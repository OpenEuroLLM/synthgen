#!/bin/bash
#SBATCH --job-name=pp-gen-judge
#SBATCH --account=project_462001516
#SBATCH --partition=standard-g
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=16:00:00
#SBATCH --output=/scratch/project_462001516/abhasjha/prelude-sft-ablations/runs/logs/%x_%j.out
#
# Parallel-prompt synthetic EU-12 arm (transfer ablation, layer 2), full generation + judging.
# Input: the translated arm's prompts, 12 languages x ~60k (1.5x r13's 40,338 share; r13's own rows first),
# from post-training/data_prep/export_parallel_prompts.py. Two phases on the same nodes, each node
# serving 4 vLLM replicas of TP=2 from the production ROCm container:
#   1. Gemma-4-31B-it answers every prompt (synthgen generate --mode response: plain user turn, no system
#      prompt, no persona; T=0.9 top_p=0.95, 1536 tokens, as in production). Resumable: rows already in
#      outputs/sft_gen.jsonl are skipped.
#   2. Qwen3.6-27B scores {instruction, response} with the production judge prompt (T=0, thinking off).
# Smoke (pp-smoke-de 24845021): 198 prompts / 310 s on one replica at concurrency 128.
# 16 nodes x 4 replicas = 64 replicas: ~720k prompts in ~5 h, judging ~1-2 h.
# Outputs under $ROOT/outputs/: sft_gen.jsonl, loc_gen.jsonl (judge input), judged_judge.jsonl.
# Submit: sbatch production/parallel_prompt_arm/generate_judge.slurm   (from $B/code/synthgen)
set -uo pipefail
export B=/scratch/project_462001516/abhasjha/prelude-sft-ablations
export REPO=$B/code/synthgen
export SIF=/scratch/project_465002530/containers/vllm-openai-rocm.sif
export HF_HOME=/scratch/project_462001516/cache/huggingface/abhasjha
export ROOT=$B/data/datasets/prelude_ratio_study/parallel_prompt_arm/full
export EP=$ROOT/endpoints
export GEN_MODEL=google/gemma-4-31b-it
export JUDGE_MODEL=Qwen/Qwen3.6-27B
export REPLICAS_PER_NODE=4
PROMPTS=$B/data/datasets/prelude_ratio_study/parallel_prompts
mkdir -p "$ROOT/logs" "$ROOT/outputs" "$ROOT/prompts"

# One input file, 12 languages, fixed order (cs ... uk) so resume is deterministic.
if [ ! -s "$ROOT/prompts/all.jsonl" ]; then
  for l in cs de el es fi fr it nl pl ro sv uk; do cat "$PROMPTS/$l.jsonl"; done > "$ROOT/prompts/all.jsonl.tmp" \
    && mv "$ROOT/prompts/all.jsonl.tmp" "$ROOT/prompts/all.jsonl"
fi
echo "[pp] prompts: $(wc -l < "$ROOT/prompts/all.jsonl") rows"

BIND="--bind /scratch/project_462001516:/scratch/project_462001516 --bind /scratch/project_465002530:/scratch/project_465002530"
ENV="--env HF_HOME=$HF_HOME --env HF_HUB_OFFLINE=1 --env PYTHONPATH=$REPO --env REPO=$REPO --env ROOT=$ROOT --env EP=$EP --env REPLICAS_PER_NODE=$REPLICAS_PER_NODE"

cat > "$ROOT/_serve.sh" <<'CONTAINER_SCRIPT'
#!/usr/bin/env bash
# Runs inside the container on every node: 4 replicas of $MODEL served as $ROLE, endpoint files on Lustre.
set -uo pipefail
cd "$REPO"; NODE_ID=$SLURM_PROCID; HOST=$(hostname)
serve() {  # port gpus
  ROCR_VISIBLE_DEVICES=$2 vllm serve "$MODEL" --served-model-name "$ROLE" --host 0.0.0.0 --port "$1" \
    --tensor-parallel-size 2 --max-model-len 16384 --gpu-memory-utilization 0.90 --enforce-eager \
    > "$ROOT/logs/vllm_${ROLE}_node${NODE_ID}_port$1.log" 2>&1 &
}
wait_ready() {  # port replica
  for t in $(seq 1 120); do
    if curl -sf "http://localhost:$1/v1/models" >/dev/null 2>&1; then
      echo "$HOST:$1" > "$EP/$ROLE/${ROLE}_node${NODE_ID}_$2.endpoint"; echo "[ready] $ROLE node=$NODE_ID replica=$2 after ${t}0s"; return 0
    fi
    sleep 10
  done
  echo "[WARN] $ROLE node=$NODE_ID replica=$2 never came up"; return 1
}
pairs=("0,1" "2,3" "4,5" "6,7")
for i in $(seq 0 $((REPLICAS_PER_NODE - 1))); do serve $((8001 + i)) "${pairs[$i]}"; done
for i in $(seq 0 $((REPLICAS_PER_NODE - 1))); do wait_ready $((8001 + i)) "$i" || true; done
wait
CONTAINER_SCRIPT
chmod +x "$ROOT/_serve.sh"

phase() {  # role model mode in_path extra_args...
  local role=$1 model=$2 mode=$3 in=$4; shift 4
  rm -rf "$EP/$role"; mkdir -p "$EP/$role"
  srun --ntasks=$SLURM_JOB_NUM_NODES --ntasks-per-node=1 \
    singularity exec $BIND $ENV --env ROLE="$role" --env MODEL="$model" "$SIF" bash "$ROOT/_serve.sh" &
  local SRUN_PID=$!
  local expect=$((SLURM_JOB_NUM_NODES * REPLICAS_PER_NODE)) min=$((SLURM_JOB_NUM_NODES * REPLICAS_PER_NODE * 80 / 100)) n=0
  for t in $(seq 1 120); do
    n=$(ls "$EP/$role"/*.endpoint 2>/dev/null | wc -l)
    [ $((t % 6)) -eq 0 ] && echo "  [${t}0s] $role replicas up: $n/$expect"
    [ "$n" -ge "$min" ] && break
    kill -0 $SRUN_PID 2>/dev/null || { echo "[pp] FATAL: $role servers died"; return 1; }
    sleep 10
  done
  [ "$n" -ge "$min" ] || { echo "[pp] FATAL: only $n/$expect $role replicas (need $min)"; kill $SRUN_PID; return 1; }
  sleep 60; n=$(ls "$EP/$role"/*.endpoint 2>/dev/null | wc -l)
  echo "[pp] $role phase: $n replicas, concurrency $((n * 256)), start $(date)"
  singularity exec $BIND $ENV "$SIF" bash -c "cd '$REPO' && python3 -m synthgen.cli generate --root '$ROOT' \
    --concurrency $((n * 256)) --mode $mode --backend vllm --models $role --in '$in' \
    --endpoints-dir '$EP/$role' --min-endpoints $min --max-attempts 3 --retry-delay 15 $*"
  local rc=$?
  echo "[pp] $role phase: exit $rc $(date)"
  kill $SRUN_PID 2>/dev/null; wait $SRUN_PID 2>/dev/null
  # vllm workers outlive the API server on ROCm occasionally: make sure the GPUs are free for the next phase
  srun --ntasks=$SLURM_JOB_NUM_NODES --ntasks-per-node=1 bash -c 'pkill -u $USER -f "vllm serve" 2>/dev/null; sleep 20; true'
  return $rc
}

phase gen "$GEN_MODEL" response "$ROOT/prompts/all.jsonl" --max-tokens 1536 || exit 1

singularity exec $BIND $ENV "$SIF" python3 - <<PY
import json
rows = [json.loads(l) for l in open('$ROOT/outputs/sft_gen.jsonl')]
ok = [r for r in rows if not r.get('error')]
print(f'[pp] generation: {len(ok)} responses, {len(rows)-len(ok)} errors')
with open('$ROOT/outputs/loc_gen.jsonl', 'w') as f:
    for r in ok:
        f.write(json.dumps({'id': r['id'], 'lang': r['lang'], 'instruction': r['prompt'], 'response': r['response'],
                            'model': r['model'], 'usage': r.get('usage', {})}, ensure_ascii=False) + '\n')
PY

phase judge "$JUDGE_MODEL" judge "$ROOT/outputs/loc_gen.jsonl" || exit 1

singularity exec $BIND $ENV "$SIF" python3 - <<PY
import json, collections
jd = [json.loads(l) for l in open('$ROOT/outputs/judged_judge.jsonl')]
by = collections.defaultdict(collections.Counter)
for j in jd: by[j['lang']][j.get('score', 'err')] += 1
print('[pp] per-language keep rate (score >= 7):')
for l in sorted(by):
    n = sum(by[l].values()); k = sum(v for s, v in by[l].items() if isinstance(s, (int, float)) and s >= 7)
    print(f'  {l}: {k}/{n} = {k/n:.3f}')
PY
echo "[pp] ALL DONE $(date)"
