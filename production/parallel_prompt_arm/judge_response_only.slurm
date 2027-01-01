#!/bin/bash
#SBATCH --job-name=pp-judge-ro
#SBATCH --account=project_462001516
#SBATCH --partition=standard-g
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/project_462001516/abhasjha/prelude-sft-ablations/runs/logs/%x_%j.out
#
# Parallel-prompt arm: second judge pass with the RESPONSE-ONLY prompt (SYNTHGEN_JUDGE_PROMPT=response-only,
# synthgen/localized/prompts.py JUDGE_RESPONSE_ONLY_PROMPT). Same Qwen3.6-27B judge, T=0, thinking off; the
# instruction is fixed by design so the production prompt's disqualifying-task rules are dropped.
# Input: loc_gen.jsonl of a generation run; output: $OUTROOT/outputs/judged_judge.jsonl (own --root so the
# production-prompt scores in the generation root are kept).
#   IN=<loc_gen.jsonl> OUTROOT=<dir> sbatch [-p dev-g -N 1 -t 1:00:00] production/parallel_prompt_arm/judge_response_only.slurm
set -uo pipefail
export B=/scratch/project_462001516/abhasjha/prelude-sft-ablations
export REPO=$B/code/synthgen
export SIF=/scratch/project_465002530/containers/vllm-openai-rocm.sif
export HF_HOME=/scratch/project_462001516/cache/huggingface/abhasjha
export JUDGE_MODEL=Qwen/Qwen3.6-27B
export REPLICAS_PER_NODE=4
IN=${IN:?set IN=<loc_gen.jsonl>}; export ROOT=${OUTROOT:?set OUTROOT}; export EP=$ROOT/endpoints
mkdir -p "$ROOT/logs" "$ROOT/outputs"; rm -rf "$EP"; mkdir -p "$EP/judge"
[ -s "$IN" ] || { echo "missing $IN"; exit 1; }
echo "[ro] input $(wc -l < "$IN") rows -> $ROOT"

BIND="--bind /scratch/project_462001516:/scratch/project_462001516 --bind /scratch/project_465002530:/scratch/project_465002530"
ENV="--env HF_HOME=$HF_HOME --env HF_HUB_OFFLINE=1 --env PYTHONPATH=$REPO --env REPO=$REPO --env ROOT=$ROOT --env EP=$EP --env REPLICAS_PER_NODE=$REPLICAS_PER_NODE --env ROLE=judge --env MODEL=$JUDGE_MODEL"

cat > "$ROOT/_serve.sh" <<'CONTAINER_SCRIPT'
#!/usr/bin/env bash
set -uo pipefail
cd "$REPO"; NODE_ID=$SLURM_PROCID; HOST=$(hostname)
serve() { ROCR_VISIBLE_DEVICES=$2 vllm serve "$MODEL" --served-model-name "$ROLE" --host 0.0.0.0 --port "$1" \
    --tensor-parallel-size 2 --max-model-len 16384 --gpu-memory-utilization 0.90 --enforce-eager \
    > "$ROOT/logs/vllm_${ROLE}_node${NODE_ID}_port$1.log" 2>&1 & }
wait_ready() { for t in $(seq 1 120); do
    if curl -sf "http://localhost:$1/v1/models" >/dev/null 2>&1; then
      echo "$HOST:$1" > "$EP/$ROLE/${ROLE}_node${NODE_ID}_$2.endpoint"; echo "[ready] $ROLE node=$NODE_ID replica=$2 after ${t}0s"; return 0; fi
    sleep 10; done; echo "[WARN] $ROLE node=$NODE_ID replica=$2 never came up"; return 1; }
pairs=("0,1" "2,3" "4,5" "6,7")
for i in $(seq 0 $((REPLICAS_PER_NODE - 1))); do serve $((8001 + i)) "${pairs[$i]}"; done
for i in $(seq 0 $((REPLICAS_PER_NODE - 1))); do wait_ready $((8001 + i)) "$i" || true; done
wait
CONTAINER_SCRIPT
chmod +x "$ROOT/_serve.sh"

srun --ntasks=$SLURM_JOB_NUM_NODES --ntasks-per-node=1 singularity exec $BIND $ENV "$SIF" bash "$ROOT/_serve.sh" &
SRUN_PID=$!
expect=$((SLURM_JOB_NUM_NODES * REPLICAS_PER_NODE)); min=$((expect * 80 / 100)); n=0
for t in $(seq 1 120); do
  n=$(ls "$EP/judge"/*.endpoint 2>/dev/null | wc -l); [ "$n" -ge "$min" ] && break
  kill -0 $SRUN_PID 2>/dev/null || { echo "[ro] FATAL: servers died"; exit 1; }; sleep 10
done
[ "$n" -ge "$min" ] || { echo "[ro] FATAL: only $n/$expect replicas"; kill $SRUN_PID; exit 1; }
sleep 30; n=$(ls "$EP/judge"/*.endpoint | wc -l); echo "[ro] $n replicas, start $(date)"

singularity exec $BIND $ENV --env SYNTHGEN_JUDGE_PROMPT=response-only "$SIF" bash -c "cd '$REPO' && \
  python3 -m synthgen.cli generate --root '$ROOT' --concurrency $((n * 256)) --mode judge --backend vllm --models judge \
  --in '$IN' --endpoints-dir '$EP/judge' --min-endpoints $min --max-attempts 3 --retry-delay 15"
RC=$?; echo "[ro] judge exit $RC $(date)"
kill $SRUN_PID 2>/dev/null

singularity exec $BIND $ENV "$SIF" python3 - <<PY
import json, collections
jd = [json.loads(l) for l in open('$ROOT/outputs/judged_judge.jsonl')]
by = collections.defaultdict(collections.Counter)
for j in jd: by[j['lang']][j.get('score', 'err')] += 1
print('[ro] per-language score histogram and keep rate (>=7):')
for l in sorted(by):
    n = sum(by[l].values()); k = sum(v for s, v in by[l].items() if isinstance(s, (int, float)) and s >= 7)
    print(f'  {l}: keep {k}/{n} = {k/n:.3f}  hist {dict(sorted(by[l].items(), key=lambda x: str(x[0])))}')
PY
echo "[ro] ALL DONE $(date)"; exit $RC
