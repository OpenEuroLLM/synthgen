#!/bin/bash
#SBATCH --job-name=pp-smoke-de
#SBATCH --account=project_462001516
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/project_462001516/abhasjha/prelude-sft-ablations/runs/logs/%x_%j.out
#
# Parallel-prompt synthetic EU-12 arm (transfer ablation, layer 2), generation smoke:
# 200 German prompts from the translated arm (data_prep/export_parallel_prompts.py --limit 200)
# answered by Gemma-4-31B-it (production generator, sampling T=0.9 top_p=0.95, 1536 tokens, no system
# prompt, no persona) and scored by Qwen3.6-27B with the production judge prompt (T=0, thinking off).
# One node of dev-g: gen replica TP=2 on GCDs 0,1 and judge replica TP=2 on GCDs 2,3, both from the
# vLLM ROCm container the 35-language production run used. Prints the score histogram and 10 samples.
set -uo pipefail
export B=/scratch/project_462001516/abhasjha/prelude-sft-ablations
export REPO=$B/code/synthgen
export SIF=/scratch/project_465002530/containers/vllm-openai-rocm.sif
export HF_HOME=/scratch/project_462001516/cache/huggingface/abhasjha
export ROOT=$B/data/datasets/prelude_ratio_study/parallel_prompt_arm/smoke_de   # synthgen --root
export EP=$ROOT/endpoints
export GEN_MODEL=google/gemma-4-31b-it
export JUDGE_MODEL=Qwen/Qwen3.6-27B
IN=$B/data/datasets/prelude_ratio_study/parallel_prompts_smoke/de.jsonl

rm -rf "$EP"; mkdir -p "$EP/gen" "$EP/judge" "$ROOT/logs" "$ROOT/outputs"
[ -s "$IN" ] || { echo "missing $IN"; exit 1; }

cat > "$ROOT/_serve.sh" <<'CONTAINER_SCRIPT'
#!/usr/bin/env bash
set -uo pipefail
cd "$REPO"
serve() {  # role port gpus model
  ROCR_VISIBLE_DEVICES=$3 vllm serve "$4" --served-model-name "$1" --host 0.0.0.0 --port "$2" \
    --tensor-parallel-size 2 --max-model-len 16384 --gpu-memory-utilization 0.90 --enforce-eager \
    > "$ROOT/logs/vllm_$1.log" 2>&1 &
}
wait_ready() {  # role port
  for t in $(seq 1 120); do
    if curl -sf "http://localhost:$2/v1/models" >/dev/null 2>&1; then
      echo "$(hostname):$2" > "$EP/$1/$1_0.endpoint"; echo "[ready] $1 after ${t}0s"; return 0
    fi
    sleep 10
  done
  echo "[FATAL] $1 never came up"; return 1
}
serve gen 8001 0,1 "$GEN_MODEL"
serve judge 8002 2,3 "$JUDGE_MODEL"
wait_ready gen 8001 && wait_ready judge 8002 || exit 1
wait
CONTAINER_SCRIPT
chmod +x "$ROOT/_serve.sh"

singularity exec --bind /scratch/project_462001516:/scratch/project_462001516 \
  --bind /scratch/project_465002530:/scratch/project_465002530 \
  --env HF_HOME="$HF_HOME" --env HF_HUB_OFFLINE=1 --env PYTHONPATH="$REPO" \
  --env REPO="$REPO" --env ROOT="$ROOT" --env EP="$EP" --env GEN_MODEL="$GEN_MODEL" --env JUDGE_MODEL="$JUDGE_MODEL" \
  "$SIF" bash "$ROOT/_serve.sh" &
SERVE_PID=$!

for t in $(seq 1 120); do
  [ -s "$EP/gen/gen_0.endpoint" ] && [ -s "$EP/judge/judge_0.endpoint" ] && break
  kill -0 $SERVE_PID 2>/dev/null || { echo "[smoke] server launcher died"; exit 1; }
  sleep 10
done
[ -s "$EP/gen/gen_0.endpoint" ] && [ -s "$EP/judge/judge_0.endpoint" ] || { echo "[smoke] endpoints missing"; kill $SERVE_PID; exit 1; }
echo "[smoke] endpoints up $(date)"

singularity exec --bind /scratch/project_462001516:/scratch/project_462001516 \
  --bind /scratch/project_465002530:/scratch/project_465002530 \
  --env HF_HOME="$HF_HOME" --env HF_HUB_OFFLINE=1 --env PYTHONPATH="$REPO" \
  "$SIF" bash -c "
set -uo pipefail
cd '$REPO'
echo '[smoke] generation start' \$(date)
python3 -m synthgen.cli generate --root '$ROOT' --concurrency 128 --mode response --backend vllm --models gen \
  --in '$IN' --endpoints-dir '$EP/gen' --max-tokens 1536 --max-attempts 3 --retry-delay 15
echo '[smoke] generation done' \$(date)
python3 - <<'PY'
import json
rows = [json.loads(l) for l in open('$ROOT/outputs/sft_gen.jsonl')]
ok = [r for r in rows if not r.get('error')]
print(f'[smoke] {len(ok)} responses, {len(rows)-len(ok)} errors')
with open('$ROOT/outputs/loc_gen.jsonl', 'w') as f:
    for r in ok:
        f.write(json.dumps({'id': r['id'], 'lang': r['lang'], 'instruction': r['prompt'], 'response': r['response'],
                            'model': r['model'], 'usage': r.get('usage', {})}, ensure_ascii=False) + '\n')
PY
echo '[smoke] judge start' \$(date)
python3 -m synthgen.cli generate --root '$ROOT' --concurrency 128 --mode judge --backend vllm --models judge \
  --in '$ROOT/outputs/loc_gen.jsonl' --endpoints-dir '$EP/judge' --max-attempts 3 --retry-delay 15
echo '[smoke] judge done' \$(date)
python3 - <<'PY'
import json, collections, random
loc = {json.loads(l)['id']: json.loads(l) for l in open('$ROOT/outputs/loc_gen.jsonl')}
jd = [json.loads(l) for l in open('$ROOT/outputs/judged_judge.jsonl')]
sc = collections.Counter(j.get('score', 'err') for j in jd)
print('[smoke] score histogram:', dict(sorted(sc.items(), key=lambda x: str(x[0]))))
keep = sum(v for k, v in sc.items() if isinstance(k, (int, float)) and k >= 7)
print(f'[smoke] keep rate (score>=7): {keep}/{len(jd)}')
random.Random(0).shuffle(jd)
for j in jd[:10]:
    r = loc[j['id']]
    print('=' * 100); print('ID', j['id'], 'SCORE', j.get('score'), '|', (j.get('reason') or '')[:300])
    print('--- PROMPT ---'); print(r['instruction'][:800]); print('--- RESPONSE ---'); print(r['response'][:1500])
PY
"
RC=$?
echo "[smoke] exit $RC $(date)"
kill $SERVE_PID 2>/dev/null; exit $RC
