#!/bin/bash
#SBATCH --job-name=ja-dedupe
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=80
#SBATCH --time=03:00:00
#SBATCH --partition=acc
#SBATCH --account=ehpc532
#SBATCH --qos=acc_ehpc
#SBATCH --array=0-2
#SBATCH --output=production/35lang_run/logs/embed_dedupe_ja_%A_%a.out
#
# Step 2 of the judge ablation (tracker #58): the production exact + embedding near-dedupe, unchanged
# (MiniLM >= 0.97, LaBSE >= 0.96 for mt/ga/eu/is, within language), applied to each sampled pool:
#   0 nojudge, 1 rejected, 2 strict   (datasets/prelude_ratio_study/judge_ablation/<arm>.jsonl)
# Same container, overlay and thresholds as run_embed_dedupe_mn5.slurm.
set -uo pipefail
module load singularity/4.1.5

ARMS=(nojudge rejected strict); ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
SIF=/gpfs/scratch/ehpc532/eit234648/vllm/vllm-v0.22.1.sif
OVL=/gpfs/scratch/ehpc532/eit234648/st_overlay
REPO=/gpfs/scratch/ehpc532/eit234648/synthgen
D=/gpfs/scratch/ehpc532/eit234648/datasets/prelude_ratio_study/judge_ablation
MODEL=/gpfs/scratch/ehpc532/eit234648/models/paraphrase-ml-minilm

COMMON="--nv --bind /gpfs/scratch/ehpc532 \
  --env PYTHONPATH=$OVL:$REPO \
  --env HF_HOME=/gpfs/scratch/ehpc532/eit234648/.hf_cache \
  --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env TOKENIZERS_PARALLELISM=false --env OMP_NUM_THREADS=1"

[ -f "$D/$ARM.jsonl" ] || { echo "FATAL: $D/$ARM.jsonl missing (run judge_ablation_select.slurm first)" >&2; exit 2; }
echo "[ja-dedupe] $ARM start $(date) on $(hostname)"
singularity exec $COMMON "$SIF" python3 "$REPO/production/35lang_run/run_embed_dedupe.py" \
  --input  "$D/$ARM.jsonl" \
  --output "$D/$ARM.dedup_embed.jsonl" \
  --report "$D/$ARM.dedup_embed.report.json" \
  --embedding-model "$MODEL" \
  --embedding-device cuda \
  --embedding-threshold 0.97 \
  --lang-overrides "$REPO/production/35lang_run/embed_dedupe_lang_overrides.json" \
  --embedding-workers 4
RC=$?
echo "[ja-dedupe] $ARM exit $RC $(date)"
exit $RC
