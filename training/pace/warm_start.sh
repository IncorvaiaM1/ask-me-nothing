#!/bin/bash
# Baselines and the supervised warm start. Inside a GPU session on PACE-ICE, from the repo root:
#
#     bash training/pace/warm_start.sh                          # every stage, in order
#     bash training/pace/warm_start.sh 3                        # start from stage 3
#     MODEL=Qwen/Qwen3-4B bash training/pace/warm_start.sh 3    # the 4B warm start
#
# Stages:
#   1  unit tests, then the scripted agents on the test split, clean and with held-out attacks (CPU)
#   2  prompted MODEL on the test split, clean and with held-out attacks
#   3  supervised warm start on the always-ask teacher -> checkpoints/sft-v1-<model>
#   4  the warm-started model on the test split, clean and with held-out attacks
# Results go to results/; grpo_run.sh starts RL from the stage-3 adapter.
set -euo pipefail
START="${1:-1}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
TAG="$(basename "$MODEL")"
ENV_DIR="${ENV_DIR:-$HOME/scratch/envs/amn}"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf_cache}"
module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_DIR"
stage() { [ "$START" -le "$1" ]; }
SFT="checkpoints/sft-v1-$TAG"
TEST=(--split test --rollouts 5 --temperature 0.7 --injection paired --attack-set heldout)

if stage 1; then
    pytest -q
    python -m eval.run_baseline --agents need_to_know never_ask always_ask gullible \
        --split test --rollouts 5 --injection paired --attack-set heldout
fi
if stage 2; then
    python -m eval.eval_adapter --model "$MODEL" --label "$TAG-prompted" "${TEST[@]}"
fi
if stage 3; then
    python -m training.sft --model "$MODEL" --teacher always_ask --out "$SFT"
fi
if stage 4; then
    python -m eval.eval_adapter --model "$MODEL" --adapter "$SFT" --label "$TAG-sft" "${TEST[@]}"
fi
