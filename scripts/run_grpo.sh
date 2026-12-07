#!/usr/bin/env bash
# GRPO on Llama-2-7b-chat (DAIS3) + evaluation against the zero-shot baseline.
#   START=base (default): RFT from the base model with a fresh LoRA      -> run grpo_r16
#   START=sft           : SFT -> RFT, continuing the SFT+augment adapter -> run sft_grpo_r16
# Usage (inside tmux): source /data/adeshm2/env.sh && bash scripts/run_grpo.sh
# Quick test first:    STEPS=4 RUN=grpo_test bash scripts/run_grpo.sh
# Env: STEPS (default 200), START, RUN, SFT_ADAPTER, MODEL, QUANT, LR, TEMP.
set -euo pipefail
cd "$(dirname "$0")/.."
LOCAL_LLAMA=/data/adeshm2/models/Llama-2-7b-chat-hf
MODEL=${MODEL:-$LOCAL_LLAMA}; [ -d "$MODEL" ] && export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
QUANT=${QUANT:-true}; STEPS=${STEPS:-200}; START=${START:-base}
LR=${LR:-1.0e-5}; TEMP=${TEMP:-1.0}
SFT_ADAPTER=${SFT_ADAPTER:-outputs/sft_qlora_r16_augment/adapter}
if [ "$START" = sft ]; then RUN=${RUN:-sft_grpo_r16}; INIT="init_adapter=$SFT_ADAPTER"
  [ -f "$SFT_ADAPTER/adapter_config.json" ] || { echo "SFT adapter not found: $SFT_ADAPTER"; exit 1; }
else RUN=${RUN:-grpo_r16}; INIT=""; fi
echo "== GRPO run $RUN (start: $START, steps: $STEPS) on $MODEL (4-bit: $QUANT)"

# Prompts: EPITOME + iCare training prompts with personality (data/processed/icare/prompts_train.jsonl).
python -m icare_ft.data.epitome --config configs/base.yaml > /dev/null
python -m icare_ft.data.icare --config configs/base.yaml > /dev/null

# Each optimizer step: 4 prompts x 4 sampled replies (group size 4), up to 160 new tokens per reply.
# Replies are generated 4 at a time (one prompt's group per micro-batch) to fit 11 GB.
if [ ! -f outputs/$RUN/adapter/adapter_config.json ]; then
  python -m icare_ft.train.grpo --config configs/grpo.yaml --set model.name_or_path=$MODEL model.load_in_4bit=$QUANT \
      run_name=$RUN data.processed_dir=data/processed/icare $INIT \
      train.max_steps=$STEPS train.lr=$LR train.batch_size=4 train.grad_accum=4 train.num_generations=4 \
      train.max_completion_length=160 train.logging_steps=5 generation.temperature=$TEMP
fi
TITLE="GRPO ($START start, $STEPS steps)" bash scripts/eval_adapter.sh $RUN
