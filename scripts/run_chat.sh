#!/usr/bin/env bash
# Mini Carebot web chat on DAIS3 (research demo). See src/icare_ft/demo/web_chat.py.
# Usage: bash scripts/run_chat.sh [--adapter outputs/<run>/adapter] [--port 7860]
set -euo pipefail
cd "$(dirname "$0")/.."
LOCAL_LLAMA=/data/adeshm2/models/Llama-2-7b-chat-hf
MODEL=${MODEL:-$LOCAL_LLAMA}
[ -d "$MODEL" ] && export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}   # GPU 1, so GPU 0 stays free for experiments
python -m icare_ft.demo.web_chat --config configs/base.yaml \
  --set model.name_or_path=$MODEL model.load_in_4bit=true "$@"
