#!/usr/bin/env bash
# Is Llama-2-7b-chat available? Prefers the local copy (no Hugging Face needed).
# Usage: bash scripts/check_llama.sh
LOCAL_LLAMA=/data/adeshm2/models/Llama-2-7b-chat-hf
if [ -f "$LOCAL_LLAMA/config.json" ] && ls "$LOCAL_LLAMA"/*.safetensors >/dev/null 2>&1; then
  echo "LLAMA READY (local copy, no Hugging Face needed): $LOCAL_LLAMA"
  exit 0
fi
# Ungated mirror of meta-llama/Llama-2-7b-chat-hf; safetensors SHA-256 identical (see REWARD_DESIGN_LOG D2).
MODEL=${MODEL:-NousResearch/Llama-2-7b-chat-hf}
if python -c "from huggingface_hub import hf_hub_download; hf_hub_download('$MODEL', 'config.json')" >/dev/null 2>&1; then
  echo "LLAMA ACCESS OK ($MODEL) - run: bash scripts/save_llama_local.sh  (one-time local copy)"
else
  echo "Llama not available yet ($MODEL)."
fi
