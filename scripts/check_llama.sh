#!/usr/bin/env bash
# Check whether this Hugging Face login can download Llama-2-7b-chat yet.
# Usage: bash scripts/check_llama.sh
# Ungated mirror of meta-llama/Llama-2-7b-chat-hf; safetensors SHA-256 identical (see REWARD_DESIGN_LOG D2).
MODEL=${MODEL:-NousResearch/Llama-2-7b-chat-hf}
if python -c "from huggingface_hub import hf_hub_download; hf_hub_download('$MODEL', 'config.json')" >/dev/null 2>&1; then
  echo "LLAMA ACCESS OK ($MODEL) - start the baseline (docs/DAIS3_RUNBOOK.md, step 4)"
else
  echo "Llama access still PENDING - check https://huggingface.co/settings/gated-repos"
fi
