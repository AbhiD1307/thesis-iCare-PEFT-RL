#!/usr/bin/env bash
# One-time: copy Llama-2-7b-chat (ungated NousResearch mirror, weights identical to meta-llama)
# into a local folder, so later runs need no Hugging Face login, approval or network.
# Usage: bash scripts/save_llama_local.sh [/data/adeshm2/models/Llama-2-7b-chat-hf]
set -euo pipefail
DEST=${1:-/data/adeshm2/models/Llama-2-7b-chat-hf}
mkdir -p "$DEST"
python - "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download
dest = sys.argv[1]
snapshot_download("NousResearch/Llama-2-7b-chat-hf", local_dir=dest,
                  allow_patterns=["*.json", "*.model", "*.safetensors"])
print("saved to", dest)
PY
du -sh "$DEST"
echo "Done. Runs now use this folder offline (scripts/run_official_baseline.sh picks it up automatically)."
