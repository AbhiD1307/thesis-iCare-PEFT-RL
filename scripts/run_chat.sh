#!/usr/bin/env bash
# DAIS3 by default. Use --local first for an offline laptop demonstration.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ ${1:-} == --local ]]; then
  shift
  export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
  exec .venv/bin/python -m icare_ft.demo.web_chat --config configs/demo_local.yaml "$@"
fi
MODEL=${MODEL:-/data/adeshm2/models/Llama-2-7b-chat-hf}
if [[ "$MODEL" = /* && ! -d "$MODEL" ]]; then
  echo "DAIS3 model directory not found. On the laptop, run 'make demo'." >&2
  exit 1
fi
[[ -d "$MODEL" ]] && export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
exec python -m icare_ft.demo.web_chat --config configs/base.yaml \
  --set "model.name_or_path=$MODEL" model.load_in_4bit=true "$@"
