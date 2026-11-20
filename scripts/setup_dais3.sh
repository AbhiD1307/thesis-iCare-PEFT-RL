#!/usr/bin/env bash
# One-time setup on the DAIS3 research server.
# Usage (on DAIS3):  bash scripts/setup_dais3.sh /data/<your-netid>
# Everything (venv, Hugging Face model cache, outputs) lives under the DAIS project dir,
# not in $HOME, per DAIS storage rules and docs/DATA_POLICY.md.
set -euo pipefail
WORK=${1:?usage: setup_dais3.sh /data/<your-netid>}
cd "$(dirname "$0")/.."
REPO=$PWD

echo "== GPUs"; nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv || { echo "no GPU visible"; exit 1; }

PY=$(command -v python3.11 || command -v python3.10 || command -v python3)
echo "== Python: $PY ($($PY --version))"
$PY -m venv "$WORK/venv-icare"
source "$WORK/venv-icare/bin/activate"
pip install -q --upgrade pip
pip install -q -e ".[cuda,dev]"

mkdir -p "$WORK/hf_cache" "$WORK/outputs"
ln -sfn "$WORK/outputs" "$REPO/outputs"   # outputs/ stays on the DAIS data disk
cat > "$WORK/env.sh" <<ENV
source "$WORK/venv-icare/bin/activate"
export HF_HOME="$WORK/hf_cache"
export PYTHONPATH="$REPO/src"
ENV
echo "== Wrote $WORK/env.sh  (run: source $WORK/env.sh  in every new shell)"

source "$WORK/env.sh"
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.device_count(),'GPU(s)')"
python -m pytest -q
echo "== Next: huggingface-cli login   (needs approved Llama 2 access), then scripts/run_official_baseline.sh"
