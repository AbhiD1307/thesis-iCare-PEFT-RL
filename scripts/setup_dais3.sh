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
# Newer PyTorch wheels may drop older GPUs (DAIS3 = GTX 1080 Ti, sm_61). Check, and fall back to the CUDA 12.6 build.
gpu_ok() {
  python - <<'PY'
import torch, sys
cap = torch.cuda.get_device_capability(0)
arch = f"sm_{cap[0]}{cap[1]}"
ok = arch in torch.cuda.get_arch_list()
print("torch", torch.__version__, "| GPU", torch.cuda.get_device_name(0), arch, "| supported:", ok)
if ok:
    x = torch.randn(256, 256, device="cuda", dtype=torch.float16); (x @ x).sum().item()
    print("GPU matmul OK")
sys.exit(0 if ok else 1)
PY
}
if ! gpu_ok; then
  echo "== Installing a PyTorch build that supports this GPU (cu126)"
  pip install -q --force-reinstall "torch" --index-url https://download.pytorch.org/whl/cu126
  gpu_ok || { echo "PyTorch still does not support this GPU - ask me which torch version to pin"; exit 1; }
fi
python -c "import bitsandbytes as b; print('bitsandbytes', b.__version__)"
python -m pytest -q
echo "== Next: huggingface-cli login   (needs approved Llama 2 access), then scripts/run_official_baseline.sh"
