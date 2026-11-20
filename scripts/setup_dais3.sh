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

mkdir -p "$WORK/hf_cache" "$WORK/outputs" "$WORK/tmp"
ln -sfn "$WORK/outputs" "$REPO/outputs"   # outputs/ stays on the DAIS data disk
cat > "$WORK/env.sh" <<ENV
source "$WORK/venv-icare/bin/activate"
export HF_HOME="$WORK/hf_cache"
export PYTHONPATH="$REPO/src"
# DAIS3 /tmp is shared and can fill up; keep temp files (pip, tmux, HF) on the data disk.
export TMPDIR="$WORK/tmp" TMUX_TMPDIR="$WORK/tmp"
ENV
echo "== Wrote $WORK/env.sh  (run: source $WORK/env.sh  in every new shell)"

source "$WORK/env.sh"
# Newer PyTorch wheels target newer drivers/GPUs. DAIS3: driver CUDA 12.9, GTX 1080 Ti (sm_61).
# Test with a real GPU op (an sm_60 build also runs on sm_61), and fall back to older wheels if needed.
gpu_ok() {
  python - <<'PY' 2>&1 | tail -3
import torch
print("torch", torch.__version__, "| archs", torch.cuda.get_arch_list())
x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
print("GPU matmul OK on", torch.cuda.get_device_name(0), float((x @ x).sum()))
PY
  python -c "import torch; x=torch.ones(8,8,device='cuda',dtype=torch.float16); (x@x).sum().item()" 2>/dev/null
}
if ! gpu_ok; then
  for spec in "torch|cu126" "torch==2.8.0|cu126" "torch==2.7.1|cu126" "torch==2.7.1|cu118"; do
    pkg=${spec%|*}; idx=${spec#*|}
    echo "== Trying $pkg ($idx)"
    pip install -q "$pkg" --index-url "https://download.pytorch.org/whl/$idx" || continue
    if gpu_ok; then echo "== Using $pkg ($idx)"; break; fi
  done
  gpu_ok >/dev/null || { echo "No PyTorch build worked on this GPU - paste this output to Claude"; exit 1; }
fi
python -c "import transformers, peft, trl; print('transformers', transformers.__version__, '| peft', peft.__version__, '| trl', trl.__version__)"
python -c "import bitsandbytes as b; print('bitsandbytes', b.__version__)"
python -m pytest -q
echo "== Next: huggingface-cli login   (needs approved Llama 2 access), then scripts/run_official_baseline.sh"
