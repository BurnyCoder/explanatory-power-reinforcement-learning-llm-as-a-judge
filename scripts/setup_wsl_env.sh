#!/usr/bin/env bash
# Global context: Sets up the reproducible WSL2 Linux GPU environment for EP-GRPO
# on NVIDIA Blackwell (RTX 5070, sm_120) with CUDA 12.8 PyTorch, Transformers >=5.0,
# TRL, PEFT, and bitsandbytes, keeping model caches off Windows C: drive.
# Reference: https://pytorch.org/get-started/locally/ and https://huggingface.co/docs/trl/

set -euo pipefail

# Local explanation: Keep Python venv on fast WSL2 native ext4, while routing heavy model
# weights, checkpoints, and SQLite judge caches to `/mnt/d/AI/ep-grpo` when available so
# WSL2's `ext4.vhdx` never exhausts Windows C: drive free space.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WSL_ENV_DIR="${HOME}/projects/ep-grpo-wsl"
if [[ -d "/mnt/d/AI" ]]; then
  WSL_CACHE_DIR="/mnt/d/AI/ep-grpo"
else
  WSL_CACHE_DIR="${HOME}/ep-grpo-cache"
fi

mkdir -p "${WSL_ENV_DIR}" "${WSL_CACHE_DIR}/hf_cache" "${WSL_CACHE_DIR}/checkpoints" "${WSL_CACHE_DIR}/judge_cache"

export UV_HTTP_TIMEOUT=300
export UV_CONCURRENT_DOWNLOADS=2

echo "[EP-GRPO] Creating WSL2 Python 3.12 virtual environment at ${WSL_ENV_DIR}/.venv ..."
uv venv "${WSL_ENV_DIR}/.venv" --python 3.12 --allow-existing

echo "[EP-GRPO] Installing PyTorch CUDA 12.8 (Blackwell sm_120 support) ..."
uv pip install --python "${WSL_ENV_DIR}/.venv/bin/python" \
  torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu128

echo "[EP-GRPO] Installing ep-grpo editable package with [ml,dev] extras ..."
uv pip install --python "${WSL_ENV_DIR}/.venv/bin/python" \
  -e "${REPO_DIR}[ml,dev]"

echo "[EP-GRPO] Verifying Blackwell sm_120 CUDA & ML library versions ..."
"${WSL_ENV_DIR}/.venv/bin/python" - <<'PY'
import torch, transformers, trl, peft, bitsandbytes
print("TORCH:", torch.__version__)
print("CUDA_AVAILABLE:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("COMPUTE_CAP:", torch.cuda.get_device_capability(0))
    x = torch.randn(4, 4, device="cuda")
    print("CUDA_MATMUL_OK:", float((x @ x.T).sum().item()))
print("TRANSFORMERS:", transformers.__version__)
print("TRL:", trl.__version__)
print("PEFT:", peft.__version__)
print("BITSANDBYTES:", bitsandbytes.__version__)
PY

echo "[EP-GRPO] Checking PDF/LaTeX compilers in WSL2 ..."
for tool in pdflatex xelatex tectonic typst weasyprint pandoc; do
  if command -v "${tool}" >/dev/null 2>&1; then
    echo "PDF_TOOL_FOUND: ${tool} -> $(command -v "${tool}")"
  fi
done
echo "[EP-GRPO] WSL2 GPU setup complete."
