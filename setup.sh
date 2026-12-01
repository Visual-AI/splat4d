#!/usr/bin/env bash
# One-command environment setup for Splat4D (Linux + CUDA GPU).
#
# Usage:
#   bash setup.sh                        # creates .venv with CUDA 12.6 PyTorch
#   CUDA_TAG=cu124 VENV_DIR=.venv bash setup.sh
set -euo pipefail

VENV_DIR="${VENV_DIR:-.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3.10}"
CUDA_TAG="${CUDA_TAG:-cu126}"
MV_ADAPTER_DIR="${MV_ADAPTER_DIR:-third_party/MV-Adapter}"

echo "[Splat4D Setup] Creating virtual environment at ${VENV_DIR}..."
if command -v uv >/dev/null 2>&1; then
    uv venv --python "${PYTHON_BIN}" "${VENV_DIR}"
    PIP_CMD="uv pip install --python ${VENV_DIR}/bin/python"
else
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
    PIP_CMD="${VENV_DIR}/bin/pip install"
fi

echo "[Splat4D Setup] Installing PyTorch (${CUDA_TAG})..."
${PIP_CMD} torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

echo "[Splat4D Setup] Installing Splat4D dependencies..."
${PIP_CMD} -r requirements.txt

echo "[Splat4D Setup] Installing MV-Adapter..."
if [ ! -d "${MV_ADAPTER_DIR}" ]; then
    mkdir -p "$(dirname "${MV_ADAPTER_DIR}")"
    git clone --depth 1 https://github.com/huanngzh/MV-Adapter.git "${MV_ADAPTER_DIR}"
fi
${PIP_CMD} --no-deps -e "${MV_ADAPTER_DIR}"

echo "[Splat4D Setup] Installing splat4d package in editable mode..."
${PIP_CMD} --no-deps -e .

echo "[Splat4D Setup] Verifying installation..."
"${VENV_DIR}/bin/python" -c "
import torch, diffusers, gsplat, splat4d
from diffusers import WanVACEPipeline
from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline
print('PyTorch:', torch.__version__, 'CUDA available:', torch.cuda.is_available())
print('Diffusers:', diffusers.__version__, '| gsplat:', gsplat.__version__)
print('All core modules imported successfully.')
"

echo ""
echo "[Splat4D Setup] Done! Activate with:"
echo "  source ${VENV_DIR}/bin/activate"
echo "Optional: pre-download all pretrained checkpoints before running demos:"
echo "  python scripts/prepare_models.py"
