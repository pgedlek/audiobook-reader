#!/usr/bin/env bash
# Re-enable GPU (CUDA) execution for Piper.
#
# Why this script exists: piper-tts depends on the CPU `onnxruntime` package.
# Any `pip install` (including `pip install -e .`) can re-resolve that dependency
# and reinstall the CPU build on top of `onnxruntime-gpu`, which silently
# disables CUDA (you'll see "CUDAExecutionProvider is not in available providers").
# Run this script afterwards to restore the GPU build.
set -euo pipefail

cd "$(dirname "$0")/.."
VENV="${VENV:-.venv}"
PIP="$VENV/bin/pip"
PY="$VENV/bin/python"

echo ">> Removing any CPU/GPU onnxruntime builds..."
"$PIP" uninstall -y onnxruntime onnxruntime-gpu >/dev/null 2>&1 || true

echo ">> Installing onnxruntime-gpu (CUDA 12) + CUDA/cuDNN libraries..."
"$PIP" install "onnxruntime-gpu==1.22.0" \
    nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cublas-cu12 \
    nvidia-cufft-cu12 nvidia-curand-cu12

echo ">> Verifying CUDA provider is available..."
"$PY" - <<'PY'
import onnxruntime as ort
ort.preload_dlls()
providers = ort.get_available_providers()
print("Available providers:", providers)
if "CUDAExecutionProvider" in providers:
    print("OK: GPU acceleration is enabled. Run with --cuda (CLI) or tick the GPU box (web).")
else:
    raise SystemExit("ERROR: CUDAExecutionProvider still missing — check GPU/driver setup.")
PY
