#!/usr/bin/env bash
# Install the OmniVoice engine (needs an NVIDIA GPU, ~11 GB of disk).
#
# OmniVoice needs PyTorch, which brings its own CUDA libraries. It gets its own
# virtualenv so it can never disturb the onnxruntime-gpu setup Piper relies on.
# The model weights are licensed CC-BY-NC: personal, non-commercial use only.
set -euo pipefail

ROOT="${AUDIOBOOK_OMNIVOICE_DIR:-$HOME/.local/share/audiobook-reader/omnivoice}"
mkdir -p "$ROOT"

if [ ! -x "$ROOT/venv/bin/python" ]; then
    echo ">> Creating virtualenv in $ROOT/venv"
    python3 -m venv "$ROOT/venv"
fi

echo ">> Installing OmniVoice + PyTorch (large download on first run)..."
"$ROOT/venv/bin/python" -m pip install --quiet --upgrade pip
"$ROOT/venv/bin/python" -m pip install --quiet \
    "torch==2.8.0" "torchaudio==2.8.0" "omnivoice==0.2.1" "transformers==5.27.1" soundfile

if [ ! -f "$ROOT/model/model.safetensors" ]; then
    echo ">> Downloading the model (3.1 GB)..."
    "$ROOT/venv/bin/python" -c "import sys; from huggingface_hub import snapshot_download; snapshot_download('k2-fsa/OmniVoice', local_dir=sys.argv[1])" "$ROOT/model"
fi

echo ">> Checking the GPU..."
"$ROOT/venv/bin/python" -c "import torch, omnivoice; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('OK:', torch.cuda.get_device_name(0))"
