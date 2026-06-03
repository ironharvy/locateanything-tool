#!/usr/bin/env bash
#
# setup.sh — One-shot setup for LocateAnything-3B on RTX 4090 Linux.
#
# Usage:
#   bash setup.sh
#
# What it does:
#   1. Creates a Python venv
#   2. Installs PyTorch with CUDA support
#   3. Installs all pip dependencies
#   4. Downloads the model from HuggingFace to local cache
#   5. Prints a success message with smoke-test instructions

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================"
echo " LocateAnything Tool — Setup"
echo "============================================"
echo ""

# ---- Detect Python ----
PYTHON=""
for py in python3.11 python3 python; do
    if command -v "$py" &>/dev/null; then
        PYVER=$("$py" --version 2>&1 | grep -oP '\d+\.\d+')
        MAJOR=$(echo "$PYVER" | cut -d. -f1)
        MINOR=$(echo "$PYVER" | cut -d. -f2)
        if [ "$MAJOR" -ge 3 ] && [ "$MINOR" -ge 10 ]; then
            PYTHON="$py"
            break
        fi
    fi
done

if [ -z "$PYTHON" ]; then
    echo "ERROR: Python 3.10+ not found. Please install Python 3.10+ first."
    exit 1
fi
echo "Using Python: $PYTHON ($($PYTHON --version))"

# ---- Detect CUDA ----
if command -v nvidia-smi &>/dev/null; then
    echo "GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
else
    echo "WARNING: nvidia-smi not found. Ensure CUDA is installed before running."
fi

# ---- Create venv ----
if [ ! -d "venv" ]; then
    echo ""
    echo "Creating virtual environment ..."
    $PYTHON -m venv venv
else
    echo ""
    echo "Virtual environment already exists, skipping creation."
fi

source venv/bin/activate
echo "Activated venv: $(which python)"

# ---- Upgrade pip ----
echo ""
echo "Upgrading pip ..."
pip install --upgrade pip -q

# ---- Install PyTorch with CUDA ----
echo ""
echo "Installing PyTorch with CUDA support ..."
# Detect CUDA version for appropriate PyTorch index
CUDA_VER=""
if command -v nvcc &>/dev/null; then
    CUDA_VER=$(nvcc --version 2>/dev/null | grep -oP 'release \K\d+\.\d+' | head -1 || echo "")
fi

if [ -n "$CUDA_VER" ]; then
    echo "Detected CUDA $CUDA_VER"
    # For CUDA 12.x, use cu124; for 11.x, use cu118
    CUDA_MAJOR=$(echo "$CUDA_VER" | cut -d. -f1)
    if [ "$CUDA_MAJOR" -ge 12 ]; then
        TORCH_INDEX="https://download.pytorch.org/whl/cu124"
    else
        TORCH_INDEX="https://download.pytorch.org/whl/cu118"
    fi
else
    echo "No nvcc found, defaulting to CUDA 12.4 PyTorch index"
    TORCH_INDEX="https://download.pytorch.org/whl/cu124"
fi

pip install torch torchvision --index-url "$TORCH_INDEX" -q

# Verify CUDA is available
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available!'; print(f'PyTorch {torch.__version__} with CUDA {torch.version.cuda} — OK')"

# ---- Install remaining dependencies ----
echo ""
echo "Installing Python dependencies from requirements.txt ..."
pip install -r requirements.txt -q

# ---- Verify key packages ----
echo ""
echo "Verifying key packages ..."
python -c "
import transformers; print(f'transformers {transformers.__version__}')
import torch; print(f'torch {torch.__version__}')
import PIL; print(f'Pillow {PIL.__version__}')
import peft; print(f'peft {peft.__version__}')
print('All core packages OK')
"

# ---- Download model ----
echo ""
echo "Downloading LocateAnything-3B model from HuggingFace ..."
MODEL_ID="nvidia/LocateAnything-3B"

python -c "
from transformers import AutoProcessor
print('Downloading processor & tokenizer ...')
processor = AutoProcessor.from_pretrained('$MODEL_ID', trust_remote_code=True)
print('Processor downloaded successfully.')
print(f'Tokenizer vocab size: {len(processor.tokenizer)}')
" || {
    echo ""
    echo "WARNING: Model download failed (network issue or HF auth required)."
    echo "You can retry manually after setup with:"
    echo "  source venv/bin/activate"
    echo "  python -c \"from transformers import AutoProcessor; AutoProcessor.from_pretrained('$MODEL_ID', trust_remote_code=True)\""
}

# ---- Done ----
echo ""
echo "============================================"
echo " Setup complete!"
echo "============================================"
echo ""
echo "To run the smoke test:"
echo "  source venv/bin/activate"
echo "  python test_worker.py"
echo ""
echo "To start the HTTP server:"
echo "  source venv/bin/activate"
echo "  python server.py"
echo ""
echo "Python API usage:"
echo "  from worker import LocateAnythingWorker"
echo "  worker = LocateAnythingWorker('nvidia/LocateAnything-3B')"
echo "  boxes = worker.locate('image.png', 'submit button')"
