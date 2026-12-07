#!/usr/bin/env bash
set -euo pipefail

echo "======================================================================"
echo "          TESSERA MI300X ROCm ENVIRONMENT & BUILD SETUP               "
echo "======================================================================"

if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -y
    sudo apt-get install -y build-essential git tmux python3-pip python3-venv htop
fi

if ! python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    echo "[SETUP] Installing PyTorch with ROCm support..."
    pip3 install --upgrade pip
    pip3 install torch numpy --index-url https://download.pytorch.org/whl/rocm6.2
else
    echo "[SETUP] PyTorch ROCm GPU already available."
fi

python3 - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("HIP/CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"VRAM: {total_b / (1024**3):.1f} GB total ({free_b / (1024**3):.1f} GB free)")
    print("BF16 supported:", torch.cuda.is_bf16_supported())
PY

echo "[SETUP] Building Tessera C engine & tools..."
make clean
make -j"$(nproc)" all tools
make test
make test-gpu

echo "[SETUP] MI300X setup complete!"
