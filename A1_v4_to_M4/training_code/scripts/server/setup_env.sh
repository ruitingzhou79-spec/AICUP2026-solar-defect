#!/usr/bin/env bash
# Create the Phase 2 conda env on the GPU server (run once from the project root).
#   bash scripts/server/setup_env.sh            # env name: aicup
set -euo pipefail
ENV_NAME=${1:-aicup}

source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n "$ENV_NAME" python=3.11
conda activate "$ENV_NAME"
python -m pip install --upgrade pip
# PyPI Linux wheels of torch ship their own CUDA runtime; the server driver (CUDA 13.2) is newer.
pip install torch torchvision
pip install -r requirements-phase2.txt

# Ultralytics pulls opencv-python, which needs libGL; fall back to the headless build if missing.
if ! python -c "import cv2" 2>/dev/null; then
    pip uninstall -y opencv-python
    pip install opencv-python-headless
fi

python - <<'EOF'
import torch, cv2, ultralytics, shapely, bert_score
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "gpus", torch.cuda.device_count())
print("opencv", cv2.__version__, "| ultralytics", ultralytics.__version__, "| shapely", shapely.__version__)
EOF
