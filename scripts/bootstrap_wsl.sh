#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3.10}"
VENV_DIR="${VENV_DIR:-.venv}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Missing ${PYTHON_BIN}. Install Python 3.10 first." >&2
  exit 1
fi

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy pandas pillow pyyaml scikit-learn scipy tqdm
python -m pip install einops h5py ipdb ml-collections opencv-python timm ultralytics xarray yacs
python -m pip install boxmot cython easydict faiss-cpu gdown prettytable tabulate tensorboard termcolor || true
python -m pip install mmengine || true
python -m pip install mmpose || true
python -m pip install mamba-ssm --no-build-isolation || true
python -m pip install -e .

echo "Bootstrap completed."
echo "Activate with: source ${VENV_DIR}/bin/activate"
