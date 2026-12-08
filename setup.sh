#!/usr/bin/env bash
# Smart Trash Bin AI — MVP v2 setup script.
# Target: Raspberry Pi 4/5 (or any Linux dev box) with Python 3.11+.
#
# What this does:
#   1. Verifies Python 3 is available.
#   2. Creates a `.venv`.
#   3. Upgrades pip + installs `requirements.txt`.
# Local PaddleOCR is optional because Groq Vision reads the badge. To install
# it in a compatible Python 3.11 environment, run:
#   INSTALL_LOCAL_OCR=1 ./setup.sh
#
# After it finishes:
#   source .venv/bin/activate
#   cp .env.example .env       # already present if you cloned with it
#   python app.py
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "== Smart Trash Bin setup =="
echo "Project dir: $PROJECT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "ERROR: $PYTHON_BIN not found." >&2
    echo "  Install with: sudo apt install python3 python3-venv" >&2
    exit 1
fi

VENV_DIR="$PROJECT_DIR/.venv"
IS_RASPBERRY_PI=0
if [[ -r /proc/device-tree/model ]] && grep -aq "Raspberry Pi" /proc/device-tree/model; then
    IS_RASPBERRY_PI=1
fi

if [[ ! -d "$VENV_DIR" ]]; then
    echo "Creating virtualenv at $VENV_DIR ..."
    if [[ "$IS_RASPBERRY_PI" == "1" ]]; then
        # Picamera2/libcamera and the accelerated ARM builds of OpenCV/Torch
        # are supplied by Raspberry Pi OS.  Expose those packages inside the
        # project venv instead of replacing them with incompatible PyPI wheels.
        "$PYTHON_BIN" -m venv --system-site-packages "$VENV_DIR"
    else
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    fi
else
    echo "Reusing existing virtualenv at $VENV_DIR ..."
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip wheel setuptools

echo "Installing requirements ..."
if [[ "$IS_RASPBERRY_PI" == "1" ]]; then
    for module in cv2 picamera2 torch PIL httpx dotenv; do
        if ! python -c "import $module" >/dev/null 2>&1; then
            echo "ERROR: missing Raspberry Pi OS module: $module" >&2
            echo "Run the apt command in README.md, then rerun ./setup.sh." >&2
            exit 1
        fi
    done
    # Ultralytics itself is pure Python.  Its heavy numerical dependencies
    # were verified above and come from apt, so do not download duplicate ARM
    # wheels into the venv.
    pip install --no-deps "ultralytics==8.3.40" "ultralytics-thop>=2.0.0"
else
    pip install -r requirements.txt
fi

if [[ "${INSTALL_LOCAL_OCR:-0}" == "1" ]]; then
    echo "Installing optional local PaddleOCR fallback ..."
    pip install -r requirements-ocr.txt
fi

# Verify required imports.
echo "Verifying imports ..."
python - <<'PY'
import importlib
for name in ("cv2", "numpy", "PIL", "dotenv", "ultralytics", "httpx"):
    importlib.import_module(name)
    print(f"  ok: {name}")
try:
    importlib.import_module("picamera2")
    print("  ok: picamera2")
except ModuleNotFoundError as exc:
    print(f"  WARN: picamera2 not available ({exc}) — camera module will run in "
          "test-image mode. Install libcamera + picamera2 on Raspberry Pi OS.")
try:
    importlib.import_module("paddleocr")
    print("  ok: paddleocr (optional local badge fallback)")
except ModuleNotFoundError:
    print("  INFO: paddleocr not installed — Groq Vision will read badges")
PY

echo
echo "== Setup complete =="
echo "Next steps:"
echo "  source .venv/bin/activate"
echo "  cp .env.example .env   # already present if you cloned with it"
echo "  # edit .env with GROQ_API_KEY and your Supabase settings"
echo "  # drop a trained YOLO .pt file at models/best.pt"
echo "  python app.py"
