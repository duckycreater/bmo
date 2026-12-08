#!/usr/bin/env bash
# Launch the Smart Trash Bin UI on the Raspberry Pi's attached monitor.
set -u

PROJECT_DIR="/home/bmo/smart_trash_bin"
cd "$PROJECT_DIR" || exit 1

export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/home/bmo/.Xauthority}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
# OMP_THREAD_LIMIT/OMP_WAIT_POLICY caused corrupt YOLO tensors on the Pi 5
# ARM build. Let PyTorch manage its own worker pool (detector.py caps it).
unset OMP_THREAD_LIMIT
unset OMP_WAIT_POLICY
export YOLO_AUTOINSTALL="${YOLO_AUTOINSTALL:-False}"

# Avoid duplicate camera processes if the desktop session is restarted.
mkdir -p data logs
exec 9>"/run/user/$(id -u)/smart-trash-bin.lock"
# A deploy may start the replacement a fraction of a second before the old
# process releases the camera lock. Wait briefly instead of silently leaving
# the kiosk stopped.
flock -w 10 9 || exit 0

exec .venv/bin/python app.py >> logs/display.log 2>&1
