#!/usr/bin/env bash
set -u

PROJECT_DIR="/home/bmo/smart_trash_bin"
ENTRYPOINT="snapshot_app.py"

# The touchscreen button is intentionally idempotent. A second camera owner
# would make Picamera2 fail and leave the kiosk black.
if pgrep -u "$(id -u)" -f "[p]ython .*${ENTRYPOINT}" >/dev/null 2>&1; then
    command -v notify-send >/dev/null 2>&1 \
        && notify-send "BMO" "Ứng dụng đang chạy" >/dev/null 2>&1 || true
    exit 0
fi

export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/home/bmo/.Xauthority}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

mkdir -p "$PROJECT_DIR/logs"
nohup "$PROJECT_DIR/run_display.sh" \
    >>"$PROJECT_DIR/logs/desktop-launcher.log" 2>&1 &
disown

command -v notify-send >/dev/null 2>&1 \
    && notify-send "BMO" "Đang mở ứng dụng…" >/dev/null 2>&1 || true
