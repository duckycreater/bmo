#!/usr/bin/env bash
# Launch the Smart Trash Bin UI on the Raspberry Pi's attached monitor.
set -u

PROJECT_DIR="/home/bmo/smart_trash_bin"
cd "$PROJECT_DIR" || exit 1

# Release-specific, non-secret overrides. The real API key stays in .env and
# is loaded by config.py after these values have been exported.
if [ -f .env.snapshot ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env.snapshot
    set +a
fi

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

ENTRYPOINT="app.py"
if [ "${APP_MODE:-}" = "snapshot" ]; then
    ENTRYPOINT="snapshot_app.py"
fi
# A clean exit (touchscreen THOÁT) must stay closed. An unexpected exception
# gets one automatic restart loop so a field crash cannot leave a blank kiosk.
while true; do
    .venv/bin/python "$ENTRYPOINT" >> logs/display.log 2>&1
    STATUS=$?
    if [ "$STATUS" -eq 0 ]; then
        exit 0
    fi
    printf '%s kiosk crashed with exit %s; restarting in 2s\n' \
        "$(date --iso-8601=seconds)" "$STATUS" >> logs/display.log
    sleep 2
done
