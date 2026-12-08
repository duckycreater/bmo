#!/usr/bin/env bash
set -euo pipefail

old_release="/home/bmo/bmo-releases/20261004-091011"
active_link="/home/bmo/smart_trash_bin"

ln -sfn "$old_release" "$active_link"
pkill -TERM -u bmo -f '[p]ython.*app.py' 2>/dev/null || true
sleep 2
nohup "$active_link/run_display.sh" >/dev/null 2>&1 &
echo "Rolled back to $old_release"
