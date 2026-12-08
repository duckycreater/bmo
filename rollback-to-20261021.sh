#!/bin/bash
set -euo pipefail
CURRENT=/home/bmo/smart_trash_bin
TARGET=/home/bmo/bmo-releases/20261021-gemini
test -d "$TARGET"
pkill -f '/home/bmo/smart_trash_bin/app.py' 2>/dev/null || true
ln -sfnT "$TARGET" "$CURRENT"
sleep 1
nohup "$CURRENT/run_display.sh" > /home/bmo/bmo-app.log 2>&1 &
echo "Rolled back to $TARGET"
