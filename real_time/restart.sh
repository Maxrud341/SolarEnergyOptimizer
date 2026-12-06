#!/bin/bash
# ==============================================================================
# Restart Real-Time FVE Services (Self-contained in real_time folder)
# ==============================================================================

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR" || exit 1

echo "==> Restarting Real-Time FVE Services..."
bash "$DIR/stop.sh"
sleep 1
bash "$DIR/start.sh"
