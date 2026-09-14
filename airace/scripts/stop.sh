#!/usr/bin/env bash
# Stop the engine and the proxy.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/airace/scripts/config.sh"
docker rm -f "$NAME" "$PNAME" 2>/dev/null
echo "stopped: $NAME $PNAME"
