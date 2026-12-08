#!/usr/bin/env bash
# Compatibility entry point for the pinned Spanish voice.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
exec bash "$here/provision-voice.sh" "${1:?provide the preview asset directory}" ef_dora "${2:-}"
