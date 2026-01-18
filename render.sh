#!/bin/bash
# Render script - runs Blender in background mode with the render script

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${1:-${SCRIPT_DIR}/scripts/render_board.py}"

blender --background --python "${SCRIPT}"
