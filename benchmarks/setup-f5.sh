#!/bin/bash
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")"
uv pip install --python .venv-xtts/bin/python f5-tts 2>&1 | tail -8
echo "=== DONE f5 ==="
