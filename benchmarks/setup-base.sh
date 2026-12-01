#!/bin/bash
# instala lo basico: piper (TTS CPU) + faster-whisper (STT)
set -x
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")"
uv pip install --python .venv/bin/python piper-tts faster-whisper soundfile numpy 2>&1
echo "=== DONE base ==="
