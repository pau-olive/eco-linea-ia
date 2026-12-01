#!/bin/bash
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")"
echo "### espeak-ng"
echo | sudo -n apt-get install -y espeak-ng libsndfile1 2>&1 | tail -3
echo "### venv-kokoro"
uv venv --python 3.12 .venv-kokoro 2>&1|tail -1
uv pip install --python .venv-kokoro/bin/python kokoro soundfile "misaki[es]" 2>&1|tail -5
echo "### venv-xtts (torch cu124 + coqui-tts)"
uv venv --python 3.11 .venv-xtts 2>&1|tail -1
uv pip install --python .venv-xtts/bin/python torch torchaudio --index-url https://download.pytorch.org/whl/cu124 2>&1|tail -4
uv pip install --python .venv-xtts/bin/python coqui-tts 2>&1|tail -6
echo "=== DONE heavy ==="
