#!/bin/bash
# Descarga voces es_ES de Piper (HuggingFace rhasspy/piper-voices, licencias abiertas) a ./voces
set -e
mkdir -p "$(dirname "$0")/voces" && cd "$(dirname "$0")/voces"
B=https://huggingface.co/rhasspy/piper-voices/resolve/main/es
for v in "ES/carlfm/x_low/es_ES-carlfm-x_low" "ES/davefx/medium/es_ES-davefx-medium" "ES/sharvard/medium/es_ES-sharvard-medium" "ES/mls_9972/low/es_ES-mls_9972-low" "ES/mls_10246/low/es_ES-mls_10246-low"; do
  n=$(basename $v)
  [ -f "$n.onnx" ] || curl -fsSL "$B/$v.onnx" -o "$n.onnx"
  [ -f "$n.onnx.json" ] || curl -fsSL "$B/$v.onnx.json" -o "$n.onnx.json"
  echo "ok $n"
done
