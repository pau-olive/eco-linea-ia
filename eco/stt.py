"""Transcripción. El modelo vive en su propio proceso (servicios/stt_whisper.py): así el
servidor web no carga la GPU y se puede reiniciar sin esperar a que cargue Whisper.

  - whisper: POST del wav al servicio de faster-whisper.
  - demo:    sin audio; la página manda el texto escrito.
"""
from __future__ import annotations

import io
import json
import subprocess
import tempfile
import time
import urllib.request
import wave

from . import config
from .texto import es_alucinacion, sin_bucles


def a_wav16(datos: bytes) -> bytes:
    """Lo que manda el navegador (webm/opus, mp4/aac, ogg, wav...) -> wav mono 16 kHz."""
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(datos)
        f.flush()
        p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", f.name,
                            "-ac", "1", "-ar", "16000", "-f", "wav", "pipe:1"],
                           capture_output=True, check=True)
    return p.stdout


def duracion_wav(wav: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav)) as w:
            return w.getnframes() / float(w.getframerate())
    except (wave.Error, EOFError):
        return 0.0


def transcribir(wav: bytes, telefono: bool = False) -> tuple[str, float]:
    """(texto, segundos). Un reintento: con la GPU llena Whisper puede dar un 500 suelto, y es
    mejor pedir que repita que tumbar la llamada."""
    if config.STT == "demo":
        return "", 0.0
    url = config.STT_URL + ("?v=tel" if telefono else "")
    for intento in range(2):
        try:
            t0 = time.perf_counter()
            req = urllib.request.Request(url, data=wav, headers={"content-type": "audio/wav"})
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read())
            texto = sin_bucles(d.get("texto", ""))
            if es_alucinacion(texto):
                texto = ""
            return texto, round(d.get("stt_s", time.perf_counter() - t0), 3)
        except Exception as e:  # noqa: BLE001
            print(f"# STT falló (intento {intento + 1}): {e}", flush=True)
            time.sleep(0.8)
    return "", 0.0
