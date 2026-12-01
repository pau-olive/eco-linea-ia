"""Síntesis de voz. Todas las funciones devuelven mp3 (bytes); b"" significa «sin audio»
(la página web lo lee entonces con la voz del navegador).

  - demo:   sin audio. Cero dependencias.
  - espeak: espeak-ng + ffmpeg. Robótica, pero local y sin descargas: útil para probar el
            puente telefónico de punta a punta.
  - edge:   voces neuronales de catálogo de Microsoft a través del servicio servicios/tts_edge.py.
  - piper:  Piper (ONNX, CPU). Rápido y con licencia abierta.
  - xtts:   Coqui XTTS-v2 con un locutor de catálogo, en GPU. OJO: licencia CPML, NO comercial.

Nunca se clona la voz de una persona real: solo locutores de catálogo.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import urllib.request

from . import config
from .texto import texto_para_voz

_cache: dict[str, bytes] = {}
_candado = threading.Lock()


def wav_a_mp3(wav: bytes) -> bytes:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
                        "-ac", "1", "-ar", "24000", "-b:a", "64k", "-f", "mp3", "pipe:1"],
                       input=wav, capture_output=True, check=True)
    return p.stdout


def _demo(texto: str) -> bytes:
    return b""


def _espeak(texto: str) -> bytes:
    wav = subprocess.run(["espeak-ng", "-v", "es", "-s", "165", "--stdout", texto],
                         capture_output=True, check=True).stdout
    return wav_a_mp3(wav)


def _edge(texto: str) -> bytes:
    req = urllib.request.Request(config.TTS_EDGE_URL,
                                 data=json.dumps({"texto": texto, "voz": config.TTS_EDGE_VOZ}).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


_piper = None


def _piper_tts(texto: str) -> bytes:
    global _piper
    import io
    import wave
    from piper import PiperVoice, SynthesisConfig   # noqa: PLC0415
    if _piper is None:
        _piper = PiperVoice.load(config.TTS_PIPER_MODELO)
    cfg = SynthesisConfig(speaker_id=int(config.TTS_PIPER_LOCUTOR) if config.TTS_PIPER_LOCUTOR else None)
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        primero = True
        for c in _piper.synthesize(texto, cfg):
            if primero:
                w.setnchannels(c.sample_channels)
                w.setsampwidth(c.sample_width)
                w.setframerate(c.sample_rate)
                primero = False
            w.writeframes(c.audio_int16_bytes)
    return wav_a_mp3(b.getvalue())


_xtts = None


def _xtts_tts(texto: str) -> bytes:
    """XTTS-v2 con un locutor de catálogo. Temperatura baja y top_k/top_p cerrados: la voz es
    la misma de frase a frase (con los valores por defecto cada frase cambia algo de timbre)."""
    global _xtts
    import io
    import os
    import numpy as np
    import soundfile as sf
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    from TTS.api import TTS   # noqa: PLC0415
    if _xtts is None:
        _xtts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
    with _candado:
        y = _xtts.tts(text=texto, speaker=config.TTS_XTTS_LOCUTOR, language="es",
                      temperature=0.3, top_k=20, top_p=0.7)
    b = io.BytesIO()
    sf.write(b, np.asarray(y, dtype="float32"), 24000, format="WAV")
    return wav_a_mp3(b.getvalue())


BACKENDS = {"demo": _demo, "espeak": _espeak, "edge": _edge, "piper": _piper_tts, "xtts": _xtts_tts}


def sintetizar(texto: str, backend: str | None = None, cachear: bool = False) -> bytes:
    """mp3 de una frase. `cachear` para lo que se repite (saludo, muletillas)."""
    b = backend or config.TTS
    t = texto_para_voz(texto)
    clave = hashlib.sha1(f"{b}|{t}".encode()).hexdigest()
    if clave in _cache:
        return _cache[clave]
    mp3 = BACKENDS[b](t)
    if cachear and mp3:
        _cache[clave] = mp3
    return mp3


def precalentar(frases: list[str]) -> None:
    """Saludo y muletillas sintetizados antes de la primera llamada (salen al instante)."""
    for f in frases:
        try:
            sintetizar(f, cachear=True)
        except Exception as e:  # noqa: BLE001
            print(f"# precalentar '{f}': {e}", flush=True)
