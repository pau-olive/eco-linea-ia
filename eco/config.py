"""Configuración por variables de entorno (ver .env.example).

Todo tiene un valor por defecto que funciona en MODO DEMO: sin GPU, sin claves y
sin módem. Para producción se cambian los backends uno a uno.
"""
from __future__ import annotations

import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def _carga_env(fichero: Path) -> None:
    """Lee un .env sencillo (CLAVE=valor) sin pisar lo que ya venga del entorno."""
    if not fichero.exists():
        return
    for linea in fichero.read_text().splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#") or "=" not in linea:
            continue
        k, _, v = linea.partition("=")
        v = v.strip()
        if v[:1] in ("'", '"'):
            v = v[1:].split(v[0], 1)[0]           # valor entre comillas: se respeta tal cual
        else:
            v = v.split(" #", 1)[0].strip()       # comentario al final de la línea
        os.environ.setdefault(k.strip(), v)


_carga_env(RAIZ / ".env")


def env(nombre: str, defecto: str = "") -> str:
    return os.environ.get(nombre, defecto)


# --- servidor de conversación (el «cerebro»)
HOST = env("ECO_HOST", "127.0.0.1")
PUERTO = int(env("ECO_PUERTO", "8780"))
TOKEN = env("ECO_TOKEN", "demo")          # la página y el puente lo mandan en cada petición
DATOS = Path(env("ECO_DATOS", str(RAIZ / "datos")))

# --- backends: demo | whisper  /  demo | anthropic | openai  /  demo | edge | piper | xtts
STT = env("ECO_STT", "demo")
LLM = env("ECO_LLM", "demo")
TTS = env("ECO_TTS", "demo")

STT_URL = env("ECO_STT_URL", "http://127.0.0.1:8781/stt")

ANTHROPIC_URL = env("ECO_ANTHROPIC_URL", "https://api.anthropic.com/v1/messages")
ANTHROPIC_API_KEY = env("ANTHROPIC_API_KEY")
ANTHROPIC_MODELO = env("ECO_ANTHROPIC_MODELO", "claude-haiku-4-5")

OPENAI_URL = env("ECO_OPENAI_URL", "http://127.0.0.1:8091/v1/chat/completions")
OPENAI_API_KEY = env("ECO_OPENAI_API_KEY")
OPENAI_MODELO = env("ECO_OPENAI_MODELO", "local")

TTS_EDGE_URL = env("ECO_TTS_EDGE_URL", "http://127.0.0.1:8783/tts")
TTS_EDGE_VOZ = env("ECO_TTS_EDGE_VOZ", "es-ES-ElviraNeural")
TTS_PIPER_MODELO = env("ECO_TTS_PIPER_MODELO", "voces/es_ES-sharvard-medium.onnx")
TTS_PIPER_LOCUTOR = env("ECO_TTS_PIPER_LOCUTOR", "1")
TTS_XTTS_LOCUTOR = env("ECO_TTS_XTTS_LOCUTOR", "Daisy Studious")

# --- agente (empresa ficticia de ejemplo)
AGENTE = env("ECO_AGENTE", "Nora")
EMPRESA = env("ECO_EMPRESA", "Inmobiliaria Ejemplo")
