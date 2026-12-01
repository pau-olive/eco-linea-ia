"""Voces neuronales de catálogo de Microsoft a través de edge-tts (sin clave).

    POST /tts  {"texto": "...", "voz": "es-ES-ElviraNeural"}  ->  audio/mpeg
    GET  /salud
Puerto 127.0.0.1:8783. Microsoft da algún 429 suelto: una petición a la vez, caché en
disco para las frases que se repiten y reintentos con espera creciente.

Nota: edge-tts usa un servicio no documentado pensado para el navegador. Para un uso
comercial, mejor Azure Speech con su clave (mismas voces) o un TTS local (Piper).
"""
import asyncio
import hashlib
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import edge_tts

PUERTO = int(os.environ.get("ECO_TTS_EDGE_PUERTO", "8783"))
VOCES = {"Ximena": "es-ES-XimenaNeural", "Elvira": "es-ES-ElviraNeural", "Alvaro": "es-ES-AlvaroNeural"}
RITMO = os.environ.get("ECO_TTS_EDGE_RITMO", "+4%")


async def _gen(texto: str, voz: str) -> bytes:
    out = b""
    async for ch in edge_tts.Communicate(texto, voz, rate=RITMO).stream():
        if ch["type"] == "audio":
            out += ch["data"]
    return out


# Una ráfaga de peticiones (6 muletillas a la vez al empezar cada llamada) provocaba 429 y la
# voz cambiaba al respaldo. Ahora: UNA petición a la vez, caché en disco para las frases que
# se repiten y hasta 5 reintentos con espera creciente.
_candado = threading.Lock()
CACHE = os.environ.get("ECO_TTS_EDGE_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                           "..", "datos", "tts-cache"))
os.makedirs(CACHE, exist_ok=True)


def sintetiza(texto: str, voz: str) -> bytes:
    v = VOCES.get(voz, voz)
    clave = hashlib.sha1(f"{v}|{RITMO}|{texto}".encode()).hexdigest()[:20]
    fich = os.path.join(CACHE, clave + ".mp3")
    if os.path.exists(fich) and os.path.getsize(fich) > 500:
        return open(fich, "rb").read()
    ultimo = None
    for intento in range(5):
        try:
            with _candado:
                b = asyncio.run(_gen(texto, v))
            if len(b) > 500:
                if len(texto) <= 120:          # las cortas se repiten: a disco
                    try:
                        open(fich, "wb").write(b)
                    except OSError:
                        pass
                return b
            ultimo = RuntimeError("audio vacio")
        except Exception as e:  # noqa: BLE001
            ultimo = e
            print(f"# edge-tts intento {intento + 1}: {type(e).__name__}: {str(e)[:80]}", flush=True)
        time.sleep(0.6 * (intento + 1))
    raise ultimo


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _resp(self, code, cuerpo: bytes, tipo="application/json"):
        self.send_response(code)
        self.send_header("content-type", tipo)
        self.send_header("content-length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        if self.path == "/salud":
            return self._resp(200, json.dumps({"listo": True, "voces": list(VOCES)}).encode())
        self._resp(404, b"{}")

    def do_POST(self):
        if self.path != "/tts":
            return self._resp(404, b"{}")
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
            self._resp(200, sintetiza(d["texto"], d.get("voz", "Elvira")), "audio/mpeg")
        except Exception as e:  # noqa: BLE001
            print(f"# edge-tts fallo: {type(e).__name__}: {e}", flush=True)
            self._resp(502, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())


if __name__ == "__main__":
    print(f"# edge-tts en 127.0.0.1:{PUERTO} (voces {', '.join(VOCES)})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PUERTO), H).serve_forever()
