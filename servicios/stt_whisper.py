"""Servicio de transcripción: faster-whisper (large-v3 por defecto) en GPU o CPU.

Vive en su propio proceso: el servidor web no carga la GPU, se puede reiniciar sin
esperar a Whisper y cada uno puede ir en su propio entorno virtual (XTTS y faster-whisper
piden versiones distintas de las mismas librerías). El salto HTTP local cuesta milisegundos.

    ECO_STT_MODELO=large-v3 ECO_STT_DISPOSITIVO=cuda python servicios/stt_whisper.py

  POST /stt   cuerpo = bytes de un wav   ->  {"texto": ..., "stt_s": ...}
  GET  /salud ->  {"listo": true}
"""
import io, json, os, re, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np, soundfile as sf
from faster_whisper import WhisperModel

MODELO = os.environ.get("ECO_STT_MODELO", "large-v3")
PUERTO = int(os.environ.get("ECO_STT_PUERTO", "8781"))
DISPOSITIVO = os.environ.get("ECO_STT_DISPOSITIVO", "cuda")

t0 = time.perf_counter()
modelo = WhisperModel(MODELO, device=DISPOSITIVO,
                      compute_type="int8_float16" if DISPOSITIVO == "cuda" else "int8")
print(f"# stt {MODELO} cargado en {time.perf_counter()-t0:.1f}s", flush=True)


def transcribir(wav: bytes, variante: str = "auto") -> tuple[str, float, bool]:
    """`variante`: auto (detecta si es audio de teléfono) | base | tel."""
    # Se le pasa el array ya decodificado, no la ruta: así no depende de la versión de PyAV.
    x, sr = sf.read(io.BytesIO(wav), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        n = int(round(len(x) * 16000 / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    t = time.perf_counter()
    tel = variante == "tel" or (variante == "auto" and es_telefonica(x, sr))
    x = puerta_de_voz(x.astype("float32"))
    if tel:
        x = nivela(x)
    segmentos, _ = modelo.transcribe(
        x, language="es", beam_size=5, vad_filter=True,
        vad_parameters={"threshold": 0.5, "min_speech_duration_ms": 200, "min_silence_duration_ms": 400},
        condition_on_previous_text=False, initial_prompt=CONTEXTO_TEL if tel else CONTEXTO,
        hotwords=HOTWORDS if tel else None,
        no_speech_threshold=0.6, log_prob_threshold=-1.0, compression_ratio_threshold=2.4,
        temperature=0.0,
    )
    # fuera los trozos que Whisper "se inventa" (muy poco seguros o casi sin voz)
    texto = " ".join(s.text.strip() for s in segmentos
                     if s.avg_logprob > -1.5 and s.no_speech_prob < 0.8).strip()
    texto = sin_bucles(texto)
    return texto, round(time.perf_counter() - t, 3), bool(tel)


def sin_bucles(texto: str) -> str:
    """Con un trozo corto de audio telefónico Whisper puede entrar en bucle y
    devolver «No, no, no, no…» 80 veces. Una palabra (o grupo de 1-3) repetida
    más de 4 veces seguidas se deja en 2; si el bucle era casi todo el texto,
    no se ha entendido nada y se devuelve vacío."""
    palabras = texto.split()
    if len(palabras) < 8:
        return texto
    norm = [re.sub(r"[^\wáéíóúüñ]", "", w.lower()) for w in palabras]
    for n in (1, 2, 3):
        i, out, quitadas = 0, [], 0
        while i < len(palabras):
            unidad = norm[i:i + n]
            k = 1
            while norm[i + k * n:i + (k + 1) * n] == unidad and len(unidad) == n:
                k += 1
            if k > 4:
                out += palabras[i:i + 2 * n]
                quitadas += (k - 2) * n
                i += k * n
            else:
                out.append(palabras[i])
                i += 1
        if quitadas:
            if quitadas > 0.6 * len(palabras):
                return ""
            palabras = out
            norm = [re.sub(r"[^\wáéíóúüñ]", "", w.lower()) for w in palabras]
    return " ".join(palabras)


# Dos ayudas contra el ruido de fondo (gente hablando cerca de quien llama):
# 1) CONTEXTO: Whisper acierta más los términos si sabe de qué va la conversación.
# 2) PUERTA DE VOZ: quien llama está pegado al micro; lo que suena muy por debajo de su
#    voz se atenúa antes de transcribir.
CONTEXTO = os.environ.get("ECO_STT_CONTEXTO", (
    "Llamada telefónica en español de España con el asistente de una inmobiliaria: vivienda, "
    "piso, visita, videollamada, presupuesto, hipoteca, financiación, fondos propios, asesor."))

# Audio de teléfono (2G/3G, 8 kHz, sin agudos): Whisper falla en frases cortas. Se le da más
# contexto (frases típicas de la llamada), palabras clave y se sube el nivel.
CONTEXTO_TEL = (CONTEXTO + " Es una llamada por móvil, con calidad telefónica. Frases habituales: "
                "Buenos días. Sí, dígame. Sí, claro, cuénteme. ¿De parte de quién? "
                "Lo quiero para vivir. Es para invertir. ¿Qué precio tiene? "
                "Tengo los ahorros. Necesitaría hipoteca. Que me llame un asesor.")
HOTWORDS = "vivienda piso visita videollamada hipoteca financiación asesor"


def es_telefonica(x: np.ndarray, sr: int) -> bool:
    """Audio de teléfono: o viene a 8 kHz o no tiene casi nada por encima de 3,8 kHz."""
    if sr <= 8000:
        return True
    if len(x) < 4000:
        return False
    f = np.abs(np.fft.rfft(x[: 16000 * 8]))
    hz = np.fft.rfftfreq(min(len(x), 16000 * 8), 1 / 16000)
    total = f[(hz > 200)].sum() + 1e-9
    return f[hz > 3800].sum() / total < 0.01


def nivela(x: np.ndarray) -> np.ndarray:
    """Sube el nivel a un pico de 0,9 (sin pasarse: el GSM llega flojo)."""
    pico = float(np.max(np.abs(x))) if len(x) else 0.0
    if pico < 1e-4:
        return x
    return (x * min(0.9 / pico, 8.0)).astype("float32")


def puerta_de_voz(x: np.ndarray, sr: int = 16000) -> np.ndarray:
    if len(x) < sr // 4:
        return x
    v = int(sr * 0.02)                                   # ventanas de 20 ms
    n = len(x) // v
    rms = np.sqrt(np.mean(x[: n * v].reshape(n, v) ** 2, axis=1) + 1e-12)
    ref = np.percentile(rms, 95)                         # el nivel de SU voz
    if ref < 0.01:
        return x
    # -6 dB por debajo de su voz = fondo. Medido con una voz de fondo a 0,25 y 0,4 del
    # volumen: sin puerta se transcribía el fondo; con la puerta + CONTEXTO, solo la frase
    # de quien llama (y sin puerta el CONTEXTO empeoraba).
    voz = rms > ref * 0.5
    # se alarga 120 ms por cada lado para no comerse principios ni finales de palabra
    k = 6
    voz = np.convolve(voz.astype(float), np.ones(2 * k + 1), mode="same") > 0
    g = np.where(voz, 1.0, 0.05).repeat(v)
    g = np.convolve(g, np.ones(v) / v, mode="same")      # sin chasquidos
    y = x.copy()
    y[: n * v] *= g[: n * v]
    return y


class Mango(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _responder(self, codigo: int, payload: dict) -> None:
        cuerpo = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(codigo)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        if self.path == "/salud":
            self._responder(200, {"listo": True, "modelo": MODELO})
        else:
            self._responder(404, {"error": "no existe"})

    def do_POST(self):
        ruta, _, q = self.path.partition("?")
        if ruta != "/stt":
            return self._responder(404, {"error": "no existe"})
        variante = dict(x.split("=", 1) for x in q.split("&") if "=" in x).get("v", "auto")
        if variante not in ("auto", "base", "tel"):
            variante = "auto"
        n = int(self.headers.get("content-length") or 0)
        if not n:
            return self._responder(400, {"error": "sin audio"})
        try:
            texto, stt_s, tel = transcribir(self.rfile.read(n), variante)
        except Exception as e:                                  # noqa: BLE001
            return self._responder(500, {"error": f"{type(e).__name__}: {e}"})
        self._responder(200, {"texto": texto, "stt_s": stt_s, "telefono": tel})

    def log_message(self, fmt, *args):
        print("# " + fmt % args, flush=True)


if __name__ == "__main__":
    print(f"# escuchando en 127.0.0.1:{PUERTO}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PUERTO), Mango).serve_forever()
