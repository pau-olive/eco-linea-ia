#!/usr/bin/env python3
"""Puente telefónico: línea de teléfono <-> servidor de conversación de Eco.

Asterisk (con el módem SIM7600 vía chan_quectel, o con una pasarela SIP) entrega cada
llamada por AudioSocket: un TCP con el audio crudo a 8 kHz. Este puente hace de «página
web» para el servidor (eco/servidor.py): detecta cuándo habla la persona (VAD), le manda la
frase a /turno, recibe las frases de la IA en mp3 y las reproduce en la línea a 8 kHz.
Lo que habla con la SIM (Asterisk) y el cerebro no se tocan: da igual módem que pasarela.

    Asterisk --AudioSocket :9092--> puente.py --HTTP--> eco/servidor.py :8780

Protocolo AudioSocket: mensajes [tipo 1 B][largo 2 B big-endian][datos].
  0x00 colgar · 0x01 uuid (16 B) · 0x03 dtmf · 0x10 audio slin16 8 kHz · 0xff error

Quién llama / a quién se llama: <ECO_VAR>/pendientes/<uuid>.json, que escribe llamar.py
(salientes). Sin fichero: llamada entrante.
"""
from __future__ import annotations

import asyncio
import io
import json
import urllib.request
import re
import os
import struct
import subprocess
import sys
import threading
import time
import uuid as uuidlib
import wave
from base64 import b64decode
from collections import deque
from datetime import datetime
from http.client import HTTPConnection
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import GRABACIONES, PENDIENTES, VAR, log  # noqa: E402
from eco import config  # noqa: E402

DEMO_HOST = config.HOST if config.HOST != "0.0.0.0" else "127.0.0.1"
DEMO_PUERTO = config.PUERTO
TOKEN = config.TOKEN
ESCUCHA = os.environ.get("ECO_PUENTE_ESCUCHA", "127.0.0.1")
PUERTO = int(os.environ.get("ECO_PUENTE_PUERTO", "9092"))
# Escucha en directo (solo 127.0.0.1): una web de supervisión puede hacer de proxy con su
# propia autenticación. Solo lee graba_in/graba_out, no toca el audio de la llamada.
ESCUCHA_PUERTO = int(os.environ.get("ECO_PUENTE_ESCUCHA_PUERTO", "9094"))

SR = 8000
TRAMA = 160                  # 20 ms a 8 kHz
TRAMA_B = TRAMA * 2
SILENCIO = b"\x00" * TRAMA_B

# VAD por volumen (el mismo planteamiento que la página, ajustado a teléfono)
VAD = {
    "umbral_min": 0.010,      # RMS mínimo (escala 0..1) para contar como voz
    "factor_ruido": 3.0,      # voz = por encima de 3 x el ruido de fondo
    "arranque_ms": 120,       # voz (en los últimos 200 ms) que hace falta para empezar frase
    "fin_ms": 1300,           # silencio que cierra la frase
    "min_voz_ms": 300,        # menos que esto: tos, golpe… no se manda
    "preroll_ms": 700,        # lo que se guarda de antes del arranque
    "corte_ms": 400,          # voz en los últimos 700 ms para cortar a la IA (barge-in)
    "corte_factor": 1.6,      # y más fuerte que el umbral normal (eco de línea)
    "max_frase_s": 25,        # frase interminable: se corta y se manda
}
ESPERA_DIGA_S = 2.5           # saliente: margen para su «¿diga?» antes del saludo
DIGA_LARGO_MS = 2000          # un «¿diga?» dura <2 s; más largo suele ser un contestador
STT_URL = config.STT_URL + "?v=tel"
# Frases de buzón/contestador/operadora: se cuelga sin dejar mensaje
BUZON = re.compile(
    r"(deja\w* (su|tu|un) mensaje|dejar (su|tu|un) mensaje|despu[eé]s de (la )?se[ñn]al|"
    r"(al|tras el) (o[ií]r|escuchar) (la se[ñn]al|el tono)|buz[oó]n de voz|contestador|"
    r"no (est[aá]|se encuentra) disponible|no puede (atender|contestar|ponerse)|"
    r"fuera de cobertura|apagado o fuera|el (n[uú]mero|tel[eé]fono) (marcado|al que llama)|"
    r"no existe|mensaje de voz|grabe su mensaje|servicio de mensajer[ií]a)", re.I)
SILENCIO_COLGAR_S = 40        # nadie dice nada en 40 s tras hablar la IA: se cuelga
DURACION_MAX_S = 15 * 60
# Si la persona calla, a los SILENCIO_AVISO_S[0] s la IA repite la pregunta y a los [1] s se
# despide (/silencio); luego cuelga. Sin esto la llamada se quedaba muda hasta el corte.
SILENCIO_AVISO_S = (12, 26)


# --- audio ------------------------------------------------------------------

def mp3_a_slin(mp3: bytes) -> bytes:
    """mp3 de la IA → PCM 16 bit 8 kHz mono. Paso de banda telefónico y algo de
    nivel: los móviles comprimen mucho y una voz floja se pierde."""
    p = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", "pipe:0",
         "-af", "highpass=f=200,lowpass=f=3400",
         "-f", "s16le", "-ar", str(SR), "-ac", "1", "pipe:1"],
        input=mp3, capture_output=True, check=True)
    return nivel_constante(p.stdout)


NIVEL_RMS = 0.085      # nivel de voz objetivo (0..1): ni flojo ni saturado
TECHO = 0.85           # pico máximo


def nivel_constante(pcm: bytes) -> bytes:
    """Cada voz/modelo sale a un nivel distinto. Se iguala cada frase al mismo nivel de voz,
    con techo de pico (por teléfono una voz floja se pierde)."""
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if not x.size:
        return pcm
    tr = x[: x.size // 160 * 160].reshape(-1, 160) if x.size >= 160 else x.reshape(1, -1)
    r = np.sqrt((tr ** 2).mean(axis=1))
    voz = r[r > 0.005]
    if not voz.size:
        return pcm
    g = NIVEL_RMS / float(voz.mean())
    pico = float(np.abs(x).max()) or 1.0
    g = min(g, TECHO / pico, 4.0)
    return (np.clip(x * g, -1, 1) * 32767).astype(np.int16).tobytes()


def a_wav(pcm: bytes, sr: int = SR, canales: int = 1) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(canales)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return b.getvalue()


def rms(trama: bytes) -> float:
    x = np.frombuffer(trama, dtype=np.int16).astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


# --- servidor de conversación ----------------------------------------------------------

def _multipart(campos: dict, ficheros: dict) -> tuple[bytes, str]:
    frontera = "----puente" + uuidlib.uuid4().hex
    partes = []
    for k, v in campos.items():
        partes.append(f'--{frontera}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, (nombre, datos, tipo) in ficheros.items():
        partes.append(f'--{frontera}\r\nContent-Disposition: form-data; name="{k}"; filename="{nombre}"\r\n'
                      f"Content-Type: {tipo}\r\n\r\n".encode() + datos + b"\r\n")
    partes.append(f"--{frontera}--\r\n".encode())
    return b"".join(partes), f"multipart/form-data; boundary={frontera}"


def servidor_post(ruta: str, campos: dict, ficheros: dict | None = None, timeout: float = 1900):
    """POST al servidor. Devuelve un iterador de eventos NDJSON (o el JSON entero)."""
    cuerpo, tipo = _multipart({"t": TOKEN, **campos}, ficheros or {})
    c = HTTPConnection(DEMO_HOST, DEMO_PUERTO, timeout=timeout)
    c.request("POST", ruta, body=cuerpo, headers={"Content-Type": tipo})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"{ruta} -> {r.status} {r.read()[:300]!r}")
    if "ndjson" not in (r.getheader("content-type") or ""):
        datos = json.loads(r.read() or b"{}")
        c.close()
        return datos

    def eventos():
        try:
            while True:
                linea = r.readline()
                if not linea:
                    break
                if linea.strip():
                    yield json.loads(linea)
        finally:
            c.close()
    return eventos()


# --- una llamada ------------------------------------------------------------

class Llamada:
    def __init__(self, uid: str, writer: asyncio.StreamWriter, loop: asyncio.AbstractEventLoop):
        self.uid = uid
        self.w = writer
        self.loop = loop
        meta = {}
        f = PENDIENTES / f"{uid}.json"
        if f.exists():
            try:
                meta = json.loads(f.read_text())
            except ValueError:
                pass
        self.modo = meta.get("modo") or "entrante"
        self.telefono = meta.get("telefono") or ""
        self.nombre = meta.get("nombre") or ""
        # para qué llama (instrucciones del equipo para esta llamada)
        self.motivo = meta.get("motivo") or ""
        self.datos = meta.get("datos") or {}
        self.sesion: str | None = None
        self.t0 = time.time()
        self.viva = True
        self.colgar_al_acabar = False
        # salida: frases de la IA en cola, en orden. Cada una [texto, pcm, pos]
        self.cola: deque[list] = deque()
        self.lock = threading.Lock()
        self.gen = 0                  # turno vigente: el audio de turnos viejos se tira
        self.retener = self.modo == "saliente"   # el saludo espera a su «¿diga?»
        self.ultima_voz_ia = time.time()
        self.ultima_voz_persona = time.time()
        self.interrumpidos = 0
        self.avisos_silencio = 0      # /silencio ya pedidos desde la ultima frase de la persona
        self.pidiendo = False         # hay un /turno o /silencio en marcha
        # VAD
        self.ruido = 0.003
        self.en_frase = False
        self.ventana: deque[bool] = deque(maxlen=35)    # últimos 700 ms: ¿voz?
        self.sil_ms = 0
        self.frase: list[bytes] = []
        self.pre: deque[bytes] = deque(maxlen=VAD["preroll_ms"] // 20)
        self.pico = 0.0
        self.corte_oido = ""          # lo que la persona llegó a oír cuando cortó
        self.cortada = False
        # grabación estéreo: izquierda persona, derecha IA
        self.graba_in: list[bytes] = []
        self.graba_out: list[bytes] = []
        self.eventos: list[dict] = []
        self.ultimo_in = time.monotonic()   # última trama recibida de la línea
        self.comprobando_buzon = False

    # -- salida
    def hablando(self) -> bool:
        with self.lock:
            return bool(self.cola)

    def siguiente_trama(self) -> bytes:
        with self.lock:
            if self.retener or not self.cola:
                return SILENCIO
            item = self.cola[0]
            texto, pcm, pos = item
            t = pcm[pos:pos + TRAMA_B]
            item[2] = pos + TRAMA_B
            if item[2] >= len(pcm):
                self.cola.popleft()
                self.apunta("ia_dijo", texto=texto)
            self.ultima_voz_ia = time.time()
        return t.ljust(TRAMA_B, b"\x00")

    def oido_hasta_ahora(self) -> str:
        """Lo que la persona ha oído de lo que está en la cola (al cortar):
        la frase en curso, hasta la palabra que sonaba."""
        with self.lock:
            if not self.cola:
                return ""
            texto, pcm, pos = self.cola[0]
            palabras = texto.split()
            n = int(len(palabras) * min(1.0, pos / max(1, len(pcm))))
            return " ".join(palabras[:n])

    def callar(self) -> None:
        with self.lock:
            self.cola.clear()

    def apunta(self, tipo: str, **datos) -> None:
        self.eventos.append({"t": round(time.time() - self.t0, 2), "tipo": tipo, **datos})

    # -- entrada (cada trama de 20 ms que llega de la línea)
    def oye(self, trama: bytes) -> None:
        self.ultimo_in = time.monotonic()
        self.graba_in.append(trama)
        r = rms(trama)
        umbral = max(VAD["umbral_min"], self.ruido * VAD["factor_ruido"])
        ia = self.hablando() and not self.retener
        if ia:
            umbral *= VAD["corte_factor"]
        voz = r > umbral
        if not self.en_frase:
            self.pre.append(trama)
            self.ventana.append(voz)
            # Entre sílabas la voz baja un momento: se cuenta la voz que hay en
            # una ventana, no la voz SEGUIDA (con «seguida» cortaba a la
            # IA tarde y la frase de quien interrumpía se quedaba en 1 s).
            ventana = list(self.ventana)
            voz_ms = 20 * (sum(ventana) if ia else sum(ventana[-10:]))
            if voz_ms >= (VAD["corte_ms"] if ia else VAD["arranque_ms"]):
                self.en_frase = True
                self.frase = list(self.pre)
                self.sil_ms = 0
                self.pico = r
                self.ventana.clear()
                if ia:          # barge-in: corta a la IA en seco
                    self.corte_oido = " ".join(
                        x for x in (self._ya_oido(), self.oido_hasta_ahora()) if x)
                    self.cortada = True
                    self.gen += 1
                    self.callar()
                    self.interrumpidos += 1
                    self.apunta("corte", oido=self.corte_oido)
                    log(f"[{self.uid[:8]}] CORTE: la persona interrumpe")
            elif r < max(VAD["umbral_min"], self.ruido * VAD["factor_ruido"]) and not any(ventana[-10:]):
                # el ruido de fondo solo se aprende en silencio de verdad: si se
                # aprende con la voz floja de quien habla, el umbral se dispara
                self.ruido = min(0.02, self.ruido * 0.98 + r * 0.02)
        else:
            self.frase.append(trama)
            self.pico = max(self.pico, r)
            self.sil_ms = 0 if voz else self.sil_ms + 20
            dur = len(self.frase) * 20
            if self.sil_ms >= VAD["fin_ms"] or dur >= VAD["max_frase_s"] * 1000:
                pcm = b"".join(self.frase[: len(self.frase) - self.sil_ms // 20 + 10])
                voz_ms = dur - self.sil_ms
                self.en_frase = False
                self.frase = []
                self.pre.clear()
                if voz_ms >= VAD["min_voz_ms"]:
                    self.ultima_voz_persona = time.time()
                    self.avisos_silencio = 0
                    if self.retener:          # su «¿diga?»: ya puede sonar el saludo
                        if voz_ms >= DIGA_LARGO_MS and not self.comprobando_buzon:
                            # frase larga al descolgar: ¿contestador? se mira antes de hablar
                            self.comprobando_buzon = True
                            threading.Thread(target=self.comprobar_buzon, args=(pcm, voz_ms),
                                             daemon=True).start()
                            return
                        if self.comprobando_buzon:
                            return
                        self.retener = False
                        self.apunta("diga", ms=voz_ms)
                        return
                    corte, oido = self.cortada, self.corte_oido
                    self.cortada, self.corte_oido = False, ""
                    self.gen += 1
                    threading.Thread(target=self.turno, args=(pcm, voz_ms, corte, oido, self.gen),
                                     daemon=True).start()

    def es_buzon(self, texto: str) -> bool:
        return bool(texto) and bool(BUZON.search(texto))

    def colgar_buzon(self, texto: str) -> None:
        log(f"[{self.uid[:8]}] BUZÓN detectado ({texto[:80]!r}): cuelga sin dejar mensaje")
        self.callar()
        self.apunta("cuelga", por="buzon", texto=texto)
        self.viva = False

    def comprobar_buzon(self, pcm: bytes, voz_ms: int) -> None:
        """Transcribe la frase larga del descolgar; si es un contestador, cuelga."""
        texto = ""
        try:
            req = urllib.request.Request(STT_URL, data=a_wav(pcm), headers={"Content-Type": "audio/wav"})
            with urllib.request.urlopen(req, timeout=15) as r:
                texto = json.loads(r.read()).get("texto", "")
        except Exception as e:  # noqa: BLE001
            log(f"[{self.uid[:8]}] comprobar_buzon: STT falló: {e}")
        self.apunta("descolgar", ms=voz_ms, texto=texto)
        if self.es_buzon(texto):
            self.colgar_buzon(texto)
        else:
            log(f"[{self.uid[:8]}] al descolgar dijo {texto!r}: es una persona, saluda")
            self.retener = False
        self.comprobando_buzon = False

    def _ya_oido(self) -> str:
        """Frases de este turno que ya sonaron enteras (para oido_ia)."""
        dichas = []
        for e in reversed(self.eventos):
            if e["tipo"] in ("persona", "corte"):
                break
            if e["tipo"] == "ia_dijo":
                dichas.append(e["texto"])
        return " ".join(reversed(dichas))

    # -- conversación con el servidor
    def _consume(self, eventos, gen: int) -> None:
        frase = ""                # el texto llega justo antes que su audio
        for ev in eventos:
            if not self.viva:
                return
            tipo = ev.get("tipo")
            if tipo == "sesion":
                self.sesion = ev["sesion"]
            elif tipo == "persona":
                self.apunta("persona", texto=ev.get("texto"))
                log(f"[{self.uid[:8]}] persona: {ev.get('texto')!r}")
                if time.time() - self.t0 < 40 and self.es_buzon(ev.get("texto") or ""):
                    self.colgar_buzon(ev.get("texto") or "")
                    return
            elif tipo == "frase":
                frase = ev.get("texto", "")
            elif tipo == "audio":
                if gen != self.gen:
                    continue                     # turno ya cortado: no suena
                mp3 = b64decode(ev.get("mp3") or "")
                # sin audio (TTS de demo): silencio del largo aproximado de la frase
                pcm = mp3_a_slin(mp3) if mp3 else SILENCIO * max(10, len(frase) * 3)
                with self.lock:
                    self.cola.append([frase, pcm, 0])
                log(f"[{self.uid[:8]}] IA: {frase!r}")
            elif tipo == "envio":
                self.apunta("envio", **{k: v for k, v in ev.items() if k != "tipo"})
            elif tipo == "nada":
                self.apunta("nada", motivo=ev.get("motivo") or ev.get("texto"))
            elif tipo == "fin":
                lat = ev.get("latencias") or {}
                self.apunta("fin_turno", primer_audio_s=lat.get("primer_audio_s"),
                            total_s=lat.get("total_s"))
                if ev.get("terminada"):
                    self.colgar_al_acabar = True

    def empezar(self) -> None:
        try:
            campos = {"origen": "telefono", "modo": self.modo, "telefono": self.telefono,
                      "nombre": self.nombre, "motivo": self.motivo}
            if self.datos:
                campos["datos"] = json.dumps(self.datos, ensure_ascii=False)
            ev = servidor_post("/empezar", campos)
            self._consume(ev, self.gen)
        except Exception as e:  # noqa: BLE001
            log(f"[{self.uid[:8]}] /empezar falló: {e}")
            self.apunta("error", donde="empezar", error=str(e))
            self.colgar_al_acabar = True

    def turno(self, pcm: bytes, voz_ms: int, corte: bool, oido: str, gen: int) -> None:
        if not self.sesion:
            return
        try:
            ev = servidor_post("/turno", {"sesion": self.sesion, "ms": voz_ms, "pico": round(self.pico, 4),
                                      "interrumpido": int(corte), "oido_ia": oido, "telefono": 1},
                           {"audio": ("linea.wav", a_wav(pcm), "audio/wav")})
            self._consume(ev, gen)
        except Exception as e:  # noqa: BLE001
            log(f"[{self.uid[:8]}] /turno falló: {e}")
            self.apunta("error", donde="turno", error=str(e))

    def silencio(self, n: int, gen: int) -> None:
        if not self.sesion:
            return
        self.pidiendo = True
        try:
            log(f"[{self.uid[:8]}] silencio {n}: la IA {'repregunta' if n == 1 else 'se despide'}")
            ev = servidor_post("/silencio", {"sesion": self.sesion, "n": n})
            self._consume(ev, gen)
        except Exception as e:  # noqa: BLE001
            log(f"[{self.uid[:8]}] /silencio falló: {e}")
        finally:
            self.pidiendo = False

    def colgar_servidor(self) -> None:
        if self.sesion:
            try:
                servidor_post("/colgar", {"sesion": self.sesion}, timeout=30)
            except Exception as e:  # noqa: BLE001
                log(f"[{self.uid[:8]}] /colgar falló: {e}")

    def guardar(self) -> Path:
        GRABACIONES.mkdir(exist_ok=True)
        n = min(len(self.graba_in), len(self.graba_out))
        izq = np.frombuffer(b"".join(self.graba_in[:n]), dtype=np.int16)
        der = np.frombuffer(b"".join(self.graba_out[:n]), dtype=np.int16)
        est = np.empty(izq.size * 2, dtype=np.int16)
        est[0::2], est[1::2] = izq, der
        base = GRABACIONES / f"{datetime.now():%Y%m%d-%H%M%S}-{self.uid[:8]}"
        base.with_suffix(".wav").write_bytes(a_wav(est.tobytes(), canales=2))
        base.with_suffix(".json").write_text(json.dumps(
            {"uuid": self.uid, "modo": self.modo, "telefono": self.telefono,
             "sesion": self.sesion, "duracion_s": round(time.time() - self.t0, 1),
             "interrupciones": self.interrumpidos, "eventos": self.eventos},
            ensure_ascii=False, indent=1))
        return base


async def enviar(w: asyncio.StreamWriter, tipo: int, datos: bytes = b"") -> None:
    w.write(struct.pack(">BH", tipo, len(datos)) + datos)
    await w.drain()


VIVAS: dict[str, "Llamada"] = {}     # llamadas abiertas ahora (para la escucha en directo)


async def escuchar(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """GET /escucha → PCM 16 bit 8 kHz estéreo (izq. cliente, der. IA) de la llamada abierta, en
    directo (~0,2 s de retardo) hasta que cuelgan. 404 si no hay ninguna. No toca el audio."""
    try:
        peticion = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
    except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError,
            ConnectionError):
        writer.close()
        return
    partes = peticion.decode(errors="replace").split(" ", 2)
    ll = max(VIVAS.values(), key=lambda x: x.t0, default=None)
    if len(partes) < 3 or not partes[1].startswith("/escucha") or ll is None:
        writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        writer.close()
        return
    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
                 b"Cache-Control: no-store\r\nX-Llamada: " + ll.uid[:8].encode() +
                 b"\r\nConnection: close\r\n\r\n")
    i = max(0, min(len(ll.graba_in), len(ll.graba_out)) - 10)      # desde 200 ms atrás
    try:
        while True:
            n = min(len(ll.graba_in), len(ll.graba_out))
            if n > i:
                izq = np.frombuffer(b"".join(ll.graba_in[i:n]), dtype=np.int16)
                der = np.frombuffer(b"".join(ll.graba_out[i:n]), dtype=np.int16)
                m = min(izq.size, der.size)
                est = np.empty(m * 2, dtype=np.int16)
                est[0::2], est[1::2] = izq[:m], der[:m]
                writer.write(est.tobytes())
                await writer.drain()
                i = n
            elif not ll.viva:
                break
            await asyncio.sleep(0.1)
    except (ConnectionError, RuntimeError):
        pass
    finally:
        writer.close()


async def atender(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    loop = asyncio.get_running_loop()
    try:
        cab = await reader.readexactly(3)
        tipo, n = struct.unpack(">BH", cab)
        datos = await reader.readexactly(n)
    except (asyncio.IncompleteReadError, ConnectionError):
        writer.close()
        return
    if tipo != 0x01 or n != 16:
        log(f"conexión sin uuid (tipo {tipo:#x}): fuera")
        writer.close()
        return
    uid = str(uuidlib.UUID(bytes=datos))
    for viejo in PENDIENTES.glob("*.json"):       # de llamadas que nunca descolgaron
        if time.time() - viejo.stat().st_mtime > 3600:
            viejo.unlink(missing_ok=True)
    ll = Llamada(uid, writer, loop)
    VIVAS[uid] = ll
    log(f"[{uid[:8]}] DESCUELGA: {ll.modo} {'(con número)' if ll.telefono else '(sin número)'}")
    ll.apunta("descuelga", modo=ll.modo)
    threading.Thread(target=ll.empezar, daemon=True).start()

    async def reproducir():
        siguiente = time.monotonic()
        while ll.viva:
            espera = time.time() - ll.t0
            if ll.retener and ((espera > ESPERA_DIGA_S and not ll.en_frase and not ll.comprobando_buzon)
                               or espera > 15):
                ll.retener = False             # no dijo «¿diga?»: saluda igual
            # Si la línea calla, Asterisk no siempre manda tramas (canal Local,
            # pasarelas con supresión de silencios): sin esto la frase de la
            # persona no se cerraba nunca. Se rellena con silencio.
            if time.monotonic() - ll.ultimo_in > 0.1:     # una trama de silencio por tick
                ll.oye(SILENCIO)
                ll.ultimo_in -= 0.1                         # y sigue «callada»
            t = ll.siguiente_trama()
            ll.graba_out.append(t)
            try:
                await enviar(writer, 0x10, t)
            except (ConnectionError, RuntimeError):
                ll.viva = False
                return
            ahora = time.time()
            if ll.colgar_al_acabar and not ll.hablando() and ahora - ll.ultima_voz_ia > 0.8:
                log(f"[{uid[:8]}] la IA se despide: cuelga")
                ll.apunta("cuelga", por="ia")
                ll.viva = False
            elif (not ll.hablando() and not ll.en_frase and ll.sesion and not ll.pidiendo and not ll.retener
                  and not ll.colgar_al_acabar and ll.avisos_silencio < len(SILENCIO_AVISO_S)
                  and ahora - max(ll.ultima_voz_ia, ll.ultima_voz_persona) > SILENCIO_AVISO_S[ll.avisos_silencio]
                  - (SILENCIO_AVISO_S[ll.avisos_silencio - 1] if ll.avisos_silencio else 0)):
                ll.avisos_silencio += 1
                threading.Thread(target=ll.silencio, args=(ll.avisos_silencio, ll.gen), daemon=True).start()
            elif (not ll.hablando() and not ll.en_frase and ll.sesion
                  and ahora - max(ll.ultima_voz_ia, ll.ultima_voz_persona) > SILENCIO_COLGAR_S):
                log(f"[{uid[:8]}] {SILENCIO_COLGAR_S} s sin nadie: cuelga")
                ll.apunta("cuelga", por="silencio")
                ll.viva = False
            elif ahora - ll.t0 > DURACION_MAX_S:
                ll.apunta("cuelga", por="duracion_max")
                ll.viva = False
            siguiente += 0.020
            await asyncio.sleep(max(0.0, siguiente - time.monotonic()))
        try:
            await enviar(writer, 0x00)
        except (ConnectionError, RuntimeError):
            pass

    tarea = asyncio.create_task(reproducir())
    try:
        while ll.viva:
            cab = await reader.readexactly(3)
            tipo, n = struct.unpack(">BH", cab)
            datos = await reader.readexactly(n) if n else b""
            if tipo == 0x10:
                # Asterisk manda 20 ms; si llega otro tamaño, se trocea igual
                for i in range(0, len(datos) - TRAMA_B + 1, TRAMA_B):
                    ll.oye(datos[i:i + TRAMA_B])
            elif tipo == 0x00:
                log(f"[{uid[:8]}] la persona cuelga")
                ll.apunta("cuelga", por="persona")
                break
            elif tipo == 0x03:
                ll.apunta("dtmf", tecla=datos.decode(errors="replace"))
            elif tipo == 0xFF:
                log(f"[{uid[:8]}] error de Asterisk: {datos!r}")
                break
    except (asyncio.IncompleteReadError, ConnectionError):
        ll.apunta("cuelga", por="linea")
    finally:
        ll.viva = False
        VIVAS.pop(uid, None)
        await asyncio.gather(tarea, return_exceptions=True)
        writer.close()
        await loop.run_in_executor(None, ll.colgar_servidor)
        base = await loop.run_in_executor(None, ll.guardar)
        (PENDIENTES / f"{uid}.json").unlink(missing_ok=True)
        log(f"[{uid[:8]}] FIN {round(time.time() - ll.t0)} s · sesión {ll.sesion} · {base.name}.wav")


async def main() -> None:
    for d in (VAR, PENDIENTES, GRABACIONES):
        d.mkdir(parents=True, exist_ok=True)
    srv = await asyncio.start_server(atender, ESCUCHA, PUERTO)
    log(f"puente telefónico en {ESCUCHA}:{PUERTO} -> servidor {DEMO_HOST}:{DEMO_PUERTO}")
    try:
        escucha = await asyncio.start_server(escuchar, "127.0.0.1", ESCUCHA_PUERTO)  # noqa: F841
        log(f"escucha en directo en 127.0.0.1:{ESCUCHA_PUERTO}/escucha")
    except OSError as e:  # sin escucha el puente sigue atendiendo igual
        log(f"escucha en directo no disponible: {e}")
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
