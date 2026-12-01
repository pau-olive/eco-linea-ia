#!/usr/bin/env python3
"""Cliente falso: prueba el puente sin teléfono ni Asterisk.

Se conecta al puente exactamente como lo haría Asterisk (AudioSocket, 8 kHz) y hace de
persona que contesta: frases sintetizadas con espeak-ng y degradadas con el códec GSM ida y
vuelta (como suena un móvil por 2G). Espera a que la IA calle para hablar; las frases con
`cortar` las suelta mientras la IA habla, para probar la interrupción. Graba la llamada en
estéreo (izq. cliente, der. IA).

    python3 telefono/cliente_falso.py [--puerto 9092]

Para que el cliente «oiga» a la IA, el servidor tiene que tener un TTS con audio
(ECO_TTS=espeak sirve).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import struct
import sys
import subprocess
import time
import uuid
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import GRABACIONES, PENDIENTES  # noqa: E402

CACHE = GRABACIONES.parent / "cliente-cache"
SR, TRAMA_B = 8000, 320
SILENCIO = b"\x00" * TRAMA_B

GUION = [
    {"texto": "¿Sí? ¿Dígame?", "diga": True},
    {"texto": "Sí, dime, tengo un momento."},
    {"texto": "Es para invertir.", "cortar": True},
    {"texto": "Unos ciento ochenta mil euros."},
    {"texto": "Pediría hipoteca para una parte."},
    {"texto": "En dos meses más o menos."},
    {"texto": "Mejor por videollamada."},
    {"texto": "Perfecto, gracias. Hasta luego."},
]


def voz_cliente(texto: str, voz: str = "es+m3") -> bytes:
    """Frase del cliente con espeak-ng -> PCM 8 kHz pasado por GSM (si ffmpeg trae libgsm)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / (hashlib.md5(f"{voz}|{texto}".encode()).hexdigest()[:16] + ".pcm")
    if f.exists():
        return f.read_bytes()
    wav = subprocess.run(["espeak-ng", "-v", voz, "-s", "160", "--stdout", texto],
                         capture_output=True, check=True).stdout
    try:
        gsm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ar", "8000", "-ac", "1",
                              "-c:a", "libgsm", "-f", "gsm", "pipe:1"], input=wav, capture_output=True,
                             check=True).stdout
        pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "gsm", "-ar", "8000", "-i", "pipe:0",
                              "-f", "s16le", "-ar", "8000", "-ac", "1", "pipe:1"],
                             input=gsm, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError:
        pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-af", "highpass=f=300,lowpass=f=3400",
                              "-f", "s16le", "-ar", "8000", "-ac", "1", "pipe:1"], input=wav,
                             capture_output=True, check=True).stdout
    f.write_bytes(pcm)
    return pcm


def rms(b: bytes) -> float:
    x = np.frombuffer(b, dtype=np.int16).astype(np.float32) / 32768
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


async def llamada(args, frases: list[dict]) -> None:
    uid = uuid.uuid4()
    PENDIENTES.mkdir(parents=True, exist_ok=True)
    (PENDIENTES / f"{uid}.json").write_text(json.dumps(
        {"modo": "saliente", "telefono": "", "nombre": "Marta"}))
    r, w = await asyncio.open_connection("127.0.0.1", args.puerto)
    w.write(struct.pack(">BH", 1, 16) + uid.bytes)
    await w.drain()

    rec_in: list[bytes] = []      # lo que oye el cliente (la IA)
    rec_out: list[bytes] = []     # lo que dice el cliente
    estado = {"colgada": False, "ia_ult": 0.0, "ia_desde": None}
    t0 = time.monotonic()
    ruido = np.random.default_rng(1)

    async def leer():
        try:
            while True:
                tipo, n = struct.unpack(">BH", await r.readexactly(3))
                d = await r.readexactly(n) if n else b""
                if tipo == 0x10:
                    rec_in.append(d)
                    if rms(d) > 0.01:
                        estado["ia_ult"] = time.monotonic()
                        if estado["ia_desde"] is None:
                            estado["ia_desde"] = time.monotonic()
                    elif time.monotonic() - estado["ia_ult"] > 0.6:
                        estado["ia_desde"] = None
                elif tipo == 0x00:
                    print(f"{time.monotonic() - t0:6.1f}s  el puente cuelga", flush=True)
                    break
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        estado["colgada"] = True

    lector = asyncio.create_task(leer())
    i, hablando, pos, fin_mio = 0, None, 0, 0.0
    siguiente = time.monotonic()
    while not estado["colgada"] and time.monotonic() - t0 < args.max_s:
        ahora = time.monotonic()
        if hablando is None and i < len(frases):
            f = frases[i]
            # como una persona: espera a que la IA conteste algo a lo último que
            # dijo y luego calle 3 s (la IA suelta «Ajá» y piensa unos segundos)
            ia_calla = estado["ia_ult"] > fin_mio and ahora - estado["ia_ult"] > 3.0
            if f.get("diga"):
                listo = ahora - t0 > 0.8
            elif f.get("cortar"):
                listo = estado["ia_desde"] is not None and ahora - estado["ia_desde"] > 1.8
            else:
                listo = ia_calla
            if listo:
                hablando, pos = f["pcm"], 0
                print(f"{ahora - t0:6.1f}s  CLIENTE{' (corta)' if f.get('cortar') else ''}: "
                      f"{f['texto']}", flush=True)
                i += 1
        if hablando is not None:
            t = hablando[pos:pos + TRAMA_B].ljust(TRAMA_B, b"\x00")
            pos += TRAMA_B
            if pos >= len(hablando):
                hablando = None
                fin_mio = time.monotonic()
        else:   # ruido de fondo de línea, flojito
            t = (ruido.normal(0, 25, 160)).astype(np.int16).tobytes()
        rec_out.append(t)
        w.write(struct.pack(">BH", 0x10, len(t)) + t)
        await w.drain()
        if i >= len(frases) and hablando is None and ahora - estado["ia_ult"] > 15 and estado["ia_ult"]:
            print(f"{ahora - t0:6.1f}s  el cliente cuelga (15 s sin oír nada)", flush=True)
            w.write(struct.pack(">BH", 0, 0))
            await w.drain()
            break
        siguiente += 0.02
        await asyncio.sleep(max(0, siguiente - time.monotonic()))
    await asyncio.sleep(0.3)
    lector.cancel()
    w.close()

    n = min(len(rec_in), len(rec_out))
    a = np.frombuffer(b"".join(rec_out[:n]), dtype=np.int16)
    b = np.frombuffer(b"".join(rec_in[:n]), dtype=np.int16)
    est = np.empty(a.size * 2, dtype=np.int16)
    est[0::2], est[1::2] = a, b
    out = GRABACIONES / f"prueba-{time.strftime('%Y%m%d-%H%M%S')}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(est.tobytes())
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(out), "-b:a", "64k",
                    str(out.with_suffix(".mp3"))], check=True)
    print(f"grabación: {out.with_suffix('.mp3')}  ({n * 0.02:.0f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", type=int, default=9092)
    ap.add_argument("--max-s", type=float, default=300)
    args = ap.parse_args()
    frases = [dict(g, pcm=voz_cliente(g["texto"])) for g in GUION]   # antes del bucle de asyncio
    asyncio.run(llamada(args, frases))
