"""Cuantas llamadas aguanta de verdad, con el ritmo de una llamada real.

En una llamada de 3 minutos hay ~12 turnos: cada llamada pide STT una vez cada
~15 s, no todo el rato. Aqui cada "llamada" espera su turno como en la vida
real y medimos la latencia que sufre (cola + STT + primer audio del TTS).

Tope aceptable de latencia de turno: 1,2 s.
"""
import json, os, random, statistics, threading, time
import numpy as np, soundfile as sf
from faster_whisper import WhisperModel
from piper import PiperVoice, SynthesisConfig

SEGUNDOS_ENTRE_TURNOS = 15.0     # ritmo real de una conversacion
TURNOS = 8
MODELO = os.environ.get("STT_GPU", "large-v3")

x, sr = sf.read("audio/piper-davefx.wav", dtype="float32", always_2d=True)
x = x.mean(axis=1)
n = int(round(len(x) * 16000 / sr))
pcm = np.interp(np.linspace(0, len(x)-1, n), np.arange(len(x)), x).astype("float32")
TURNO = pcm[: 16000 * 4]
FRASE = "Perfecto, lo anoto. ¿Necesitarías financiación para el resto, o vas con fondos propios?"

stt = WhisperModel(MODELO, device="cuda", compute_type="int8_float16")
cola = threading.Semaphore(1)    # la GPU atiende de una en una


def llamada(i, res, barrera, servicio):
    voz = PiperVoice.load("voces/es_ES-sharvard-medium.onnx")
    cfg = SynthesisConfig(speaker_id=1)
    list(voz.synthesize("Hola.", cfg))
    barrera.wait()
    time.sleep(random.random() * SEGUNDOS_ENTRE_TURNOS)   # las llamadas no van sincronizadas
    lat = []
    for _ in range(TURNOS):
        t0 = time.perf_counter()
        with cola:
            t_serv = time.perf_counter()
            list(stt.transcribe(TURNO, language="es", beam_size=1)[0])
            servicio.append(time.perf_counter() - t_serv)
        for c in voz.synthesize(FRASE, cfg):
            break                                          # primer trozo de audio
        lat.append(time.perf_counter() - t0)
        time.sleep(SEGUNDOS_ENTRE_TURNOS)
    res[i] = lat


salida = []
for n_llamadas in [1, 8, 16, 24, 32, 40]:
    res = [None] * n_llamadas; servicio = []
    bar = threading.Barrier(n_llamadas)
    hs = [threading.Thread(target=llamada, args=(i, res, bar, servicio)) for i in range(n_llamadas)]
    for h in hs: h.start()
    for h in hs: h.join()
    todas = sorted(l for r in res for l in r)
    fila = dict(
        llamadas=n_llamadas,
        latencia_media_s=round(statistics.mean(todas), 3),
        latencia_p95_s=round(todas[int(len(todas) * 0.95) - 1], 3),
        peor_s=round(todas[-1], 3),
        servicio_gpu_s=round(statistics.mean(servicio), 3),
        uso_gpu=round(len(servicio) * statistics.mean(servicio)
                      / (n_llamadas * TURNOS * SEGUNDOS_ENTRE_TURNOS / n_llamadas), 3),
        carga=round(os.getloadavg()[0], 1),
    )
    salida.append(fila); print(fila, flush=True)
json.dump(dict(modelo_stt=MODELO, s_entre_turnos=SEGUNDOS_ENTRE_TURNOS, filas=salida),
          open("bench_llamadas_reales.json", "w"), indent=1)
