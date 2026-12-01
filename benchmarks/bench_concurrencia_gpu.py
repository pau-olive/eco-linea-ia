"""Concurrencia REAL de la arquitectura buena: STT en la GPU (un solo modelo
compartido, las peticiones se encolan) y TTS Piper en la CPU.

Modelamos un turno de conversacion de verdad: la persona habla ~4 s, se
transcribe, y se le contesta una frase de ~6 s. En una llamada de 3 minutos
hay unos 12 turnos, asi que cada llamada ocupa a la maquina una fraccion
pequena del tiempo: lo que medimos es la LATENCIA del turno con N llamadas
simultaneas pidiendo a la vez.

Criterio de aceptacion: latencia de turno (STT + primer audio del TTS) por
debajo de 1,2 s. Por encima de eso el silencio se nota y la gente cuelga.
"""
import json, os, statistics, threading, time
import numpy as np, soundfile as sf
from faster_whisper import WhisperModel
from piper import PiperVoice, SynthesisConfig

TURNOS = 6
MODELO = os.environ.get("STT_GPU", "large-v3")

x, sr = sf.read("audio/piper-davefx.wav", dtype="float32", always_2d=True)
x = x.mean(axis=1)
n = int(round(len(x) * 16000 / sr))
pcm = np.interp(np.linspace(0, len(x)-1, n), np.arange(len(x)), x).astype("float32")
TURNO = pcm[: 16000 * 4]                       # 4 s de habla del lead
FRASE = "Perfecto, lo anoto. ¿Necesitarías financiación para el resto, o vas con fondos propios?"

stt = WhisperModel(MODELO, device="cuda", compute_type="int8_float16", num_workers=4)
lock = threading.Lock()        # la GPU se comparte: una transcripcion a la vez


def turno(voz, cfg, m):
    t0 = time.perf_counter()
    with lock:
        segs, _ = stt.transcribe(TURNO, language="es", beam_size=1)
        list(segs)
    t_stt = time.perf_counter() - t0
    t0 = time.perf_counter(); first = None; dur = 0
    for c in voz.synthesize(FRASE, cfg):
        if first is None: first = time.perf_counter() - t0
        dur += len(c.audio_int16_bytes) / (c.sample_rate * c.sample_width * c.sample_channels)
    return t_stt, first, time.perf_counter() - t0, dur


def llamada(i, res, barrera):
    voz = PiperVoice.load("voces/es_ES-sharvard-medium.onnx")
    cfg = SynthesisConfig(speaker_id=1)
    list(voz.synthesize("Hola.", cfg))
    barrera.wait()
    s, p, t, d = [], [], [], []
    for _ in range(TURNOS):
        a, b, c, e = turno(voz, cfg, i)
        s.append(a); p.append(b); t.append(c); d.append(e)
    res[i] = dict(stt=statistics.mean(s), primer=statistics.mean(p),
                  tts=statistics.mean(t), audio=statistics.mean(d))


salida = []
for n_llamadas in [1, 4, 8, 12, 16, 24, 32]:
    res = [None] * n_llamadas
    bar = threading.Barrier(n_llamadas)
    hs = [threading.Thread(target=llamada, args=(i, res, bar)) for i in range(n_llamadas)]
    t0 = time.perf_counter()
    for h in hs: h.start()
    for h in hs: h.join()
    pared = time.perf_counter() - t0
    stt_m = statistics.mean(r["stt"] for r in res)
    pri_m = statistics.mean(r["primer"] for r in res)
    fila = dict(llamadas=n_llamadas, stt_s=round(stt_m, 3), tts_primer_s=round(pri_m, 3),
                latencia_turno_s=round(stt_m + pri_m, 3),
                tts_rtf=round(statistics.mean(r["tts"] for r in res)
                              / statistics.mean(r["audio"] for r in res), 3),
                pared_s=round(pared, 1), carga=round(os.getloadavg()[0], 1))
    salida.append(fila); print(fila, flush=True)
json.dump(dict(modelo_stt=MODELO, filas=salida), open("bench_concurrencia_gpu.json", "w"), indent=1)
