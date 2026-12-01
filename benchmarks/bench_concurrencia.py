"""Cuantas llamadas aguanta el servidor de verdad.

Una llamada consume, por cada turno: STT del audio del lead + TTS de la
respuesta. Aqui lanzamos N "llamadas" en paralelo haciendo exactamente eso en
bucle y medimos el RTF que sale CON la maquina cargada (que es lo unico que
cuenta: la maquina ya tiene carga propia de otros servicios).

Criterio: una llamada va holgada si STT+TTS consumen menos de ~0,5x del tiempo
real de audio, porque el resto del presupuesto se lo come el LLM y la red.
"""
import json, os, statistics, sys, threading, time
import numpy as np, soundfile as sf
from faster_whisper import WhisperModel
from piper import PiperVoice, SynthesisConfig

TURNOS = 4
MODELO_STT = os.environ.get("STT", "small")
HILOS_STT = int(os.environ.get("HILOS_STT", "4"))
VOZ = "voces/es_ES-sharvard-medium.onnx"
FRASE_TTS = ("Perfecto, lo anoto. ¿Necesitarías financiación para el resto "
             "o vas con fondos propios?")

# audio del lead: 5 s de una muestra ya generada, re-muestreada a 16 kHz
x, sr = sf.read("audio/piper-davefx.wav", dtype="float32", always_2d=True)
x = x.mean(axis=1)
n = int(round(len(x) * 16000 / sr))
LEAD = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype("float32")[:16000 * 5]
DUR_LEAD = len(LEAD) / 16000


def una_llamada(idx, res, barrera):
    stt = WhisperModel(MODELO_STT, device="cpu", compute_type="int8", cpu_threads=HILOS_STT)
    voz = PiperVoice.load(VOZ)
    cfg = SynthesisConfig(speaker_id=1)
    list(voz.synthesize("Hola.", cfg))                     # calentamiento
    list(stt.transcribe(LEAD[:16000], language="es", beam_size=1))
    barrera.wait()
    t_stt, t_tts, t_primer, audio_tts = [], [], [], []
    for _ in range(TURNOS):
        t0 = time.perf_counter()
        segs, _ = stt.transcribe(LEAD, language="es", beam_size=1, vad_filter=True)
        list(segs)
        t_stt.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); first = None; tot = 0
        for c in voz.synthesize(FRASE_TTS, cfg):
            if first is None: t_primer.append(time.perf_counter() - t0)
            tot += len(c.audio_int16_bytes) / (c.sample_rate * c.sample_width * c.sample_channels)
        t_tts.append(time.perf_counter() - t0); audio_tts.append(tot)
    res[idx] = dict(
        stt_med=statistics.mean(t_stt), stt_rtf=statistics.mean(t_stt) / DUR_LEAD,
        tts_med=statistics.mean(t_tts), tts_rtf=statistics.mean(t_tts) / statistics.mean(audio_tts),
        tts_primer=statistics.mean(t_primer),
    )


def main():
    salida = []
    for n_llamadas in [int(a) for a in (sys.argv[1:] or ["1", "4", "8", "12", "16"])]:
        res = [None] * n_llamadas
        barrera = threading.Barrier(n_llamadas)
        hs = [threading.Thread(target=una_llamada, args=(i, res, barrera)) for i in range(n_llamadas)]
        t0 = time.perf_counter()
        for h in hs: h.start()
        for h in hs: h.join()
        pared = time.perf_counter() - t0
        fila = dict(
            llamadas=n_llamadas, hilos_stt=HILOS_STT, modelo_stt=MODELO_STT,
            stt_rtf=round(statistics.mean(r["stt_rtf"] for r in res), 3),
            tts_rtf=round(statistics.mean(r["tts_rtf"] for r in res), 3),
            tts_primer_s=round(statistics.mean(r["tts_primer"] for r in res), 3),
            total_rtf=round(statistics.mean(r["stt_rtf"] for r in res)
                            + statistics.mean(r["tts_rtf"] for r in res), 3),
            pared_s=round(pared, 1), carga=round(os.getloadavg()[0], 1),
        )
        salida.append(fila); print(fila, flush=True)
    json.dump(salida, open(f"bench_concurrencia_{MODELO_STT}_{HILOS_STT}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
