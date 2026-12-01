"""STT en la GPU (RTX 2070). Es la pieza mas cara de la llamada: si va a la
grafica, la CPU queda libre para la telefonia y el TTS."""
import json, os, sys, time, glob, wave
import numpy as np, soundfile as sf
from faster_whisper import WhisperModel

def leer(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True); x = x.mean(axis=1)
    if sr != 16000:
        n = int(round(len(x) * 16000 / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype("float32")
    return x, len(x) / 16000.0

WAV = "audio/piper-davefx.wav"
pcm, dur = leer(WAV)
corto = pcm[:16000 * 4]          # turno real de conversacion: ~4 s

res = []
for size, ctype in [("small", "int8_float16"), ("medium", "int8_float16"), ("large-v3", "int8_float16")]:
    try:
        t0 = time.perf_counter()
        m = WhisperModel(size, device="cuda", compute_type=ctype)
        carga = time.perf_counter() - t0
        for _ in range(2):
            list(m.transcribe(corto, language="es", beam_size=1)[0])
        for etiqueta, audio, d in (("turno_4s", corto, 4.0), ("frase_15s", pcm, dur)):
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                segs, _ = m.transcribe(audio, language="es", beam_size=1, vad_filter=True)
                txt = " ".join(s.text for s in segs)
                ts.append(time.perf_counter() - t0)
            r = dict(modelo=size, ctype=ctype, caso=etiqueta, carga_s=round(carga,1),
                     stt_s=round(min(ts),3), rtf=round(min(ts)/d,3), texto=txt.strip()[:70])
            res.append(r); print(r, flush=True)
        del m
        import gc, ctranslate2; gc.collect()
    except Exception as e:
        print(f"# {size} FALLO: {type(e).__name__}: {str(e)[:200]}", flush=True)
json.dump(res, open("bench_stt_gpu.json","w"), indent=1, ensure_ascii=False)
