"""Benchmark Piper es_ES: latencia al primer trozo de audio y RTF (tiempo de
generacion / segundos de audio). Para una conversacion telefonica nos interesa
sobre todo el primer trozo: es lo que oye el lead antes de notar silencio."""
import json, time, wave, sys, os
from piper import PiperVoice, SynthesisConfig

TEXT = open("frase.txt").read().strip()
OUT = "audio"
os.makedirs(OUT, exist_ok=True)

VOCES = [
    ("piper-sharvard-F", "voces/es_ES-sharvard-medium.onnx", 1),   # femenina
    ("piper-sharvard-M", "voces/es_ES-sharvard-medium.onnx", 0),   # masculina
    ("piper-davefx",     "voces/es_ES-davefx-medium.onnx",   None),
    ("piper-carlfm",     "voces/es_ES-carlfm-x_low.onnx",    None),
    ("piper-mls9972",    "voces/es_ES-mls_9972-low.onnx",    None),
    ("piper-mls10246",   "voces/es_ES-mls_10246-low.onnx",   None),
]

res = []
for nombre, modelo, spk in VOCES:
    t0 = time.perf_counter()
    voice = PiperVoice.load(modelo)
    t_load = time.perf_counter() - t0
    cfg = SynthesisConfig(speaker_id=spk, length_scale=1.0)

    # pasada de calentamiento (la primera inferencia de onnxruntime siempre es lenta)
    list(voice.synthesize("Hola.", cfg))

    t0 = time.perf_counter()
    first = None
    chunks, sr, sw, ch = [], None, None, None
    for c in voice.synthesize(TEXT, cfg):
        if first is None:
            first = time.perf_counter() - t0
        chunks.append(c.audio_int16_bytes)
        sr, sw, ch = c.sample_rate, c.sample_width, c.sample_channels
    total = time.perf_counter() - t0
    raw = b"".join(chunks)
    dur = len(raw) / (sr * sw * ch)

    wav = f"{OUT}/{nombre}.wav"
    with wave.open(wav, "wb") as w:
        w.setnchannels(ch); w.setsampwidth(sw); w.setframerate(sr)
        w.writeframes(raw)

    res.append(dict(voz=nombre, sr=sr, carga_s=round(t_load,2), primer_trozo_s=round(first,3),
                    total_s=round(total,2), audio_s=round(dur,2), rtf=round(total/dur,3),
                    trozos=len(chunks), wav=wav))
    print(res[-1], flush=True)

json.dump(res, open("bench_piper.json","w"), indent=1, ensure_ascii=False)
