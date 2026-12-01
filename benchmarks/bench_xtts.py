"""XTTS-v2 (Coqui) en espanol con los locutores de estudio que trae el modelo.
OJO licencia: el modelo XTTS-v2 es Coqui Public Model License (NO comercial).
Esto es solo una medicion tecnica, no un uso en produccion."""
import json, os, sys, time
os.environ["COQUI_TOS_AGREED"] = "1"
import numpy as np, soundfile as sf, torch
from TTS.api import TTS

TEXT = open("frase.txt").read().strip()
device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
t0 = time.perf_counter()
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
print(f"# carga={time.perf_counter()-t0:.1f}s device={device}", flush=True)
sr = tts.synthesizer.output_sample_rate
spk = [s.strip() for s in (tts.synthesizer.tts_model.speaker_manager.speaker_names or [])]
print(f"# locutores disponibles={len(spk)} ej={spk[:6]}", flush=True)

ELEGIDOS = [s for s in ["Daisy Studious", "Sofia Hellen", "Alma María", "Damien Black"] if s in spk][:3]
if not ELEGIDOS: ELEGIDOS = spk[:3]

tts.tts(text="Hola.", speaker=ELEGIDOS[0], language="es")   # calentamiento
res = []
for s in ELEGIDOS:
    t0 = time.perf_counter()
    y = np.asarray(tts.tts(text=TEXT, speaker=s, language="es"), dtype="float32")
    total = time.perf_counter() - t0
    dur = len(y) / sr
    nombre = "xtts2-" + s.replace(" ", "_") + "-" + device
    sf.write(f"audio/{nombre}.wav", y, sr)
    res.append(dict(voz=nombre, primer_trozo_s=round(total,3), total_s=round(total,2),
                    audio_s=round(dur,2), rtf=round(total/dur,3)))
    print(res[-1], flush=True)
if device == "cuda":
    print("# VRAM pico MB:", round(torch.cuda.max_memory_allocated()/1e6))
json.dump(res, open(f"bench_xtts_{device}.json","w"), indent=1, ensure_ascii=False)
