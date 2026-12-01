"""Kokoro 82M: pipeline de espanol ('e'). Mide primer trozo y RTF en CPU y GPU."""
import json, sys, time, os
import numpy as np, soundfile as sf
from kokoro import KPipeline

TEXT = open("frase.txt").read().strip()
device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
os.makedirs("audio", exist_ok=True)
pipe = KPipeline(lang_code="e", device=device)   # 'e' = espanol
res = []
for voz in ["ef_dora", "em_alex", "em_santa"]:
    list(pipe("Hola.", voice=voz))               # calentamiento
    t0 = time.perf_counter(); first = None; trozos = []
    for gs, ps, audio in pipe(TEXT, voice=voz):
        if first is None: first = time.perf_counter() - t0
        trozos.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio))
    total = time.perf_counter() - t0
    y = np.concatenate(trozos); dur = len(y) / 24000
    nombre = f"kokoro-{voz}-{device}"
    sf.write(f"audio/{nombre}.wav", y, 24000)
    res.append(dict(voz=nombre, primer_trozo_s=round(first,3), total_s=round(total,2),
                    audio_s=round(dur,2), rtf=round(total/dur,3)))
    print(res[-1], flush=True)
json.dump(res, open(f"bench_kokoro_{device}.json","w"), indent=1, ensure_ascii=False)
