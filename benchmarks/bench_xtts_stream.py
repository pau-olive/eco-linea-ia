"""XTTS-v2 en streaming: lo que importa para conversar es el tiempo hasta el
PRIMER trozo de audio. Cargamos por TTS.api y usamos el modelo de dentro."""
import json, os, time
os.environ["COQUI_TOS_AGREED"] = "1"
import numpy as np, soundfile as sf, torch
from TTS.api import TTS

TEXT = open("frase.txt").read().strip()
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
model = tts.synthesizer.tts_model
spk = model.speaker_manager.speakers["Sofia Hellen"]
gpt_cond, spk_emb = spk["gpt_cond_latent"].cuda(), spk["speaker_embedding"].cuda()

for _ in model.inference_stream("Hola.", "es", gpt_cond, spk_emb): break   # calentamiento

res = []
for chunk_size in (20, 40):
    t0 = time.perf_counter(); first = None; trozos = []
    for ch in model.inference_stream(TEXT, "es", gpt_cond, spk_emb, stream_chunk_size=chunk_size):
        if first is None: first = time.perf_counter() - t0
        trozos.append(ch.squeeze().detach().cpu().numpy())
    total = time.perf_counter() - t0
    y = np.concatenate(trozos); dur = len(y) / 24000
    nombre = f"xtts2-Sofia_Hellen-stream{chunk_size}"
    sf.write(f"audio/{nombre}.wav", y, 24000)
    r = dict(voz=nombre, primer_trozo_s=round(first,3), total_s=round(total,2),
             audio_s=round(dur,2), rtf=round(total/dur,3), trozos=len(trozos),
             vram_pico_mb=round(torch.cuda.max_memory_allocated()/1e6))
    res.append(r); print(r, flush=True)
json.dump(res, open("bench_xtts_stream.json","w"), indent=1, ensure_ascii=False)
