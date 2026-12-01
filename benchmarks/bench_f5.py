"""F5-TTS espanol (jpgallegoar/F5-Spanish) en la RTX 2070.
Necesita un audio de referencia + su texto (es un modelo de clonacion).
Usamos como referencia una muestra de Piper: no nos interesa el timbre, nos
interesa el TIEMPO que tarda el modelo en esta maquina."""
import json, os, time
import numpy as np, soundfile as sf, torch
from huggingface_hub import hf_hub_download
from f5_tts.api import F5TTS

TEXT = open("frase.txt").read().strip()
ckpt = hf_hub_download("jpgallegoar/F5-Spanish", "model_1200000.safetensors")
vocab = hf_hub_download("jpgallegoar/F5-Spanish", "vocab.txt")
print("# pesos descargados", flush=True)

# referencia: 8 s de una muestra ya generada (texto conocido)
x, sr = sf.read("audio/piper-sharvard-F.wav", dtype="float32", always_2d=True)
x = x.mean(axis=1)[: int(sr * 8)]
sf.write("audio/_ref_f5.wav", x, sr)
# texto de esos 8 s: las dos primeras frases de frase.txt
REF_TXT = " ".join(TEXT.split(". ")[:2]) + "."

t0 = time.perf_counter()
f5 = F5TTS(model="F5TTS_Base", ckpt_file=ckpt, vocab_file=vocab, device="cuda")
print(f"# carga={time.perf_counter()-t0:.1f}s", flush=True)

res = []
for nfe in (32, 16):
    f5.infer(ref_file="audio/_ref_f5.wav", ref_text=REF_TXT, gen_text="Hola.",
             nfe_step=nfe, file_wave="/tmp/_warm.wav", remove_silence=False)   # calentamiento
    t0 = time.perf_counter()
    wav, s, _ = f5.infer(ref_file="audio/_ref_f5.wav", ref_text=REF_TXT, gen_text=TEXT,
                         nfe_step=nfe, file_wave=f"audio/f5-es-nfe{nfe}.wav",
                         remove_silence=False)
    total = time.perf_counter() - t0
    dur = len(wav) / s
    r = dict(voz=f"f5-es-nfe{nfe}", primer_trozo_s=round(total,3), total_s=round(total,2),
             audio_s=round(dur,2), rtf=round(total/dur,3),
             vram_pico_mb=round(torch.cuda.max_memory_allocated()/1e6), streaming=False)
    res.append(r); print(r, flush=True)
json.dump(res, open("bench_f5.json","w"), indent=1, ensure_ascii=False)
