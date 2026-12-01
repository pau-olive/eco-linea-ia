"""STT local con faster-whisper. Mide RTF por stream con pocos hilos (que es lo que
tendra cada llamada) y transcribe las muestras de TTS: la fidelidad de la
transcripcion nos sirve de medida objetiva de inteligibilidad de cada voz."""
import json, os, sys, time, glob, re, unicodedata
import numpy as np, soundfile as sf
from faster_whisper import WhisperModel

def leer_wav_16k(path):
    """wav -> float32 mono 16 kHz (saltamos el decodificador de faster-whisper:
    su PyAV no es compatible con el instalado)"""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        n = int(round(len(x) * 16000 / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype("float32")
    return x, len(x) / 16000.0

FRASE = open("frase.txt").read().strip()

def norm(s):
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9ñ ]+", " ", s).split()

def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1]!=h[j-1]))
    return d[len(r)][len(h)]/max(1,len(r))

size = sys.argv[1] if len(sys.argv) > 1 else "small"
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 4
device = sys.argv[3] if len(sys.argv) > 3 else "cpu"
ctype = "int8" if device == "cpu" else "float16"

t0 = time.perf_counter()
m = WhisperModel(size, device=device, compute_type=ctype, cpu_threads=threads)
print(f"# modelo={size} device={device} {ctype} hilos={threads} carga={time.perf_counter()-t0:.1f}s", flush=True)

out = []
for wav in sorted(glob.glob("audio/*.wav")):
    pcm, dur = leer_wav_16k(wav)
    t0 = time.perf_counter()
    segs, info = m.transcribe(pcm, language="es", beam_size=1, vad_filter=True)
    text = " ".join(s.text for s in segs).strip()
    el = time.perf_counter() - t0
    out.append(dict(wav=os.path.basename(wav), audio_s=round(dur,2), stt_s=round(el,2),
                    rtf=round(el/dur,3), wer=round(wer(FRASE, text),3), texto=text[:160]))
    print(out[-1], flush=True)

json.dump(dict(modelo=size, device=device, hilos=threads, filas=out),
          open(f"bench_stt_{size}_{device}_{threads}.json","w"), indent=1, ensure_ascii=False)
