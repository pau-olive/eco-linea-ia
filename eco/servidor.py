"""Servidor de conversación de Eco (el «cerebro»). No sabe nada de teléfonos: lo mismo le
habla la página web (micrófono del navegador) que el puente telefónico (Asterisk).

Cada turno se devuelve como NDJSON en streaming: la transcripción aparece en cuanto
Whisper acaba, el texto de la IA mientras el LLM lo escribe y el audio frase a frase en
cuanto la primera está sintetizada. Esperar a tenerlo todo haría que cada turno tardase
el doble.

  GET  /?t=TOKEN        página de prueba (habla con la IA desde el navegador)
  GET  /consola?t=TOKEN consola de la línea: llamada en curso, historial y detalle
  POST /empezar         primer turno: la IA descuelga o llama (modo entrante | saliente)
  POST /turno           audio (o texto en demo) de la persona -> turno completo
  POST /silencio        la persona no dice nada: la IA repregunta (n=1) o se despide (n=2)
  POST /colgar          cierra la sesión, extrae las respuestas y guarda la llamada
  GET  /llamadas        historial      GET /llamada  detalle      GET /salud
"""
from __future__ import annotations

import base64
import json
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse

from . import config, guion, llm, stt, tts
from .texto import DESPEDIDA, MULETILLAS, QUITA_MULETILLA, cortar_frase, filtra_frase, importes, muletilla, \
    quitar_fin

WEB = Path(__file__).parent / "web"
LLAMADAS = config.DATOS / "llamadas"
LLAMADAS.mkdir(parents=True, exist_ok=True)

# Inmueble de ejemplo para las llamadas salientes de demo (inventado).
INMUEBLE_DEMO = {
    "inmueble": "piso de 3 habitaciones y 85 m2 con terraza, barrio Centro",
    "precio": "185.000 euros",
    "habitaciones": 3,
    "metros": 85,
}

@asynccontextmanager
async def _vida(_app):
    # Saludo y muletillas sintetizados antes de la primera llamada.
    frases = MULETILLAS + [guion.saludo("entrante")]
    threading.Thread(target=tts.precalentar, args=(frases,), daemon=True).start()
    yield


app = FastAPI(title="Eco", docs_url=None, redoc_url=None, lifespan=_vida)
SESIONES: dict[str, "Sesion"] = {}


class Sesion:
    """Una conversación. Lo que oye la persona (tras los filtros) es lo que va al historial,
    no lo que escribió el LLM: si no, el modelo «recuerda» frases que nunca sonaron."""

    def __init__(self, modo: str, origen: str, telefono: str, nombre: str, motivo: str, datos: dict):
        self.id = uuid.uuid4().hex[:8]
        self.modo = modo if modo in ("entrante", "saliente") else "saliente"
        self.origen = origen
        self.telefono = telefono
        self.nombre = nombre
        self.motivo = motivo
        self.datos = datos
        self.inicio = datetime.now()
        self.historial: list[dict] = []
        self.turnos: list[dict] = []
        self.tapado: list[str] = []
        self.terminada = False
        self.colgada = False
        self.gen = 0                    # sube en cada turno: el turno viejo se calla
        self.interrupciones = 0
        self.recien_cortada = False
        self.ultima_muletilla = ""
        self.respuestas: dict = {}
        self.sistema = guion.prompt_sistema(motivo or ("ha pedido información de una vivienda" if
                                                       self.modo == "saliente" else "llama él"), datos)
        if motivo:
            self.sistema += (f"\n\nMOTIVO DE ESTA LLAMADA (escrito por el equipo, manda sobre el guion "
                             f"genérico): «{motivo}». No lo leas tal cual: cuéntalo con tus palabras.")
        self.conocidas = [float(x) for x in importes(str(datos.get("precio") or ""))]
        for k in ("habitaciones", "metros"):
            if datos.get(k):
                self.conocidas.append(float(datos[k]))

    def resumen(self) -> dict:
        return {"sesion": self.id, "modo": self.modo, "origen": self.origen, "telefono": self.telefono,
                "inicio": self.inicio.isoformat(timespec="seconds"), "turnos": len(self.turnos),
                "duracion_s": round((datetime.now() - self.inicio).total_seconds()),
                "terminada": self.terminada, "colgada": self.colgada}

    def guardar(self) -> Path:
        r = self.respuestas or llm.extraer_reglas(self.historial)
        ok, motivo = guion.cualifica(r, llm.precio_de(self.datos))
        f = LLAMADAS / f"{self.inicio:%Y%m%d-%H%M%S}-{self.id}.json"
        f.write_text(json.dumps({
            **self.resumen(), "agente": guion.AGENTE.nombre, "empresa": guion.AGENTE.empresa,
            "motivo": self.motivo, "datos": self.datos, "historial": self.historial,
            "latencias": self.turnos, "tapado": self.tapado, "interrupciones": self.interrupciones,
            "respuestas": r, "cualifica": ok, "motivo_cualifica": motivo,
            "destinos": guion.destinos(r) if ok else [],
            "backends": {"stt": config.STT, "llm": config.LLM, "tts": config.TTS},
        }, ensure_ascii=False, indent=1))
        return f


def exige_token(t: str | None) -> None:
    if t != config.TOKEN:
        raise HTTPException(403, "token incorrecto")


def sesion_de(sid: str) -> Sesion:
    s = SESIONES.get(sid)
    if not s:
        raise HTTPException(404, "sesión desconocida")
    return s


def _ev(**d) -> str:
    return json.dumps(d, ensure_ascii=False) + "\n"


def _turno(ses: Sesion, oido: str | None, t0: float, stt_s: float | None = None,
           saludo: str | None = None, extra_sistema: str = ""):
    """Genera el NDJSON de un turno: sesión -> persona -> (frase, audio)* -> fin."""
    ses.gen += 1
    mio = ses.gen
    marca: dict = {"turno": len(ses.turnos) + 1}
    if stt_s is not None:
        marca["stt_s"] = stt_s
    yield _ev(tipo="sesion", sesion=ses.id)
    if oido is not None:
        ses.historial.append({"role": "user", "content": oido})
        yield _ev(tipo="persona", texto=oido, stt_s=stt_s)

    dicho: list[str] = []
    orden = 0
    sintetizadas = 0

    def decir(frase: str, cachear: bool = False):
        nonlocal orden, sintetizadas
        orden += 1
        dicho.append(frase)
        yield _ev(tipo="frase", texto=frase, orden=orden)
        t_s = time.perf_counter()
        try:
            mp3 = tts.sintetizar(frase, cachear=cachear)
        except Exception as e:  # noqa: BLE001
            print(f"# TTS falló: {e}", flush=True)
            mp3 = b""
        sintetizadas += 0 if cachear else 1
        if orden == 1:
            marca["tts_s"] = round(time.perf_counter() - t_s, 3)
            marca["primer_audio_s"] = round(time.perf_counter() - t0, 3)
        yield _ev(tipo="audio", orden=orden, mp3=base64.b64encode(mp3).decode())

    sistema = ses.sistema + extra_sistema
    mensajes = list(ses.historial) or [{"role": "user", "content": "(la persona ha cogido el teléfono)"}]
    if saludo:
        # El saludo es fijo: sale al instante y el LLM no hace falta si ya acaba en pregunta.
        for trozo in [x for x in re.split(r"(?<=[.?!])\s+", saludo) if x]:
            yield from decir(trozo, cachear=ses.modo == "entrante")
        flujo = iter(())
    else:
        if oido:
            # «Vale.», «Entiendo.»: pregenerada, sale en cuanto Whisper ha entendido y tapa la
            # espera del LLM. Se le dice al LLM en el sistema (sin prefill) y se le quita si la repite.
            mul = muletilla(oido, ses.ultima_muletilla)
            ses.ultima_muletilla = mul
            if mul:
                marca["muletilla"] = mul
                yield from decir(mul, cachear=True)
                sistema += f"\n\nACABAS DE DECIR «{mul}» (ya sonó). Sigue sin empezar por otra muletilla."
        if ses.recien_cortada:
            ses.recien_cortada = False
            sistema += ("\n\nLA PERSONA TE ACABA DE CORTAR. Olvida lo que ibas a decir y responde SOLO a "
                        "lo que acaba de decir.")
        try:
            flujo = llm.trozos(sistema, mensajes)
        except Exception as e:  # noqa: BLE001
            print(f"# LLM falló: {e}", flush=True)
            flujo = iter(["Perdona, se ha cortado un momento. ¿Me lo repites?"])

    completo, pendiente, frases, hecho = "", "", 0, False
    dichas_persona = " ".join(m["content"] for m in ses.historial if m["role"] == "user")
    try:
        for trozo in flujo:
            if ses.gen != mio:
                return                      # la persona ha interrumpido: este turno ya no vale
            marca.setdefault("llm_s", round(time.perf_counter() - t0, 3))
            completo += trozo
            pendiente += trozo
            while True:
                frase, pendiente = cortar_frase(pendiente, primera=(sintetizadas == 0))
                if not frase:
                    break
                frase, fin = quitar_fin(frase)
                ses.terminada = ses.terminada or fin
                if frases == 0 and marca.get("muletilla"):
                    frase = QUITA_MULETILLA.sub("", frase).strip()
                    frase = frase[:1].upper() + frase[1:]
                frase = filtra_frase(frase, ses.conocidas, dichas_persona, ses.tapado)
                if not frase:
                    continue
                yield from decir(frase)
                frases += 1
                # UNA pregunta por turno y como mucho 4 frases: turno hecho.
                if frase.rstrip().endswith("?") or frases >= 4:
                    pendiente, hecho = "", True
                    break
            if hecho:
                if hasattr(flujo, "close"):
                    flujo.close()
                break
    except Exception as e:  # noqa: BLE001
        print(f"# LLM falló a medio turno: {e}", flush=True)
        if not dicho:
            yield from decir("Perdona, se ha cortado un momento. ¿Me lo repites?")
    if ses.gen != mio:
        return
    cola, fin = quitar_fin(pendiente)
    ses.terminada = ses.terminada or fin or "[FIN]" in completo
    cola = filtra_frase(cola.strip(), ses.conocidas, dichas_persona, ses.tapado)
    if len(cola) >= 2:
        yield from decir(cola)
    texto = " ".join(dicho)
    ses.historial.append({"role": "assistant", "content": texto})
    if not ses.terminada and "?" not in texto and DESPEDIDA.search(texto):
        ses.terminada = True            # se despide sin [FIN]: la llamada se da por cerrada
    marca["total_s"] = round(time.perf_counter() - t0, 3)
    ses.turnos.append(marca)
    if ses.terminada:
        threading.Thread(target=_cierra, args=(ses,), daemon=True).start()
    yield _ev(tipo="fin", latencias=marca, terminada=ses.terminada, sesion=ses.id,
              agente=guion.AGENTE.nombre, empresa=guion.AGENTE.empresa)


def _cierra(ses: Sesion) -> None:
    if not ses.respuestas:
        ses.respuestas = llm.extraer(ses.historial)
    ses.guardar()


def _ndjson(gen) -> StreamingResponse:
    return StreamingResponse(gen, media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


# ----------------------------------------------------------------- rutas


@app.get("/salud")
def salud():
    return {"ok": True, "backends": {"stt": config.STT, "llm": config.LLM, "tts": config.TTS},
            "agente": guion.AGENTE.nombre, "empresa": guion.AGENTE.empresa,
            "sesiones_abiertas": sum(1 for s in SESIONES.values() if not s.colgada)}


@app.get("/", response_class=HTMLResponse)
def pagina(t: str | None = None):
    exige_token(t)
    return (WEB / "pagina.html").read_text()


@app.get("/consola", response_class=HTMLResponse)
def consola(t: str | None = None):
    exige_token(t)
    return (WEB / "consola.html").read_text()


@app.post("/empezar")
def empezar(t: str = Form(...), modo: str = Form("saliente"), origen: str = Form("web"),
            telefono: str = Form(""), nombre: str = Form(""), motivo: str = Form(""),
            datos: str = Form("")):
    exige_token(t)
    try:
        d = json.loads(datos) if datos else (dict(INMUEBLE_DEMO) if modo != "entrante" else {})
    except ValueError:
        d = {}
    ses = Sesion(modo, origen, telefono, nombre, motivo.strip()[:1000], d)
    SESIONES[ses.id] = ses
    return _ndjson(_turno(ses, None, time.perf_counter(), saludo=guion.saludo(ses.modo, nombre)))


@app.post("/turno")
def turno(t: str = Form(...), sesion: str = Form(...), audio: UploadFile | None = File(None),
          texto: str = Form(""), interrumpido: int = Form(0), oido_ia: str = Form(""),
          telefono: int = Form(0)):
    exige_token(t)
    ses = sesion_de(sesion)
    t0 = time.perf_counter()
    if interrumpido:
        # Al historial va lo que la persona llegó a oír antes de cortar, no la frase entera.
        ses.interrupciones += 1
        ses.recien_cortada = True
        if ses.historial and ses.historial[-1]["role"] == "assistant":
            ses.historial[-1]["content"] = (oido_ia.strip() + "...") if oido_ia.strip() else "(cortada)"
    stt_s = None
    oido = texto.strip()
    if not oido and audio is not None:
        datos = audio.file.read()
        oido, stt_s = stt.transcribir(stt.a_wav16(datos), telefono=bool(telefono))
    if not oido:
        def nada():
            yield _ev(tipo="sesion", sesion=ses.id)
            yield _ev(tipo="nada", motivo="no se ha entendido nada")
        return _ndjson(nada())
    return _ndjson(_turno(ses, oido, t0, stt_s=stt_s))


@app.post("/silencio")
def silencio(t: str = Form(...), sesion: str = Form(...), n: int = Form(1)):
    exige_token(t)
    ses = sesion_de(sesion)
    if n >= 2:
        extra = ("\n\nLA PERSONA LLEVA UN RATO SIN DECIR NADA. Despídete en una frase (le llamará un "
                 "asesor) y acaba con [FIN].")
    else:
        extra = ("\n\nLA PERSONA NO HA CONTESTADO. Pregunta si sigue ahí y repite tu última pregunta "
                 "con otras palabras.")
    if config.LLM == "demo":
        frase = ("Parece que no te oigo bien. Te llamará un asesor, hasta luego. [FIN]" if n >= 2 else
                 "¿Sigues ahí? " + next((m["content"].split(". ")[-1] for m in reversed(ses.historial)
                                         if m["role"] == "assistant"), ""))
        return _ndjson(_turno_fijo(ses, frase))
    return _ndjson(_turno(ses, None, time.perf_counter(), extra_sistema=extra))


def _turno_fijo(ses: Sesion, frase: str):
    texto, fin = quitar_fin(frase)
    ses.terminada = ses.terminada or fin
    yield _ev(tipo="sesion", sesion=ses.id)
    yield _ev(tipo="frase", texto=texto, orden=1)
    yield _ev(tipo="audio", orden=1, mp3=base64.b64encode(tts.sintetizar(texto)).decode())
    ses.historial.append({"role": "assistant", "content": texto})
    if ses.terminada:
        threading.Thread(target=_cierra, args=(ses,), daemon=True).start()
    yield _ev(tipo="fin", latencias={}, terminada=ses.terminada, sesion=ses.id)


@app.get("/estado")
def estado(t: str, sesion: str):
    """Lo que ya se sabe de la persona (para el panel de la encuesta). Sin LLM: reglas."""
    exige_token(t)
    ses = sesion_de(sesion)
    r = ses.respuestas or llm.extraer_reglas(ses.historial)
    ok, motivo = guion.cualifica(r, llm.precio_de(ses.datos))
    return {"respuestas": {k: r.get(k) for k in [p.id for p in guion.ENCUESTA] + ["no_volver_a_llamar"]},
            "preguntas": [{"id": p.id, "texto": p.texto} for p in guion.ENCUESTA],
            "cualifica": ok, "motivo": motivo, "terminada": ses.terminada, "datos": ses.datos,
            "tapado": ses.tapado, "interrupciones": ses.interrupciones}


@app.post("/colgar")
def colgar(t: str = Form(...), sesion: str = Form("")):
    exige_token(t)
    ses = SESIONES.get(sesion)
    if not ses:
        return {"ok": False}
    ses.colgada = True
    ses.gen += 1
    if not ses.respuestas:
        ses.respuestas = llm.extraer(ses.historial)
    f = ses.guardar()
    return {"ok": True, "fichero": f.name, "respuestas": ses.respuestas}


@app.get("/llamadas")
def llamadas(t: str, n: int = 100):
    exige_token(t)
    out = []
    for f in sorted(LLAMADAS.glob("*.json"), reverse=True)[:n]:
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        out.append({k: d.get(k) for k in ("sesion", "modo", "origen", "telefono", "inicio", "turnos",
                                          "duracion_s", "cualifica", "motivo_cualifica", "interrupciones")}
                   | {"resumen": (d.get("respuestas") or {}).get("resumen", "")})
    en_curso = [s.resumen() | {"ultimo": (s.historial[-1]["content"] if s.historial else "")}
                for s in SESIONES.values() if not s.colgada and not s.terminada]
    return {"llamadas": out, "en_curso": en_curso, "linea": _linea()}


@app.get("/llamada")
def llamada(t: str, sesion: str):
    exige_token(t)
    for f in LLAMADAS.glob(f"*-{re.sub(r'[^0-9a-f]', '', sesion)}.json"):
        return json.loads(f.read_text())
    raise HTTPException(404, "no existe")


def _linea() -> dict:
    """Estado del módem que escribe telefono/estado_linea.py. Sin módem: modo demo."""
    f = config.DATOS / "linea.json"
    if f.exists():
        try:
            return json.loads(f.read_text())
        except ValueError:
            pass
    return {"estado": "demo", "detalle": "sin módem: las llamadas son desde el navegador"}


def main() -> None:
    import uvicorn
    print(f"# Eco en http://{config.HOST}:{config.PUERTO}/?t={config.TOKEN}  "
          f"(stt={config.STT} llm={config.LLM} tts={config.TTS})", flush=True)
    uvicorn.run(app, host=config.HOST, port=config.PUERTO, log_level="warning")


if __name__ == "__main__":
    main()
