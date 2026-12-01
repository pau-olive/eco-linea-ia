"""El LLM de la llamada, en streaming. Tres backends con el mismo contrato:

    trozos(system, mensajes) -> iterador de pedacitos de texto

  - anthropic: API de mensajes de Anthropic (o cualquier proxy compatible).
  - openai:    cualquier servidor compatible con /v1/chat/completions (llama.cpp, vLLM...).
  - demo:      motor de reglas sin red que recorre la encuesta. Sirve para enseñar el sistema
               entero sin claves y para los tests.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from typing import Iterator

from . import config, guion
from .texto import hablado_a_cifras, importes, normaliza

# ----------------------------------------------------------------- anthropic


def _anthropic(system: str, mensajes: list[dict], max_tokens: int = 220) -> Iterator[str]:
    # Caché del prompt: la parte fija del sistema se marca para no releerla en cada turno.
    corte = system.find("\nDATOS DE ESTA LLAMADA\n")
    bloques = ([{"type": "text", "text": system[:corte], "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": system[corte:]}] if corte > 500 else [{"type": "text", "text": system}])
    cuerpo = json.dumps({"model": config.ANTHROPIC_MODELO, "max_tokens": max_tokens, "system": bloques,
                         "messages": mensajes, "stream": True, "stop_sequences": ["[FIN]"]}).encode()
    cab = {"content-type": "application/json", "anthropic-version": "2023-06-01"}
    if config.ANTHROPIC_API_KEY:
        cab["x-api-key"] = config.ANTHROPIC_API_KEY
    req = urllib.request.Request(config.ANTHROPIC_URL, data=cuerpo, headers=cab)
    with urllib.request.urlopen(req, timeout=120) as r:
        for linea in r:
            linea = linea.decode("utf-8", "replace").strip()
            if not linea.startswith("data:"):
                continue
            try:
                d = json.loads(linea[5:])
            except json.JSONDecodeError:
                continue
            if d.get("type") == "content_block_delta":
                t = d.get("delta", {}).get("text")
                if t:
                    yield t
            elif d.get("type") == "message_delta" and d.get("delta", {}).get("stop_reason") == "stop_sequence":
                yield " [FIN]"


# ----------------------------------------------------------------- openai compatible


def _openai(system: str, mensajes: list[dict], max_tokens: int = 220) -> Iterator[str]:
    cuerpo = json.dumps({"model": config.OPENAI_MODELO, "max_tokens": max_tokens, "stream": True,
                         "temperature": 0.6, "messages": [{"role": "system", "content": system}] + mensajes
                         }).encode()
    cab = {"content-type": "application/json"}
    if config.OPENAI_API_KEY:
        cab["authorization"] = "Bearer " + config.OPENAI_API_KEY
    req = urllib.request.Request(config.OPENAI_URL, data=cuerpo, headers=cab)
    with urllib.request.urlopen(req, timeout=120) as r:
        for linea in r:
            linea = linea.decode("utf-8", "replace").strip()
            if not linea.startswith("data:") or linea == "data: [DONE]":
                continue
            try:
                d = json.loads(linea[5:])
            except json.JSONDecodeError:
                continue
            t = (d.get("choices") or [{}])[0].get("delta", {}).get("content")
            if t:
                yield t


# ----------------------------------------------------------------- reglas (demo y respaldo)

_NO_LLAMAR = re.compile(r"no (?:me )?(?:vuelvas?|vuelva) a llamar|no me llam|b[oó]rra(?:me|d|r) (?:mis )?datos|"
                        r"no quiero que me llam", re.I)
_PERSONA = re.compile(r"(?:hablar|habla) con (?:una )?persona|una persona de verdad|con un humano", re.I)
_ERES_IA = re.compile(r"eres (?:una )?(?:ia|m[aá]quina|robot|inteligencia artificial)|es una grabaci[oó]n", re.I)
_NO_PUEDE = re.compile(r"no (?:puedo|tengo tiempo)|ahora no|estoy (?:conduciendo|ocupad)", re.I)
_SI = re.compile(r"\b(s[ií]|vale|claro|de acuerdo|perfecto|adelante|dime|d[ií]game|venga)\b", re.I)


def _plazo(t: str) -> str | None:
    n = normaliza(t)
    if re.search(r"este mes|cuanto antes|ya mismo|urgente|semanas?", n):
        return "este mes"
    if re.search(r"\b(uno|un|dos|tres|1|2|3) mes|pronto|primavera", n):
        return "1-3 meses"
    if re.search(r"\b(cuatro|cinco|seis|4|5|6) meses|medio ano", n):
        return "3-6 meses"
    if re.search(r"ano|mas adelante|largo plazo", n):
        return "más de 6 meses"
    if re.search(r"sin prisa|no se|ni idea|sin fecha", n):
        return "sin fecha"
    return None


def interpreta(pregunta: str, oido: str) -> object | None:
    """Lo que vale la respuesta a una pregunta de la encuesta (o None si no se entiende)."""
    n = normaliza(oido)
    if pregunta == "finalidad":
        if re.search(r"invers|invertir|alquilar|rentab", n):
            return "inversion"
        if re.search(r"vivir|para mi|familia|residencia|primera vivienda", n):
            return "vivir"
    elif pregunta == "presupuesto":
        v = importes(oido)
        if v:
            return v[0]
    elif pregunta == "financiacion":
        if re.search(r"hipoteca|financiacion|financiar|prestamo|banco", n) and not re.search(r"sin hipoteca|no necesit", n):
            return True
        if re.search(r"fondos propios|al contado|contado|ahorros|sin hipoteca|no necesit|efectivo", n):
            return False
    elif pregunta == "plazo":
        return _plazo(oido)
    elif pregunta == "cita":
        if "video" in n:
            return "videollamada"
        if re.search(r"visita|verla|ir a ver|en persona", n):
            return "visita"
        if re.search(r"\bno\b|ninguna|por ahora no", n):
            return "ninguna por ahora"
        if _SI.search(oido):
            return "visita"
    return None


def extraer_reglas(historial: list[dict]) -> dict:
    """Respuestas a la encuesta deducidas de la transcripción, sin LLM. Cada respuesta de la
    persona se atribuye a la última pregunta que hizo la IA."""
    r: dict = {p.id: None for p in guion.ENCUESTA}
    r["no_volver_a_llamar"] = False
    ultima = None
    for m in historial:
        if m["role"] == "assistant":
            for p in guion.ENCUESTA:
                if _pregunta_de(m["content"]) == p.id:
                    ultima = p.id
        elif m["role"] == "user":
            t = m["content"]
            if _NO_LLAMAR.search(t):
                r["no_volver_a_llamar"] = True
            if ultima and r.get(ultima) is None:
                r[ultima] = interpreta(ultima, t)
            # lo que diga de más también vale («para invertir, unos doscientos mil»)
            for p in guion.ENCUESTA:
                if r[p.id] is None and p.id != ultima and p.id in ("finalidad", "presupuesto", "financiacion"):
                    v = interpreta(p.id, t)
                    if v is not None and (p.id != "financiacion" or re.search(r"hipoteca|contado|fondos", t, re.I)):
                        r[p.id] = v
    return r


_CLAVES_PREGUNTA = {
    "finalidad": r"vivir o (?:como )?inversi",
    "presupuesto": r"presupuesto",
    "financiacion": r"financiaci[oó]n|fondos propios",
    "plazo": r"plazo|cu[aá]ndo te gustar",
    "cita": r"asesor te ense|visita o (?:por )?videollamada",
}


def _pregunta_de(texto: str) -> str | None:
    """Qué pregunta de la encuesta hace un turno de la IA (mirando solo su última pregunta)."""
    preguntas = re.findall(r"[^.!?]*\?", texto or "")
    if not preguntas:
        return None
    for pid, rx in _CLAVES_PREGUNTA.items():
        if re.search(rx, preguntas[-1], re.I):
            return pid
    return None


PLAZO_HABLADO = {"este mes": "este mismo mes", "1-3 meses": "en uno a tres meses",
                 "3-6 meses": "en tres a seis meses", "más de 6 meses": "en más de seis meses",
                 "sin fecha": "sin fecha fija"}


def _euros(v: float) -> str:
    return f"{int(v):,}".replace(",", ".") + " euros"


def _demo_respuesta(mensajes: list[dict]) -> str:
    """Un turno del agente de demo: confirma lo entendido y hace la siguiente pregunta."""
    hist = [m for m in mensajes if m["role"] in ("user", "assistant")]
    oido = next((m["content"] for m in reversed(hist) if m["role"] == "user"), "")
    ia_turnos = sum(1 for m in hist if m["role"] == "assistant")
    if _NO_LLAMAR.search(oido):
        return ("Por supuesto, queda registrado que no te volvamos a llamar y no usaremos tus datos. "
                "Perdona la molestia, que vaya bien. [FIN]")
    if _PERSONA.search(oido):
        return "Claro, apunto que te llame un asesor del equipo en cuanto pueda. Gracias por tu tiempo, hasta luego. [FIN]"
    if _ERES_IA.search(oido):
        return "Sí, soy un asistente automático. Si lo prefieres, te llama un asesor del equipo. ¿Seguimos un momento?"
    if ia_turnos <= 1 and _NO_PUEDE.search(oido):
        return "Sin problema, te llamamos en otro momento. Gracias y hasta luego. [FIN]"
    r = extraer_reglas(hist)
    ultima = next((_pregunta_de(m["content"]) for m in reversed(hist) if m["role"] == "assistant"), None)
    confirma = ""
    if ultima and r.get(ultima) is not None:
        v = r[ultima]
        confirma = {
            "finalidad": "Para invertir, apuntado. " if v == "inversion" else "Para vivir, apuntado. ",
            "presupuesto": f"Unos {_euros(v)}, anotado. " if isinstance(v, float) else "",
            "financiacion": "Con financiación, de acuerdo. " if v is True else "Con fondos propios, de acuerdo. ",
            "plazo": f"Comprar {PLAZO_HABLADO.get(v, v)}, entendido. ",
            "cita": "",
        }.get(ultima, "")
    elif ultima and oido and r.get(ultima) is None and ia_turnos > 1:
        # no se ha entendido: se repregunta una vez con otras palabras
        repetida = sum(1 for m in hist if m["role"] == "assistant" and _pregunta_de(m["content"]) == ultima)
        if repetida < 2:
            otra = {
                "finalidad": "Perdona, ¿sería para vivir tú o para invertir?",
                "presupuesto": "Perdona, ¿qué presupuesto más o menos tienes pensado, en euros?",
                "financiacion": "Perdona, ¿pedirías hipoteca o lo pagarías con tus ahorros?",
                "plazo": "¿Y para cuándo más o menos querrías comprar?",
                "cita": "¿Prefieres que el asesor te enseñe la vivienda en visita o por videollamada?",
            }[ultima]
            return otra
    for p in guion.ENCUESTA:
        if r.get(p.id) is None:
            return confirma + p.texto
    fin = ("visita" if r["cita"] == "visita" else "videollamada" if r["cita"] == "videollamada" else "llamada")
    resumen = (f"Resumo: {'para invertir' if r['finalidad'] == 'inversion' else 'para vivir'}, unos "
               f"{_euros(r['presupuesto'])}, {'con financiación' if r['financiacion'] else 'con fondos propios'} "
               f"y comprar {PLAZO_HABLADO.get(r['plazo'], r['plazo'])}.")
    return (f"{resumen} Un asesor te contactará para concretar la {fin}. Gracias por tu tiempo, hasta luego. [FIN]")


def _demo(system: str, mensajes: list[dict], max_tokens: int = 220) -> Iterator[str]:
    texto = _demo_respuesta(mensajes)
    for palabra in re.findall(r"\S+\s*", texto):
        time.sleep(0.015)           # imita el ritmo de un LLM en streaming
        yield palabra


# ----------------------------------------------------------------- selección

BACKENDS = {"anthropic": _anthropic, "openai": _openai, "demo": _demo}


def trozos(system: str, mensajes: list[dict], backend: str | None = None) -> Iterator[str]:
    return BACKENDS[backend or config.LLM](system, mensajes)


ESQUEMA = {
    "finalidad": "vivir | inversion | null",
    "presupuesto": "número en euros o null",
    "financiacion": "true si necesita financiación, false si va con fondos propios, null",
    "plazo": "este mes | 1-3 meses | 3-6 meses | más de 6 meses | sin fecha | null",
    "cita": "visita | videollamada | ninguna por ahora | null",
    "no_volver_a_llamar": "true si ha pedido no ser llamado otra vez, si no false",
    "resumen": "una frase para la ficha del contacto",
}


def extraer(historial: list[dict], backend: str | None = None) -> dict:
    """Respuestas de la encuesta en JSON. Con LLM real se le pide al modelo; si falla, o en
    demo, se usan las reglas."""
    reglas = extraer_reglas(historial)
    if (backend or config.LLM) == "demo":
        partes = []
        if reglas["finalidad"]:
            partes.append("para invertir" if reglas["finalidad"] == "inversion" else "para vivir")
        if reglas["presupuesto"]:
            partes.append(f"presupuesto {_euros(reglas['presupuesto'])}")
        if reglas["financiacion"] is not None:
            partes.append("con financiación" if reglas["financiacion"] else "con fondos propios")
        if reglas["plazo"]:
            partes.append(f"plazo {reglas['plazo']}")
        reglas["resumen"] = ("Busca vivienda " + ", ".join(partes) + ".") if partes else "Sin datos suficientes."
        if reglas["no_volver_a_llamar"]:
            reglas["resumen"] = "Pide no volver a ser llamado y que no se usen sus datos."
        return reglas
    texto = "\n".join(f"{'CLIENTE' if m['role'] == 'user' else 'IA'}: {m['content']}" for m in historial)
    system = ("Extraes datos de la transcripción de una llamada. Devuelves SOLO un objeto JSON con estas "
              "claves. No inventas: lo que no se haya dicho va a null.\n" + json.dumps(ESQUEMA, ensure_ascii=False))
    try:
        bruto = "".join(trozos(system, [{"role": "user", "content": texto}], backend))
        bruto = bruto[bruto.find("{"): bruto.rfind("}") + 1]
        return {**reglas, **{k: v for k, v in json.loads(bruto).items() if k in ESQUEMA}}
    except Exception:  # noqa: BLE001
        reglas["resumen"] = ""
        return reglas


def precio_de(datos: dict) -> float | None:
    v = importes(hablado_a_cifras(str(datos.get("precio") or "")))
    return v[0] if v else None
