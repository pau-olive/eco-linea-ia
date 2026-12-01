"""Tratamiento del texto entre el LLM y la voz.

Todo lo de aquí salió de llamadas de prueba: cada filtro corrige un fallo que se oyó.
  - cortar_frase: el audio se genera frase a frase mientras el LLM sigue escribiendo.
  - quitar_fin: la marca de cierre [FIN] no se puede decir en voz alta.
  - filtros: lo que el LLM no debe decir nunca por teléfono (direcciones, cifras que no
    están en la ficha, promesas que el sistema no puede cumplir, transferencias).
  - muletillas: un «Vale.» pregenerado que tapa la espera del LLM.
"""
from __future__ import annotations

import random
import re
import unicodedata

# ----------------------------------------------------------------- fin de llamada

# El LLM escribe unas veces "[FIN]" y otras "FIN" a secas. En mayúsculas a propósito,
# para no comerse un "fin" normal de una frase.
_MARCA_FIN = re.compile(r"\[?\bFIN\b\]?")


def quitar_fin(texto: str) -> tuple[str, bool]:
    limpio = _MARCA_FIN.sub("", texto)
    return re.sub(r"\s{2,}", " ", limpio).strip(), limpio != texto


DESPEDIDA = re.compile(r"\b(?:gracias por (?:llamar|tu llamada|su llamada|tu tiempo)|hasta luego|"
                       r"que tengas? (?:un )?buen|adi[óo]s|hasta pronto)\b", re.I)

# ----------------------------------------------------------------- corte en frases

_FIN_FRASE = re.compile(r"[.!?…]+[\"'»)\]]*(\s+)")
# El PRIMER trozo de cada turno se corta en la primera pausa (coma incluida): sintetizar
# "Bien, te cuento" cuesta mucho menos que la frase entera, y es el silencio que más se
# nota. Mínimo 12 caracteres: con menos, algunos TTS cambian de timbre.
_CORTE_PRIMERO = re.compile(r"^(.{12,}?[.!?…,;:])(\s+)(.*)$", re.S)
# Trozos largos sin punto: se corta en la última coma para que la síntesis del siguiente
# no tarde más que lo que dura el anterior sonando (si no, queda un hueco a media frase).
_CORTE_LARGO = re.compile(r"^(.{30,90}[,;:])(\s+)(.*)$", re.S)


def cortar_frase(pendiente: str, primera: bool = False,
                 partir_largas: bool = True) -> tuple[str | None, str]:
    """Devuelve (frase lista para sintetizar o None, lo que queda pendiente)."""
    if primera:
        m = _CORTE_PRIMERO.match(pendiente)
        if m:
            return m.group(1).strip(), m.group(3)
    # primer final de frase que deje al menos 12 caracteres («Entendido.» solo se junta con
    # la siguiente frase en vez de quedarse esperando)
    m = next((x for x in _FIN_FRASE.finditer(pendiente) if len(pendiente[:x.start(1)].strip()) >= 12), None)
    if m:
        frase, resto = pendiente[:m.start(1)].strip(), pendiente[m.end(1):]
        if partir_largas and len(frase) > 100:
            m2 = _CORTE_LARGO.match(frase + " ")
            if m2 and len(m2.group(3).strip()) >= 12:
                return m2.group(1).strip(), m2.group(3).strip() + " " + resto
        return frase, resto
    if partir_largas and len(pendiente) > 70:
        m2 = _CORTE_LARGO.match(pendiente)
        if m2:
            return m2.group(1).strip(), m2.group(3)
    return None, pendiente


def texto_para_voz(texto: str) -> str:
    """Lo que se lee en voz alta no lleva signos de escritura: la raya, los dos puntos o
    los paréntesis hacen que la voz entone raro."""
    t = re.sub(r"\s*[—–]\s*", ", ", texto)
    t = re.sub(r"[()«»\"]", "", t)
    t = re.sub(r":\s*", ", ", t)
    t = re.sub(r"\s*;\s*", ", ", t)
    return re.sub(r"\s{2,}", " ", t).strip(" ,")

# ----------------------------------------------------------------- cifras habladas

_U = {"cero": 0, "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
      "seis": 6, "siete": 7, "ocho": 8, "nueve": 9}
_D = {"diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15, "dieciseis": 16,
      "diecisiete": 17, "dieciocho": 18, "diecinueve": 19, "veinte": 20, "veintiun": 21, "veintiuno": 21,
      "veintiuna": 21, "veintidos": 22, "veintitres": 23, "veinticuatro": 24, "veinticinco": 25,
      "veintiseis": 26, "veintisiete": 27, "veintiocho": 28, "veintinueve": 29, "treinta": 30,
      "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90}
_C = {"cien": 100, "ciento": 100, "doscientos": 200, "doscientas": 200, "trescientos": 300,
      "trescientas": 300, "cuatrocientos": 400, "cuatrocientas": 400, "quinientos": 500,
      "quinientas": 500, "seiscientos": 600, "seiscientas": 600, "setecientos": 700,
      "setecientas": 700, "ochocientos": 800, "ochocientas": 800, "novecientos": 900,
      "novecientas": 900}


def normaliza(s: str) -> str:
    s = unicodedata.normalize("NFD", (s or "").lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def hablado_a_cifras(texto: str) -> str:
    """Whisper escribe lo dictado en palabras. «ciento cincuenta mil» -> 150000,
    «cinco seis dos» -> 562 (cifras dictadas una a una se juntan)."""
    fichas = re.findall(r"\w+|[^\w\s]|\s+", texto or "")
    out, num, mag = [], None, 9
    pendiente_y: list[str] = []

    def suelta():
        nonlocal num, mag
        if num is not None:
            out.append(("N", num))
        num, mag = None, 9

    for tok in fichas:
        k = normaliza(tok)
        val = m = None
        if k in _U:
            val, m = _U[k], 1
        elif k in _D:
            val, m = _D[k], 2
        elif k in _C:
            val, m = _C[k], 3
        if val is not None:
            if num is not None and m >= mag:
                suelta()
            pendiente_y = []
            num = (num or 0) + val
            mag = m
            continue
        if k == "mil" and num is not None:
            num *= 1000
            mag = 4
            pendiente_y = []
            continue
        if k == "y" and num is not None and mag == 2:
            pendiente_y.append(tok)
            continue
        if tok.isspace() and num is not None:
            pendiente_y.append(tok)
            continue
        suelta()
        out.extend(("T", x) for x in pendiente_y)
        pendiente_y = []
        out.append(("T", tok))
    suelta()
    res = []
    for i, (tipo, v) in enumerate(out):
        if tipo == "T" and v.isspace() and i and out[i - 1][0] == "N" \
                and i + 1 < len(out) and out[i + 1][0] == "N":
            continue
        res.append(str(v))
    return "".join(res)


_MIL = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mil|k)\b", re.I)
_CIFRA = re.compile(r"\b(\d{1,3}(?:\.\d{3})+|\d{5,7})\b")


def importes(texto: str) -> list[float]:
    """Importes en euros que aparecen en un texto (ya hablado o escrito)."""
    t = hablado_a_cifras(texto)
    out = [float(m.group(1).replace(",", ".")) * 1000 for m in _MIL.finditer(t)]
    for m in _CIFRA.finditer(t):
        v = float(m.group(1).replace(".", ""))
        if 10_000 <= v <= 5_000_000:
            out.append(v)
    return out


_UNIDAD = re.compile(r"(\d[\d.]*)\s*(metros|m2|m²|habitaci|dormitori|baños|banos|euros|€|mil)", re.I)


def cifras_no_permitidas(frase: str, conocidas: list[float], dichas_por_persona: str) -> list[str]:
    """Cifras de metros, habitaciones, baños o euros que la IA dice y que no están en la
    ficha ni las ha dicho la persona. Si hay alguna, la IA se las está inventando."""
    permitidas = {int(round(float(x))) for x in conocidas if x}
    for m in re.finditer(r"\d[\d.]*", hablado_a_cifras(dichas_por_persona)):
        try:
            v = int(m.group(0).replace(".", ""))
        except ValueError:
            continue
        permitidas.add(v)
        if 20 <= v <= 3000:
            permitidas.add(v * 1000)        # «unos ciento sesenta» = 160.000
    malas = []
    for m in _UNIDAD.finditer(hablado_a_cifras(frase)):
        try:
            v = int(m.group(1).replace(".", ""))
        except ValueError:
            continue
        if m.group(2).lower() == "mil":
            v *= 1000
        if v in permitidas or any(abs(v - p) <= max(1, p * 0.02) for p in permitidas if p > 1000):
            continue
        malas.append(m.group(0))
    return malas

# ----------------------------------------------------------------- frases prohibidas

# Señas exactas: calle + nombre, número, piso, código postal, coordenadas...
_SENAS = re.compile(
    r"\b(?i:calle|c/|avenida|avda|plaza|paseo|camino|carretera|ctra|ronda|traves[ií]a|rambla|"
    r"urbanizaci[oó]n|pol[ií]gono)\.?\s+(?:(?i:de|del|de la|la|el|los|las)\s+)?[A-ZÁÉÍÓÚÑ]"
    r"|\b(?i:n[uú]mero|portal|escalera|bloque|puerta|piso|planta)\s+(?:\d|(?i:uno|dos|tres|cuatro|"
    r"cinco|seis|siete|ocho|nueve|diez)\b)"
    r"|\b\d{1,3}\s*[ºª]\s*[A-Z0-9]?\b|(?i:c[oó]digo postal)|\b(?i:coordenadas|referencia catastral)\b")
FRASE_DIRECCION = "La dirección exacta te la facilita tu asesor."

# «Le paso con un asesor»: no puede pasar llamadas.
_TRANSFIERE = re.compile(
    r"\b(?:te |le )?(?:paso|pongo|transfiero|comunico|conecto)(?: la llamada)?\s+con\s+"
    r"(?:un|una|el|la|nuestro|nuestra)?\s*(?:asesor|asesora|agente|persona|compa[ñn]er|equipo)"
    r"|\bno cuelgues?\b|\bespera un momento\b", re.I)
FRASE_SIN_TRANSFERIR = "No puedo pasarte la llamada, pero un asesor te llamará en la franja que elijas."

# «Un momento, lo busco»: la búsqueda ya está hecha, no hay nada que esperar.
_BUSCO = re.compile(r"\b(?:un momento|un segundo|d[ée]jame (?:que )?(?:lo )?(?:busc|comprueb|mir|consult)|"
                    r"voy a (?:buscar|comprobar|consultar)|estoy (?:buscando|comprobando))", re.I)

# Promesas de plazo que nadie ha comprometido.
_PROMESA = re.compile(r"((?:llamar[áa]n?|llame|contactar[áa]n?)(?: contigo| con usted)?\s+)"
                      r"(?:en breve|enseguida|hoy mismo|en (?:las )?próximas? (?:\w+ )?horas)\b", re.I)


def filtra_frase(frase: str, conocidas: list[float], dichas_por_persona: str,
                 tapado: list[str]) -> str:
    """Último freno antes de sintetizar. Devuelve la frase (cambiada o vacía si no se dice).
    Lo que se cambia queda en `tapado` para revisar después la llamada."""
    if not frase:
        return frase
    if _SENAS.search(frase) and not re.search(r"direcci[oó]n exacta", frase, re.I):
        tapado.append(f"direccion:{frase[:80]}")
        return FRASE_DIRECCION
    if _TRANSFIERE.search(frase):
        tapado.append(f"transferencia:{frase[:80]}")
        return FRASE_SIN_TRANSFERIR
    if _BUSCO.search(frase) and not frase.rstrip().endswith("?"):
        tapado.append(f"busqueda_fingida:{frase[:80]}")
        return ""
    malas = cifras_no_permitidas(frase, conocidas, dichas_por_persona)
    if malas:
        tapado += [f"cifra_inventada:{x}" for x in malas]
        return "" if all(re.search(r"euros|€|mil", x, re.I) for x in malas) \
            else "Ese dato concreto te lo confirma tu asesor."
    nueva = _PROMESA.sub(lambda m: m.group(1) + "en el horario que prefieras", frase)
    if nueva != frase:
        tapado.append(f"promesa_plazo:{frase[:80]}")
    return nueva

# ----------------------------------------------------------------- muletillas

MULETILLAS = ["Ajá.", "Vale.", "Entiendo.", "Muy bien.", "Claro.", "Buena pregunta."]
_NEGATIVO = re.compile(r"\b(no me interesa|no quiero|caro|no me f[ií]o|enfadad|harto|molest|no s[ée])\b", re.I)
_PREGUNTA = re.compile(r"^\s*(?:y\s+)?(?:qu[ée]|c[óo]mo|cu[áa]nto|cu[áa]ndo|d[óo]nde|por qu[ée]|qui[ée]n|cu[áa]l)\b",
                       re.I)
QUITA_MULETILLA = re.compile(r"^\s*(?:(?:perfecto|excelente|estupendo|genial|entendido|entiendo|vale|claro|"
                             r"muy bien|bien|ajá|aja|de acuerdo|buena pregunta)\b\s*[.,!¡]*\s*)+", re.I)


def muletilla(oido: str, anterior: str = "", azar: random.Random | None = None) -> str:
    """La reacción inmediata a lo que ha dicho la persona, sin repetir la anterior."""
    r = azar or random
    t = (oido or "").strip()
    if not t:
        return ""
    for _ in range(6):
        if _NEGATIVO.search(t):
            m = r.choice(["Entiendo.", "Claro."])
        elif _PREGUNTA.search(t) and "?" in t and len(t.split()) >= 3:
            m = r.choice(["Claro.", "Buena pregunta."])
        elif "?" in t or _PREGUNTA.search(t):
            m = "Claro."
        elif len(t.split()) <= 3:
            m = r.choice(["Vale.", "Muy bien.", "Ajá."])
        else:
            m = r.choice(["Ajá.", "Vale.", "Entiendo.", "Muy bien."])
        if m != anterior:
            return m
    return m

# ----------------------------------------------------------------- STT

_ALUCINACION = re.compile(
    r"(www\.|\.com\b|subt[ií]tul|suscr[ií]bete|gracias por ver|amara\.org|traducido por|"
    r"nos vemos en el pr[oó]ximo|dale like|s[ií]guenos en|activa la campanita)", re.I)
_SOLO_GRACIAS = re.compile(
    r"^\W*(?:muchas\s+)?gracias(?:\s+por\s+(?:su|tu)\s+(?:atenci[oó]n|tiempo))?"
    r"(?:\s+por\s+(?:ver|escuchar))?\W*$", re.I)


def es_alucinacion(texto: str) -> bool:
    """Frases que Whisper se inventa con ruido de fondo (créditos de vídeos de YouTube)."""
    t = (texto or "").strip()
    return bool(t) and (bool(_ALUCINACION.search(t)) or bool(_SOLO_GRACIAS.match(t)))


def sin_bucles(texto: str) -> str:
    """Con un trozo corto Whisper puede entrar en bucle («No, no, no...» 80 veces). Una
    unidad de 1-3 palabras repetida más de 4 veces se deja en 2; si el bucle era casi todo
    el texto, no se ha entendido nada y se devuelve vacío."""
    palabras = texto.split()
    if len(palabras) < 8:
        return texto
    norm = [re.sub(r"[^\wáéíóúüñ]", "", w.lower()) for w in palabras]
    for n in (1, 2, 3):
        i, out, quitadas = 0, [], 0
        while i < len(palabras):
            unidad = norm[i:i + n]
            k = 1
            while norm[i + k * n:i + (k + 1) * n] == unidad and len(unidad) == n:
                k += 1
            if k > 4:
                out += palabras[i:i + 2 * n]
                quitadas += (k - 2) * n
                i += k * n
            else:
                out.append(palabras[i])
                i += 1
        if quitadas:
            if quitadas > 0.6 * len(palabras):
                return ""
            palabras = out
            norm = [re.sub(r"[^\wáéíóúüñ]", "", w.lower()) for w in palabras]
    return " ".join(palabras)
