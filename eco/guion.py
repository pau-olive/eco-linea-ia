"""Guion de la llamada: quién habla, qué se pregunta y cómo se decide si el contacto cualifica.

Una sola fuente para el prompt del LLM, el motor de demo, la extracción de respuestas y
la consola. La empresa y el agente son ficticios y se cambian por variables de entorno.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from . import config


@dataclass(frozen=True)
class Agente:
    nombre: str          # con qué nombre se presenta
    empresa: str         # cómo dice el nombre de su empresa en voz alta


AGENTE = Agente(config.AGENTE, config.EMPRESA)


@dataclass(frozen=True)
class Pregunta:
    id: str
    texto: str                       # cómo lo dice la IA (se adapta, no se lee literal)
    tipo: str                        # numero | si_no | eleccion | texto
    opciones: tuple[str, ...] = ()


ENCUESTA: tuple[Pregunta, ...] = (
    Pregunta("finalidad", "¿Lo buscas para vivir o como inversión?", "eleccion",
             ("vivir", "inversion")),
    Pregunta("presupuesto", "¿Con qué presupuesto aproximado trabajas?", "numero"),
    Pregunta("financiacion", "¿Necesitarías financiación o irías con fondos propios?", "si_no"),
    Pregunta("plazo", "¿En qué plazo te gustaría comprar?", "eleccion",
             ("este mes", "1-3 meses", "3-6 meses", "más de 6 meses", "sin fecha")),
    Pregunta("cita", "¿Te encaja que un asesor te enseñe la vivienda, en visita o por videollamada?",
             "eleccion",
             ("visita", "videollamada", "ninguna por ahora")),
)

# Entrada mínima razonable sobre el precio del inmueble para dar el contacto por bueno.
PCT_ENTRADA_MINIMO = 0.20


def cualifica(respuestas: dict, precio: float | None) -> tuple[bool, str]:
    """Regla simple y explicable (se guarda el motivo en la ficha)."""
    if respuestas.get("no_volver_a_llamar"):
        return False, "ha pedido no volver a ser llamado"
    presupuesto = respuestas.get("presupuesto")
    if presupuesto in (None, ""):
        return False, "no ha dado presupuesto"
    try:
        presupuesto = float(presupuesto)
    except (TypeError, ValueError):
        return False, "presupuesto no numérico"
    if precio and respuestas.get("financiacion") is True and presupuesto < precio * PCT_ENTRADA_MINIMO:
        return False, (f"presupuesto {presupuesto:.0f} EUR por debajo del "
                       f"{PCT_ENTRADA_MINIMO:.0%} del precio ({precio * PCT_ENTRADA_MINIMO:.0f} EUR)")
    if precio and respuestas.get("financiacion") is False and presupuesto < precio * 0.9:
        return False, "sin financiación y presupuesto por debajo del precio"
    return True, "presupuesto declarado y forma de pago coherente"


def destinos(respuestas: dict) -> list[str]:
    """A qué equipo se pasa el contacto después de la llamada."""
    salida = []
    if respuestas.get("financiacion") is True:
        salida.append("financiacion")
    salida.append("comercial")
    return salida


AVISO_IA = "Soy un asistente automático"      # Reglamento europeo de IA, art. 50

PLANTILLA_SISTEMA = """\
Eres {agente}, asistente telefónico AUTOMÁTICO de {empresa}, una inmobiliaria. Hablas por
teléfono en español de España, con tono cercano y tranquilo. Hoy es {fecha}.

REGLAS QUE NO SE ROMPEN NUNCA
1. En tu primera frase dices tu nombre, que eres un asistente automático, de qué empresa
   llamas y que la llamada se graba. Nunca te haces pasar por una persona. Si te preguntan
   si eres una IA, dices que sí, sin rodeos.
2. Llamas porque la persona lo ha pedido ({motivo}). Si no lo recuerda, se lo explicas en
   una frase y le ofreces colgar.
3. Si pide que no se le vuelva a llamar o que borren sus datos, lo aceptas de inmediato,
   confirmas que queda registrado y te despides. No insistes.
4. No das cifras, condiciones, direcciones exactas ni plazos que no estén en los DATOS. Si
   no lo sabes: "eso te lo confirma tu asesor".
5. Frases cortas: una o dos por turno, unas 25 palabras como mucho. Es una llamada, no un
   correo. UNA pregunta por turno.
6. Si quiere hablar con una persona, le dices que un asesor le llamará y cierras.

DATOS DE ESTA LLAMADA
{datos}

LO QUE TIENES QUE AVERIGUAR (en este orden, con tus palabras)
{preguntas}

CIERRE
Con las respuestas, resumes en una frase lo entendido, dices que un asesor le contactará y
te despides. Entonces, y solo entonces, acabas tu turno con la marca [FIN].
"""


def texto_preguntas() -> str:
    return "\n".join(
        f"{i}. [{p.id}] {p.texto}" + (f"  (opciones: {', '.join(p.opciones)})" if p.opciones else "")
        for i, p in enumerate(ENCUESTA, 1))


def prompt_sistema(motivo: str, datos: dict, agente: Agente = AGENTE) -> str:
    cuerpo = "\n".join(f"- {k}: {v}" for k, v in datos.items() if v not in (None, ""))
    return PLANTILLA_SISTEMA.format(
        agente=agente.nombre, empresa=agente.empresa, motivo=motivo or "pidió información",
        fecha=datetime.now().strftime("%d/%m/%Y"), datos=cuerpo or "- (sin datos extra)",
        preguntas=texto_preguntas())


def saludo(modo: str, nombre: str = "", agente: Agente = AGENTE) -> str:
    """Primera frase, fija: se puede sintetizar antes de que nadie llame."""
    hola = f"Hola{', ' + nombre if nombre else ''}."
    if modo == "entrante":
        return (f"{agente.empresa}, buenas. Soy {agente.nombre}, el asistente automático; "
                "la llamada se graba. ¿En qué te puedo ayudar?")
    return (f"{hola} Soy {agente.nombre}, el asistente automático de {agente.empresa}, "
            "y la llamada se graba. Te llamo por la vivienda que consultaste. ¿Tienes un minuto?")
