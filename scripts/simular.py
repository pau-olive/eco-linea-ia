#!/usr/bin/env python3
"""Simula una llamada completa en texto, sin teléfono ni audio, por el mismo camino que una
llamada real (Sesion + turno en streaming + filtros + extracción + cualificación).

La persona que contesta puede ser:
  - un guion fijo (por defecto; funciona en modo demo sin claves), o
  - otro LLM con un perfil (--perfil, necesita ECO_LLM=anthropic u openai).

    python scripts/simular.py                    # guion «normal»
    python scripts/simular.py --guion corta      # pide que no le llamen más
    ECO_LLM=anthropic python scripts/simular.py --perfil normal
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("ECO_DATOS", str(Path(__file__).resolve().parent.parent / "datos" / "simulaciones"))

from eco import guion, llm  # noqa: E402
from eco.servidor import INMUEBLE_DEMO, Sesion, _turno  # noqa: E402

GUIONES = {
    "normal": ["Sí, dime", "Es para invertir", "Unos ciento ochenta mil euros", "Pediría hipoteca",
               "En dos meses más o menos", "Por videollamada mejor"],
    "contado": ["Vale, cuéntame", "Para vivir con mi familia", "Doscientos mil", "Al contado, tengo ahorros",
                "Sin prisa, la verdad", "Visita, prefiero verla"],
    "corta": ["¿Quién es? ¿Eres una máquina?", "No me vuelvas a llamar, borra mis datos"],
}

PERFILES = {
    "normal": ("Eres Marta, 41 años. Pediste información de un piso por la web. Tienes 60.000 euros "
               "ahorrados y quieres hipoteca para el resto. Te gustaría comprar en unos dos meses y "
               "prefieres videollamada. Contestas corto, como por teléfono."),
    "corta": "Estás molesta por la llamada. A la segunda frase pides que no te vuelvan a llamar.",
}


def turno(ses: Sesion, oido: str | None, saludo: str | None = None) -> str:
    frases = []
    for linea in _turno(ses, oido, time.perf_counter(), saludo=saludo):
        ev = json.loads(linea)
        if ev["tipo"] == "frase":
            frases.append(ev["texto"])
    return " ".join(frases)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--guion", default="normal", choices=sorted(GUIONES))
    ap.add_argument("--perfil", choices=sorted(PERFILES), help="la persona la hace otro LLM")
    a = ap.parse_args()

    ses = Sesion("saliente", "simulacion", "", "Marta", "", dict(INMUEBLE_DEMO))
    dicho = turno(ses, None, saludo=guion.saludo("saliente", "Marta"))
    print(f"[{guion.AGENTE.nombre}] {dicho}")
    respuestas = iter(GUIONES[a.guion])
    for _ in range(14):
        if ses.terminada:
            break
        if a.perfil:
            hist = [{"role": "user" if m["role"] == "assistant" else "assistant", "content": m["content"]}
                    for m in ses.historial if not m["content"].startswith("(")]
            sistema = PERFILES[a.perfil] + "\nEstás al teléfono. Respondes en una o dos frases cortas."
            oido = "".join(llm.trozos(sistema, hist or [{"role": "user", "content": dicho}])).strip()
        else:
            oido = next(respuestas, None)
            if oido is None:
                break
        print(f"[Persona] {oido}")
        dicho = turno(ses, oido)
        print(f"[{guion.AGENTE.nombre}] {dicho}")

    ses.respuestas = llm.extraer(ses.historial)
    ok, motivo = guion.cualifica(ses.respuestas, llm.precio_de(ses.datos))
    print("\n--- respuestas extraídas ---")
    print(json.dumps(ses.respuestas, ensure_ascii=False, indent=1))
    print(f"\ncualifica: {ok} ({motivo}) -> {guion.destinos(ses.respuestas) if ok else []}")
    print(f"guardada en {ses.guardar()}")


if __name__ == "__main__":
    main()
