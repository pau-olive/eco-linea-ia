#!/usr/bin/env python3
"""Lanza una llamada saliente de la IA.

    python3 telefono/llamar.py 900000000 --nombre Marta [--motivo "..."]
    python3 telefono/llamar.py --falso        # prueba sin SIM: contesta un cliente grabado

Apunta en <ECO_VAR>/pendientes/<uuid>.json a quién se llama y para qué (lo lee puente.py
al descolgar) y pide a Asterisk por AMI que marque por la línea (ECO_TRONCAL). Al contestar,
el dialplan [eco-ia] manda el audio al puente y la IA saluda.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import AMI, LINEA, PENDIENTES, TRONCAL, VAR, normaliza  # noqa: E402

TIMBRE_S = 30                 # cuánto suena antes de darla por no contestada
# OriginateResponse -> Reason (códigos de Asterisk)
_MOTIVO = {"4": "contestada", "5": "ocupado", "3": "no_contesta", "1": "no_contesta"}


def llamar(telefono: str = "", nombre: str = "", motivo: str = "", datos: dict | None = None,
           falso: bool = False, esperar: bool = True) -> tuple[str, str]:
    """Marca y (si `esperar`) aguarda a saber si contesta. Devuelve (uuid, estado):
    contestada (la IA ya está hablando) · no_contesta · ocupado · fallida."""
    uid = str(uuid.uuid4())
    if falso:
        canal, num = "Local/s@eco-cliente-falso", ""
    else:
        num = normaliza(telefono)
        canal = TRONCAL.format(num=num)
    PENDIENTES.mkdir(parents=True, exist_ok=True)
    pend = PENDIENTES / f"{uid}.json"
    pend.write_text(json.dumps({"modo": "saliente", "telefono": num, "nombre": nombre,
                                "motivo": (motivo or "").strip()[:1000], "datos": datos or {}},
                               ensure_ascii=False))
    inicio = datetime.now(timezone.utc)
    a = AMI()
    try:
        r = a.manda({"Action": "Originate", "Channel": canal, "Context": "eco-ia", "Exten": "s",
                     "Priority": 1, "Async": "true", "Timeout": TIMBRE_S * 1000, "CallerID": LINEA,
                     "Variable": f"UUID_LLAMADA={uid}", "ActionID": uid})
        if r.get("Response") != "Success":
            pend.unlink(missing_ok=True)
            raise RuntimeError(f"Asterisk no acepta la llamada: {r.get('Message')}")
        if not esperar:
            return uid, "marcando"
        ev = a.espera("OriginateResponse", uid, TIMBRE_S + 15)
    finally:
        a.cierra()
    estado = _MOTIVO.get((ev or {}).get("Reason", ""), "fallida")
    if estado != "contestada":
        pend.unlink(missing_ok=True)
        apunta_sin_contestar(uid, num, estado, inicio)
    return uid, estado


def apunta_sin_contestar(uid: str, num: str, estado: str, inicio: datetime) -> None:
    """Las que no llegan a hablar también quedan registradas (las contestadas las guarda el servidor)."""
    f = VAR / "sin_contestar.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("a") as fh:
        fh.write(json.dumps({"uuid": uid, "telefono": num, "estado": estado,
                             "iniciada": inicio.isoformat()}) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("telefono", nargs="?", default="")
    ap.add_argument("--nombre", default="")
    ap.add_argument("--motivo", default="", help="para qué llama (instrucciones para la IA)")
    ap.add_argument("--falso", action="store_true", help="prueba sin SIM: contesta un cliente grabado")
    ap.add_argument("--no-esperar", action="store_true", help="no esperar a saber si contesta")
    a = ap.parse_args()
    if not a.falso and not a.telefono:
        ap.error("falta el teléfono (o --falso)")
    try:
        print(*llamar(a.telefono, a.nombre, a.motivo, falso=a.falso, esperar=not a.no_esperar))
    except (ValueError, RuntimeError, OSError) as e:
        sys.exit(f"error: {e}")
