#!/usr/bin/env python3
"""Envía un SMS por la línea de la IA (módem SIM7600 + chan_quectel).

    python3 telefono/enviar_sms.py 900000000 "texto"

Usa el AMI (QuectelSendSMS) con un uuid como Payload: el dialplan ([eco-entrante] exten
report) apunta si salió bien. Con `quectel sms ...` desde la consola también sale, pero
Asterisk no guarda el texto. Cada SMS cuesta saldo: tope por hora en ECO_SMS_TOPE_HORA.
"""
from __future__ import annotations

import argparse
import base64
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import AMI, LINEA, SMS, normaliza  # noqa: E402
from eco import config  # noqa: E402

TOPE_HORA = int(config.env("ECO_SMS_TOPE_HORA", "20"))


def enviados_ultima_hora() -> int:
    f = SMS / "enviados.log"
    if not f.exists():
        return 0
    desde = time.time() - 3600
    return sum(1 for linea in f.read_text().splitlines()
               if linea.startswith("v1|") and int(linea.split("|")[1]) > desde)


def enviar(numero: str, texto: str, linea: str = LINEA, uid: str = "") -> str:
    num = normaliza(numero)
    if enviados_ultima_hora() >= TOPE_HORA:
        raise RuntimeError(f"tope de {TOPE_HORA} SMS por hora alcanzado")
    uid = str(uuid.UUID(uid)) if uid else str(uuid.uuid4())
    SMS.mkdir(parents=True, exist_ok=True)
    b64 = base64.b64encode(texto.encode()).decode()
    with (SMS / "enviados.log").open("a") as f:
        f.write(f"v1|{int(time.time())}|{uid}|{num}|{b64}\n")
    a = AMI()
    try:
        # el AMI desescapa con barras invertidas: se doblan para que lleguen tal cual
        msg = texto.replace("\\", "\\\\").replace("\r", "").replace("\n", "\\n")
        r = a.manda({"Action": "QuectelSendSMS", "Device": linea, "Number": num, "Message": msg,
                     "Validity": "1440", "Report": "no", "Payload": uid})
    finally:
        a.cierra()
    if r.get("Response") != "Success":
        raise RuntimeError(f"Asterisk no acepta el SMS: {r.get('Message')}")
    return uid


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("numero")
    ap.add_argument("texto")
    ap.add_argument("--linea", default=LINEA)
    a = ap.parse_args()
    try:
        print(enviar(a.numero, a.texto, a.linea))
    except (ValueError, RuntimeError, OSError) as e:
        sys.exit(f"error: {e}")
