#!/usr/bin/env python3
"""Estado del módem para la consola: cada ECO_ESTADO_S segundos pregunta a Asterisk
(AMI QuectelShowDevices, solo lectura) y escribe <ECO_DATOS>/linea.json.

    python3 telefono/estado_linea.py          # servicio
    python3 telefono/estado_linea.py --una    # una lectura y sale

El dispositivo devuelve, entre otros, State (Free / Ring / Dialing / Outgoing / Incoming...),
RSSI (cobertura), GSMRegistrationStatus y ProviderName. La consola solo enseña un resumen.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import AMI, LINEA, log  # noqa: E402
from eco import config  # noqa: E402

CADA_S = int(config.env("ECO_ESTADO_S", "10"))
SALIDA = config.DATOS / "linea.json"


def resume(dev: dict | None) -> dict:
    """Pasa la entrada del AMI a lo que enseña la consola (función pura, con test)."""
    if not dev:
        return {"estado": "sin_modem", "detalle": f"Asterisk no ve el dispositivo {LINEA}"}
    estado = dev.get("State", "?")
    libre = estado == "Free"
    partes = []
    if dev.get("RSSI"):
        partes.append(f"cobertura {dev['RSSI']}")
    if dev.get("GSMRegistrationStatus"):
        partes.append(dev["GSMRegistrationStatus"].lower())
    if dev.get("Voice"):
        partes.append(f"voz {dev['Voice'].lower()}")
    return {"estado": "libre" if libre else estado.lower(), "detalle": ", ".join(partes)}


def lee() -> dict:
    a = AMI()
    try:
        filas = a.lista({"Action": "QuectelShowDevices", "Device": LINEA}, "QuectelShowDevicesComplete")
    finally:
        a.cierra()
    dev = next((f for f in filas if f.get("Event") == "QuectelDeviceEntry" and f.get("Device") == LINEA), None)
    return resume(dev)


def escribe(d: dict) -> None:
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    tmp = SALIDA.with_suffix(".tmp")
    tmp.write_text(json.dumps({**d, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                              ensure_ascii=False))
    tmp.replace(SALIDA)


def main() -> None:
    while True:
        try:
            escribe(lee())
        except (OSError, RuntimeError, ConnectionError) as e:
            escribe({"estado": "error", "detalle": str(e)[:200]})
            log(f"estado: {e}")
        if "--una" in sys.argv:
            return
        time.sleep(CADA_S)


if __name__ == "__main__":
    main()
