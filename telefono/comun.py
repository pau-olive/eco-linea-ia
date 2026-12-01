"""Piezas compartidas de la parte telefónica: rutas, AMI de Asterisk y números de teléfono."""
from __future__ import annotations

import os
import re
import socket
import sys
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from eco import config  # noqa: E402  (carga también el .env)

# Carpeta compartida entre Asterisk (dialplan), el puente y la cola. En producción suele
# ser /var/lib/eco; por defecto, dentro del repo.
VAR = Path(config.env("ECO_VAR", str(RAIZ / "datos" / "linea")))
PENDIENTES = VAR / "pendientes"          # <uuid>.json: quién llama, a quién y para qué
SMS = VAR / "sms"                        # entrantes.log / enviados.log / informes.log
GRABACIONES = Path(config.env("ECO_GRABACIONES", str(RAIZ / "datos" / "grabaciones")))

LINEA = config.env("ECO_LINEA", "eco")                       # dispositivo en quectel.conf
# Plantilla del canal de salida. Módem SIM7600 con chan_quectel: Quectel/<linea>/{num}.
# Pasarela SIP: PJSIP/{num}@pasarela.
TRONCAL = config.env("ECO_TRONCAL", "Quectel/eco/{num}")

AMI_HOST = config.env("ECO_AMI_HOST", "127.0.0.1")
AMI_PUERTO = int(config.env("ECO_AMI_PUERTO", "5038"))
AMI_USUARIO = config.env("ECO_AMI_USUARIO", "eco")
AMI_SECRETO = config.env("ECO_AMI_SECRETO", "")


def log(msg: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


def normaliza(num: str) -> str:
    """Número español a 9 cifras (lo que marca una SIM española)."""
    d = re.sub(r"\D", "", num or "")
    if d.startswith("0034"):
        d = d[4:]
    elif d.startswith("34") and len(d) == 11:
        d = d[2:]
    if not re.fullmatch(r"[6789]\d{8}", d):
        raise ValueError(f"teléfono no válido: {num!r}")
    return d


def es_movil(num: str | None) -> str | None:
    try:
        d = normaliza(num or "")
    except ValueError:
        return None
    return d if d[0] in "67" else None


class AMI:
    """Asterisk Manager Interface por TCP. Escuchar SOLO en 127.0.0.1 (ver asterisk/manager.conf)."""

    def __init__(self, timeout: float = 10):
        if not AMI_SECRETO:
            raise RuntimeError("falta ECO_AMI_SECRETO (ver .env.example)")
        self.s = socket.create_connection((AMI_HOST, AMI_PUERTO), timeout=timeout)
        self.f = self.s.makefile("rwb")
        self.f.readline()                               # «Asterisk Call Manager/...»
        r = self.manda({"Action": "Login", "Username": AMI_USUARIO, "Secret": AMI_SECRETO})
        if r.get("Response") != "Success":
            raise RuntimeError(f"AMI no deja entrar: {r.get('Message')}")

    def bloque(self) -> dict:
        d: dict = {}
        linea = ""
        while (linea := self.f.readline().decode(errors="replace")) not in ("\r\n", ""):
            k, _, v = linea.strip().partition(": ")
            d[k] = v
        if not d and not linea:
            raise ConnectionError("AMI cerrado")
        return d

    def manda(self, accion: dict) -> dict:
        self.f.write("".join(f"{k}: {v}\r\n" for k, v in accion.items()).encode() + b"\r\n")
        self.f.flush()
        while True:      # por medio llegan eventos sueltos (FullyBooted...): se saltan
            d = self.bloque()
            if "Response" in d:
                return d

    def espera(self, evento: str, action_id: str, timeout: float) -> dict | None:
        self.s.settimeout(timeout)
        try:
            while True:
                d = self.bloque()
                if d.get("Event") == evento and d.get("ActionID") == action_id:
                    return d
        except (socket.timeout, ConnectionError):
            return None

    def lista(self, accion: dict, evento_fin: str, timeout: float = 10) -> list[dict]:
        """Acciones que devuelven una lista de eventos (CoreShowChannels, QuectelShowDevices...)."""
        aid = accion.setdefault("ActionID", f"eco-{os.getpid()}")
        r = self.manda(accion)
        if r.get("Response") != "Success":
            raise RuntimeError(f"{accion['Action']}: {r.get('Message')}")
        self.s.settimeout(timeout)
        filas = []
        while True:
            d = self.bloque()
            if d.get("ActionID") != aid:
                continue
            if d.get("Event") == evento_fin:
                return filas
            filas.append(d)

    def cierra(self) -> None:
        try:
            self.manda({"Action": "Logoff"})
        except (OSError, ConnectionError):
            pass
        self.s.close()


def canales_abiertos() -> int:
    """Canales abiertos en Asterisk: 0 = nadie hablando ni marcando."""
    a = AMI()
    try:
        return len(a.lista({"Action": "CoreShowChannels"}, "CoreShowChannelsComplete"))
    finally:
        a.cierra()
