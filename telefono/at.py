#!/usr/bin/env python3
"""Manda comandos AT a un puerto serie del módem y enseña la respuesta. Para diagnosticar
el SIM7600 antes de dárselo a Asterisk (con Asterisk parado o en otro puerto ttyUSB).

    python3 telefono/at.py /dev/ttyUSB2 ATI AT+CPIN? AT+CSQ AT+COPS? AT+CREG?

Útiles: ATI (modelo), AT+CPIN? (SIM lista / pide PIN), AT+CSQ (cobertura, 10-31 bien),
AT+COPS? (operadora registrada), AT+CPCMREG? (audio por USB del SIM7600).
"""
import os
import select
import sys
import termios
import time


def at(dev: str, cmd: str, espera: float = 1.5) -> str:
    fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        a = termios.tcgetattr(fd)
        a[0] = a[1] = a[3] = 0
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        a[4] = a[5] = termios.B115200
        termios.tcsetattr(fd, termios.TCSANOW, a)
        termios.tcflush(fd, termios.TCIOFLUSH)
        os.write(fd, (cmd + "\r").encode())
        out, t = b"", time.time()
        while time.time() - t < espera:
            r, _, _ = select.select([fd], [], [], 0.2)
            if r:
                try:
                    out += os.read(fd, 4096)
                except BlockingIOError:
                    pass
        return out.decode(errors="replace").replace("\r", "").strip()
    finally:
        os.close(fd)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    dev = sys.argv[1]
    for c in sys.argv[2:]:
        print(f"[{dev}] {c} -> {at(dev, c)!r}")
