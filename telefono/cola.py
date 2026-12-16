#!/usr/bin/env python3
"""Cola de llamadas salientes de la línea (SQLite).

Reglas, todas aprendidas en pruebas con una sola SIM:
  * una llamada a la vez, y nunca si Asterisk tiene otro canal abierto o hay una llamada
    pendiente de descolgar;
  * solo de lunes a viernes de 9 a 21 h (hora de España, la última empieza con 10 min de
    margen). Las RELLAMADAS (alguien llamó con la línea ocupada) van primero y también en
    fin de semana; si entretanto ya se habló con esa persona, no se llama;
  * si contesta un buzón (el puente cuelga) o nadie habla, cuenta como no contestada;
  * reintentos limitados (3 por defecto) con espera según el resultado: 2 h si no contesta o
    buzón, 30 min si comunica o falla, 20 min si es una rellamada;
  * APAGADA por partida doble: el servicio systemd viene desactivado y, aunque corra, no
    marca nada si no existe el fichero <ECO_VAR>/COLA_ACTIVA.

    python3 telefono/cola.py anadir 900000000 --nombre Marta --motivo "..."
    python3 telefono/cola.py listar
    python3 telefono/cola.py seco        # una vuelta: dice qué haría, sin marcar ni cambiar nada
    python3 telefono/cola.py una         # una vuelta de verdad aunque esté apagada (LLAMA)
    python3 telefono/cola.py servicio    # lo que corre systemd
"""
from __future__ import annotations

import argparse
import fcntl
import json
import sqlite3
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import GRABACIONES, PENDIENTES, VAR, canales_abiertos, es_movil, log, normaliza  # noqa: E402

BD = VAR / "cola.sqlite3"
INTERRUPTOR = VAR / "COLA_ACTIVA"
LOCK = VAR / "cola.lock"
MADRID = ZoneInfo("Europe/Madrid")
HORA_INICIO, HORA_FIN, MARGEN_FIN_MIN = 9, 21, 10
CICLO_S, PAUSA_ENTRE_S = 3, 20
ESPERA_S = {"no_contesta": 2 * 3600, "buzon": 2 * 3600, "ocupado": 30 * 60, "fallida": 30 * 60}
ESPERA_RELLAMADA_S = 20 * 60
HABLANDO_MAX_S = 30 * 60
EN_CURSO_HUERFANA_S = 40 * 60

ESQUEMA = """
create table if not exists cola (
  id integer primary key autoincrement,
  telefono text not null,
  nombre text,
  motivo text,
  origen text not null default 'manual',      -- manual | web | rellamada
  prioridad integer not null default 0,        -- rellamadas: 10
  estado text not null default 'pendiente',    -- pendiente | en_curso | hecha | fallida | cancelada
  intentos integer not null default 0,
  max_intentos integer not null default 3,
  programada_para text not null,
  ultimo_intento text,
  resultado text,
  error text,
  llamada_uuid text,
  llamo_at text,
  creada text not null
);
create index if not exists cola_pendientes on cola(estado, prioridad desc, programada_para);
"""


def ahora() -> datetime:
    return datetime.now(timezone.utc)


def iso(d: datetime) -> str:
    return d.isoformat(timespec="seconds")


def en_horario(t: datetime | None = None, findes: bool = False) -> bool:
    m = (t or ahora()).astimezone(MADRID)
    if m.weekday() >= 5 and not findes:
        return False
    minutos = m.hour * 60 + m.minute
    return HORA_INICIO * 60 <= minutos < HORA_FIN * 60 - MARGEN_FIN_MIN


def nombre_de_pila(n: str) -> str:
    """Solo el nombre de pila, sin etiquetas: «Marta (prueba)» no puede salir en el saludo."""
    import re
    n = re.sub(r"\(.*?\)|\[.*?\]", " ", n or "")
    n = re.sub(r"\b(TEST|PRUEBA|borrar|cliente|lead)\b", " ", n, flags=re.I)
    trozos = [t for t in n.split() if re.fullmatch(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ'-]+", t)]
    return trozos[0].capitalize() if trozos else ""


def conecta(ruta: Path = BD) -> sqlite3.Connection:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(ruta, isolation_level=None)
    c.row_factory = sqlite3.Row
    c.executescript(ESQUEMA)
    return c


def anadir(c: sqlite3.Connection, telefono: str, nombre: str = "", motivo: str = "",
           origen: str = "manual", cuando: datetime | None = None) -> int:
    num = normaliza(telefono)
    cur = c.execute(
        "insert into cola(telefono, nombre, motivo, origen, prioridad, programada_para, llamo_at, creada) "
        "values (?,?,?,?,?,?,?,?)",
        (num, nombre, motivo, origen, 10 if origen == "rellamada" else 0, iso(cuando or ahora()),
         iso(ahora()) if origen == "rellamada" else None, iso(ahora())))
    return cur.lastrowid


def siguiente(c: sqlite3.Connection, solo_rellamadas: bool = False, t: datetime | None = None):
    q = "select * from cola where estado='pendiente' and programada_para <= ?"
    if solo_rellamadas:
        q += " and origen='rellamada'"
    q += " order by prioridad desc, programada_para asc, id asc limit 1"
    return c.execute(q, (iso(t or ahora()),)).fetchone()


def resultado_real(uid: str, intentos: int = 12) -> str:
    """Contestada según Asterisk; según el puente puede ser un buzón o que nadie hablara."""
    for _ in range(intentos):
        js = sorted(GRABACIONES.glob(f"*-{uid[:8]}.json"))
        if js:
            try:
                ev = json.loads(js[-1].read_text()).get("eventos", [])
            except ValueError:
                time.sleep(5)
                continue
            if any(e.get("tipo") == "cuelga" and e.get("por") == "buzon" for e in ev):
                return "buzon"
            if not any(e.get("tipo") == "persona" and e.get("texto") for e in ev):
                return "no_contesta"
            return "contestada"
        time.sleep(5)
    return "contestada"


def decide(fila: sqlite3.Row, resultado: str, error: str | None) -> dict:
    """Qué hacer con la fila tras un intento (función pura: se prueba en tests)."""
    if resultado == "contestada":
        return {"estado": "hecha"}
    if int(fila["intentos"]) >= int(fila["max_intentos"]) or (error and "no válido" in error):
        return {"estado": "fallida"}
    espera = ESPERA_RELLAMADA_S if fila["origen"] == "rellamada" else ESPERA_S.get(resultado, 1800)
    return {"estado": "pendiente", "programada_para": iso(ahora() + timedelta(seconds=espera))}


class Cola:
    def __init__(self, c: sqlite3.Connection, seco: bool = False):
        self.c, self.seco = c, seco

    def actualiza(self, fid: int, **cambios) -> None:
        if self.seco:
            return
        sets = ", ".join(f"{k}=?" for k in cambios)
        self.c.execute(f"update cola set {sets} where id=?", (*cambios.values(), fid))

    def rescata_huerfanas(self) -> None:
        limite = iso(ahora() - timedelta(seconds=EN_CURSO_HUERFANA_S))
        for f in self.c.execute("select * from cola where estado='en_curso' and ultimo_intento < ?", (limite,)):
            final = f["intentos"] >= f["max_intentos"]
            log(f"cola: {f['id']} se quedó en curso; {'fallida' if final else 'vuelve a la cola'}")
            self.actualiza(f["id"], estado="fallida" if final else "pendiente", error="trabajador interrumpido")

    def ya_hablado(self, fila: sqlite3.Row) -> bool:
        """Rellamada: si desde que llamó ya se habló con él (otra llamada contestada), no se llama."""
        desde = fila["llamo_at"] or fila["creada"]
        return bool(self.c.execute(
            "select 1 from cola where telefono=? and resultado='contestada' and ultimo_intento > ? limit 1",
            (fila["telefono"], desde)).fetchone())

    @staticmethod
    def por_que_ocupada() -> str | None:
        if any(PENDIENTES.glob("*.json")):
            return "hay una llamada pendiente de descolgar"
        n = canales_abiertos()
        return f"Asterisk tiene {n} canal(es) abierto(s)" if n else None

    def espera_fin(self, uid: str) -> None:
        limite = time.time() + HABLANDO_MAX_S
        while time.time() < limite:
            time.sleep(5)
            if (PENDIENTES / f"{uid}.json").exists():
                continue
            try:
                if canales_abiertos() == 0:
                    return
            except (OSError, RuntimeError, ConnectionError):
                continue
        log(f"cola: {uid[:8]} sigue tras {HABLANDO_MAX_S} s; se da por terminada")

    def atiende(self, fila: sqlite3.Row) -> None:
        import llamar
        intento = int(fila["intentos"]) + 1
        self.actualiza(fila["id"], estado="en_curso", intentos=intento, ultimo_intento=iso(ahora()), error=None)
        log(f"cola: marca fila {fila['id']} intento {intento}/{fila['max_intentos']}")
        uid, resultado, error = None, "fallida", None
        try:
            uid, resultado = llamar.llamar(fila["telefono"], nombre_de_pila(fila["nombre"] or ""),
                                           fila["motivo"] if fila["origen"] == "manual" else "")
            self.actualiza(fila["id"], llamada_uuid=uid)
            if resultado == "contestada":
                self.espera_fin(uid)
                resultado = resultado_real(uid)
        except (ValueError, RuntimeError, OSError, ConnectionError) as e:
            error = str(e)[:500]
            log(f"cola: error al marcar: {error}")
        fila = self.c.execute("select * from cola where id=?", (fila["id"],)).fetchone()
        cambios = decide(fila, resultado, error)
        self.actualiza(fila["id"], **cambios, resultado=resultado, error=error)
        log(f"cola: fila {fila['id']} -> {resultado} ({cambios['estado']})")

    def vuelta(self, forzar: bool = False) -> bool:
        """True si ha marcado (para dejar la pausa entre llamadas)."""
        self.rescata_huerfanas()
        if not (INTERRUPTOR.exists() or forzar):
            if self.seco:
                log(f"cola: APAGADA (no existe {INTERRUPTOR.name}): no marca nada")
            return False
        if not en_horario(findes=True):
            if self.seco:
                log("cola: fuera de horario (9-21 h, España)")
            return False
        fila = siguiente(self.c, solo_rellamadas=not en_horario())
        if fila and fila["origen"] == "rellamada" and self.ya_hablado(fila):
            log(f"cola: rellamada {fila['id']}: ya se habló con él; no se llama")
            self.actualiza(fila["id"], estado="hecha", resultado="ya_hablado")
            return False
        if not fila:
            if self.seco:
                log("cola: nada pendiente para ahora")
            return False
        try:
            motivo = self.por_que_ocupada()
        except (OSError, RuntimeError) as e:
            if not self.seco:
                raise
            log(f"cola: sin acceso a Asterisk ({e}); con la línea libre marcaría la fila {fila['id']}")
            return False
        if motivo:
            if self.seco:
                log(f"cola: línea ocupada: {motivo}")
            return False
        if self.seco:
            log(f"cola: marcaría la fila {fila['id']} ({fila['origen']}, intento {fila['intentos'] + 1})")
            return False
        self.atiende(fila)
        return True


def servicio(c: sqlite3.Connection) -> None:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    cerrojo = LOCK.open("w")
    try:
        fcntl.flock(cerrojo, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("ya hay otra cola corriendo")
    log(f"cola: en marcha (solo marca si existe {INTERRUPTOR})")
    cola, espera = Cola(c), CICLO_S
    while True:
        try:
            marco = cola.vuelta()
            espera = CICLO_S
            time.sleep(PAUSA_ENTRE_S if marco else CICLO_S)
        except Exception as e:  # noqa: BLE001  el servicio no se cae por una vuelta mala
            log(f"cola: {e}; reintento en {espera} s")
            traceback.print_exc()
            time.sleep(espera)
            espera = min(espera * 2, 300)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="orden", required=True)
    a = sub.add_parser("anadir")
    a.add_argument("telefono")
    a.add_argument("--nombre", default="")
    a.add_argument("--motivo", default="")
    a.add_argument("--rellamada", action="store_true")
    sub.add_parser("listar")
    sub.add_parser("seco")
    sub.add_parser("una")
    sub.add_parser("servicio")
    args = ap.parse_args()
    c = conecta()
    if args.orden == "anadir":
        if not es_movil(args.telefono) and not args.rellamada:
            sys.exit("solo móviles españoles")
        print(anadir(c, args.telefono, args.nombre, args.motivo, "rellamada" if args.rellamada else "manual"))
    elif args.orden == "listar":
        for f in c.execute("select id, origen, estado, intentos, programada_para, resultado from cola "
                           "order by id desc limit 50"):
            print(dict(f))
    elif args.orden in ("seco", "una"):
        Cola(c, seco=args.orden == "seco").vuelta(forzar=args.orden == "una")
    else:
        servicio(c)


if __name__ == "__main__":
    main()
