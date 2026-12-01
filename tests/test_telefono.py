import sqlite3
from datetime import datetime, timezone

import pytest

import comun
import cola


def test_normaliza_numeros():
    assert comun.normaliza("+34 900 000 001") == "900000001"
    assert comun.normaliza("0034900000001") == "900000001"
    with pytest.raises(ValueError):
        comun.normaliza("12345")


def test_horario_madrid():
    lunes_10 = datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc)      # 10:00 en Madrid
    sabado_10 = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
    lunes_noche = datetime(2026, 11, 30, 20, 0, tzinfo=timezone.utc)  # 21:00 en Madrid
    assert cola.en_horario(lunes_10)
    assert not cola.en_horario(sabado_10)
    assert cola.en_horario(sabado_10, findes=True)
    assert not cola.en_horario(lunes_noche)


def test_nombre_de_pila():
    assert cola.nombre_de_pila("Marta (prueba)") == "Marta"
    assert cola.nombre_de_pila("TEST lead") == ""


def test_cola_y_decision(tmp_path):
    c = cola.conecta(tmp_path / "cola.sqlite3")
    cola.anadir(c, "900000001", "Marta")
    rid = cola.anadir(c, "900000002", "Jorge", origen="rellamada")
    fila = cola.siguiente(c)
    assert fila["id"] == rid                     # las rellamadas van primero
    assert cola.decide(fila, "contestada", None) == {"estado": "hecha"}
    assert cola.decide(fila, "no_contesta", None)["estado"] == "pendiente"
    agotada = dict(fila) | {"intentos": 3}
    assert cola.decide(agotada, "no_contesta", None) == {"estado": "fallida"}
