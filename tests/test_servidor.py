import json

from fastapi.testclient import TestClient

from eco.servidor import app

c = TestClient(app)


def eventos(r):
    return [json.loads(l) for l in r.text.splitlines() if l.strip()]


def test_token_obligatorio():
    assert c.get("/?t=malo").status_code == 403
    assert c.get("/?t=demo").status_code == 200
    assert c.get("/consola?t=demo").status_code == 200


def test_llamada_completa_en_demo():
    ev = eventos(c.post("/empezar", data={"t": "demo", "modo": "saliente", "nombre": "Marta"}))
    sid = ev[0]["sesion"]
    assert any(e["tipo"] == "frase" for e in ev)
    for dicho in ["Sí, dime", "Para vivir", "Doscientos mil", "Al contado", "Sin prisa", "Visita"]:
        ev = eventos(c.post("/turno", data={"t": "demo", "sesion": sid, "texto": dicho}))
        assert ev[-1]["tipo"] == "fin"
    assert ev[-1]["terminada"] is True
    est = c.get("/estado", params={"t": "demo", "sesion": sid}).json()
    assert est["respuestas"]["finalidad"] == "vivir"
    assert est["respuestas"]["presupuesto"] == 200000.0
    r = c.post("/colgar", data={"t": "demo", "sesion": sid}).json()
    assert r["ok"]
    hist = c.get("/llamadas", params={"t": "demo"}).json()
    assert any(l["sesion"] == sid and l["cualifica"] for l in hist["llamadas"])
    det = c.get("/llamada", params={"t": "demo", "sesion": sid}).json()
    assert det["destinos"] == ["comercial"]


def test_silencio_en_demo():
    ev = eventos(c.post("/empezar", data={"t": "demo"}))
    sid = ev[0]["sesion"]
    ev = eventos(c.post("/silencio", data={"t": "demo", "sesion": sid, "n": 2}))
    assert ev[-1]["terminada"] is True
