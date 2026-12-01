from eco import guion, llm


def test_saludo_dice_que_es_automatico_y_que_se_graba():
    s = guion.saludo("saliente", "Marta")
    assert "asistente automático" in s and "se graba" in s and "Marta" in s
    assert "asistente automático" in guion.saludo("entrante")


def test_prompt_lleva_reglas_y_datos():
    p = guion.prompt_sistema("pidió información", {"precio": "185.000 euros"})
    assert "AUTOMÁTICO" in p and "185.000 euros" in p and "[presupuesto]" in p


def test_cualifica():
    assert guion.cualifica({"no_volver_a_llamar": True}, 100000)[0] is False
    assert guion.cualifica({"presupuesto": None}, 100000)[0] is False
    assert guion.cualifica({"presupuesto": 10000, "financiacion": True}, 185000)[0] is False
    assert guion.cualifica({"presupuesto": 60000, "financiacion": True}, 185000)[0] is True
    assert guion.cualifica({"presupuesto": 100000, "financiacion": False}, 185000)[0] is False


def test_destinos():
    assert guion.destinos({"financiacion": True}) == ["financiacion", "comercial"]
    assert guion.destinos({"financiacion": False}) == ["comercial"]


def test_interpreta_respuestas():
    assert llm.interpreta("finalidad", "es para invertir") == "inversion"
    assert llm.interpreta("presupuesto", "unos doscientos mil euros") == 200000.0
    assert llm.interpreta("financiacion", "pediría hipoteca") is True
    assert llm.interpreta("financiacion", "al contado") is False
    assert llm.interpreta("plazo", "en dos meses") == "1-3 meses"
    assert llm.interpreta("cita", "por videollamada") == "videollamada"


def test_demo_pide_baja_y_cierra():
    r = llm._demo_respuesta([{"role": "assistant", "content": "¿Tienes un minuto?"},
                             {"role": "user", "content": "No me vuelvas a llamar"}])
    assert r.endswith("[FIN]")
