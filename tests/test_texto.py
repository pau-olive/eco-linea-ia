from eco.texto import (cifras_no_permitidas, cortar_frase, es_alucinacion, filtra_frase, hablado_a_cifras,
                       importes, quitar_fin)


def test_hablado_a_cifras_e_importes():
    assert importes(hablado_a_cifras("unos ciento ochenta mil euros")) == [180000.0]
    assert importes("tengo 200.000") == [200000.0]
    assert importes("200 mil") == [200000.0]


def test_quitar_fin():
    assert quitar_fin("Hasta luego. [FIN]") == ("Hasta luego.", True)
    assert quitar_fin("Hola.")[1] is False


def test_cortar_frase_por_puntos():
    frase, resto = cortar_frase("Hola, soy Nora. ¿Tienes un minuto")
    assert frase == "Hola, soy Nora."
    assert resto.startswith("¿Tienes")


def test_cifra_inventada_se_detecta():
    assert cifras_no_permitidas("Tiene 120 metros", [85.0], "") == ["120 metros"]
    assert cifras_no_permitidas("Tiene 85 metros", [85.0], "") == []
    # lo que ha dicho la persona sí se puede repetir
    assert cifras_no_permitidas("Unos 180.000 euros", [], "unos ciento ochenta mil") == []


def test_filtro_tapa_direcciones_y_transferencias():
    tapado = []
    assert "dirección exacta" in filtra_frase("Está en la Calle Mayor 3", [], "", tapado)
    assert "No puedo pasarte" in filtra_frase("Te paso con un asesor ahora", [], "", tapado)
    assert filtra_frase("Un momento, lo busco.", [], "", tapado) == ""
    assert len(tapado) == 3


def test_alucinaciones_de_whisper():
    assert es_alucinacion("Subtítulos realizados por la comunidad de Amara.org")
    assert not es_alucinacion("Quiero comprar en dos meses")
