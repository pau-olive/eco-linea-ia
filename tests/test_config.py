import os

from eco import config


def test_env_quita_comentarios_y_comillas(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("A_ECO=demo            # demo | whisper\nB_ECO='va # dentro'\n# C_ECO=no\nD_ECO=Quectel/eco/{num}  # x\n")
    for k in ("A_ECO", "B_ECO", "C_ECO", "D_ECO"):
        monkeypatch.delenv(k, raising=False)
    config._carga_env(f)
    assert os.environ["A_ECO"] == "demo"
    assert os.environ["B_ECO"] == "va # dentro"
    assert "C_ECO" not in os.environ
    assert os.environ["D_ECO"] == "Quectel/eco/{num}"
