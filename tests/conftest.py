import os
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "telefono"))

# Todo en modo demo y con los datos en una carpeta temporal.
_tmp = tempfile.mkdtemp(prefix="eco-tests-")
for k, v in {"ECO_STT": "demo", "ECO_LLM": "demo", "ECO_TTS": "demo", "ECO_TOKEN": "demo",
             "ECO_DATOS": _tmp, "ECO_VAR": _tmp + "/linea", "ECO_GRABACIONES": _tmp + "/grab"}.items():
    os.environ[k] = v
