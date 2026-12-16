<p align="center"><img src="docs/cover.png" alt="Eco" width="100%"></p>

# Eco

Asistente telefónico con IA que llama (o contesta) por una línea móvil real, conversa en español con voz, hace una encuesta corta de cualificación y guarda el resultado. Pensado para equipos comerciales que quieren devolver en minutos la llamada a quien pide información.

![Licencia MIT](https://img.shields.io/badge/licencia-MIT-38bdf8)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![Estado: prototipo](https://img.shields.io/badge/estado-prototipo-f59e0b)
![Tests](https://img.shields.io/badge/tests-pytest-4ade80)

Desarrollado para una empresa del sector inmobiliario (anonimizada). La empresa, el agente ("Nora, de Inmobiliaria Ejemplo") y todos los datos de este repositorio son ficticios.

## Qué hace

- **Llamadas salientes y entrantes por una SIM de verdad**: un módem SIM7600 por USB, Asterisk con `chan_quectel` y un puente AudioSocket que lleva el audio de la línea (8 kHz) al "cerebro". También admite una pasarela GSM-SIP en lugar del módem.
- **Conversación en streaming**: transcripción con faster-whisper, LLM en streaming (Anthropic, cualquier servidor compatible con OpenAI o un motor de reglas de demo) y síntesis frase a frase (Piper, voces de catálogo de Edge, espeak-ng). La primera frase suena mientras el LLM sigue escribiendo.
- **Interrupciones (barge-in) y silencios**: si la persona habla encima, la IA se calla y el historial guarda solo lo que llegó a oír; si nadie contesta, repregunta y luego se despide.
- **Encuesta y cualificación explicable**: cinco preguntas (finalidad, presupuesto, financiación, plazo, cita), extracción de respuestas y una regla simple que deja escrito el motivo. Si la persona pide que no la llamen más, se registra y no se insiste.
- **Cola de llamadas con reglas aprendidas en pruebas**: una llamada a la vez por SIM, horario laboral, rellamadas primero, reintentos limitados y doble interruptor de apagado.
- **Web de prueba y consola**: hablar con la IA desde el navegador (texto o micrófono) y ver el historial de llamadas, respuestas y latencias por turno.

## Capturas

Llamada de prueba desde el navegador en modo demo (sin claves ni GPU). A la derecha, la encuesta rellenándose y las latencias de cada turno:

![Llamada de prueba en modo demo](docs/screenshots/llamada-demo.png)

Consola de la línea: estado del módem, llamadas en curso, historial y detalle de cada llamada:

![Consola de la línea](docs/screenshots/consola.png)

## Arquitectura

```mermaid
flowchart LR
    P((Persona<br/>al teléfono)) <-- GSM --> M[Módem SIM7600<br/>o pasarela SIP]
    M <--> A[Asterisk<br/>chan_quectel + AudioSocket]
    A <-- "audio 8 kHz (TCP)" --> B[telefono/puente.py<br/>VAD + barge-in]
    W[Navegador<br/>eco/web] <-- HTTP --> S
    B <-- "HTTP / NDJSON" --> S[eco/servidor.py<br/>sesiones + guion]
    S --> STT[servicios/stt_whisper.py<br/>faster-whisper]
    S --> LLM[LLM en streaming<br/>Anthropic / OpenAI-compatible / demo]
    S --> TTS[TTS<br/>Piper / Edge / espeak / demo]
    C[telefono/cola.py<br/>cola SQLite] -- AMI --> A
```

- `eco/servidor.py` es el cerebro: abre sesiones, ejecuta cada turno (STT, LLM en streaming, filtros, TTS) y devuelve eventos NDJSON (`frase`, `audio`, `fin`). No sabe si al otro lado hay un navegador o un teléfono.
- `telefono/puente.py` hace de "navegador" para la línea: recibe el audio de Asterisk por AudioSocket, detecta cuándo habla la persona, manda la frase a `/turno` y reproduce en la línea los mp3 que devuelve el servidor.
- `telefono/llamar.py`, `cola.py`, `enviar_sms.py` y `estado_linea.py` hablan con Asterisk por AMI (solo en 127.0.0.1).
- `servicios/` son procesos aparte para la GPU (Whisper) y para Edge TTS, cada uno en su propio entorno si hace falta.
- `benchmarks/` contiene los scripts y resultados con los que se eligieron los modelos.

## Tecnologías

- Python 3.11, FastAPI, Uvicorn, NumPy
- faster-whisper (Whisper large-v3 en GPU, small en CPU)
- Piper TTS, edge-tts, espeak-ng, ffmpeg (también se midieron XTTS-v2, F5-TTS y Kokoro)
- API de mensajes de Anthropic o cualquier endpoint `/v1/chat/completions` (llama.cpp, vLLM)
- Asterisk 20 (AudioSocket, AMI, PJSIP) y `chan_quectel` con un módem Waveshare SIM7600
- SQLite para la cola, systemd para los servicios
- HTML y JavaScript sin dependencias para la web y la consola
- pytest

## Puesta en marcha

### Requisitos

- Python 3.11 o superior.
- Para el modo demo, nada más. Opcional: `espeak-ng` y `ffmpeg` para oír voz sintética y probar el puente telefónico; GPU NVIDIA para Whisper large-v3.

### Instalación y modo demo

```bash
git clone https://github.com/pau-olive/eco-linea-ia.git
cd eco-linea-ia
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # los valores por defecto ya son modo demo
.venv/bin/python -m pytest -q # tests
.venv/bin/python -m eco.servidor
```

Abre `http://127.0.0.1:8780/?t=cambia-este-token` (el token es `ECO_TOKEN` del `.env`; sin `.env`, el token es `demo`). Pulsa "Llamar" y contesta escribiendo. En modo demo:

- `ECO_LLM=demo`: un motor de reglas sin red recorre la encuesta y entiende respuestas como "unos ciento ochenta mil euros" o "pediría hipoteca".
- `ECO_TTS=demo`: el servidor no genera audio y la página lee las frases con la voz del navegador (si tiene).
- `ECO_STT=demo`: sin transcripción; se contesta por texto.

### Simular una llamada completa en la terminal

```bash
.venv/bin/python scripts/simular.py                 # contacto que cualifica
.venv/bin/python scripts/simular.py --guion contado # paga al contado
.venv/bin/python scripts/simular.py --guion corta   # pide que no le vuelvan a llamar
```

Recorre exactamente el mismo camino que una llamada real (sesión, turno en streaming, filtros, extracción y cualificación) y guarda la llamada en `datos/simulaciones/llamadas/`.

### Backends reales

Se cambian uno a uno en el `.env`:

| Variable | Valores | Qué necesita |
|---|---|---|
| `ECO_LLM` | `demo`, `anthropic`, `openai` | `ANTHROPIC_API_KEY`, o la URL de un servidor compatible con OpenAI |
| `ECO_STT` | `demo`, `whisper` | `pip install -r requirements-voz.txt` y `python servicios/stt_whisper.py` (GPU con `ECO_STT_DISPOSITIVO=cuda`, o `cpu` con `ECO_STT_MODELO=small`) |
| `ECO_TTS` | `demo`, `espeak`, `edge`, `piper`, `xtts` | espeak-ng + ffmpeg; `servicios/tts_edge.py`; un modelo Piper en `voces/` (`benchmarks/dl-voces.sh` descarga voces con licencia abierta) |

Solo se usan voces de catálogo con licencia abierta o de servicio. El código no clona la voz de ninguna persona. XTTS-v2 aparece porque se midió, pero su licencia (Coqui CPML) no permite uso comercial.

### Probar el puente telefónico sin teléfono

`telefono/cliente_falso.py` se conecta al puente igual que Asterisk (AudioSocket, 8 kHz) y hace de persona que contesta: frases sintetizadas con espeak-ng y pasadas por el códec GSM, incluida una interrupción. Necesita espeak-ng, ffmpeg y un STT real (Whisper):

```bash
# terminal 1: transcripción en CPU (en otro entorno con requirements-voz.txt)
ECO_STT_MODELO=small ECO_STT_DISPOSITIVO=cpu python servicios/stt_whisper.py
# terminal 2: el servidor con voz y STT reales
ECO_TTS=espeak ECO_STT=whisper .venv/bin/python -m eco.servidor
# terminal 3: el puente
.venv/bin/python telefono/puente.py
# terminal 4: la "persona"
.venv/bin/python telefono/cliente_falso.py
```

El puente escribe en su log cada frase transcrita, cada respuesta de la IA y cada interrupción, y deja la grabación en `datos/grabaciones/`.

### Línea real (hardware)

Requiere un módem SIM7600 con una SIM sin PIN (o una pasarela GSM-SIP), Asterisk 20 con `chan_quectel` y `app_audiosocket`, y los ficheros de `asterisk/` adaptados (puertos ttyUSB, clave del AMI). Los servicios de `deploy/` asumen el proyecto en `/opt/eco` con un usuario `eco`. La cola viene apagada por partida doble: el servicio `eco-cola` está desactivado y, aunque corra, no marca nada sin el fichero `<ECO_VAR>/COLA_ACTIVA`.

## Uso

```bash
# llamada saliente (con Asterisk y módem)
python3 telefono/llamar.py 900000000 --nombre Marta --motivo "pidió información de un piso"
# prueba de punta a punta sin SIM: contesta un cliente grabado dentro de Asterisk
python3 telefono/llamar.py --falso

# cola: añadir, ver y una vuelta en seco (dice qué haría sin marcar). Funciona sin Asterisk:
# la cola vive en datos/linea/ y solo admite móviles españoles (sustituye 6XXXXXXXX por uno)
.venv/bin/python telefono/cola.py anadir 6XXXXXXXX --nombre Marta
.venv/bin/python telefono/cola.py listar
.venv/bin/python telefono/cola.py seco

# diagnóstico del módem antes de dárselo a Asterisk
python3 telefono/at.py /dev/ttyUSB2 ATI AT+CPIN? AT+CSQ AT+COPS?

# medir latencias de STT/TTS en tu máquina
cd benchmarks && bash setup-base.sh && python bench_piper.py
```

API del servidor (todas las rutas piden el token `t`):

| Ruta | Qué hace |
|---|---|
| `POST /empezar` | abre una sesión (saliente o entrante) y devuelve el saludo en NDJSON |
| `POST /turno` | audio o texto de la persona; devuelve frases y audio en streaming |
| `POST /silencio` | la persona no contesta: repregunta o se despide |
| `POST /colgar` | cierra, extrae respuestas, cualifica y guarda la llamada |
| `GET /estado`, `/llamadas`, `/llamada` | encuesta en curso, historial y detalle |
| `GET /salud` | backends activos |

## Estructura del repositorio

```
eco/                 servidor de conversación (cerebro)
  servidor.py        FastAPI: sesiones, turnos en streaming, historial
  guion.py           agente, encuesta, prompt del sistema y regla de cualificación
  llm.py             backends de LLM, motor demo y extracción de respuestas
  stt.py, tts.py     clientes de transcripción y síntesis
  texto.py           troceo en frases, filtros de lo que no se dice por teléfono
  web/               página de prueba y consola
telefono/            parte telefónica (Asterisk)
  puente.py          AudioSocket <-> servidor, VAD, interrupciones, grabación
  cola.py            cola de salientes en SQLite con horario y reintentos
  llamar.py, enviar_sms.py, estado_linea.py, at.py
  cliente_falso.py   persona sintética para probar el puente sin teléfono
servicios/           procesos aparte: Whisper (GPU/CPU) y Edge TTS
asterisk/            dialplan, AMI, chan_quectel y PJSIP de ejemplo
deploy/              unidades systemd
benchmarks/          scripts de medida y resultados (JSON)
scripts/simular.py   llamada completa en texto
tests/               pytest (modo demo)
```

## Decisiones técnicas

- **El cerebro no sabe de teléfonos.** El servidor habla HTTP con eventos NDJSON y el puente telefónico se comporta como un navegador más. Así se puede desarrollar y probar todo desde la web, y cambiar el módem USB por una pasarela SIP sin tocar la conversación.
- **Frase a frase, no respuesta entera.** El texto del LLM se corta en la primera pausa (incluida la coma) para sintetizar y reproducir el primer trozo mientras sigue escribiendo; un "Vale." pregenerado tapa la espera. Con Whisper large-v3 en una GPU de 8 GB, la latencia media por turno medida fue de unos 0,7 s con hasta 16 llamadas simultáneas (`benchmarks/resultados/bench_llamadas_reales.json`).
- **Modelos elegidos por medida, no por fama.** Se midieron Piper, Kokoro, XTTS-v2, F5-TTS y Whisper small/medium/large en CPU y GPU, incluido el error de transcripción de cada voz. Piper en CPU da el primer audio en ~0,13 s (RTF 0,03); XTTS-v2 sonaba mejor pero tardaba ~10 s sin streaming y no tiene licencia comercial.
- **Seguridad del guion fuera del LLM.** El prompt obliga a presentarse como asistente automático y avisar de la grabación (Reglamento europeo de IA, art. 50), pero además hay filtros en `eco/texto.py` que frenan cifras, direcciones o promesas que no estén en la ficha, y la petición de no volver a llamar se respeta aunque el LLM falle.
- **Una SIM, una llamada.** La cola nunca marca si Asterisk tiene un canal abierto, y las llamadas entrantes con la línea ocupada se apuntan para devolverlas antes que cualquier otra.

## Estado y siguientes pasos

Prototipo funcional. Verificado en este repositorio:

- Modo demo completo (web, consola, `scripts/simular.py`) y tests en verde.
- Puente telefónico de punta a punta sin hardware: `cliente_falso.py` contra `puente.py` con Whisper small en CPU y voz espeak-ng; transcribe, responde, detecta interrupciones y silencios, y graba la llamada.

No verificable sin hardware y, por tanto, no probado desde este repositorio público: la parte con el módem SIM7600 y Asterisk real (llamadas a móviles, SMS, estado del módem). La configuración de `asterisk/` es de ejemplo y hay que adaptarla a cada equipo.

Siguientes pasos:

- La transcripción de voz por GSM con espeak es frágil (frases mal transcritas en la prueba con `cliente_falso.py`); con voz humana y Whisper large-v3 en GPU mejora mucho, pero conviene un modo de confirmación cuando la respuesta no encaja con las opciones.
- Número de salida: la normativa española reserva el prefijo 400 para llamadas comerciales salientes, que no admite rellamadas; hay que decidir cómo se ofrece un número de vuelta.
- Integrar la ficha de la llamada con un CRM por webhook (ahora se guarda en JSON).

## Licencia

MIT, ver [LICENSE](LICENSE).

## Autor

Pau Olivé - https://pau-olive.github.io - https://github.com/pau-olive
