# omnivoice.cpp — Build & Deployment

## Image-Varianten

| Ziel | GPU | Build-Arg | Image-Tag |
|------|-----|-----------|-----------|
| Pascal (1080 Ti) | sm_61 | *(Default, keiner nötig)* | `omnivoice-pascal:1080ti` |
| Ampere (3070 Ti) | sm_86 | `CMAKE_CUDA_ARCHITECTURES=86-real` | `omnivoice-3070ti:latest` |

Beide Varianten nutzen denselben Dockerfile (`Dockerfile`) und dasselbe
CUDA-Toolchain-Image (`nvidia/cuda:12.9.1`). Der Unterschied liegt allein im
`CMAKE_CUDA_ARCHITECTURES`-Build-Arg.

## Build

### Voraussetzung

Das `ggml`-Submodule muss vor dem Build checked out sein (der Dockerfile
macht `COPY . /src` und clonnt keine Submodules selbst):

```
git clone --recurse-submodules https://github.com/herr-schreiber/omnivoice.cpp
cd omnivoice.cpp
```

### Pascal (GTX 1080 Ti, sm_61)

```
docker build -t omnivoice-pascal:1080ti .
```

### Ampere (RTX 3070 Ti, sm_86)

```
docker build --build-arg CMAKE_CUDA_ARCHITECTURES=86-real \
             -t omnivoice-3070ti:latest .
```

### Verifikation

Im Build-Log muss die Configure-Zeile die richtige Architektur zeigen:

```
docker build --progress=plain -t omnivoice-3070ti:latest \
    --build-arg CMAKE_CUDA_ARCHITECTURES=86-real . 2>&1 | grep -i 'architectures'
```

Erwartet: `CMAKE_CUDA_ARCHITECTURES=86-real` (oder `86-virtual;86-real`).

## Deployment (3070 Ti / Windows + Docker Desktop)

Das Image ist self-contained: `tts-server` + alle ggml-Backend-`.so`-Dateien.
Nur die Modelle werden zur Laufzeit als Host-Bind-Mount supplied.

```
docker run -d --name omnivoice \
    --gpus '"device=0"' \
    -p 8015:8080 \
    -v /pfad/zu/models:/opt/models:ro \
    -v /pfad/zu/voices:/opt/voices \
    omnivoice-3070ti:latest \
    --model /opt/models/omnivoice-base-Q8_0.gguf \
    --codec /opt/models/omnivoice-tokenizer-Q8_0.gguf \
    --device CUDA0 \
    --host 0.0.0.0 --port 8080 \
    --voices /opt/voices
```

Hinweise:
- `--gpus '"device=0"'` : dedizierte GPU (bei Windows/Docker Desktop: `--gpus all` oder `device=0`)
- `--voices /opt/voices` : Voice-Persistenz (Klon-Stimme überleben Neustarts)
- Die GGUF-Modelle (`omnivoice-base-Q8_0.gguf`, `omnivoice-tokenizer-Q8_0.gguf`) sind arch-unabhängig und identisch mit dem Pascal-Build.

## API

OpenAI-kompatibel, siehe `src/tts-server.h`:

- `POST /v1/audio/speech` — `{"input": "...", "instructions": "...", "response_format": "wav"}`
- `POST /v1/audio/voices` — Klon-Stimme registrieren
- `GET /v1/models`, `GET /health`

Smoke-Test:

```
curl http://<host>:8015/health
curl -X POST http://<host>:8015/v1/audio/speech \
     -H "Content-Type: application/json" \
     -d '{"model":"omnivoice","input":"Hallo Welt.","instructions":"male, moderate pitch, british accent","response_format":"wav"}' \
     -o out.wav
```