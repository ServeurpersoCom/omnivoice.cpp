# omnivoice.cpp — Pascal (GTX 1080 Ti) fork

Fork of [ServeurpersoCom/omnivoice.cpp](https://github.com/ServeurpersoCom/omnivoice.cpp),
tuned to build and run the OpenAI-compatible `tts-server` on a **Pascal GTX 1080 Ti
(compute capability 6.1 / sm_61)**.

Upstream targets a wide GPU matrix; Pascal is the one architecture the default
CMake CUDA arch list omits, and CUDA 13 dropped it entirely. This fork pins the
build to `sm_61` and ships a Docker build + compose file for that target.

## What this fork changes (vs. upstream)

1. **`ggml` submodule → this fork's own `ggml`** (`.gitmodules` points at
   `herr-schreiber/ggml`). Keeps the whole build in one place and lets the
   ggml side carry the same Pascal-oriented build settings.
2. **Pinned CUDA arch `61`** — the Docker build sets
   `-DCMAKE_CUDA_ARCHITECTURES=61` (no fat binary for newer GPUs).
3. **Short-unprompted-duration patch** in `src/duration-estimator.h` — a minimum
   frame floor so very short, unprompted utterances don't collapse to a DC
   blip / near-silence.
4. **`Dockerfile`** — two-stage (CUDA 12.9 *devel* build → CUDA 12.9 *runtime*
   slim) producing `tts-server` + the ggml backend `.so` files. One Dockerfile,
   two GPU targets via `--build-arg CMAKE_CUDA_ARCHITECTURES`: default `61`
   (Pascal 1080 Ti → `omnivoice-pascal:1080ti`), `86-real` (Ampere RTX 3070 Ti
   → `omnivoice-3070ti:latest`). See `BUILD.md`.
5. **`compose.yaml`** — deploys the server on the GPU host with the 1080 Ti
   reserved as **GPU 0** and the GGUFs mounted read-only from the host.
6. **OpenAI-client compatibility** in the speech endpoint:
   - `response_format: "mp3"` is accepted and served as RIFF/WAV (OpenAI-style
     clients such as Open-WebUI default to `mp3`; the engine emits WAV).
   - an **unregistered** `voice` (e.g. `alloy` from Open-WebUI) no longer 400s —
     it falls back to **voice design** from `instructions` (and only errors when
     `instructions` is also empty, so a bare unknown voice is still reported).

Everything else (the C++ core, the OpenAI endpoints, the voice registry) is
unchanged from upstream.

## The target

| | |
|---|---|
| Host | `gputainer` (`ollama.ugin.herr-schreiber.com`) |
| GPU | NVIDIA GTX 1080 Ti = **GPU 0** (`device_ids: ['0']`) |
| Models | already on the host at **`/opt/1080ki/models`** (mounted read-only as `/opt/models`) |
| Model / codec | `omnivoice-base-Q8_0.gguf` / `omnivoice-tokenizer-Q8_0.gguf` |
| Port | `8015` on the host → `8080` in the container |

## Build

The `ggml` submodule must be checked out **before** `docker build` (the
Dockerfile does `COPY . /src` and does *not* clone submodules itself).

```
git clone --recurse-submodules https://github.com/herr-schreiber/omnivoice.cpp
cd omnivoice.cpp
docker build -t omnivoice-pascal:1080ti .
```

For the **RTX 3070 Ti (Ampere, sm_86)** build, pass the arch build-arg:

```
docker build --build-arg CMAKE_CUDA_ARCHITECTURES=86-real \
             -t omnivoice-3070ti:latest .
```

Full build matrix + 3070 Ti deployment notes: see **`BUILD.md`**.

Verify the build compiled for Pascal — the configure line must show
`CMAKE_CUDA_ARCHITECTURES=61`:

```
docker build --progress=plain -t omnivoice-pascal:1080ti . 2>&1 | grep -i 'architectures'
```

The image is self-contained: `tts-server` plus every ggml backend `.so` it
`dlopen`s (they sit beside the binary, resolved via `CMAKE_BUILD_RPATH=$ORIGIN`).
Only the models are supplied at runtime, as a host bind mount.

## Run (compose)

```
docker compose -f compose.yaml up -d
docker compose -f compose.yaml logs -f
```

`compose.yaml` sets, for the `omnivoice` service:

- `--model /opt/models/omnivoice-base-Q8_0.gguf`
- `--codec /opt/models/omnivoice-tokenizer-Q8_0.gguf`
- `--device CUDA0`            (the 1080 Ti, explicitly)
- `--host 0.0.0.0 --port 8080`
- `volumes: /opt/1080ki/models:/opt/models:ro`
- `deploy.resources.reservations.devices: driver nvidia, device_ids ['0']`
- a `curl /health` liveness probe (`start_period: 60s` for model load)

If your GGUFs on the host have different filenames, only the two `--model` /
`--codec` paths in `compose.yaml` need changing.

## API

OpenAI-compatible, from `src/tts-server.h`:

- `POST /v1/audio/speech` — `{"input": "...", "instructions": "...", "response_format": "wav"}`
  (or `"voice": "<registered>"` for a cloned voice)
- `POST /v1/audio/voices` — register a cloned voice (WAV or `.rvq`), selected by name
- `GET  /v1/models`, `GET /health`

Notes on the speech request (verified against `src/tts-server.h`):

- **`response_format`** (not `format`) selects `wav` (one-shot RIFF file) or
  `pcm` (default: raw s16le 24 kHz mono stream).
- **`voice`**: empty/omitted runs **voice design** from the `instructions`
  field. A non-empty `voice` first looks up a **registered** cloned voice
  (`POST /v1/audio/voices`); if the name is **not registered** (e.g. OpenAI
  names like `alloy` sent by Open-WebUI) it falls back to voice design from
  `instructions` — it only errors when `instructions` is also empty. There is
  no built-in "default" voice.
- `instructions` for voice design is a **fixed-vocabulary** descriptor
  (see `src/voice-design.h`):
  - gender: `male` / `female`
  - age: `child` / `teenager` / `young adult` / `middle-aged` / `elderly`
  - pitch: `very low pitch` / `low pitch` / `moderate pitch` / `high pitch` /
    `very high pitch`
  - style: `whisper`
  - accents: `american accent` / `british accent` / `australian accent` /
    `chinese accent` / `canadian accent` / `indian accent` / `korean accent` /
    `portuguese accent` / `russian accent` / `japanese accent`
  - (plus a set of Chinese dialects, e.g. `东北话`, `四川话`, …)
  Example: `"male, moderate pitch, british accent"`.

Smoke test once it is up:

```
curl http://<gputainer>:8015/health
curl -X POST http://<gputainer>:8015/v1/audio/speech \
     -H "Content-Type: application/json" \
     -d '{"model":"omnivoice","input":"Hallo Welt.","instructions":"male, moderate pitch, british accent","response_format":"wav"}' \
     -o out.wav
```

Verified on the 1080 Ti: `RIFF` PCM16 24 kHz mono, ~3.5 s audio,
`[Perf] Total ~1.6 s (RTF 0.46)` — i.e. ~2.2x faster than real time.

## Why CUDA 12.9

Newest CUDA that still ships a Pascal (`sm_61`) target. CUDA 13 dropped the
6.x / 7.0 architectures, so 12.9 is the ceiling for a 1080 Ti.

## License

MIT (code); models OmniVoice (Xiaomi / k2-fsa, Apache-2.0) + Higgs Audio v2
tokenizer (Apache-2.0). See upstream `docs/ARCHITECTURE.md` for the full
model / pipeline / API reference.
## Voices

Omnivoice has **no built-in OpenAI voice names** (alloy / nova / echo / …).
The voice registry is empty by default. Three ways to pick a voice:

| Mode | Request | Result |
|------|---------|--------|
| **Default** | `{"input":"…"}` (no `voice`) | the model's default voice |
| **Voice-design** | `{"input":"…","instructions":"male, moderate pitch, british accent"}` | a designed voice from the `instructions` vocabulary |
| **Cloned** | `POST /v1/audio/voices` to register, then `{"input":"…","voice":"<name>"}` | a cloned reference voice |

### Open-WebUI behaviour

Open-WebUI's voice dropdown sends `voice:"alloy"` (or another OpenAI name)
**without** an `instructions` field. The fork handles this so the dropdown works
out of the box:

* `voice:"default"` (any casing) → treated as "no voice" → **default voice**.
* any other unknown `voice` **with** `instructions` → **voice-design** fallback.
* any other unknown `voice` **without** `instructions` → **default voice**
  (no 400).

So in Open-WebUI you can leave the voice at `default` (or any name) and get
the default voice; to control timbre, set `instructions` to a voice-design
vocabulary string (see `src/voice-design.h` for the accepted terms).
