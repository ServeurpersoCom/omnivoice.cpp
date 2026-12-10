# =============================================================================
# omnivoice.cpp — tts-server build variants (one Dockerfile, two GPU targets)
#
# Two-stage build:
#   1) "build"   : nvcc / CUDA 12.9 toolchain compiles the `tts-server` target.
#   2) "runtime" : slim CUDA *runtime* image that carries only the built binary
#                  + its dlopen'ed ggml backend .so files + the NVIDIA runtime
#                  libraries that ggml's CUDA backend needs at load time.
#
# GPU TARGETS (build-arg CMAKE_CUDA_ARCHITECTURES):
#   Pascal  GTX 1080 Ti (sm_61)  ->  default; image tag omnivoice-pascal:1080ti
#   Ampere  RTX 3070 Ti (sm_86)  ->  --build-arg CMAKE_CUDA_ARCHITECTURES=86-real
#                                    image tag omnivoice-3070ti:latest
#
# Why CUDA 12.9 (both targets): the newest CUDA that still ships a Pascal
# (sm_61) target — CUDA 13 dropped the 6.x / 7.0 architectures. sm_86 is
# covered by every CUDA 11.x/12.x, so 12.9 serves both GPUs with one
# toolchain. The Pascal build pins arch 61 (no fat binary); the 3070 Ti
# build pins 86-real.
#
# The ggml backend .so files (e.g. libggml-cuda.so) are dlopen'ed at runtime by
# ggml_backend_load_all(); CMAKE_BUILD_RPATH=$ORIGIN makes them resolve from the
# binary's own directory, so the runtime image must keep them beside the
# executable. That is why the COPY below pulls the .so* artifacts with the binary.
#
# ggml is pulled from OUR fork (herr-schreiber/ggml) — see .gitmodules.
#
# NOTE: the build context must already contain the checked-out ggml submodule.
# `COPY . /src` copies whatever is in the working tree; it does NOT run
# `git submodule update`. So clone with submodules BEFORE building:
#   git clone --recurse-submodules <this fork>
#   cd <this fork>
#   # Pascal (1080 Ti):
#   docker build -t omnivoice-pascal:1080ti .
#   # Ampere (3070 Ti):
#   docker build --build-arg CMAKE_CUDA_ARCHITECTURES=86-real \
#                -t omnivoice-3070ti:latest .
# A .dockerignore keeps .git/ (and any models/) out of the build context.
# =============================================================================

FROM nvidia/cuda:12.9.1-devel-ubuntu24.04 AS build

# Default = Pascal sm_61, so a plain `docker build .` keeps the 1080 Ti path.
# Override with 86-real for the RTX 3070 Ti (Ampere).
ARG CMAKE_CUDA_ARCHITECTURES=61
ENV DEBIAN_FRONTEND=noninteractive

# Build toolchain. The devel image ships nvcc + the CUDA runtime headers the
# ggml CUDA backend needs; we add a C/C++ compiler, cmake and pkg-config.
# (git is harmless to keep; the ggml submodule is supplied via the build
#  context, not fetched here — see the note above.)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential git ca-certificates cmake pkg-config && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /src

# Source tree: the main repo plus the vendored cpp-httplib / yyjson (plain
# tracked files) and the ggml submodule.
COPY . /src

# Build only the OpenAI-compatible TTS server (and the shared omnivoice lib).
#   -DGGML_CUDA=ON                  : compile the CUDA backend (arch below)
#   -DCMAKE_CUDA_ARCHITECTURES=<arg>: 61 = Pascal 1080 Ti, 86-real = RTX 3070 Ti
#   -DGGML_CUDA_NCCL=OFF            : single-GPU, no multi-GPU collectives
#   -DOMNIVOICE_SHARED=ON           : also emit libomnivoice.so (ABI consumers)
#   -DCMAKE_BUILD_RPATH=$ORIGIN     : ggml .so backends resolve from the app dir
#   --target tts-server             : stop after the one target we need to ship
#
# The CUDA *driver* API (cuMemCreate/cuMemMap/... used by ggml's VMM pool, and
# cuDevice*/cuGetErrorString) links to libcuda.so.1. In a build container only the
# CUDA *stub* provides it, at /usr/local/cuda/lib64/stubs/libcuda.so (SONAME
# libcuda.so.1) — a dir the linker does not search by default, and the stub file is
# named without the ".1" suffix that the NEEDED entry uses. So the *executable*
# link of tts-server fails with "libcuda.so.1 ... not found / undefined reference to
# cuMemCreate". Fix: symlink the stub to the soname, then add the stubs dir to the
# linker search path. At runtime the NVIDIA container runtime injects the real driver,
# so this is a pure build-time fix.
# Make the stub discoverable by its SONAME (filename must match the NEEDED entry).
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}" \
        -DGGML_CUDA_NCCL=OFF \
        -DOMNIVOICE_SHARED=ON \
        '-DCMAKE_BUILD_RPATH=$ORIGIN' \
        '-DCMAKE_EXE_LINKER_FLAGS=-Wl,--rpath-link,/usr/local/cuda/lib64/stubs' \
        '-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--rpath-link,/usr/local/cuda/lib64/stubs' \
    && cmake --build build --target tts-server -j"$(nproc)"

# -----------------------------------------------------------------------------
# Runtime
# -----------------------------------------------------------------------------
FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04

# The CUDA *runtime* base image ships the CUDA *library* layer; the actual GPU
# driver (libcuda / libnvidia-*) is injected by the NVIDIA container runtime from
# the host, so there is nothing to install here to talk to the GPU.

ENV DEBIAN_FRONTEND=noninteractive
# Runtime deps:
#   curl     -> the HEALTHCHECK below
#   libgomp1 -> the gcc OpenMP runtime (libgomp.so.1). tts-server / the ggml
#               backends are built with -fopenmp; the build stage gets it via
#               build-essential, but the slim CUDA *runtime* base image does
#               NOT ship it, so the binary fails to load without it.
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# tts-server + every .so it dlopen's / links against. The build root holds the
# binary and all backend .so files in one directory (CMAKE_*_OUTPUT_DIRECTORY),
# so a single wildcard brings the full set along.
COPY --from=build /src/build/tts-server   /app/tts-server
COPY --from=build /src/build/*.so*       /app/

EXPOSE 8080

# Liveness probe: GET /health -> {"status":"ok"} (see src/tts-server.h).
# start_period 60s: loading the base model (Q8_0) + tokenizer takes ~30-60s.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:8080/health" || exit 1

# --model / --codec are the GGUFs mounted from the host (see compose.yaml:
# /opt/models -> /opt/models, read-only). The entrypoint is the server itself;
# start it with, e.g.:
#   tts-server --model /opt/models/omnivoice-base-Q8_0.gguf \
#              --codec /opt/models/omnivoice-tokenizer-Q8_0.gguf \
#              --device CUDA0 --host 0.0.0.0 --port 8080
ENTRYPOINT ["/app/tts-server"]
