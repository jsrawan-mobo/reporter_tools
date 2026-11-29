# Reporter tools: the 5-tab Streamlit dashboard (ui/app.py) + all scripts, with ffmpeg and whisper.cpp.
#
# Easiest start (Mac/Linux): ./docker-up.sh   -> builds, starts, waits until the dashboard is up.
# Or by hand: see docker-compose.yml (it mounts your Drive folder, the search index and the models).
#
# Nothing personal or private is built into the image: the Drive folder, config.toml, the search
# index, the transcript data and the whisper models are all mounted at run time (.dockerignore
# keeps them out of the build).
#
# GPU note: this image runs whisper on the CPU.
#   - Mac: Docker can't reach the Mac GPU at all. For GPU speed, run outside Docker
#     (./setup.sh, then ./setup_gpu.sh --check: Apple Silicon already uses Metal).
#   - Windows/Linux + NVIDIA: easiest is outside Docker with ./setup_gpu.sh (Windows: inside WSL2).
#     For a CUDA image instead (needs the NVIDIA Container Toolkit), change stage 1 to:
#       FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS whisper-build   (+ apt-get install git cmake)
#       cmake -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF ...
#     use a CUDA runtime base for stage 2 (nvidia/cuda:12.6.3-runtime-ubuntu24.04 + Python 3.12),
#     and run with:  docker run --gpus all ...

ARG PYTHON_VERSION=3.12.7


# ---- Stage 1: build the whisper.cpp command-line tool ----
FROM python:${PYTHON_VERSION}-slim AS whisper-build

# Same whisper.cpp version as setup.sh
ARG WHISPER_COMMIT=1fe009caeda75f69bc864d6370b10674e45a92bd

RUN apt-get update \
 && apt-get install -y --no-install-recommends git cmake build-essential ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Static build so the single binary can be copied into the final image.
RUN git clone https://github.com/ggerganov/whisper.cpp /whisper.cpp \
 && cd /whisper.cpp \
 && git checkout "$WHISPER_COMMIT" \
 && cmake -B build -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
 && cmake --build build --config Release -j"$(nproc)" --target whisper-cli


# ---- Stage 2: the app ----
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    POETRY_VIRTUALENVS_CREATE=false \
    POETRY_NO_INTERACTION=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_DISABLE_TELEMETRY=1

# ffmpeg: audio extraction + video cutting; fonts: captions in the video builder (incl. Cyrillic)
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

RUN pip install "poetry==2.5.1"

WORKDIR /app

# Install dependencies first, so code changes don't reinstall them on every build.
#
# spacy and torch are skipped in the image: no code imports them, the locked
# spacy (3.8.4) has no Linux-ARM package (Apple-silicon Macs can't install it),
# and torch adds several GB of GPU libraries. This edits only the image's copy of
# pyproject.toml/poetry.lock; every other package keeps its locked version.
# If code starts using spacy or torch, delete the `poetry remove` line.
COPY pyproject.toml poetry.lock ./
RUN poetry remove spacy torch --lock \
 && poetry install --no-root \
 && python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)" \
 && rm -rf /root/.cache

# App code (data folders are excluded by .dockerignore and mounted at run time)
COPY index.py config.example.toml ./
COPY pages ./pages
COPY ui ./ui
COPY docker ./docker
COPY src/project_config.py ./src/
COPY src/scripts/*.py ./src/scripts/
COPY src/embeddings ./src/embeddings
COPY src/clean_and_chunk ./src/clean_and_chunk

# transcribe_video.py / whisper_output_splitter.py call ./whisper.cpp/main from src/scripts
COPY --from=whisper-build /whisper.cpp/build/bin/whisper-cli /usr/local/bin/whisper-cli
RUN mkdir -p src/scripts/whisper.cpp/models src/embeddings/qdrant_data \
        src/clean_and_chunk/data src/clean_and_chunk/output /content /cache \
 && ln -s /usr/local/bin/whisper-cli src/scripts/whisper.cpp/main

# Inside the container the Drive folder is always /content (mounted by docker-compose.yml).
ENV CONTENT_DIR=/content \
    FASTEMBED_CACHE=/cache/fastembed

EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "ui/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
