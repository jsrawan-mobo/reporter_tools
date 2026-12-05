#!/usr/bin/env bash
# build-search-index.sh -- build (or update) the search data from the transcripts on Google Drive.
#
#   ./build-search-index.sh             in Docker (default; needs ./docker-up.sh to have built the image once)
#   ./build-search-index.sh --local     on this computer with Poetry (after ./setup.sh / poetry install)
#
# Options:  --skip-zip    reuse the newest transcripts zip already in src/clean_and_chunk/data/
#           --recreate    rebuild the search index from scratch (e.g. after changing embedding_model)
#
# Steps (each prints what it does):
#   1. collect every *_optimized.srt from your Drive content folder into src/clean_and_chunk/data/<date>.zip
#   2. clean + split them into sentences and chunks         -> src/clean_and_chunk/output/
#   3. embed the chunks and store them in the search index   -> src/embeddings/qdrant_data/
# Run it again whenever new interviews are transcribed: step 3 only embeds new/changed chunks.
# Nothing is ever written to the Drive content folder.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

MODE=docker; SKIP_ZIP=0; RECREATE=()
for arg in "$@"; do
  case "$arg" in
    --local) MODE=local ;;
    --skip-zip) SKIP_ZIP=1 ;;
    --recreate) RECREATE=(--recreate) ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) printf 'ERROR: unknown option %s (see --help)\n' "$arg" >&2; exit 1 ;;
  esac
done

step() { printf '\n=== %s\n' "$*"; }

if [[ $MODE == local ]]; then
  command -v poetry >/dev/null 2>&1 || { echo "ERROR: poetry not found (run ./setup.sh, or use Docker: ./build-search-index.sh)" >&2; exit 1; }
  run() { poetry run python "$@"; }
  poetry run python src/project_config.py >/dev/null || { poetry run python src/project_config.py; exit 1; }
else
  source docker/config-env.sh
  # (re)build the image so it has the current code; quick when nothing changed
  echo "Updating the Docker image ..."; docker compose build -q app >/dev/null
  # The dashboard keeps the search index open; it's paused while the index is rebuilt.
  WAS_RUNNING=$(docker compose ps --status running -q app 2>/dev/null || true)
  if [[ -n "$WAS_RUNNING" ]]; then echo "Pausing the dashboard while the index is rebuilt ..."; docker compose stop app >/dev/null; fi
  trap '[[ -n "${WAS_RUNNING:-}" ]] && { echo "Starting the dashboard again ..."; docker compose start app >/dev/null; }' EXIT
  run() { docker compose run --rm --no-deps -T app python "$@"; }

  if [[ $SKIP_ZIP == 0 ]]; then
    # Google Drive keeps most transcripts "online only", and Docker can't make Drive download them,
    # so read them once here on the computer first (small text files; nothing is changed).
    step "0. Making sure the transcripts are on this computer (Google Drive downloads online-only ones)"
    n=0
    while IFS= read -r -d '' f; do cat "$f" > /dev/null; n=$((n + 1)); done \
      < <(find "$CONTENT" -name '*_optimized*.srt' -print0)
    echo "$n transcripts ready"
  fi
fi

if [[ $SKIP_ZIP == 0 ]]; then
  step "1. Collecting transcripts from Google Drive into src/clean_and_chunk/data/"
  run src/clean_and_chunk/make_srt_zip.py
fi

step "2. Cleaning and chunking the transcripts -> src/clean_and_chunk/output/"
run src/clean_and_chunk/run.py

step "3. Embedding the chunks into the search index (first time: downloads the model, ~550 MB, and takes a few minutes)"
run src/embeddings/index_chunks.py "${RECREATE[@]+"${RECREATE[@]}"}"

step "Done. Open the dashboard (./docker-up.sh, or: poetry run streamlit run ui/app.py) and use the Search tab."
