#!/usr/bin/env bash
# docker-up.sh -- start the dashboard in Docker and wait until Streamlit is up.
#
#   ./docker-up.sh           build (if needed), start, wait, print the URL
#   ./docker-up.sh --stop    stop it (and the Drive download helper)
#   ./docker-up.sh --logs    follow the app's logs
#
# Needs: Docker Desktop running, and config.toml with your Drive content folder (see SCRIPTS.md).
# Another port:  PORT=8502 ./docker-up.sh       Windows: see SCRIPTS.md ("Windows").

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

stop_helper() {  # the Drive download helper (docker/drive-helper.sh) running on this computer
  if [[ -f .drive-requests/helper.pid ]]; then
    kill "$(cat .drive-requests/helper.pid)" 2>/dev/null || true
    rm -f .drive-requests/helper.pid .drive-requests/helper.alive
  fi
}

case "${1:-}" in
  --stop) docker compose down; stop_helper; exit 0 ;;
  --logs) docker compose logs -f app; exit 0 ;;
  "") ;;
  *) printf 'ERROR: Unknown option: %s (use --stop, --logs or no option)\n' "$1" >&2; exit 1 ;;
esac

# ---- config.toml: Drive folder (read-only) and output folder ----------------
source docker/config-env.sh
echo "Drive folder:  $CONTENT  (read-only)"
echo "Output folder: $OUT"

# Drive download helper: on this computer, downloads online-only videos when you click Generate
stop_helper
rm -f .drive-requests/*.req .drive-requests/*.status
nohup docker/drive-helper.sh "$CONTENT" .drive-requests > .drive-requests/helper.log 2>&1 &
echo $! > .drive-requests/helper.pid
echo "Drive download helper started (log: .drive-requests/helper.log)"

# ---- build ------------------------------------------------------------------
echo "Building the image (first time takes a few minutes) ..."
docker compose build

# ---- whisper models (once) --------------------------------------------------
if [[ ! -s src/scripts/whisper.cpp/models/ggml-large-v3.bin || ! -s src/scripts/whisper.cpp/models/ggml-silero-v6.2.0.bin ]]; then
  echo "Whisper models missing: downloading them once (~3 GB) ..."
  docker compose run --rm --no-deps app python docker/download_models.py
fi

# ---- start and wait ---------------------------------------------------------
docker compose up -d
echo -n "Waiting for Streamlit "
for _ in $(seq 1 90); do
  if curl -fs -o /dev/null http://localhost:$PORT/_stcore/health 2>/dev/null; then
    echo
    echo "Dashboard is up:  http://localhost:$PORT"
    echo "Stop it with:     ./docker-up.sh --stop"
    if [[ ! -s src/clean_and_chunk/output/chunks.parquet ]]; then
      echo
      echo "No search data yet: build it with  ./build-search-index.sh  (see SCRIPTS.md, setup step 4)."
    fi
    exit 0
  fi
  if [[ "$(docker compose ps --status exited -q app)" != "" ]]; then
    echo; docker compose logs --tail 40 app; die "The container stopped. Logs above."
  fi
  echo -n "."; sleep 2
done
echo; docker compose logs --tail 40 app
die "Streamlit didn't come up within 3 minutes. Logs above."
