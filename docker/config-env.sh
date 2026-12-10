# docker/config-env.sh -- read config.toml for the Docker scripts (sourced by docker-up.sh, build-search-index.sh).
#
# Sets and exports:
#   CONTENT / HOST_CONTENT_DIR   your Google Drive content folder (mounted read-only at /content)
#   OUT     / HOST_OUTPUT_DIR    where generated files go (mounted at /outputs); ./outputs if not set
# and creates the repo folders that are shared with the container.

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

toml_value() {  # toml_value <key>: the first  key = '...'  (or "...") in config.toml, ~ expanded
  local v
  v="$(sed -n -e "s/^[[:space:]]*$1[[:space:]]*=[[:space:]]*'\(.*\)'.*/\1/p" \
              -e "s/^[[:space:]]*$1[[:space:]]*=[[:space:]]*\"\(.*\)\".*/\1/p" config.toml | head -1)"
  printf '%s' "${v/#\~/$HOME}"
}

command -v docker >/dev/null 2>&1 || die "Docker isn't installed. Get Docker Desktop: https://www.docker.com/products/docker-desktop/"
docker info >/dev/null 2>&1 || die "Docker isn't running. Start Docker Desktop and try again."

[[ -f config.toml ]] || die "config.toml not found. Run:  cp config.example.toml config.toml  and set content_dir (see SCRIPTS.md)."
CONTENT="$(toml_value content_dir)"
[[ -n "$CONTENT" ]] || die "content_dir is empty in config.toml (see SCRIPTS.md, setup step 2)."
[[ -d "$CONTENT" ]] || die "content_dir doesn't exist: $CONTENT  (is Google Drive for Desktop running and signed in?)"
export HOST_CONTENT_DIR="$CONTENT"

OUT="$(toml_value output_dir)"
[[ -n "$OUT" ]] || OUT="$PWD/outputs"
case "$OUT/" in "$CONTENT"/*) die "output_dir must not be inside content_dir (originals are read-only)." ;; esac
[[ -d "$(dirname "$OUT")" ]] || die "output_dir's parent folder doesn't exist: $(dirname "$OUT")"
mkdir -p "$OUT"
export HOST_OUTPUT_DIR="$OUT"

# folders shared with the container (so data survives rebuilds and is visible outside Docker)
mkdir -p src/embeddings/qdrant_data src/clean_and_chunk/data src/clean_and_chunk/output \
         src/scripts/whisper.cpp/models .drive-requests outputs
export PORT="${PORT:-8501}"
