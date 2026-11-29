#!/usr/bin/env bash
# docker/drive-helper.sh -- runs on YOUR COMPUTER (not in Docker), started by docker-up.sh.
#
# The dashboard in Docker can't make Google Drive download an online-only video. When you click
# Generate, it drops a request into the shared folder .drive-requests/; this helper reads that file
# on your computer (which makes Drive download it) and writes progress back for the dashboard.
#
#   docker/drive-helper.sh <Drive content folder> <requests folder>
#
# Only reads files inside the content folder; never writes to Drive.

set -uo pipefail
CONTENT="${1:?content folder}"
Q="${2:?requests folder}"
mkdir -p "$Q"

size_on_disk() {  # bytes of the file actually on disk (macOS stat; Linux fallback)
  local b
  b=$(stat -f '%b' "$1" 2>/dev/null || stat -c '%b' "$1" 2>/dev/null || echo 0)
  echo $(( b * 512 ))
}
file_size() { stat -f '%z' "$1" 2>/dev/null || stat -c '%s' "$1" 2>/dev/null || echo 0; }

status() {  # write status atomically: <job> <text>
  printf '%s\n' "$2" > "$Q/$1.status.tmp" && mv -f "$Q/$1.status.tmp" "$Q/$1.status"
}

download() {
  local job="$1" rel="$2" f pid total done
  case "$rel" in
    /*|*..*) status "$job" "error not a path inside the Drive folder: $rel"; return ;;
  esac
  f="$CONTENT/$rel"
  [[ -f "$f" ]] || { status "$job" "error not found in the Drive folder: $rel"; return; }
  total=$(file_size "$f")
  echo "$(date '+%H:%M:%S') downloading $rel ($total bytes)"
  cat "$f" > /dev/null &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    done=$(size_on_disk "$f"); (( done > total )) && done=$total
    status "$job" "downloading $done $total"
    sleep 2
  done
  if wait "$pid"; then
    status "$job" "done"
    echo "$(date '+%H:%M:%S') done $rel"
  else
    status "$job" "error Google Drive couldn't download it (is Drive for Desktop running and signed in?)"
  fi
}

echo "Drive download helper: watching $Q for $CONTENT"
while true; do
  date +%s > "$Q/helper.alive"
  for req in "$Q"/*.req; do
    [[ -e "$req" ]] || continue
    job="$(basename "$req" .req)"
    rel="$(cat "$req")"
    rm -f "$req"
    status "$job" "downloading 0 0"
    download "$job" "$rel" &
  done
  sleep 1
done
