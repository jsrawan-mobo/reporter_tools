#!/usr/bin/env bash
# drive-make-local.sh -- download Google Drive videos to this computer so Docker can read them.
#
# Google Drive for Desktop keeps most files "online only": they show in Finder but aren't on disk.
# On your Mac, opening one downloads it automatically; inside Docker it can't, and ffmpeg fails with
# "Resource deadlock avoided". Run this on your Mac (not in Docker) with the paths the dashboard shows:
#
#   ./drive-make-local.sh "HearOurStories/20241126_Thriver_DJ_Lina_HearOurStories/DJ_Lina_Thriver.mp4" ...
#
# Paths are relative to content_dir in config.toml (full paths work too).
# It only READS the files (that's what makes Drive download them); nothing is written to Drive.
# Alternative: in Finder, right-click the file or folder -> "Make available offline".

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
[[ $# -gt 0 ]] || die "Give one or more video paths (as shown in the dashboard's Video builder message)."

[[ -f config.toml ]] || die "config.toml not found. Run: cp config.example.toml config.toml  and set content_dir."
CONTENT="$(sed -n -e "s/^[[:space:]]*content_dir[[:space:]]*=[[:space:]]*'\(.*\)'.*/\1/p" \
                  -e 's/^[[:space:]]*content_dir[[:space:]]*=[[:space:]]*"\(.*\)".*/\1/p' config.toml | head -1)"
CONTENT="${CONTENT/#\~/$HOME}"

for p in "$@"; do
  f="$p"; [[ "$f" = /* ]] || f="$CONTENT/$p"
  [[ -f "$f" ]] || { echo "skip (not found): $f"; continue; }
  size=$(du -h "$f" | cut -f1)
  echo "Downloading $(basename "$f")  (on disk now: $size) ..."
  # reading the whole file makes Drive download it; output is thrown away
  cat "$f" > /dev/null
  echo "  done: $(du -h "$f" | cut -f1) on disk"
done
echo "All done. Click 🎬 Generate video again."
