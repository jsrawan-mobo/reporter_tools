#!/usr/bin/env bash
# rclone-content-all.sh -- copy the whole Google Drive "Content" folder to this computer.
#
# ONE WAY ONLY: Google Drive  -->  this computer. It never uploads, changes or
# deletes anything in Google Drive.
#
# Put this script in the root of your local Content folder and run it from anywhere:
#   ./rclone-content-all.sh            # DRY RUN (default): shows what would be copied, changes nothing
#   ./rclone-content-all.sh --run      # actually copy
#
# Google Docs / Sheets / Slides / Drawings are exported as .docx / .xlsx / .pptx / .svg
# (rsync can't do this: Drive for Desktop only has .gdoc/.gsheet link stubs).
#
# ---------------------------------------------------------------------------
# One-time setup
#   1. brew install rclone            (Linux: sudo apt install rclone)
#   2. rclone config
#        n) New remote  -> name: gdrive
#        Storage        -> drive  (Google Drive)
#        client_id / client_secret -> leave blank
#        scope          -> 2  "drive.readonly"   <-- IMPORTANT: rclone can then never
#                                                    modify or delete anything in Drive
#        Shared drive?  -> answer "y" and pick it if Content lives in a shared drive
#        Sign in in the browser with your company account.
#   3. Check it works (read-only listing):  rclone lsd gdrive:
#
# Settings (environment variables, all optional)
#   RCLONE_REMOTE   rclone remote name                 (default: gdrive)
#   CONTENT_PATH    folder path inside that remote     (default: Content)
#   DEST            local folder to copy into          (default: the folder this script is in)
#   LOG_DIR         where run logs go                  (default: ~/rclone-logs)
#
# Why `rclone copy` and not `rclone sync`:
#   copy only adds/updates files here. sync makes one side identical to the other,
#   INCLUDING deleting files -- pointed the wrong way it wipes the originals.
#
# Local safety: if a file here was changed (edited, emptied to 0 bytes...), the Drive
# original replaces it and the local version is moved to a backup folder next to
# DEST, so nothing on this computer is lost either. Local files that aren't in Drive
# are left alone.
# ---------------------------------------------------------------------------

set -euo pipefail

RCLONE_REMOTE="${RCLONE_REMOTE:-gdrive}"
CONTENT_PATH="${CONTENT_PATH:-Content}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${DEST:-$SCRIPT_DIR}"
LOG_DIR="${LOG_DIR:-$HOME/rclone-logs}"
STAMP="$(date +%Y%m%d-%H%M%S)"

usage() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; }

MODE="dry-run"
for arg in "$@"; do
  case "$arg" in
    --run) MODE="run" ;;
    --dry-run) MODE="dry-run" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

# ---- checks --------------------------------------------------------------

command -v rclone >/dev/null 2>&1 || die "rclone is not installed. Run: brew install rclone"

rclone listremotes | grep -qx "${RCLONE_REMOTE}:" \
  || die "No rclone remote named '${RCLONE_REMOTE}'. Run 'rclone config' (see setup at the top of this script)."

# The destination must be a local folder, never a remote -- this is what keeps the
# copy one-way. "gdrive:..." or any "name:path" form is refused.
case "$DEST" in
  *:*) die "DEST '$DEST' looks like an rclone remote. This script only copies Drive -> this computer." ;;
  ""|"/"|"$HOME") die "Refusing to copy into '$DEST'. Point DEST at the local Content folder." ;;
esac
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"

# Warn (don't stop) if the remote can write to Drive.
SCOPE="$(rclone config show "$RCLONE_REMOTE" 2>/dev/null | awk -F' *= *' '$1=="scope"{print $2}')"
if [[ "$SCOPE" != "drive.readonly" ]]; then
  echo "WARNING: remote '${RCLONE_REMOTE}' has scope '${SCOPE:-drive (full access)}'."
  echo "         This script never writes to Drive, but a read-only remote makes mistakes impossible:"
  echo "         rclone config -> e) edit '${RCLONE_REMOTE}' -> scope = drive.readonly"
  echo
fi

BACKUP_DIR="${DEST%/}.rclone-backup/${STAMP}"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/rclone-content-${STAMP}-${MODE}.log"

SOURCE="${RCLONE_REMOTE}:${CONTENT_PATH}"

echo "Mode:    ${MODE}$([[ $MODE == dry-run ]] && echo '   (nothing will be changed -- add --run to copy)')"
echo "From:    ${SOURCE}   (Google Drive, read only)"
echo "To:      ${DEST}"
echo "Backups: ${BACKUP_DIR}   (local files replaced by the Drive version)"
echo "Log:     ${LOG_FILE}"
echo

ARGS=(
  copy "$SOURCE" "$DEST"
  --drive-export-formats docx,xlsx,pptx,svg   # Google Docs/Sheets/Slides/Drawings -> real files
  --backup-dir "$BACKUP_DIR"                  # keep any local file that gets replaced
  --exclude ".DS_Store"
  --exclude "rclone-content-all.sh"           # don't overwrite this script with Drive's copy
  --transfers 4
  --checkers 8
  --retries 5
  --low-level-retries 20
  --stats 30s
  --stats-one-line
  --log-file "$LOG_FILE"
  --log-level INFO
)
[[ "$MODE" == "dry-run" ]] && ARGS+=(--dry-run)

if [[ "$MODE" == "run" ]]; then
  read -r -p "Copy ${SOURCE} -> ${DEST} now? [y/N] " answer
  [[ "$answer" =~ ^[Yy]$ ]] || { echo "Cancelled."; exit 0; }
fi

rclone "${ARGS[@]}" --progress

echo
if [[ "$MODE" == "dry-run" ]]; then
  echo "Dry run finished. Review what would be copied in: ${LOG_FILE}"
  echo "Then run for real with:  $0 --run"
else
  echo "Done. Log: ${LOG_FILE}"
  [[ -d "$BACKUP_DIR" ]] && echo "Local files that were replaced are saved in: ${BACKUP_DIR}"
fi
