#!/usr/bin/env bash
# qa-all.sh -- make the long-form Q&A video for every interview in scope, in the background (Mac stays awake).
#
#   ./qa-all.sh            start (or resume: finished interviews are skipped)
#   ./qa-all.sh --status   which interviews have a video, and the last lines of the log
#   ./qa-all.sh --log      follow the log
#   ./qa-all.sh --stop
#
# Details and per-interview commands: src/scripts/qa_longform.py (and SCRIPTS.md).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p .batch
PID_FILE=.batch/qa_all.pid
LOG=.batch/qa_all.log
running() { [[ -f $PID_FILE ]] && kill -0 "$(cat $PID_FILE)" 2>/dev/null; }
case "${1:-}" in
  --status) if running; then echo "Running (pid $(cat $PID_FILE))."; else echo "Not running."; fi
            poetry run python src/scripts/qa_longform.py list 2>/dev/null
            [[ -f $LOG ]] && { echo "--- last lines of $LOG"; grep -v -i tokenizers "$LOG" | tail -6; }; exit 0 ;;
  --log)    exec tail -f "$LOG" ;;
  --stop)   if running; then pkill -P "$(cat $PID_FILE)" 2>/dev/null || true; kill "$(cat $PID_FILE)" 2>/dev/null || true; echo "Stopped."; else echo "Not running."; fi
            rm -f $PID_FILE; exit 0 ;;
esac
if running; then echo "Already running (pid $(cat $PID_FILE)). ./qa-all.sh --status"; exit 0; fi
if pmset -g batt 2>/dev/null | grep -q "Battery Power"; then
  echo "NOTE: on battery. Plug in the charger so the Mac can stay awake (and keep the lid open)."
fi
nohup caffeinate -ims poetry run python src/scripts/qa_longform.py build --all "$@" >> "$LOG" 2>&1 &
echo $! > $PID_FILE
echo "Started in the background (pid $!).  progress: ./qa-all.sh --status   log: ./qa-all.sh --log   stop: ./qa-all.sh --stop"
