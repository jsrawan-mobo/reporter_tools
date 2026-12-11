#!/usr/bin/env bash
# generate-all.sh -- make the CSV + video for every central point in the background, keeping the Mac awake.
#
#   ./generate-all.sh            start (or resume) it in the background; safe to close the terminal
#   ./generate-all.sh --status   what's finished, and the last lines of the log
#   ./generate-all.sh --log      follow the log live (Ctrl+C stops following, not the job)
#   ./generate-all.sh --stop     stop it (run ./generate-all.sh again later to carry on)
#
# Extra options go to the script, e.g.  ./generate-all.sh --master-csv reviewed.csv
#
# Staying awake: caffeinate keeps the Mac from sleeping while the job runs, but only when it's
# PLUGGED IN, and closing the lid still sleeps a MacBook. If it sleeps anyway, the job pauses and
# continues when the Mac wakes; if something fails, run this again: finished points are skipped.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p .batch
PID_FILE=.batch/generate_all.pid
LOG=.batch/generate_all.log

running() { [[ -f $PID_FILE ]] && kill -0 "$(cat $PID_FILE)" 2>/dev/null; }

case "${1:-}" in
  --status)
    if running; then echo "Running (pid $(cat $PID_FILE))."; else echo "Not running."; fi
    [[ -f .batch/state.json ]] && python3 -c "
import json; s=json.load(open('.batch/state.json'))
for p,v in s.items(): print(f\"  {v['status']:8} {p}\" + (f\"  ({v.get('error','')})\" if v['status']=='failed' else ''))"
    [[ -f $LOG ]] && { echo "--- last lines of $LOG"; tail -8 "$LOG"; }
    exit 0 ;;
  --log)  exec tail -f "$LOG" ;;
  --stop)
    if running; then pkill -P "$(cat $PID_FILE)" 2>/dev/null || true; kill "$(cat $PID_FILE)" 2>/dev/null || true; echo "Stopped."; else echo "Not running."; fi
    rm -f $PID_FILE; exit 0 ;;
esac

if running; then echo "Already running (pid $(cat $PID_FILE)). ./generate-all.sh --status"; exit 0; fi
if pmset -g batt 2>/dev/null | grep -q "Battery Power"; then
  echo "NOTE: on battery. Plug in the charger so the Mac can stay awake (and keep the lid open)."
fi

# caffeinate -i (no idle sleep) -m (no disk sleep) -s (no system sleep on AC power), for as long as the job runs
nohup caffeinate -ims poetry run python src/scripts/generate_all_points.py "$@" >> "$LOG" 2>&1 &
echo $! > $PID_FILE
echo "Started in the background (pid $!). It keeps going if you close this terminal."
echo "  progress:  ./generate-all.sh --status     live log:  ./generate-all.sh --log     stop:  ./generate-all.sh --stop"
