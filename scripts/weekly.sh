#!/usr/bin/env bash
# Weekly run on the bench machine (cron, PLAN.md D1/D5): benchmark today's torch nightly and
# commit runs/<date>_<commit>/ to main in this clone. Pushing is optional (--push, needs a deploy
# key); otherwise another machine copies the run dir and pushes it. Only runs/ is committed:
# site/data.js is rebuilt by the Pages workflow.
#
# The machine is shared, so each attempt waits for a quiet machine (1-min load < 3 for 10 min,
# giving up on waiting after WAIT_MAX_MIN), and an attempt whose peak load reached 3 is retried,
# up to TRIES times. If every attempt was busy, the quietest one is kept (the site notes it).
#
#   crontab: 0 23 * * 6 $HOME/git/dynamo-bench-weekly/scripts/weekly.sh
#   by hand: scripts/weekly.sh [YYYYMMDD] [--push]
#
# --push pushes over SSH with the deploy key in $DEPLOY_KEY (write access to this repo only).
set -uo pipefail

export PATH="$HOME/.pixi/bin:/usr/local/bin:/usr/bin:/bin"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEPLOY_KEY="${DEPLOY_KEY:-$HOME/.ssh/dynamo_bench_deploy}"
export GIT_SSH_COMMAND="ssh -i $DEPLOY_KEY -o IdentitiesOnly=yes"
LOGDIR="$HOME/.local/state/dynamo-bench"
TRIES=3
WAIT_MAX_MIN=720
QUIET_LOAD=3

DATE="" PUSH=0
for a in "$@"; do
  case "$a" in
    --push) PUSH=1 ;;
    *) DATE="$a" ;;
  esac
done
DATE="${DATE:-$(date -u +%Y%m%d)}"

mkdir -p "$LOGDIR"
exec >>"$LOGDIR/weekly-$DATE.log" 2>&1
echo "=== weekly run for $DATE, started $(date -u)"
cd "$ROOT" || exit 1

below() { awk "BEGIN{exit !($1 < $2)}"; }

wait_quiet() {
  local quiet=0 waited=0
  while [ $quiet -lt 10 ] && [ $waited -lt $WAIT_MAX_MIN ]; do
    if below "$(cut -d' ' -f1 /proc/loadavg)" $QUIET_LOAD; then quiet=$((quiet + 1)); else quiet=0; fi
    sleep 60
    waited=$((waited + 1))
  done
  [ $quiet -ge 10 ] && echo "quiet at $(date -u)" || echo "still busy after $WAIT_MAX_MIN min, running anyway"
}

peak_of() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1] + "/meta.json"))["backends"]["aot_eager"]["load_avg"])' "$1" 2>/dev/null || echo 99
}

# --rebase keeps an earlier week's run that was never pushed (it only touches its own runs/ dir).
git checkout -q main && git pull -q --rebase origin main || { echo "!! git pull failed"; exit 1; }

TMP="$ROOT/.cache/weekly"
best="" best_peak=99
for try in $(seq 1 $TRIES); do
  wait_quiet
  out="$TMP/try$try"
  rm -rf "$out"
  python3 -m dynamo_bench.backfill "$DATE" --runs-dir="$out" || { echo "!! backfill failed (try $try)"; continue; }
  d=$(ls -d "$out"/*_* 2>/dev/null | head -1)
  [ -n "$d" ] || { echo "!! no run dir (try $try)"; continue; }
  peak=$(peak_of "$d")
  echo "try $try: $(basename "$d"), peak load $peak"
  if below "$peak" "$best_peak"; then best="$d" best_peak="$peak"; fi
  below "$peak" $QUIET_LOAD && break
done

# backfill re-pins pixi.toml / pixi.lock to $DATE; main keeps its own pin.
git checkout -q -- pixi.toml pixi.lock 2>/dev/null

if [ -z "$best" ]; then
  echo "!! no successful attempt; nothing committed"
  exit 1
fi
id=$(basename "$best")
rm -rf "runs/$id"
mv "$best" "runs/$id"
rm -rf "$TMP"

passed=$(grep -c ',pass,' "runs/$id/status.csv" || true)
total=$(($(wc -l <"runs/$id/status.csv") - 1))
git add "runs/$id"
git commit -q -m "Weekly run $id ($passed/$total passed, peak load $best_peak)" || { echo "!! commit failed"; exit 1; }
if [ $PUSH = 1 ]; then
  git push -q origin main || { echo "!! push failed"; exit 1; }
fi
echo "=== done $(date -u): $id, $passed/$total passed, peak load $best_peak, pushed=$PUSH"
