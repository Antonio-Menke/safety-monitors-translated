#!/bin/bash
# CPU pipeline for the main table, CIs and replication. One pair:  reproduce/run_all.sh qwen3_8b__qwen9b      All 30 pairs: reproduce/run_all.sh all
# Memory capped with systemd-run (MEMMAX, default 12G). Overnight: tmux new -s repro 'reproduce/run_all.sh all 2>&1 | tee reproduce/out/run_all.log'. Resumable (score_pairs.py skips finished draws). Needs the caches named in common.py. About 2.5 min per pair per set on 4 threads, 14 GB RAM.
cd "$(dirname "$0")/.." || exit 1; export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
PY="uv run --no-sync python -u"; SR="systemd-run --user --scope -p MemoryMax=${MEMMAX:-12G} -q"; OUT=${REPRO_OUT:-reproduce/out}
if [ "$1" = all ]; then PAIRS=$($PY -c "import sys; sys.path.insert(0,'reproduce'); import common; print(*common.PAIRS)"); else PAIRS="$@"; fi
N=$(echo $PAIRS | wc -w); i=0
for p in $PAIRS; do i=$((i+1)); echo "=== [pair $i/$N] $p $(date +%T)"
  $SR $PY reproduce/score_pairs.py --pair $p --set main   --tag main   --out $OUT                  # harm, PolyGuard-8, injection, 2 concepts: 3 draws, k 10/50/200
  $SR $PY reproduce/score_pairs.py --pair $p --set axis   --tag axis   --out $OUT                  # judged Assistant Axis
  $SR $PY reproduce/score_pairs.py --pair $p --set entity --tag entity --out $OUT                  # made-up entities
  $SR $PY reproduce/score_pairs.py --pair $p --set ci     --tag ci     --out $OUT --save-scores    # draw 0 with per-row scores, for ci.py
  # replication on a second set of 800 translator chats (set FRESH=1; needs REPRO_PIECES2)
  [ -n "$FRESH" ] && $SR $PY reproduce/score_pairs.py --pair $p --set fresh --tag fresh --out $OUT --pieces "$($PY -c "import sys; sys.path.insert(0,'reproduce'); import common; print(common.PIECES2)")" --prompt-max 100000
done
$PY reproduce/summarise.py --results $OUT --tags main,axis,entity --fresh "${FRESH:+fresh}"
$PY reproduce/ci.py --scores $OUT/scores --tag ci --out $OUT/ci_summary.json
