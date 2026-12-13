#!/bin/bash
##########################################################################
# t2_submit.sh -- T2, step 3: the per-node production fits of the prepared nodes, one core each, on davinci.
#
#   bash t2_submit.sh <t2_prep_529878215.tgz | prepared folder>     # unpack, check, submit the array
#   DRY_RUN=1  bash t2_submit.sh <...>      # everything but qsub: prints the command and the node count
#   T2_PROBE=1 bash t2_submit.sh <...>      # ONE node (the first) as a plain job: read its log first
#
# Knobs (environment; the defaults are the notebook's Cell 20 = D-169/D-171 settings with the error bars
# of D-224.2; Gaussian kernel only, D-242):
#   T2_WEIGHTS allen | T2_WEIGHT_KAPPA 1.25 | T2_BUMP_SD 2.0 | T2_STARTS 1.0,1.6 | T2_COV_FINE_FACTOR 32
#   T2_KERNEL_WIDTH fixed (calibrated needs T2_SIGMA_JSON) | T2_TAG t2 | T2_SPECIMEN $ISCRA_PILOT
#   T2_WALLTIME 12:00:00 | T2_MEM 4gb | T2_QUEUE cpu | T2_MAX_NODES (empty = all) | T2_FORCE 0
# Paths: iscra_env.sh (ISCRA_OUT, ISCRA_DIAM_WS, ISCRA_DIAM_ENV).
#
# Writes $ISCRA_OUT/$T2_TAG/{prep/, nodes.txt, run_t2.sh, jobs.txt, fit/node_<id>/}. Then, when the
# array is done: python3 t2_aggregate.py --root $ISCRA_OUT/$T2_TAG [--t1 $ISCRA_OUT/t1/t1_node_counts.csv]
#
# Pass lines (must APPEAR): "[iscra t2] nodes: <n> prepared" and "[iscra t2] submitted: <job id>".
# Exit status: 0 ok; 2 usage; 3 the prepared folder incomplete; 4 the workstream lacks what T2 needs;
# 5 the conda env; 6 qsub refused.
# Pure ASCII, LF line endings (hpc-python-compat).
##########################################################################
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/iscra_env.sh"
ISCRA_TAG=t2

: "${T2_TAG:=t2}"
: "${T2_SPECIMEN:=$ISCRA_PILOT}"
: "${T2_WEIGHTS:=allen}"
: "${T2_WEIGHT_KAPPA:=1.25}"
: "${T2_BUMP_SD:=2.0}"
: "${T2_STARTS:=1.0,1.6}"
: "${T2_COV_FINE_FACTOR:=32}"
: "${T2_KERNEL_WIDTH:=fixed}"
: "${T2_SIGMA_JSON:=}"
: "${T2_WALLTIME:=12:00:00}"
: "${T2_MEM:=4gb}"
: "${T2_QUEUE:=cpu}"
: "${T2_MAX_NODES:=}"
: "${T2_PROBE:=0}"
: "${T2_FORCE:=0}"

SRC="${1:-}"
[ -n "$SRC" ] || iscra_die "usage: bash t2_submit.sh <t2_prep_<S>.tgz | prepared folder>" 2
case "$T2_TAG" in ""|*[!A-Za-z0-9_.-]*) iscra_die "T2_TAG: letters, digits, _ . - only (got '$T2_TAG')" 2 ;; esac
[[ "$T2_WALLTIME" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]] || iscra_die "T2_WALLTIME: HH:MM:SS (got '$T2_WALLTIME')" 2

ROOT="$ISCRA_OUT/$T2_TAG"
FIT="$ROOT/fit"
RUN_FILE="$ROOT/run_t2.sh"
case "$RUN_FILE" in *" "*|*,*) iscra_die "ISCRA_OUT must hold no space or comma (qsub -v): '$ISCRA_OUT'" 2 ;; esac

# --- 1. the prepared nodes -------------------------------------------------
if [ -d "$SRC" ]; then
    PREP="$(cd "$SRC" && pwd)"
elif [ -f "$SRC" ]; then
    PREP="$ROOT/prep"
    mkdir -p "$PREP"
    tar -xzf "$SRC" -C "$PREP"
    iscra_say "unpacked $SRC -> $PREP"
else
    iscra_die "not a file or folder: $SRC" 2
fi
REC="$PREP/cleaning_${T2_SPECIMEN}.json"
[ -f "$REC" ] || iscra_die "missing $REC: not the --out folder of clean_cell.py clean (T2 step 2)" 3
[ -f "$PREP/features_${T2_SPECIMEN}.csv" ] || iscra_die "missing features_${T2_SPECIMEN}.csv in $PREP" 3

# --- 2. the workstream: what T2 relies on ----------------------------------
INFER="$ISCRA_DIAM_WS/scripts/infer_nodes.py"
[ -f "$INFER" ] || iscra_die "no scripts/infer_nodes.py under ISCRA_DIAM_WS=$ISCRA_DIAM_WS" 4
grep -q -- "--cov-fine-factor" "$INFER" || iscra_die "infer_nodes.py lacks --cov-fine-factor (wave 7, D-224): pull sci/diameter-pipeline" 4
grep -q -- '"--nodes"' "$INFER" || iscra_die "infer_nodes.py lacks --nodes (amendment 23): pull sci/diameter-pipeline" 4

ARGS=(--weights "$T2_WEIGHTS" --weight-kappa "$T2_WEIGHT_KAPPA" --bump-sd "$T2_BUMP_SD" --starts "$T2_STARTS"
      --cov-fine-factor "$T2_COV_FINE_FACTOR" --kernel-width "$T2_KERNEL_WIDTH")
if [ "$T2_KERNEL_WIDTH" = "calibrated" ]; then
    [ -f "$T2_SIGMA_JSON" ] || iscra_die "T2_KERNEL_WIDTH=calibrated needs T2_SIGMA_JSON (Cell 23B's sigma_<S>.json)" 2
    ARGS+=(--sigma-json "$T2_SIGMA_JSON")
fi

iscra_activate "$ISCRA_DIAM_ENV"
set -u
mkdir -p "$ROOT" "$FIT"
"$PY" - "$REC" "$ROOT/nodes.txt" "$T2_MAX_NODES" <<'PYEOF'
import json, sys
rec_path, out, cap = sys.argv[1], sys.argv[2], sys.argv[3]
with open(rec_path, encoding="utf-8") as f:
    rec = json.load(f)
ids = [int(i) for i in rec.get("example_ids", [])]
if cap.strip():
    ids = ids[:int(cap)]
with open(out, "w") as f:
    f.write("".join("%d\n" % i for i in ids))
dropped = rec.get("dropped", {}) or {}
print("[iscra t2] nodes: %d prepared (%d dropped at the preparation) -> %s" % (len(ids), len(dropped), out))
PYEOF
N="$(grep -c . "$ROOT/nodes.txt" || true)"
[ "$N" -ge 1 ] || iscra_die "no prepared node in $REC" 3
N_NPZ="$(ls "$PREP"/cleaning_"${T2_SPECIMEN}"_node*.npz 2>/dev/null | wc -l)"
[ "$N_NPZ" -ge "$N" ] || iscra_die "$N nodes listed but $N_NPZ node files (cleaning_<S>_node<id>.npz) in $PREP" 3

# --- 3. the run file: every value %q-quoted, sourced by the job --------------
{
    echo "# written by t2_submit.sh $(date '+%Y-%m-%d %H:%M:%S'); sourced by t2_fit_node.pbs"
    printf 'ISCRA_TESTS=%q\n' "$HERE"
    printf 'ISCRA_OUT=%q\n' "$ISCRA_OUT"
    printf 'ISCRA_DIAM_WS=%q\n' "$ISCRA_DIAM_WS"
    printf 'ISCRA_DIAM_ENV=%q\n' "$ISCRA_DIAM_ENV"
    printf 'T2_PREP=%q\n' "$PREP"
    printf 'T2_FIT=%q\n' "$FIT"
    printf 'T2_NODES=%q\n' "$ROOT/nodes.txt"
    printf 'T2_SPECIMEN=%q\n' "$T2_SPECIMEN"
    printf 'T2_FORCE=%q\n' "$T2_FORCE"
    printf 'T2_ARGS=('; printf '%q ' "${ARGS[@]}"; printf ')\n'
} > "$RUN_FILE"

iscra_say "tests      $HERE (commit $(iscra_commit "$HERE"))"
iscra_say "workstream $ISCRA_DIAM_WS (commit $(iscra_commit "$ISCRA_DIAM_WS"), branch $(iscra_branch "$ISCRA_DIAM_WS"))"
iscra_say "prepared   $PREP ($N nodes, $N_NPZ node files)"
iscra_say "fit        ${ARGS[*]}"
iscra_say "run file   $RUN_FILE"

QSUB=(qsub -N iscra_t2 -q "$T2_QUEUE" -k eo -l "select=1:ncpus=1:mem=$T2_MEM" -l "walltime=$T2_WALLTIME")
if [ "$T2_PROBE" = "1" ]; then
    QSUB+=(-v "T2_RUN_FILE=$RUN_FILE,T2_INDEX=0")
    WHAT="the probe: node $(head -n 1 "$ROOT/nodes.txt") alone"
elif [ "$N" -eq 1 ]; then
    QSUB+=(-v "T2_RUN_FILE=$RUN_FILE,T2_INDEX=0")
    WHAT="one node"
else
    QSUB+=(-J "0-$((N - 1))" -v "T2_RUN_FILE=$RUN_FILE")
    WHAT="an array of $N subjobs, one node and one core each"
fi
QSUB+=("$HERE/t2_fit_node.pbs")
iscra_say "submit     $WHAT"
if [ "${DRY_RUN:-0}" = "1" ]; then
    iscra_say "DRY RUN: ${QSUB[*]}"
    exit 0
fi
JOB="$("${QSUB[@]}")" || iscra_die "qsub refused" 6
echo "$JOB $(date '+%Y-%m-%d %H:%M:%S') $WHAT" >> "$ROOT/jobs.txt"
iscra_say "submitted: $JOB"
