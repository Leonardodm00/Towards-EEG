#!/bin/bash
##########################################################################
# t3_submit.sh -- T3 on davinci: one real-cell ih5 fit with D-267's budget, timed, on 3 L3_exc cells.
#
#   bash t3_submit.sh pick       # login node, no queue: loads the 18 L3_exc cells with the fit's own loader,
#                                # counts the trained sweeps, picks the fewest / a middle / the most
#                                # -> $ISCRA_OUT/t3/t3_cells.csv  (a minute or two)
#   DRY_RUN=1 bash t3_submit.sh submit   # every check, the run file, the qsub lines; nothing submitted
#   bash t3_submit.sh submit     # the 3 picks, 24 cores each (one PBS job per cell)
#   bash t3_submit.sh report     # after the jobs: qstat -fx + the logs -> $ISCRA_OUT/t3/t3_summary.md
#
# Knobs (environment):
#   T3_CELLS       comma-separated ids instead of the picks of t3_cells.csv
#   T3_NCPUS 24    cores per fit = the fit's --n-workers (the handoff: 24)
#   T3_EXTRA_8 1   also the middle cell on 8 cores (the handoff: "if cheap"; D-244 measured 3.0-4.3 on 8)
#   T3_PHASE3_B 0  >0: Phase 3 on the middle cell's 24-core run with that many bootstrap replicates
#                  (a probe of D-006 (iv)/D-007 C5's cost; the fit's own times stay separate)
#   T3_WALLTIME 96:00:00 | T3_MEM (empty: not requested) | T3_QUEUE cpu | T3_GROUP L3_exc
# Paths: iscra_env.sh (ISCRA_ARCHIVE, ISCRA_OUT, ISCRA_IH_CODE, ISCRA_IH_ENV).
#
# Pass lines (must APPEAR): "T3 PICK middle <id>" (pick); "[iscra t3] submitted: <job id> <label>" (submit).
# Exit status: 0 ok; 2 usage; 3 the archive or the picks missing; 4 the code lacks ih5 / D-267's options;
# 5 the conda env; 6 qsub refused; 7 the mechanisms do not build or load.
# Pure ASCII, LF line endings (hpc-python-compat).
##########################################################################
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/iscra_env.sh"
ISCRA_TAG=t3

MODE="${1:-}"
: "${T3_CELLS:=}"
: "${T3_NCPUS:=24}"
: "${T3_EXTRA_8:=1}"
: "${T3_PHASE3_B:=0}"
: "${T3_WALLTIME:=96:00:00}"
: "${T3_MEM:=}"
: "${T3_QUEUE:=cpu}"
: "${T3_GROUP:=L3_exc}"
T3_ROOT="$ISCRA_OUT/t3"
RUN_FILE="$T3_ROOT/run_t3.sh"
PICKS="$T3_ROOT/t3_cells.csv"

case "$MODE" in pick|submit|report) ;; *) iscra_die "usage: bash t3_submit.sh pick|submit|report" 2 ;; esac
case "$RUN_FILE" in *" "*|*,*) iscra_die "ISCRA_OUT must hold no space or comma (qsub -v): '$ISCRA_OUT'" 2 ;; esac
case "$T3_NCPUS" in ""|*[!0-9]*|0*) iscra_die "T3_NCPUS: a positive integer (got '$T3_NCPUS')" 2 ;; esac
[[ "$T3_WALLTIME" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]] || iscra_die "T3_WALLTIME: HH:MM:SS (got '$T3_WALLTIME')" 2
mkdir -p "$T3_ROOT"

if [ "$MODE" = "report" ]; then
    command -v python3 >/dev/null || iscra_die "python3 not found" 5
    exec python3 "$HERE/t3_report.py" --root "$T3_ROOT"
fi

# --- the code: what T3 relies on (sci/twins at or after e05b5ec, D-285) ----------------------------
RIF="$ISCRA_IH_CODE/run_ih_fit.py"
[ -f "$RIF" ] || iscra_die "no run_ih_fit.py under ISCRA_IH_CODE=$ISCRA_IH_CODE" 4
grep -q 'ap.add_argument("--arm", default="ih5"' "$RIF" || iscra_die "run_ih_fit.py's --arm default is not ih5 (D-285): check out sci/twins" 4
grep -q -- '--refine-max-nfev' "$RIF" || iscra_die "run_ih_fit.py lacks --refine-max-nfev (Block 28): check out sci/twins" 4
grep -q '^def refine_trf' "$ISCRA_IH_CODE/local_refine.py" || iscra_die "local_refine.py lacks refine_trf (D-245)" 4
[ -d "$ISCRA_ARCHIVE/$T3_GROUP" ] || iscra_die "no archive group $ISCRA_ARCHIVE/$T3_GROUP" 3

iscra_activate "$ISCRA_IH_ENV"
set -u
iscra_say "code $ISCRA_IH_CODE (commit $(iscra_commit "$ISCRA_IH_CODE"), branch $(iscra_branch "$ISCRA_IH_CODE"))"
iscra_say "python $PY, env $ISCRA_IH_ENV"

if [ "$MODE" = "pick" ]; then
    iscra_threads_one
    "$PY" "$HERE/t3_pick_cells.py" --code-dir "$ISCRA_IH_CODE" --archive-dir "$ISCRA_ARCHIVE/$T3_GROUP" \
        --out "$PICKS" 2>&1 | tee "$T3_ROOT/t3_pick.log"
    exit 0
fi

# --- submit: the cells -------------------------------------------------------------------------------
if [ -n "$T3_CELLS" ]; then
    IFS=',' read -r -a CELLS <<< "$T3_CELLS"
    MIDDLE="${CELLS[$(( (${#CELLS[@]} - 1) / 2 ))]}"
else
    [ -f "$PICKS" ] || iscra_die "no $PICKS: run 'bash t3_submit.sh pick' first, or set T3_CELLS" 3
    CELLS=()
    for k in fewest middle most; do
        sid="$(awk -F, -v k="$k" 'NR > 1 && $2 == k { print $1 }' "$PICKS")"
        [ -n "$sid" ] || iscra_die "no '$k' pick in $PICKS" 3
        CELLS+=("$sid")
    done
    MIDDLE="${CELLS[1]}"
fi
for sid in "${CELLS[@]}"; do
    case "$sid" in ""|*[!0-9]*) iscra_die "not a specimen id: '$sid'" 2 ;; esac
    [ -d "$ISCRA_ARCHIVE/$T3_GROUP/specimen_$sid" ] || iscra_die "no $ISCRA_ARCHIVE/$T3_GROUP/specimen_$sid" 3
done

# --- the mechanisms: built once here, on the login node, never inside three jobs at once --------------
SPECIAL="$ISCRA_IH_CODE/x86_64/special"
need_build=0
if [ ! -x "$SPECIAL" ]; then
    need_build=1
elif [ -n "$(find "$ISCRA_IH_CODE/mod" -maxdepth 1 -name '*.mod' -newer "$SPECIAL" -print 2>/dev/null | head -n 1)" ]; then
    need_build=1
fi
if [ "$need_build" = "1" ]; then
    if [ "${DRY_RUN:-0}" = "1" ]; then
        iscra_say "DRY RUN: x86_64/special missing or stale: would run nrnivmodl mod in $ISCRA_IH_CODE"
    else
        iscra_say "building the mechanisms: (cd $ISCRA_IH_CODE && nrnivmodl mod)"
        ( cd "$ISCRA_IH_CODE" && rm -rf x86_64 && nrnivmodl mod ) > "$T3_ROOT/nrnivmodl.log" 2>&1 \
            || iscra_die "nrnivmodl failed: $T3_ROOT/nrnivmodl.log" 7
    fi
fi
if [ "${DRY_RUN:-0}" != "1" ] || [ "$need_build" = "0" ]; then
    ( cd "$ISCRA_IH_CODE" && "$PY" -c "import sys; from neuron import h; sys.exit(0 if all(hasattr(h, m) for m in ('Ih', 'Ih_human')) else 7)" ) \
        || iscra_die "the mechanisms Ih, Ih_human do not load from $ISCRA_IH_CODE/x86_64" 7
    iscra_say "mechanisms Ih, Ih_human load from $ISCRA_IH_CODE/x86_64"
fi

# --- the CLI contract, checked by run_ih_fit's own parser -----------------------------------------------
( cd "$ISCRA_IH_CODE" && "$PY" - "$HERE" "$ISCRA_IH_CODE" "$T3_NCPUS" "$T3_PHASE3_B" <<'PYEOF'
import sys
here, code, ncpus, p3 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, here)
sys.path.insert(0, code)
import t3_common
import run_ih_fit as R
args = R._parse_args(t3_common.fit_argv("/nonexistent/archive", "/nonexistent/out", code, ncpus, p3))
cfg = R.resolve_arm_config(args)
print("[iscra t3] CLI contract: run_ih_fit's parser accepts T3's arguments: arm %s, n_calls %d, n_initial %d, "
      "refine %s x %d starts, max_nfev %d, workers %d, phase3 %s"
      % (cfg.name, args.n_calls, args.n_initial, args.refine, args.refine_starts, args.refine_max_nfev,
         args.n_workers, args.phase3_subset))
PYEOF
) || iscra_die "run_ih_fit's parser refused T3's arguments" 4

# --- the run file, then one job per (cell, cores) -----------------------------------------------------
{
    echo "# written by t3_submit.sh $(date '+%Y-%m-%d %H:%M:%S'); sourced by t3_fit_cell.pbs"
    printf 'ISCRA_TESTS=%q\n' "$HERE"
    printf 'ISCRA_OUT=%q\n' "$ISCRA_OUT"
    printf 'ISCRA_ARCHIVE=%q\n' "$ISCRA_ARCHIVE"
    printf 'ISCRA_IH_CODE=%q\n' "$ISCRA_IH_CODE"
    printf 'ISCRA_IH_ENV=%q\n' "$ISCRA_IH_ENV"
    printf 'T3_ROOT=%q\n' "$T3_ROOT"
    printf 'T3_GROUP=%q\n' "$T3_GROUP"
} > "$RUN_FILE"

RUNS=()
for sid in "${CELLS[@]}"; do
    p3=0
    if [ "$sid" = "$MIDDLE" ]; then p3="$T3_PHASE3_B"; fi
    RUNS+=("$sid:$T3_NCPUS:$p3")
done
if [ "$T3_EXTRA_8" = "1" ] && [ "$T3_NCPUS" != "8" ]; then RUNS+=("$MIDDLE:8:0"); fi

SEL_MEM=""
[ -n "$T3_MEM" ] && SEL_MEM=":mem=$T3_MEM"
for r in "${RUNS[@]}"; do
    IFS=':' read -r sid nc p3 <<< "$r"
    label="${sid}_n${nc}"
    [ "$p3" != "0" ] && label="${label}_p3b${p3}"
    Q=(qsub -N "iscra_t3_$sid" -q "$T3_QUEUE" -k eo -l "select=1:ncpus=$nc$SEL_MEM" -l "walltime=$T3_WALLTIME"
       -v "T3_RUN_FILE=$RUN_FILE,T3_SID=$sid,T3_NCPUS=$nc,T3_PHASE3_B=$p3,T3_LABEL=$label" "$HERE/t3_fit_cell.pbs")
    if [ "${DRY_RUN:-0}" = "1" ]; then
        iscra_say "DRY RUN: ${Q[*]}"
        continue
    fi
    if [ -f "$T3_ROOT/runs/$label/fit/phase2_results.csv" ]; then
        iscra_say "$label: phase2_results.csv exists, not resubmitted (delete $T3_ROOT/runs/$label to rerun)"
        continue
    fi
    JOB="$("${Q[@]}")" || iscra_die "qsub refused for $label" 6
    echo "$JOB $label $(date '+%Y-%m-%d %H:%M:%S')" >> "$T3_ROOT/jobs.txt"
    iscra_say "submitted: $JOB $label"
done
iscra_say "${#RUNS[@]} run(s): ${RUNS[*]} (id:cores:phase3 replicates)"
