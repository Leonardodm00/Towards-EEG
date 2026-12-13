#!/bin/bash
# t1_run.sh -- T1 on davinci's login node: the dendrite nodes within 250 um, for every cell of the archive.
# No queue, no cluster time: it reads 68 SWC files (a minute or two in all).
#
#   bash t1_run.sh                        # the archive's cells, outputs in $ISCRA_OUT/t1
#   ISCRA_T1_EXCLUDE=excl.csv bash t1_run.sh    # plus your own exclusions (specimen_id,reason)
#   DRY_RUN=1 bash t1_run.sh              # print the command, run nothing
#
# Pass line (must APPEAR):  [t1] T1 GATE PASS: pilot 529878215 N_dend 8496, N_250 5509 (basal 3141, apical 2368)
# Then send back $ISCRA_OUT/t1/t1_summary.txt and t1_node_counts.csv.
# Exit status: 0 ok; 2 usage; 3 the gate failed (nothing written); 5 the conda env.
# Pure ASCII, LF line endings (hpc-python-compat).
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/iscra_env.sh"
ISCRA_TAG=t1
: "${ISCRA_T1_EXCLUDE:=}"
: "${ISCRA_T1_ENV:=$ISCRA_DIAM_ENV}"

[ -d "$ISCRA_ARCHIVE" ] || iscra_die "archive not found: $ISCRA_ARCHIVE" 2
ARGS=(--archive "$ISCRA_ARCHIVE" --out "$ISCRA_OUT/t1")
[ -n "$ISCRA_T1_EXCLUDE" ] && ARGS+=(--exclude-csv "$ISCRA_T1_EXCLUDE")

iscra_say "archive $ISCRA_ARCHIVE"
iscra_say "tests   $HERE (commit $(iscra_commit "$HERE"), branch $(iscra_branch "$HERE"))"
iscra_say "out     $ISCRA_OUT/t1"
if [ "${DRY_RUN:-0}" = "1" ]; then
    iscra_say "DRY RUN: python3 $HERE/t1_node_counts.py ${ARGS[*]}"
    exit 0
fi
iscra_activate "$ISCRA_T1_ENV"
set -u
iscra_say "python  $PY ($("$PY" --version 2>&1)), env $ISCRA_T1_ENV"
mkdir -p "$ISCRA_OUT/t1"
"$PY" "$HERE/t1_node_counts.py" "${ARGS[@]}" 2>&1 | tee "$ISCRA_OUT/t1/t1_run.log"
