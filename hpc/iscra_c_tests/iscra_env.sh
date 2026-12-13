# iscra_env.sh -- settings and helpers shared by the ISCRA Class C test scripts on davinci-1.
#
# SOURCED, never executed:   . "<this folder>/iscra_env.sh"
# Every knob is ISCRA_*; a value set before sourcing wins (": ${VAR:=default}" never overrides).
#
#   ISCRA_ARCHIVE   the archive root: L<n>_exc|inh/specimen_<id>/ (D-281.1)
#   ISCRA_OUT       where every test writes (shared filesystem, never /tmp)
#   ISCRA_DIAM_WS   the diameter workstream folder of a checkout of sci/diameter-pipeline (T2)
#   ISCRA_IH_CODE   the "Ih Fit" folder of a checkout of sci/twins (T3), with x86_64/ compiled
#   ISCRA_DIAM_ENV  conda env of the diameter pipeline on davinci (spine_env, survey_cells.pbs)
#   ISCRA_IH_ENV    conda env of the I_h fit on davinci (prova, submit_ih_fit.sh)
#   ISCRA_PILOT     the pilot specimen (529878215)
#
# Pure ASCII, LF line endings (hpc-python-compat).

: "${ISCRA_ARCHIVE:=/davinci-1/home/ldellamea/Human Neurons Fitting}"
: "${ISCRA_OUT:=/davinci-1/home/ldellamea/iscra_c_tests}"
: "${ISCRA_DIAM_WS:=/davinci-1/home/ldellamea/TEEG/wt-diam/Passive Features/Diameter Re-measurement}"
: "${ISCRA_IH_CODE:=/davinci-1/home/ldellamea/TEEG/wt-twins/Passive Features/HPC script/Ih Fit}"
: "${ISCRA_DIAM_ENV:=spine_env}"
: "${ISCRA_IH_ENV:=prova}"
: "${ISCRA_PILOT:=529878215}"

iscra_say() { echo "[iscra ${ISCRA_TAG:-}] $*"; }
iscra_die() { echo "[iscra ${ISCRA_TAG:-}] FATAL: $1" >&2; exit "${2:-2}"; }

# iscra_activate ENV -- the conda environment, checked by its OUTCOME (sets PY).
# conda's hook and `conda activate` source third-party activate.d / deactivate.d scripts that are not
# `set -u` clean, and on davinci `conda activate spine_env` returns non-zero while activating correctly
# (scripts/pbs/survey_common.sh): -e and -u are off across BOTH the hook and the activate (the hook already
# deactivates; hpc-git-delivery), then restored, and python3 must resolve inside the env (exit 5).
iscra_activate() {
    local env="$1" opts="$-"
    set +eu
    eval "$(conda shell.bash hook 2>/dev/null)"
    conda activate "$env" >/dev/null 2>&1
    case "$opts" in *e*) set -e ;; esac
    case "$opts" in *u*) set -u ;; esac
    PY="$(command -v python3 || true)"
    case "$PY" in
        */envs/"$env"/bin/python3) ;;
        *) iscra_die "conda env '$env' not active: python3 resolves to '${PY:-nothing}'" 5 ;;
    esac
}

# One numerical-library thread per process: T2 runs one process per core; T3's --n-workers are forked
# processes, one per core (the twins' submitter does the same).
iscra_threads_one() {
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
}

# The commit and branch of the checkout that holds a folder ("unknown" outside git).
iscra_commit() { git -C "$1" rev-parse --short=12 HEAD 2>/dev/null || echo unknown; }
iscra_branch() { git -C "$1" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown; }

# Reserved names (paths reference 8.2, 8.4): the login shell exports CODE and ENV_NAME and PBS jobs source
# .bashrc. Set or not, they are never read here; report them so nobody wonders.
for _iscra_n in CODE ROOT ENV_NAME; do
    eval "_iscra_v=\${$_iscra_n:-}"
    if [ -n "$_iscra_v" ]; then
        echo "NOTE: $_iscra_n is set ($_iscra_v) and IGNORED; the knobs are ISCRA_*."
    fi
done
unset _iscra_n _iscra_v
