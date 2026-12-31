#!/bin/bash
#PBS -S /bin/bash
#PBS -N davinci_pack
#PBS -q cpu
#PBS -l select=1:ncpus=4,walltime=24:00:00
#PBS -k eo
#
# davinci_pack.sh -- pack what matters on davinci-1 into tars, most important first.
#
#   bash davinci_pack.sh                 LIST only (the default): sizes, git state, and what no tar
#                                        covers. Writes nothing.
#   bash davinci_pack.sh pack 1          write tar 1; then 2, 3, 4 ("pack 1 2 3 4" does all four)
#   bash davinci_pack.sh pack 5          only if the zips of "H01 Data" are not in your OneDrive
#   qsub -v DAVINCI_PACK=1234 davinci_pack.sh     the same as a PBS job (long runs)
#
#   tar 1  fit_results        every fit output: noise fits, twins, passive runs, ISCRA tests
#   tar 2  cells_and_scripts  the rest of "Human Neurons Fitting": Allen cells, loose scripts
#   tar 3  code_logs_envs     TEEG/ without the H01 data, the loose files and run records of
#                             $HOME, the package list of every conda env
#   tar 4  h01_exports        h01/ without the raw skeletons and synapses: P1 exports, tables,
#                             alignment banks
#   tar 5  h01_inputs         h01/neurons and h01/synapses
#
# Output, in $HOME/davinci_migration/: davinci_<n>_<name>.tar.gz (cut into .part000, .part001, ...
# above 10 GB), its .files.txt, and one SHA256SUMS for the check on the laptop.
# Every tar is read back and compared with the disk, content included, before it is listed there.
# Nothing on the cluster is moved, changed or deleted. A tar that is already done is skipped.
# The hidden files of $HOME (.ssh, .git-credentials, .netrc, .bashrc, ...) are never packed.
#
# Knobs (environment): DAVINCI_PACK_OUT (where the tars go), DAVINCI_PACK_SPLIT_GB (10),
# DAVINCI_PACK_LOOSE_MB (500: a loose file of $HOME above this is reported, not packed).
#
# Pure ASCII, LF line endings.

set -uo pipefail
export LC_ALL=C
export GIT_OPTIONAL_LOCKS=0     # git status would otherwise rewrite .git/index

BASE="${DAVINCI_PACK_BASE:-$HOME}"
OUT="${DAVINCI_PACK_OUT:-$BASE/davinci_migration}"
SPLIT_GB="${DAVINCI_PACK_SPLIT_GB:-10}"
LOOSE_MB="${DAVINCI_PACK_LOOSE_MB:-500}"
ME="${USER:-$(id -un)}"

HNF="Human Neurons Fitting"
REPO="TEEG/Towards-EEG"
ENVDIR="davinci_env_lists"
RECORDS=(noise_fit_runs twin_recovery_runs ih_fit_gate_logs diam)
NAMES=("" fit_results cells_and_scripts code_logs_envs h01_exports h01_inputs)

# rebuilt anywhere: NEURON's compiled mechanisms, Python's bytecode
COMMON_EXC=(--exclude=x86_64 --exclude=__pycache__ '--exclude=*.pyc')
# loose files of $HOME that look like a key or a password: reported, never packed
SECRET_NAMES='*.pem|*.ppk|*.key|id_rsa*|id_ed25519*|*token*|*credential*|*password*'

say()   { printf '%s\n' "$*"; }
warn()  { printf 'WARNING: %s\n' "$*"; }
die()   { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
human() { numfmt --to=si --suffix=B --format='%.1f' "${1:-0}" 2>/dev/null || printf '%s B' "${1:-0}"; }

[ -d "$BASE" ] || die "no such folder: $BASE"
case "$(tar --version 2>/dev/null)" in *'GNU tar'*) ;; *) die "this needs GNU tar" ;; esac
case "$SPLIT_GB$LOOSE_MB" in *[!0-9]*) die "DAVINCI_PACK_SPLIT_GB and DAVINCI_PACK_LOOSE_MB are whole numbers" ;; esac
[ "$SPLIT_GB" -ge 1 ] || die "DAVINCI_PACK_SPLIT_GB is at least 1"
case "$OUT/" in "$BASE/TEEG/"*|"$BASE/$HNF/"*|"$BASE/iscra_c_tests/"*) die "the tars cannot go inside a folder they pack: $OUT" ;; esac
if command -v pigz >/dev/null 2>&1; then GZ=(pigz -p 4); else GZ=(gzip); fi
SPLIT_BYTES="${DAVINCI_PACK_SPLIT_BYTES:-$((SPLIT_GB * 1000000000))}"     # bytes: for the tests
LOOSE_BYTES=$((LOOSE_MB * 1000000))

looks_secret() { # NAME
    local pat IFS='|'
    set -f
    # shellcheck disable=SC2254
    for pat in $SECRET_NAMES; do case "$1" in $pat) set +f; return 0 ;; esac; done
    set +f
    return 1
}

# ---- what each tar holds: ITEMS (paths under BASE) and EXC (tar options) -------------------
define_set() { # NUMBER
    local want=() p
    EXC=("${COMMON_EXC[@]}")
    ITEMS=()
    LOOSE=0
    case "$1" in
        1)  want=("$HNF/pipeline_outputs_ih" "$HNF/pipeline_outputs" "$HNF/diameter_survey"
                  "$HNF/diameter_tables" iscra_c_tests) ;;
        2)  want=("$HNF")
            EXC+=("--exclude=$HNF/pipeline_outputs_ih" "--exclude=$HNF/pipeline_outputs"
                  "--exclude=$HNF/diameter_survey" "--exclude=$HNF/diameter_tables"
                  "--exclude=$HNF/allen_cache") ;;
        3)  want=(TEEG "${RECORDS[@]}" "$ENVDIR")
            EXC+=("--exclude=$REPO/h01" "--exclude=$REPO/H01 Data") ;;
        4)  want=("$REPO/h01")
            EXC+=("--exclude=$REPO/h01/neurons/neuron_*" "--exclude=$REPO/h01/synapses") ;;
        5)  want=("$REPO/h01/neurons" "$REPO/h01/synapses") ;;
        *)  die "no tar number '$1': the numbers are 1 to 5" ;;
    esac
    for p in "${want[@]}"; do
        if [ -e "$BASE/$p" ]; then ITEMS+=("$p"); fi
    done
    if [ "$1" -eq 3 ]; then
        while IFS= read -r -d '' p; do
            looks_secret "$p" && continue
            ITEMS+=("$p"); LOOSE=$((LOOSE + 1))
        done < <(cd "$BASE" && find . -maxdepth 1 -type f ! -name '.*' ! -name 'davinci_pack*' \
                     ! -name 'davinci_list*' -size "-$((LOOSE_BYTES + 1))c" -printf '%P\0' | sort -z)
    fi
}

# files and bytes a tar would hold; tar does not read the contents when it writes to /dev/null
measure() { # ITEM... -> "files bytes"
    local err n b
    err=$(mktemp)
    n=$(tar -C "$BASE" "${EXC[@]}" --totals -cvf /dev/null -- "$@" 2>"$err" | grep -vc '/$')
    b=$(sed -n 's/^Total bytes written: \([0-9]*\).*/\1/p' "$err")
    rm -f "$err"
    printf '%s %s\n' "$n" "${b:-0}"
}

row() { printf '        %10s  %8s files  %s\n' "$(human "$2")" "$1" "$3"; }

show_children() { # FOLDER: its entries of 1 MB or more, as the tar would hold them
    local i q nb
    while IFS= read -r -d '' i; do
        read -r q nb <<<"$(measure "$i")"
        [ "$nb" -ge 1000000 ] && [ "$q" -gt 0 ] && row "$q" "$nb" "$i"
    done < <(cd "$BASE" && find "$1" -mindepth 1 -maxdepth 1 -print0 | sort -z)
}

running_jobs() { # how many jobs of yours are in the queue, this one left out
    local own="${PBS_JOBID:-none}"
    qstat -u "$ME" 2>/dev/null | grep -E '^[0-9]+(\[[0-9]*\])?\.' | grep -vcF "${own%%.*}."
}

token_in_config() { # GIT FOLDER: is a password or token written in its config?
    [ "$(git -C "$1" config --local --list 2>/dev/null \
        | grep -cE 'https?://[^/@ ]+:[^/@ ]+@|https?://[^/@ ]{30,}@|gh[pousr]_[A-Za-z0-9]|github_pat_|extraheader=')" -gt 0 ]
}

# ---- LIST -----------------------------------------------------------------------------------
list_all() {
    local n i q nb total=0 jobs g d dirty ahead stash branch top note where
    say "davinci_pack.sh, list only: nothing is written.  $(date '+%Y-%m-%d %H:%M')  $(hostname)"
    jobs=$(running_jobs)
    [ "${jobs:-0}" -gt 0 ] && warn "$jobs job(s) of yours in the queue: pack tar 1 after they end, they write there"
    say
    say "== What each tar would hold (sizes before compression; entries of 1 MB or more)"
    for n in 1 2 3 4 5; do
        define_set "$n"
        if [ "${#ITEMS[@]}" -eq 0 ]; then say "tar $n  ${NAMES[$n]}: nothing found"; continue; fi
        read -r q nb <<<"$(measure "${ITEMS[@]}")"
        printf 'tar %s  %-18s %9s  %8s files\n' "$n" "${NAMES[$n]}" "$(human "$nb")" "$q"
        [ "$n" -le 4 ] && total=$((total + nb))
        case "$n" in
            1|5) for i in "${ITEMS[@]}"; do read -r q nb <<<"$(measure "$i")"; row "$q" "$nb" "$i"; done ;;
            2)   show_children "$HNF" ;;
            3)   [ -e "$BASE/TEEG" ] && show_children TEEG
                 say "                    $LOOSE loose files of \$HOME (logs, scripts, archives), the run records" ;;
            4)   show_children "$REPO/h01" ;;
        esac
    done
    say "tars 1 to 4 together: $(human "$total") before compression"
    say
    say "== Free space for the tars"
    where="$BASE"; [ -d "$OUT" ] && where="$OUT"
    df -h "$where" | sed 's/^/  /'
    say "  (a quota may not show here; DAVINCI_PACK_OUT=<folder> writes the tars elsewhere)"
    say
    say "== Git folders: work that exists only here"
    while IFS= read -r -d '' g; do
        d=$(dirname "$g")
        if ! git -C "$d" rev-parse --git-dir >/dev/null 2>&1; then say "  ${d#"$BASE"/}: git cannot read it"; continue; fi
        branch=$(git -C "$d" symbolic-ref --short -q HEAD || echo detached)
        dirty=$(git -C "$d" status --porcelain 2>/dev/null | wc -l)
        if [ ! -d "$g" ]; then      # a second working copy: its commits and stashes sit in the main clone
            ahead=$(git -C "$d" log --format=%h HEAD --not --remotes 2>/dev/null | wc -l)
            say "  ${d#"$BASE"/} [$branch]: $dirty changed or untracked, $ahead commits on no remote (a worktree)"
            continue
        fi
        ahead=$(git -C "$d" log --format=%h HEAD --branches --not --remotes 2>/dev/null | wc -l)
        stash=$(git -C "$d" stash list 2>/dev/null | wc -l)
        say "  ${d#"$BASE"/} [$branch]: $dirty changed or untracked, $ahead commits on no remote, $stash stashes"
        if token_in_config "$d"; then
            warn "a password or token is written in ${d#"$BASE"/}/.git/config: remove it before that folder goes to OneDrive"
        fi
    done < <(find "$BASE" -maxdepth 5 \( -path "$BASE/.*" -o -path "$OUT" \) -prune -o -name .git -print0 -prune 2>/dev/null | sort -z)
    say
    say "== In \$HOME, but in no tar: your other projects are here, decide on each (measuring, be patient)"
    while IFS= read -r -d '' top; do
        [ "$BASE/$top" = "$OUT" ] && continue
        note=""
        case "$top" in
            "$HNF"|TEEG|iscra_c_tests|"$ENVDIR"|davinci_pack*|davinci_list*) continue ;;
            noise_fit_runs|twin_recovery_runs|ih_fit_gate_logs|diam) continue ;;
            .ssh|.git-credentials|.netrc|.gnupg) say "         -  $top   (secrets: never to OneDrive; make new keys on the next machine)"; continue ;;
            .conda|.cache|.local|.config|.npm|.ipython|.jupyter|.vscode-server|.bash_history|.condarc|.lesshst|.viminfo)
                say "         -  $top   (left out on purpose)"; continue ;;
        esac
        if [ -f "$BASE/$top" ] && [ ! -L "$BASE/$top" ]; then
            case "$top" in
                .*) note="   (hidden file: not packed)" ;;
                *)  if looks_secret "$top"; then note="   (looks like a key or password: not packed)"
                    elif [ "$(stat -c %s "$BASE/$top")" -le "$LOOSE_BYTES" ]; then continue      # in tar 3
                    else note="   (a loose file above $LOOSE_MB MB: not packed)"; fi ;;
            esac
        fi
        printf '  %8s  %s%s\n' "$(du -sh "$BASE/$top" 2>/dev/null | cut -f1)" "$top" "$note"
    done < <(cd "$BASE" && find . -mindepth 1 -maxdepth 1 -printf '%P\0' | sort -z)
    say
    say "== Left out inside the two project folders"
    for i in "$HNF/allen_cache" "$REPO/H01 Data"; do
        [ -e "$BASE/$i" ] && printf '  %8s  %s\n' "$(du -sh "$BASE/$i" 2>/dev/null | cut -f1)" "$i"
    done
    say "  also x86_64/ (nrnivmodl rebuilds it) and __pycache__/"
    say
    say "LIST DONE. Next: bash davinci_pack.sh pack 1"
}

# ---- the package list of every conda env (goes into tar 3) -----------------------------------
write_env_lists() {
    local d e k=0 conda_bin="" dir="$BASE/$ENVDIR"
    conda_bin=$(type -P conda || true)
    [ -z "$conda_bin" ] && [ -x "${CONDA_EXE:-}" ] && conda_bin="$CONDA_EXE"
    [ -z "$conda_bin" ] && [ -x /archive/apps/miniconda/miniconda3/py312_2/bin/conda ] \
        && conda_bin=/archive/apps/miniconda/miniconda3/py312_2/bin/conda
    mkdir -p "$dir" || return 1
    for d in "$BASE"/.conda/envs/*/; do
        [ -d "${d}conda-meta" ] || continue
        e=$(basename "$d")
        # the exact conda packages (name-version-build), read from the env itself
        find "${d}conda-meta" -maxdepth 1 -name '*.json' -printf '%f\n' | sed 's/\.json$//' | sort > "$dir/$e.conda_packages.txt"
        [ -f "${d}conda-meta/history" ] && cp "${d}conda-meta/history" "$dir/$e.conda_history.txt"
        if [ -x "${d}bin/python" ]; then
            "${d}bin/python" -m pip list --format=freeze > "$dir/$e.pip_packages.txt" 2>/dev/null
        fi
        if [ -n "$conda_bin" ]; then
            "$conda_bin" env export -p "${d%/}" --no-builds > "$dir/$e.environment.yml" 2>/dev/null \
                || rm -f "$dir/$e.environment.yml"
        fi
        k=$((k + 1))
    done
    say "  package lists of $k conda env(s) written to $ENVDIR/"
}

# ---- PACK -----------------------------------------------------------------------------------
pack_one() { # NUMBER
    local n="$1" name tarball files rc q nb jobs bytes p k
    name="davinci_${n}_${NAMES[$n]}"
    tarball="$OUT/$name.tar.gz"; files="$OUT/$name.files.txt"
    say
    say "== tar $n: $name"
    if grep -qE "  $name\.tar\.gz(\.part[0-9]+)?\$" "$OUT/SHA256SUMS" 2>/dev/null; then
        say "  done already, skipped (to redo it, delete its lines from SHA256SUMS)"
        return 0
    fi
    if [ "$n" -eq 1 ]; then
        jobs=$(running_jobs)
        [ "${jobs:-0}" -gt 0 ] && warn "$jobs other job(s) of yours in the queue may still be writing results"
    fi
    if [ "$n" -eq 3 ]; then
        write_env_lists || { warn "cannot write $BASE/$ENVDIR"; return 1; }
        [ -d "$BASE/$REPO/.git" ] && token_in_config "$BASE/$REPO" \
            && warn "a password or token is written in $REPO/.git/config: do not put tar 3 on OneDrive as it is"
    fi
    define_set "$n"
    if [ "${#ITEMS[@]}" -eq 0 ]; then say "  nothing found, no tar"; return 0; fi
    read -r q nb <<<"$(measure "${ITEMS[@]}")"
    say "  $q files, $(human "$nb") before compression; packing, then reading back ..."

    rm -f "$tarball" "$tarball".part* "$tarball".tmp*
    tar -C "$BASE" "${EXC[@]}" -cf - -- "${ITEMS[@]}" | "${GZ[@]}" | split -b "$SPLIT_BYTES" -d -a 3 - "$tarball.tmp"
    rc=("${PIPESTATUS[@]}")
    # tar's exit 1 ("file changed as we read it") is settled by the comparison below
    if [ "${rc[0]}" -ge 2 ] || [ "${rc[1]}" -ne 0 ] || [ "${rc[2]}" -ne 0 ]; then
        warn "tar $n FAILED (exit codes: tar ${rc[0]}, gzip ${rc[1]}, write ${rc[2]}): an unreadable file, or no space left"
        rm -f "$tarball".tmp*; return 1
    fi
    cat "$tarball".tmp* | "${GZ[@]}" -dc | tar -C "$BASE" -df - > "$files.diff" 2>&1
    rc=("${PIPESTATUS[@]}")
    if [ "${rc[0]}" -ne 0 ] || [ "${rc[1]}" -ne 0 ] || [ "${rc[2]}" -ne 0 ]; then
        warn "tar $n FAILED: it does not match the disk (a file changed meanwhile?). First lines:"
        head -5 "$files.diff"; rm -f "$tarball".tmp* "$files.diff"; return 1
    fi
    rm -f "$files.diff"
    cat "$tarball".tmp* | "${GZ[@]}" -dc | tar -tvf - > "$files"
    k=$(grep -vc '^d' "$files")
    if [ "$k" -ne "$q" ]; then
        warn "tar $n FAILED: $k files in it, $q expected"; rm -f "$tarball".tmp* "$files"; return 1
    fi

    k=0; bytes=0
    for p in "$tarball".tmp*; do k=$((k + 1)); bytes=$((bytes + $(stat -c %s "$p"))); done
    if [ "$k" -eq 1 ]; then
        mv "$tarball.tmp000" "$tarball" || return 1
        (cd "$OUT" && sha256sum "$name.tar.gz") >> "$OUT/SHA256SUMS" || return 1
        say "  OK: $(human "$bytes"), $q files, same as the disk -> $name.tar.gz"
    else
        for p in "$tarball".tmp*; do mv "$p" "$tarball.part${p##*.tmp}" || return 1; done
        (cd "$OUT" && sha256sum "$name.tar.gz".part*) >> "$OUT/SHA256SUMS" || return 1
        say "  OK: $(human "$bytes") in $k parts, $q files, same as the disk -> $name.tar.gz.part*"
        say "  to unpack: cat $name.tar.gz.part* | tar -xzf -"
    fi
}

# ---- main -----------------------------------------------------------------------------------
if [ "$#" -eq 0 ] && [ -n "${DAVINCI_PACK:-}" ]; then
    # shellcheck disable=SC2046
    set -- pack $(printf '%s' "$DAVINCI_PACK" | grep -o .)
fi
case "${1:-list}" in
    list) list_all ;;
    pack)
        shift
        [ "$#" -ge 1 ] || die "say which: pack 1 (then 2, 3, 4)"
        for n in "$@"; do case "$n" in [1-5]) ;; *) die "no tar number '$n': the numbers are 1 to 5" ;; esac; done
        mkdir -p "$OUT" || die "cannot create $OUT"
        failed=0
        for n in "$@"; do pack_one "$n" || failed=$((failed + 1)); done
        say
        if [ "$failed" -ne 0 ]; then say "PACK ENDED WITH $failed FAILED TAR(S): read the warnings above"; exit 1; fi
        say "PACK DONE. Download the whole folder $OUT"
        ;;
    *) die "unknown command '$1': use 'list' or 'pack <numbers>'" ;;
esac
