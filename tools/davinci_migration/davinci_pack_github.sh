#!/bin/bash
# davinci_pack_github.sh -- what davinci has and GitHub lacks, in one small file to send to the chat
# that pushes it (D-287, D-288): a push from davinci failed at the GitHub login on 2026-09-16.
#
#   bash davinci_pack_github.sh      writes $HOME/davinci_migration/davinci_for_github.tar.gz
#
# What goes in, under davinci_for_github/:
#   TEEG/<clone>/unpushed.bundle   the commits of its branches that no remote has (a git bundle)
#   TEEG/<clone>/files/            its files that git does not track (and does not ignore), and the
#                                  tracked ones that were edited; "H01 Data" and x86_64 left out
#   TEEG/Spines/                   the cylinder sweep: scripts, notes, collected tables and figures;
#                                  not the per-task results (task_*.npz) nor the job logs
#   scripts/                       the scripts of "Human Neurons Fitting" and the loose ones of $HOME,
#                                  to compare with the repository; no cell data, no fit output
#   LEFT_OUT.txt                   what was left out, and why
# Never in it: a file above 5 MB, an archive, compiled code, and, since the repository is public, a
# file that seems to hold a key, a password or a token (it is named, its content is not printed).
#
# It only reads: nothing on the cluster is changed except that one output file.
# Knobs: DAVINCI_PACK_OUT (the output folder), DAVINCI_PACK_GH_MAX_KB (5000).
#
# Pure ASCII, LF line endings.

set -uo pipefail
export LC_ALL=C
export GIT_OPTIONAL_LOCKS=0

BASE="${DAVINCI_PACK_BASE:-$HOME}"
OUT="${DAVINCI_PACK_OUT:-$BASE/davinci_migration}"
MAX_KB="${DAVINCI_PACK_GH_MAX_KB:-5000}"
SEND_MB=25                      # above this the file may be too large for the chat: said, not refused
HNF="Human Neurons Fitting"
NAME=davinci_for_github

say()   { printf '%s\n' "$*"; }
warn()  { printf 'WARNING: %s\n' "$*"; }
die()   { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
human() { numfmt --to=si --suffix=B --format='%.1f' "${1:-0}" 2>/dev/null || printf '%s B' "${1:-0}"; }

[ -d "$BASE" ] || die "no such folder: $BASE"
case "$MAX_KB" in ''|*[!0-9]*) die "DAVINCI_PACK_GH_MAX_KB is a whole number" ;; esac
command -v git >/dev/null 2>&1 || die "git is not on the PATH"

work=$(mktemp -d) || die "cannot make a temporary folder"
trap 'rm -rf "$work"' EXIT
S="$work/$NAME"; mkdir -p "$S"; : > "$S/LEFT_OUT.txt"

# a key block, a known token form, or a quoted value given to something called token, password, ...
SECRET_RE='-----BEGIN [A-Z ]*PRIVATE KEY-----'
SECRET_RE="$SECRET_RE|(gh[pousr]|hf|glpat|sk)[_-][A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}"
SECRET_RE="$SECRET_RE|(token|passw(or)?d|secret|api_?key)[a-z_]*[\"']?[[:space:]]*[:=(][^\"'#]{0,40}[\"'][^\"'[:space:]]{12,}[\"']"
SECRET_RE="$SECRET_RE|https?://[^/@[:space:]\"']+:[^/@[:space:]\"']+@"

N=0; B=0
left_out() { printf '%s\t%s\n' "$2" "${1#"$BASE"/}" >> "$S/LEFT_OUT.txt"; }

take() { # FILE, PATH IN THE TAR
    local size
    [ -f "$1" ] && [ ! -L "$1" ] || return 0
    [ -r "$1" ] || { left_out "$1" "unreadable"; return 0; }
    size=$(stat -c %s "$1")
    if [ "$size" -gt $((MAX_KB * 1000)) ]; then left_out "$1" "above $MAX_KB kB"; return 0; fi
    case "${1##*/}" in
        *.tar|*.tar.gz|*.tgz|*.zip|*.gz|*.bz2|*.xz|*.7z) left_out "$1" "an archive"; return 0 ;;
        *.pyc|*.o|*.so|*.a) return 0 ;;
        *.pem|*.ppk|*.key|id_rsa*|id_ed25519*|*credential*) left_out "$1" "its name says key"; return 0 ;;
    esac
    if grep -aqiE -e "$SECRET_RE" -- "$1"; then left_out "$1" "SEEMS TO HOLD A KEY OR TOKEN"; return 0; fi
    mkdir -p "$S/$(dirname "$2")" && cp -p -- "$1" "$S/$2" || die "cannot copy $1 (no space in ${TMPDIR:-/tmp}?)"
    N=$((N + 1)); B=$((B + size))
}

group() { say "  $(printf '%5d files  %9s' $((N - n0)) "$(human $((B - b0)))")   $1"; }

say "davinci_pack_github.sh: what davinci has and GitHub lacks.  $(date '+%Y-%m-%d %H:%M')  $(hostname)"

# ---- 1. every git working copy in TEEG/ --------------------------------------------------------
for d in "$BASE"/TEEG/*/; do
    d="${d%/}"; [ -e "$d/.git" ] || continue
    rel="TEEG/${d##*/}"; n0=$N; b0=$B
    if ! git -C "$d" rev-parse --verify -q HEAD >/dev/null 2>&1; then warn "git cannot read $rel: it is in tar 3 only"; continue; fi
    refs=()
    if [ -d "$d/.git" ]; then       # the main clone holds the branches of its worktrees too
        while IFS= read -r b; do
            c=$(git -C "$d" rev-list --count "$b" --not --remotes)
            if [ "$c" -gt 0 ]; then refs+=("$b"); say "  $(printf '%5d commits' "$c")            $rel, branch ${b#refs/heads/}"; fi
        done < <(git -C "$d" for-each-ref --format='%(refname)' refs/heads)
        c=$(git -C "$d" stash list | wc -l)
        [ "$c" -gt 0 ] && warn "$rel has $c stash(es): they are in tar 3 only"
    fi
    c=$(git -C "$d" rev-list --count HEAD --not --branches --remotes)
    if [ "$c" -gt 0 ]; then refs+=(HEAD); say "  $(printf '%5d commits' "$c")            $rel, on no branch"; fi
    if [ "${#refs[@]}" -gt 0 ]; then
        mkdir -p "$S/$rel"
        if ! git -C "$d" bundle create "$S/$rel/unpushed.bundle" "${refs[@]}" --not --remotes >"$work/git.txt" 2>&1 \
           || ! git -C "$d" bundle verify "$S/$rel/unpushed.bundle" >"$work/git.txt" 2>&1; then
            cat "$work/git.txt"; die "the unpushed commits of $rel could not be written"
        fi
        N=$((N + 1)); B=$((B + $(stat -c %s "$S/$rel/unpushed.bundle")))
    fi
    while IFS= read -r -d '' f; do
        case "/$f" in "/H01 Data/"*|*/x86_64/*|*/__pycache__/*) continue ;; esac
        take "$d/$f" "$rel/files/$f"
    done < <(git -C "$d" ls-files -z --others --exclude-standard; git -C "$d" diff --name-only --diff-filter=d -z HEAD)
    group "$rel (unpushed commits, untracked and edited files)"
done

# ---- 2. the cylinder sweep: a plain folder, not a clone ----------------------------------------
if [ -d "$BASE/TEEG/Spines" ] && [ ! -e "$BASE/TEEG/Spines/.git" ]; then
    n0=$N; b0=$B
    while IFS= read -r -d '' f; do take "$f" "${f#"$BASE"/}"; done < <(
        find "$BASE/TEEG/Spines" \( -name __pycache__ -o -name .git -o -name .ipynb_checkpoints \) -prune -o \
             -type f ! -name 'task_*.npz' ! -name '*.o[0-9]*' ! -name '*.e[0-9]*' ! -name '*.html' -print0 | sort -z)
    group "TEEG/Spines (the cylinder sweep, without its per-task results)"
fi

# ---- 3. the scripts that ran outside the clone, to compare with the repository -----------------
n0=$N; b0=$B
SCRIPTS=( -name '*.py' -o -name '*.sh' -o -name '*.pbs' -o -name '*.slurm' -o -name '*.mod' -o -name '*.ipynb' )
if [ -d "$BASE/$HNF" ]; then
    while IFS= read -r -d '' f; do take "$f" "scripts/${f#"$BASE"/}"; done < <(
        find "$BASE/$HNF" \( -name 'specimen_*' -o -name 'pipeline_outputs*' -o -name x86_64 -o -name allen_cache \
             -o -name diameter_survey -o -name diameter_tables -o -name __pycache__ -o -name .git \
             -o -name .ipynb_checkpoints -o -name site-packages \) -prune -o -type f \( "${SCRIPTS[@]}" \) -print0 | sort -z)
fi
while IFS= read -r -d '' f; do take "$f" "scripts/home/${f##*/}"; done < <(
    find "$BASE" -maxdepth 1 -type f ! -name '.*' ! -name 'davinci_pack*' \( "${SCRIPTS[@]}" \) -print0 | sort -z)
group "scripts of $HNF/ and of your home folder"

# ---- write it, read it back ---------------------------------------------------------------------
say
if [ -s "$S/LEFT_OUT.txt" ]; then
    say "Left out ($(wc -l < "$S/LEFT_OUT.txt")); they stay in tars 1 to 3:"
    head -20 "$S/LEFT_OUT.txt" | sed 's/^/  /'
    [ "$(wc -l < "$S/LEFT_OUT.txt")" -gt 20 ] && say "  ... the rest is in LEFT_OUT.txt, inside the file"
fi
if [ "$N" -eq 0 ]; then say "Nothing to send: GitHub has everything this script looks at."; exit 0; fi
mkdir -p "$OUT" || die "cannot make $OUT"
tarball="$OUT/$NAME.tar.gz"
if ! tar -C "$work" -czf "$tarball.tmp" "$NAME" || ! gzip -t "$tarball.tmp"; then
    rm -f "$tarball.tmp"; die "$tarball could not be written (no space left?)"
fi
k=$(tar -tzf "$tarball.tmp" | grep -vc '/$')
[ "$k" -eq $((N + 1)) ] || { rm -f "$tarball.tmp"; die "$k files in the tar, $((N + 1)) expected"; }
mv "$tarball.tmp" "$tarball" || die "cannot write $tarball"
size=$(stat -c %s "$tarball")
[ "$size" -gt $((SEND_MB * 1000000)) ] && warn "$(human "$size") may be too large for the chat: try DAVINCI_PACK_GH_MAX_KB=500"
say "OK: $N files, $(human "$size") -> $tarball"
