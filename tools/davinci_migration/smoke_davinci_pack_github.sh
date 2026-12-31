#!/bin/bash
# Tests of davinci_pack_github.sh on a stand-in of the davinci home folder. Run as a normal user:
#   bash smoke_davinci_pack_github.sh ./davinci_pack_github.sh /tmp/pack_github_test
set -u
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t
SCRIPT="$(readlink -f "${1:?usage: smoke_davinci_pack_github.sh <davinci_pack_github.sh> <work folder>}")"
W="${2:?work folder}"
PASS=0; FAIL=0
check() { if eval "$2"; then PASS=$((PASS + 1)); echo "  pass  $1"; else FAIL=$((FAIL + 1)); echo "  FAIL  $1   [$2]"; fi; }
text() { mkdir -p "$(dirname "$1")"; printf '%s\n' "${2:-content of $1}" > "$1"; }
blob() { mkdir -p "$(dirname "$2")"; head -c "$1" /dev/urandom > "$2"; }

rm -rf "$W"; mkdir -p "$W/tmp"; W="$(readlink -f "$W")"
H="$W/home"; R="$H/TEEG/Towards-EEG"; HNF="$H/Human Neurons Fitting"; mkdir -p "$H/TEEG"
IH="Passive Features/HPC script/Ih Fit"
# ---- the clone: one unpushed branch of its own root, one commit ahead of a pushed branch
git init -q --bare "$W/origin.git"; git init -q -b main "$R"
printf '/h01/\n.roadmap/\n' > "$R/.gitignore"; text "$R/$IH/fit.py" "print(1)"; text "$R/h01_code/run.py" "print(2)"
git -C "$R" add -A; git -C "$R" commit -qm one; git -C "$R" remote add origin "$W/origin.git"
git -C "$R" push -q origin main; for b in sci/twins camp; do git -C "$R" branch -q "$b"; git -C "$R" push -q origin "$b"; done
git -C "$R" checkout -q camp; text "$R/h01_code/probe.pbs" "echo probe"; git -C "$R" add -A; git -C "$R" commit -qm "probe_net fix"; git -C "$R" checkout -q main
p=""; for i in 1 2 3 4 5; do
    t=$(printf '100644 blob %s\tm%s.json\n' "$(echo "{\"job\": $i}" | git -C "$R" hash-object -w --stdin)" "$i" | git -C "$R" mktree)
    p=$(git -C "$R" commit-tree "$t" ${p:+-p "$p"} -m "roadmap: S7 $i done"); done
git -C "$R" update-ref refs/heads/hpc-status "$p"
# ---- untracked, ignored, edited
text "$R/$IH/noise_L3.csv" "sigma,rho"; text "$R/$IH/noise_L3_v2.log"; text "$R/h01_code/logs/p1.log"
text "$R/$IH/x86_64/special"; blob 3000 "$R/H01 Data/Reconstructed neurons-1.zip"; blob 3000 "$R/h01/neurons/neuron_1.csv"
git -C "$R" worktree add -q "$H/TEEG/Towards-EEG-twins" sci/twins; echo "print(11)" >> "$H/TEEG/Towards-EEG-twins/$IH/fit.py"
git -C "$R" worktree add -q --detach "$H/TEEG/wt-x" main; text "$H/TEEG/wt-x/new.py" "print(3)"; git -C "$H/TEEG/wt-x" add -A; git -C "$H/TEEG/wt-x" commit -qm "on no branch"
# ---- the sweep: a plain folder
S="$H/TEEG/Spines"
for f in run_cylinder_sweep.py cylinder_sweep.pbs environment.yml README_cylinder_sweep.md; do text "$S/$f"; done
for i in 0 1 2; do blob 4000 "$S/results/cylinder_sweep01/task_0000$i.npz"; done
blob 4000 "$S/results/cylinder_sweep01/cylinder_sweep01_merged.npz"; blob 4000 "$S/results/cylinder_sweep01/g_table_cyl.png"
text "$S/results/cylinder_sweep01/r_report.html"; text "$S/cylsweep.o123.0"; blob 4000 "$S/cylinder_sweep.tar.gz"; blob 4000 "$S/files.zip"
# ---- the data folder and the home folder
text "$HNF/passive_fitting_hpc_fixed.py"; text "$HNF/Synthetic Test/submit_all_cohorts.sh"; text "$HNF/mod files/Ih.mod"
text "$HNF/L3_exc/specimen_1/note.py"; text "$HNF/pipeline_outputs/dt01/run.py"; text "$HNF/pipeline_outputs_ih/tw8/run.py"; text "$HNF/x86_64/a.py"
text "$HNF/big.ipynb"; head -c 6000000 /dev/zero | tr '\0' 'x' >> "$HNF/big.ipynb"
text "$H/passive_fitting_hpc.py"; text "$H/davinci_pack.sh"; text "$H/notes.txt"; text "$H/.bashrc" "export A=1"
# ---- files that must never reach a public repository (every value here is made up)
FAKE="fake$(printf 'A1%.0s' $(seq 1 14))"
text "$HNF/cave_client.py" "client = CAVEclient('h01', auth_token=\"$FAKE\")"
text "$S/fetch.py" "client.auth.save_token(token='$FAKE')"
text "$H/clone.sh" "git clone https://me:$FAKE@github.com/x/y.git"
text "$R/h01_code/gh.txt" "ghp_$FAKE"
printf -- '-----BEGIN OPENSSH PRIVATE KEY-----\n%s\n' "$FAKE" > "$R/h01_code/deploy_key"
# ---- and ordinary code that only talks about tokens: must be kept
text "$HNF/tokenizer.py" "token = tokenizer.next_token(stream)  # token: the next word"
text "$HNF/args.py" "p.add_argument('--password-file', help='path')"

snap() { (cd "$H" && find . -path ./davinci_migration -prune -o -type f -printf '%p %s %T@\n' | sort | sha256sum; find . -path ./davinci_migration -prune -o -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum); }
run() { env -i GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null HOME="$1" PATH=/usr/bin:/bin TMPDIR="$W/tmp" CODE="/x y" ROOT=/r ENV_NAME=e "${@:2}" bash "$SCRIPT"; }
before=$(snap); run "$H" > "$W/out.txt" 2>&1; rc=$?; after=$(snap)
T="$H/davinci_migration/davinci_for_github.tar.gz"; X="$W/x"; mkdir -p "$X"; tar -C "$X" -xzf "$T"; X="$X/davinci_for_github"
cat "$W/out.txt"
check "ends with OK and exit 0" '[ $rc -eq 0 ] && tail -1 "$W/out.txt" | grep -q "^OK: .*davinci_for_github.tar.gz"'
check "nothing on the disk changed, no temporary folder left" '[ "$before" = "$after" ] && [ -z "$(ls -A "$W/tmp")" ]'
check "the printed number of files is the real one" '[ "$(sed -n "s/^OK: \([0-9]*\) files.*/\1/p" "$W/out.txt")" -eq "$(find "$X" -type f ! -name LEFT_OUT.txt | wc -l)" ]'
check "untracked files are in, byte for byte" 'cmp -s "$R/$IH/noise_L3.csv" "$X/TEEG/Towards-EEG/files/$IH/noise_L3.csv" && [ -f "$X/TEEG/Towards-EEG/files/$IH/noise_L3_v2.log" ] && [ -f "$X/TEEG/Towards-EEG/files/h01_code/logs/p1.log" ]'
check "H01 data, ignored and compiled files are not" '! find "$X" | grep -qE "H01 Data|/h01/|x86_64|/\.git"'
check "a tracked file edited in the worktree is in" 'grep -q "print(11)" "$X/TEEG/Towards-EEG-twins/files/$IH/fit.py"'
check "an unchanged tracked file is not" '[ ! -e "$X/TEEG/Towards-EEG/files/$IH/fit.py" ]'
check "the sweep: scripts, notes, tables, figures" 'for f in run_cylinder_sweep.py cylinder_sweep.pbs environment.yml README_cylinder_sweep.md results/cylinder_sweep01/cylinder_sweep01_merged.npz results/cylinder_sweep01/g_table_cyl.png; do cmp -s "$S/$f" "$X/TEEG/Spines/$f" || exit 1; done'
check "the sweep: no task file, log, page or archive" '! find "$X/TEEG/Spines" | grep -qE "task_|\.o123|\.html|\.tar\.gz|\.zip"'
check "the scripts that ran outside the clone" '[ -f "$X/scripts/Human Neurons Fitting/passive_fitting_hpc_fixed.py" ] && [ -f "$X/scripts/Human Neurons Fitting/Synthetic Test/submit_all_cohorts.sh" ] && [ -f "$X/scripts/Human Neurons Fitting/mod files/Ih.mod" ] && [ -f "$X/scripts/home/passive_fitting_hpc.py" ]'
check "no cell, no fit output, no pack script, no hidden file" '! find "$X/scripts" | grep -qE "specimen_|pipeline_outputs|davinci_pack|bashrc|notes.txt"'
check "a file above the limit is named and left out" '! find "$X" | grep -q big.ipynb && grep -q "above 5000 kB.*big.ipynb" "$W/out.txt"'
check "no secret in the file, not even its value on the screen" '! grep -rq "$FAKE" "$X" && ! grep -q "$FAKE" "$W/out.txt"'
check "the five files with a secret are named" '[ "$(grep -c "SEEMS TO HOLD A KEY" "$X/LEFT_OUT.txt")" -eq 5 ]'
check "code that only talks about tokens is kept" '[ -f "$X/scripts/Human Neurons Fitting/tokenizer.py" ] && [ -f "$X/scripts/Human Neurons Fitting/args.py" ]'
# ---- the other end: a fresh clone takes the commits and pushes them
git clone -q "$W/origin.git" "$W/fresh"; b="$X/TEEG/Towards-EEG/unpushed.bundle"
git -C "$W/fresh" fetch -q "$b" "refs/heads/*:refs/heads/*" 2>"$W/fetch.txt"
check "the branches come back whole from the file" '[ "$(git -C "$W/fresh" log --oneline hpc-status | wc -l)" -eq 5 ] && [ "$(git -C "$W/fresh" rev-parse hpc-status camp)" = "$(git -C "$R" rev-parse hpc-status camp)" ]'
check "branches that GitHub already has are not in it" '[ "$(git -C "$W/fresh" bundle list-heads "$b" | wc -l)" -eq 2 ]'
git -C "$W/fresh" push -q origin hpc-status camp
check "and they can be pushed" '[ "$(git --git-dir="$W/origin.git" rev-parse hpc-status camp)" = "$(git -C "$R" rev-parse hpc-status camp)" ]'
check "a commit on no branch is in too" 'git -C "$W/fresh" fetch -q "$X/TEEG/wt-x/unpushed.bundle" HEAD:nobranch && git -C "$W/fresh" log --format=%s nobranch | grep -q "on no branch"'
# ---- again, and the other cases
run "$H" > "$W/out2.txt" 2>&1; check "a second run replaces the file" '[ "$(tar -tzf "$T" | sort | sha256sum)" = "$(cd "$W/x" && find davinci_for_github \( -type d -printf "%p/\n" -o -print \) | sort | sha256sum)" ]'
mkdir -p "$W/empty"; run "$W/empty" > "$W/out3.txt" 2>&1; check "an empty home: nothing to send, exit 0, nothing written" '[ $? -eq 0 ] && grep -q "Nothing to send" "$W/out3.txt" && [ -z "$(ls -A "$W/empty")" ]'
run "$H" DAVINCI_PACK_OUT=/proc/nowhere > "$W/out4.txt" 2>&1; rc=$?; check "an output folder that cannot be made: says so, fails" '[ $rc -ne 0 ] && grep -q "ERROR" "$W/out4.txt" && ! grep -q "^OK" "$W/out4.txt"'
echo; echo "$PASS passed, $FAIL failed"; [ "$FAIL" -eq 0 ]
