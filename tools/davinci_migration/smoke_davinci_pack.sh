#!/bin/bash
# Tests of davinci_pack.sh on a stand-in of the davinci home folder. Run as a normal user:
#   bash smoke_davinci_pack.sh ./davinci_pack.sh /tmp/pack_test
set -u
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
SCRIPT="${1:?usage: smoke_davinci_pack.sh <davinci_pack.sh> <work folder>}"
W="${2:?work folder}"
PASS=0; FAIL=0
ok()  { PASS=$((PASS + 1)); echo "  pass  $1"; }
bad() { FAIL=$((FAIL + 1)); echo "  FAIL  $1"; }
check() { if eval "$2"; then ok "$1"; else bad "$1   [$2]"; fi; }

H="$W/home"; STUB="$W/stub"; rm -rf "$W"; mkdir -p "$H" "$STUB"
HNF="$H/Human Neurons Fitting"; R="$H/TEEG/Towards-EEG"
blob() { mkdir -p "$(dirname "$2")"; head -c "$1" /dev/urandom > "$2"; }
text() { mkdir -p "$(dirname "$1")"; echo "${2:-content of $1}" > "$1"; }

# ---- fit outputs, cells, loose scripts
for t in tw1 tw4 tw8; do
  text "$HNF/pipeline_outputs_ih/twin_recovery/$t/L3_exc/recovery_extras.csv"
  blob 200000 "$HNF/pipeline_outputs_ih/twin_recovery/$t/L3_exc/sensitivity/bundles_9.npz"
  text "$HNF/pipeline_outputs_ih/twin_recovery/$t/L3_exc/logs/twin_9[0].pbsserver01.log"
done
text "$HNF/pipeline_outputs_ih/noise_fit/nf2/L3_exc/cells/specimen_1.json"
text "$HNF/pipeline_outputs/dt01ls60/L3_exc/phase2_results.csv"
for g in L2_exc L3_exc L3_inh; do for s in 1 2; do
  blob 700000 "$HNF/$g/specimen_$s/ls_sweeps.npz"; text "$HNF/$g/specimen_$s/metadata.json"
done; done
text "$HNF/passive_fitting_hpc_fixed.py"; text "$HNF/passive_fitting_hpc_fixed.py.orig.bak"
text "$HNF/Eyal/pipeline_outputs/eyal2016/phase2_results.csv"          # same name one level down: must be kept
text "$HNF/Eyal/Eyal 2016 Adapter/tools/patch_eyal_support.py"
text "$HNF/Synthetic Test/Human_based/submit_all_cohorts.sh"
text "$HNF/Synthetic Test/Human_based/x86_64/special"
text "$HNF/pipeline_outputs_smoketest/phase2_results.csv"               # a longer name: must be kept
text "$HNF/__pycache__/a.cpython-312.pyc"
blob 300000 "$HNF/allen_cache/1/x.img"
# ---- the clone, a worktree, unpushed work, a stash, H01 data
git init -q --bare "$W/origin.git"
git init -q -b main "$R"; git -C "$R" config user.email t@t; git -C "$R" config user.name t
echo '/h01/' > "$R/.gitignore"; text "$R/h01_code/run_p1_export.py"; git -C "$R" add -A; git -C "$R" commit -qm one
git -C "$R" remote add origin "$W/origin.git"; git -C "$R" push -q origin main; git -C "$R" branch -q sci/twins; git -C "$R" push -q origin sci/twins
git -C "$R" worktree add -q "$H/TEEG/Towards-EEG-twins" sci/twins
text "$R/h01_code/only_here.py"; git -C "$R" add -A; git -C "$R" commit -qm "never pushed"
echo edit >> "$R/h01_code/run_p1_export.py"; git -C "$R" stash -q
echo edit2 >> "$R/h01_code/run_p1_export.py"; text "$R/h01_code/logs/p1_L3exc.log"
mkdir -p "$R/h01_code/stage1"; ln -s ../run_p1_export.py "$R/h01_code/stage1/link.py"
for c in 11 12; do
  text "$R/h01/neurons/neuron_$c.csv"; text "$R/h01/synapses/neuron_${c}_synapses.csv"
  text "$R/h01/p1/$c/neuron_${c}_aligned.hoc"; text "$R/h01/p1_inh_SST/$c/neuron_${c}_phi.csv"
done
text "$R/h01/neurons/alignment_metadata_L3.csv"; text "$R/h01/soma_census.csv"; text "$R/h01/p1/manifests/L3_exc.csv"
blob 100000 "$R/H01 Data/neurons.zip"
text "$H/TEEG/Spines/results/cylinder_sweep01/task_00000.npz"
# ---- $HOME itself
text "$H/noise_fit.o2098689"; text "$H/twin_recovery.e2103549.3"; text "$H/passive_fitting_hpc.py"; text "$H/tw8_results.tar.gz"
text "$H/name with space.txt"; text "$H/noise_fit_runs/nf2.env"; text "$H/twin_recovery_runs/tw8.env"; text "$H/ih_fit_gate_logs/a/gate.log"
text "$H/iscra_c_tests/t1/t1_node_counts.csv"; text "$H/diam/config.json"
text "$H/.ssh/id_ed25519" SECRET1; text "$H/.git-credentials" SECRET2; text "$H/.netrc" SECRET3; text "$H/.bashrc" SECRET4
text "$H/mykey.pem" SECRET5; text "$H/github_token.txt" SECRET6
blob 3000000 "$H/huge_loose.bin"
text "$H/SBI/Sbi-extractor/model.pt"; git init -q "$H/SBI/Sbi-extractor"
text "$H/Deep_bio/x.py"
for e in spine_env prova; do
  text "$H/.conda/envs/$e/conda-meta/numpy-2.5.3-py312_0.json"; text "$H/.conda/envs/$e/conda-meta/history" "# cmd: conda create -n $e"
  mkdir -p "$H/.conda/envs/$e/bin"; printf '#!/bin/bash\necho "numpy==2.5.3"\n' > "$H/.conda/envs/$e/bin/python"; chmod +x "$H/.conda/envs/$e/bin/python"
done
# ---- stubs
printf '#!/bin/bash\n[ "$1 $2" = "env export" ] || exit 3\necho "name: $(basename "$4")"\n' > "$STUB/conda"
printf '#!/bin/bash\ncat "%s/queue" 2>/dev/null\n' "$W" > "$STUB/qstat"; chmod +x "$STUB"/*
run() { env -i GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null HOME="$H" USER=ldellamea PATH="$STUB:${OLDTAR:+$OLDTAR:}/usr/bin:/bin" CODE="/x y" ROOT=/r ENV_NAME=sbi_export OUT=/nope BASE=/nope "${EXTRA[@]}" bash "$SCRIPT" "$@"; }
EXTRA=(A=1); M="$H/davinci_migration"
state() { (cd "$H" && find . -printf '%p %s %T@ %m\n' | sort | sha256sum); }

echo "1. LIST"
S0=$(state); L=$(run); rc=$?; S1=$(state); echo "$L" > "$W/list.txt"
check "list exits 0 and ends with its marker" '[ $rc -eq 0 ] && grep -q "^LIST DONE" "$W/list.txt"'
check "list changes nothing on disk" '[ "$S0" = "$S1" ]'
check "unpushed commit, stash and changed files of the clone are seen" 'grep -qE "TEEG/Towards-EEG \[main\]: [1-9][0-9]* changed or untracked, 1 commits on no remote, 1 stashes" "$W/list.txt"'
check "the worktree is listed, clean, without the main clone's stash and commits" 'grep -q "TEEG/Towards-EEG-twins \[sci/twins\]: 0 changed or untracked, 0 commits on no remote (a worktree)" "$W/list.txt"'
check "other projects are shown as in no tar" 'grep -qE "  SBI$" "$W/list.txt" && grep -qE "  Deep_bio$" "$W/list.txt"'
check "secrets are named as never packed" 'grep -q "\.ssh   (secrets" "$W/list.txt" && grep -q "mykey.pem   (looks like" "$W/list.txt"'
check "no job warning with an empty queue" '! grep -q "in the queue" "$W/list.txt"'
printf '\npbsserver01:\nJob ID  Username\n------\n2103549[].pbss* ldellame cpu twin\n2103550.pbsser* ldellame cpu m\n' > "$W/queue"
run > "$W/list2.txt"; check "running jobs are counted (truncated user names, array ids)" 'grep -q "2 job(s) of yours" "$W/list2.txt"'
EXTRA=(PBS_JOBID=2103550.pbsserver01); run > "$W/list3.txt"; check "its own PBS job is not counted" 'grep -q "1 job(s) of yours" "$W/list3.txt"'
EXTRA=(A=1); rm "$W/queue"
git -C "$R" remote set-url origin "https://me:ghp_abc123@github.com/x/y.git"; run > "$W/list4.txt"
check "a token in .git/config is reported, and not printed" 'grep -q "password or token is written in TEEG/Towards-EEG/.git/config" "$W/list4.txt" && ! grep -q ghp_abc "$W/list4.txt"'
git -C "$R" remote set-url origin "$W/origin.git"

echo "2. PACK 1 2 3 4 5"
EXTRA=(DAVINCI_PACK_LOOSE_MB=2); run pack 1 2 3 4 5 > "$W/pack.txt" 2>&1; rc=$?
check "pack exits 0 with five OK lines" '[ $rc -eq 0 ] && [ "$(grep -c "^  OK: " "$W/pack.txt")" -eq 5 ] && grep -q "^PACK DONE" "$W/pack.txt"'
check "checksums verify" '(cd "$M" && sha256sum --quiet -c SHA256SUMS)'
check "no temporary file left" '[ -z "$(find "$M" -name "*.tmp*" -o -name "*.diff")" ]'
X="$W/extract"; mkdir -p "$X"; for f in "$M"/*.tar.gz; do tar -C "$X" -xzf "$f"; done
( cd "$H" && find . \( -path ./davinci_migration -o -path './.*' -o -path ./SBI -o -path ./Deep_bio -o -path './Human Neurons Fitting/allen_cache' -o -path './TEEG/Towards-EEG/H01 Data' -o -name x86_64 -o -name __pycache__ \) -prune -o ! -type d -print | sort ) | grep -vE '^\./(mykey.pem|github_token.txt|huge_loose.bin)$' > "$W/want.txt"
( cd "$X" && find . ! -type d -print | sort ) > "$W/got.txt"
check "the five tars hold exactly the files they should ($(wc -l < "$W/want.txt"))" 'diff "$W/want.txt" "$W/got.txt" > "$W/d.txt"'
check "every extracted file is identical to the original" '( cd "$X" && find . -type f -print0 | while IFS= read -r -d "" f; do cmp -s "$f" "$H/$f" || echo "$f"; done ) | (! grep -q .)'
cat "$M"/*.files.txt | grep -v "^d" | awk '{$1=$2=$3=$4=$5=""; print}' | sort | uniq -d > "$W/twice.txt"
check "no file is in two tars, the alignment banks (tars 4 and 5) aside" '! grep -vq "h01/neurons/alignment_metadata_" "$W/twice.txt"'
check "no secret in any tar" '! grep -rqE "SECRET[1-6]" "$X"'
check "same-named folder one level down is kept" '[ -f "$X/Human Neurons Fitting/Eyal/pipeline_outputs/eyal2016/phase2_results.csv" ]'
check "tar 2 does not repeat the fit outputs" '! grep -q " Human Neurons Fitting/pipeline_outputs/" "$M/davinci_2_cells_and_scripts.files.txt" && ! grep -q "pipeline_outputs_ih/" "$M/davinci_2_cells_and_scripts.files.txt"'
check "tar 3 leaves the H01 data out, tar 4 has the banks but no skeleton" '! grep -qE "Towards-EEG/(h01/|H01 Data)" "$M/davinci_3_code_logs_envs.files.txt" && grep -q "neurons/alignment_metadata_L3.csv" "$M/davinci_4_h01_exports.files.txt" && ! grep -qE "neurons/neuron_|synapses/" "$M/davinci_4_h01_exports.files.txt"'
check "the unpushed commit and the stash come back from tar 3" 'git -C "$X/TEEG/Towards-EEG" log --oneline | grep -q "never pushed" && [ "$(git -C "$X/TEEG/Towards-EEG" stash list | wc -l)" -eq 1 ]'
check "symbolic links stay links" '[ -L "$X/TEEG/Towards-EEG/h01_code/stage1/link.py" ]'
check "env lists: conda export, packages, pip" 'grep -q "name: prova" "$X/davinci_env_lists/prova.environment.yml" && grep -q "numpy-2.5.3" "$X/davinci_env_lists/spine_env.conda_packages.txt" && grep -q "numpy==2.5.3" "$X/davinci_env_lists/prova.pip_packages.txt"'

echo "3. AGAIN, AND THINGS THAT GO WRONG"
B=$(cd "$M" && sha256sum *.tar.gz); run pack 1 2 > "$W/again.txt"; check "a second run skips what is done" '[ "$(grep -c "done already" "$W/again.txt")" -eq 2 ] && [ "$B" = "$(cd "$M" && sha256sum *.tar.gz)" ]'
EXTRA=(DAVINCI_PACK=14 DAVINCI_PACK_OUT="$W/out_pbs"); run > "$W/pbs.txt" 2>&1; check "PBS form: DAVINCI_PACK=14 packs 1 and 4, elsewhere" '[ -f "$W/out_pbs/davinci_1_fit_results.tar.gz" ] && [ -f "$W/out_pbs/davinci_4_h01_exports.tar.gz" ] && [ "$(ls "$W"/out_pbs/*.tar.gz | wc -l)" -eq 2 ]'
EXTRA=(DAVINCI_PACK_SPLIT_BYTES=100000 DAVINCI_PACK_OUT="$W/out_split"); run pack 1 > "$W/split.txt" 2>&1
check "a large tar is cut in parts that rejoin to the same files" 'ls "$W"/out_split/*.part001 >/dev/null && (cd "$W/out_split" && sha256sum --quiet -c SHA256SUMS && cat davinci_1_fit_results.tar.gz.part* | tar -C "$H" -dzf -)'
chmod 000 "$HNF/pipeline_outputs/dt01ls60/L3_exc/phase2_results.csv"; EXTRA=(DAVINCI_PACK_OUT="$W/out_perm"); run pack 1 > "$W/perm.txt" 2>&1; rc=$?
check "an unreadable file: failed, exit 1, no tar, no checksum" '[ $rc -eq 1 ] && grep -q "tar 1 FAILED" "$W/perm.txt" && [ ! -e "$W/out_perm/SHA256SUMS" ] && [ -z "$(ls "$W"/out_perm/*.tar.gz* 2>/dev/null)" ]'
chmod 644 "$HNF/pipeline_outputs/dt01ls60/L3_exc/phase2_results.csv"
( while :; do echo "line $RANDOM" >> "$HNF/pipeline_outputs_ih/twin_recovery/tw8/L3_exc/logs/live.log"; done ) & WR=$!
sleep 0.3; EXTRA=(DAVINCI_PACK_OUT="$W/out_live"); run pack 1 > "$W/live.txt" 2>&1; rc=$?; kill $WR; wait $WR 2>/dev/null
check "a job still writing: failed, not certified" '[ $rc -eq 1 ] && grep -q "tar 1 FAILED" "$W/live.txt" && [ ! -e "$W/out_live/SHA256SUMS" ]'
rm "$HNF/pipeline_outputs_ih/twin_recovery/tw8/L3_exc/logs/live.log"
if [ -d "$W.small" ]; then EXTRA=(DAVINCI_PACK_OUT="$W.small/o"); run pack 2 > "$W/full.txt" 2>&1; rc=$?
  check "disk full: failed, exit 1, nothing left behind" '[ $rc -eq 1 ] && grep -q "tar 2 FAILED" "$W/full.txt" && [ -z "$(ls "$W".small/o/*.tar.gz* 2>/dev/null)" ]'; fi
EXTRA=(DAVINCI_PACK_OUT="$H/TEEG/out"); run pack 3 > "$W/in.txt" 2>&1; check "refuses to write inside a folder it packs" 'grep -q "cannot go inside" "$W/in.txt" && [ ! -e "$H/TEEG/out" ]'
EXTRA=(A=1); run pack 7 > "$W/bad.txt" 2>&1; rc=$?; check "refuses an unknown number" '[ $rc -eq 2 ] && grep -q "no tar number" "$W/bad.txt"'
run pack > "$W/bad2.txt" 2>&1; rc=$?; check "refuses pack without a number" '[ $rc -eq 2 ]'
mkdir -p "$W/empty"; EXTRA=(DAVINCI_PACK_BASE="$W/empty"); run > "$W/e1.txt" 2>&1; run pack 1 2 3 4 > "$W/e2.txt" 2>&1; rc=$?
check "an empty home: says nothing found, no crash" 'grep -q "tar 1  fit_results: nothing found" "$W/e1.txt" && grep -q "^LIST DONE" "$W/e1.txt" && [ $rc -eq 0 ]'
echo; echo "$PASS passed, $FAIL failed"; [ "$FAIL" -eq 0 ]
