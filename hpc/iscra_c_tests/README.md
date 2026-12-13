# ISCRA Class C tests on davinci-1 -- runbook (T1 to T5)

| Date | Change |
|---|---|
| 2026-12-13 | Created on branch `sci/iscra-c-tests` from `main` `2956b70`, for `HANDOFF_2026-12-13_TEEG_tests_for_ISCRA_C.md` (the HPC-proposals thread; uploaded by the user, not in the repository). Scripts for T1 to T4, T5 answered from the code. Results file: `docs/project/claude/TEEG_tests_for_ISCRA_C_results_2026-12-13.md` on `main`. Smoke suite `tests/test_smoke_iscra.py`: 25 tests, the two slow ones included, pass in the assistant's sandbox (see "Verification"). Nothing here has run on davinci or in Colab yet. |

Tags: **[log]** decision log on `main`; **[src]** read in the code (commits below); **[run, sandbox]** executed in the
assistant's sandbox (Python 3.13, NumPy 2.5, SciPy 1.18, NEURON 9.0.1, scikit-optimize 0.10.2); **[reasoning]** not
checked. Code read: `sci/diameter-pipeline` `48eecf1`, `sci/twins` `4c64661`.

## What each script answers

| Test | Where it runs | Scripts | Output (under `$ISCRA_OUT`) |
|---|---|---|---|
| T1 nodes within 250 um, every cell | davinci login node, ~1-2 min, no queue | `t1_run.sh` -> `t1_node_counts.py`, `iscra_morph.py` | `t1/t1_node_counts.csv`, `t1/t1_summary.txt` |
| T2 step 1-2: sample ~100 pilot nodes, prepare them | **Colab** (Allen's server, D-283), ~2-3 h | `t2_colab_cell.py` -> `t2_sample_nodes.py`, `t2_prep_log.py` | Drive `diameters/iscra_t2/t2_prep_529878215.tgz` |
| T2 step 3: one production fit per node, 1 core each | davinci, PBS array, ~100 subjobs | `t2_submit.sh` -> `t2_fit_node.pbs` -> `t2_time_node.py` | `t2/fit/node_<id>/t2_node_<id>.json` |
| T2 step 4: per-class times, cost of a cell | login node | `t2_aggregate.py` | `t2/t2_summary.md`, `t2/t2_nodes.csv` |
| T3 one real-cell ih5 fit, D-267's budget, timed | davinci, 3 jobs x 24 cores (+ 1 x 8) | `t3_submit.sh pick/submit/report` -> `t3_pick_cells.py`, `t3_fit_cell.pbs` -> `t3_run_timed.py`, `t3_common.py`, `t3_report.py` | `t3/t3_cells.csv`, `t3/runs/<label>/`, `t3/t3_summary.md` |
| T4 disk per cell | login node, after T1-T3 | `t4_disk.py` | `t4/t4_disk.md` |
| T5 restart / 24 h walltime | none: read from the code | -- | the results file, section T5 |

Shared: `iscra_env.sh` (paths, the conda activation checked by its outcome, one thread per process).

## Paths and knobs (`iscra_env.sh`)

| Knob | Default | What |
|---|---|---|
| `ISCRA_ARCHIVE` | `/davinci-1/home/ldellamea/Human Neurons Fitting` | `L<n>_exc|inh/specimen_<id>/` (D-281.1) |
| `ISCRA_OUT` | `/davinci-1/home/ldellamea/iscra_c_tests` | every output; no space or comma (it travels through `qsub -v`) |
| `ISCRA_DIAM_WS` | `/davinci-1/home/ldellamea/TEEG/wt-diam/Passive Features/Diameter Re-measurement` | a checkout of `sci/diameter-pipeline` (T2 step 3) |
| `ISCRA_IH_CODE` | `/davinci-1/home/ldellamea/TEEG/wt-twins/Passive Features/HPC script/Ih Fit` | a checkout of `sci/twins` at or after `e05b5ec` (ih5 default, D-285) |
| `ISCRA_DIAM_ENV` | `spine_env` | as `scripts/pbs/survey_cells.pbs` |
| `ISCRA_IH_ENV` | `prova` | as `submit_ih_fit.sh`, `submit_twin_recovery.sh` |

Set any of them before the command (`ISCRA_IH_CODE=... bash t3_submit.sh pick`) to use checkouts you already have.

## One-time setup on davinci

Three worktrees beside the clone (detached, nothing is committed in them):

```bash
cd /davinci-1/home/ldellamea/TEEG/Towards-EEG && git fetch origin sci/iscra-c-tests:refs/remotes/origin/sci/iscra-c-tests sci/diameter-pipeline:refs/remotes/origin/sci/diameter-pipeline sci/twins:refs/remotes/origin/sci/twins && git worktree add --detach ../wt-iscra origin/sci/iscra-c-tests && git worktree add --detach ../wt-diam origin/sci/diameter-pipeline && git worktree add --detach ../wt-twins origin/sci/twins
```

Then the byte checks and the fast smoke suite, in the tests' folder (one line; it must end with `OK (skipped=...)`):

```bash
cd /davinci-1/home/ldellamea/TEEG/wt-iscra/hpc/iscra_c_tests && python3 -c "import glob,sys; b=[p for p in glob.glob('*.sh')+glob.glob('*.pbs') if b'\r' in open(p,'rb').read()]+[p for p in glob.glob('*.py')+glob.glob('tests/*.py') if any(c>127 for c in open(p,'rb').read())]; print('BYTES FAIL', b) if b else print('BYTES OK'); sys.exit(1 if b else 0)" && conda activate prova && ISCRA_IH_CODE="/davinci-1/home/ldellamea/TEEG/wt-twins/Passive Features/HPC script/Ih Fit" ISCRA_NRN_PYTHON="$(command -v python3)" python3 tests/test_smoke_iscra.py 2>&1 | tail -3
```

(`conda activate` at the prompt is fine; never paste a `set -e` line there.) To update later:
`git -C /davinci-1/home/ldellamea/TEEG/wt-iscra fetch origin sci/iscra-c-tests:refs/remotes/origin/sci/iscra-c-tests && git -C /davinci-1/home/ldellamea/TEEG/wt-iscra checkout --detach origin/sci/iscra-c-tests`.

## T1 -- nodes within 250 um

```bash
cd /davinci-1/home/ldellamea/TEEG/wt-iscra/hpc/iscra_c_tests && bash t1_run.sh
```

- Pass line (must appear): `[t1] T1 GATE PASS: pilot 529878215 N_dend 8496, N_250 5509 (basal 3141, apical 2368)`.
  On `T1 GATE FAIL` nothing is written (exit 3): send the output back; the rule or the file differs from D-210's.
- Also printed: `N_250 - stems' first nodes = <n>` -- node_spacing.py counted 5502 segments on the pilot
  (`checks/area_vs_axial_2026-11-22/node_spacing.out`); 5509 - 5502 = 7 would be the pilot's stems **[reasoning]**.
- The rule: D-210.1's path distance, the loop of `node_spacing.py` (`sci/diameter-pipeline`, 2026-11-22) copied into
  `iscra_morph.path_lengths`. D-210's count itself was computed in the gallery chat; no committed script prints it
  **[src: grep for 5509 on both branches]**, so the gate is the check that the rule is the same.
- Liable set: every cell found (68 expected, D-281.1) minus D-286's four set aside at the alignment (571464200,
  526785799, 569844159, 576084692) minus your exclusions: `ISCRA_T1_EXCLUDE=excl.csv bash t1_run.sh` with
  `specimen_id,reason` rows ("no usable planes", ...). The "approximately 50" has no recorded criterion **[log: not found]**.
- Q4 column `ih_inputs_missing`: which of `metadata.json reconstruction.swc ss_pulses.npz ls_sweeps.npz` a cell lacks.
- Send back `t1/t1_summary.txt` and `t1/t1_node_counts.csv`.

## T2 -- the per-node fit, timed

Why two places: `clean_cell.py clean` (the preparation) queries Allen's API for the plane table
(`allen_image_io.list_images`, not cached) and for the SWC (`fetch_swc` queries before it looks in its cache), and
fetches crops through a byte cache keyed by the exact request **[src]**; davinci's proxy refuses Allen (D-283).
`infer_nodes.py real` reads only the preparation's files **[src]**. So: preparation in Colab, fits on davinci.

### Step 1-2, Colab (the pilot notebook after its Cells 0, 1 and 16)

New cell:

```python
import os, subprocess
if not os.path.isdir("/content/iscra"):
    subprocess.run(["git", "clone", "--depth", "1", "-b", "sci/iscra-c-tests", "https://github.com/Leonardodm00/Towards-EEG.git", "/content/iscra"], check=True)
else:
    subprocess.run(["git", "-C", "/content/iscra", "pull", "--ff-only"], check=True)
exec(open("/content/iscra/hpc/iscra_c_tests/t2_colab_cell.py").read())
```

- Pass lines: `[t2-sample] T2 SAMPLE GATE PASS: 529878215 N_dend 8496, N_250 5509 ...` (else it stops: Allen's
  `_m.swc` differs from the archive's `reconstruction.swc` D-210 counted), then the `[t2-colab]` summary lines.
- Sample: D-210's nodes within 250 um, terciles of Allen's d_A = 2r, 33 thin + 33 middle + 34 thick, seed 20261213.
- Preparation: Cell 20's command with these nodes (`clean --no-clean`, the clear-node path, D-169) twice: cold
  (download + compute, a fresh cache on the runtime's disk) and warm (compute alone). Per-node seconds from the log.
- T4 image data: the fresh cache's bytes after the cold pass, per prepared node (`t2_machine.json`).
- Copy `MyDrive/diameters/iscra_t2/t2_prep_529878215.tgz` to davinci as a binary file (scp / MobaXterm's browser),
  e.g. into `/davinci-1/home/ldellamea/iscra_c_tests/`.

### Step 3, davinci (one core per node)

```bash
cd /davinci-1/home/ldellamea/TEEG/wt-iscra/hpc/iscra_c_tests && DRY_RUN=1 bash t2_submit.sh /davinci-1/home/ldellamea/iscra_c_tests/t2_prep_529878215.tgz
```

Expect `[iscra t2] nodes: <n> prepared (...)` and `DRY RUN: qsub ... -J 0-<n-1> ...`. Then the probe, one node:

```bash
T2_PROBE=1 bash t2_submit.sh /davinci-1/home/ldellamea/iscra_c_tests/t2_prep_529878215.tgz
```

Its `t2/fit/node_<id>/node_<id>.log` must end with `[t2-node] T2 NODE <id> converged: seconds ...` (or `at_bound`;
`failed` needs reading). Then the array (the probe's node is skipped, its JSON exists):

```bash
bash t2_submit.sh /davinci-1/home/ldellamea/iscra_c_tests/t2_prep_529878215.tgz
```

Fit settings (knobs `T2_*`, defaults = the notebook's Cell 20 today): weights `allen`, `--weight-kappa 1.25` (D-171.1),
`--bump-sd 2.0` (D-171), `--starts 1.0,1.6`, `--cov-fine-factor 32` (D-224.2, D-233.6), `--kernel-width fixed`
(0.080 um, D-172; the Gaussian kernel only, D-242). 12 h walltime and 4 GB per node.

### Step 4, after the array

```bash
cd /davinci-1/home/ldellamea/TEEG/wt-iscra/hpc/iscra_c_tests && conda activate spine_env && python3 t2_aggregate.py --root /davinci-1/home/ldellamea/iscra_c_tests/t2 --t1 /davinci-1/home/ldellamea/iscra_c_tests/t1/t1_node_counts.csv
```

`t_i = t_prep(warm) + t_fit + t_cov`; per class mean, SD, median, p95, max; failures and at-bound counts;
`T_cell = sum_k N_250,k tbar_k` with its SE (finite-population factor on the pilot); with T1, every liable cell and
their sum (the class means are shared, so the SE adds per class). Send back `t2/t2_summary.md` and `t2/t2_nodes.csv`.

Cost **[reasoning, from the pilot's Colab times, 2026-11-19]**: 100 nodes x 6-111 min x ~2 (error bars) = about
100-250 core-hours, a few hours of wall time in parallel.

## T3 -- one real-cell ih5 fit, timed

Command line (`t3_common.fit_argv`): the twins' fit options (`run_twin_recovery.fit_argv` with `run_ih_recovery`'s
defaults) + `--arm ih5` (D-282) + D-267's `--n-calls 300 --n-initial 200 --refine trf --refine-starts 5
--refine-max-nfev 60` + `--n-workers <cores>` + `--phase3-subset none`. It calls `run_ih_fit.py` directly, so the
real cells' submitter `submit_ih_fit.sh` (ih6 default, no ih5, no refinement options, 1 core, a group per job:
D-285.4, open) is not needed for T3 and stays unchanged.

```bash
cd /davinci-1/home/ldellamea/TEEG/wt-iscra/hpc/iscra_c_tests && bash t3_submit.sh pick
```

Expect `T3 PICK fewest|middle|most <id> (n_train ..., LS ... s)`: the cells loaded and split by the fit's own loader
and D-207's role rule. Then:

```bash
DRY_RUN=1 bash t3_submit.sh submit
```

Expect `CLI contract: run_ih_fit's parser accepts T3's arguments: arm ih5, n_calls 300, n_initial 200, refine trf x 5
starts, max_nfev 60, workers 24, phase3 none` and four `DRY RUN: qsub` lines (3 cells x 24 cores, the middle cell
again x 8 cores: `T3_EXTRA_8=0` drops it). It builds the mechanisms (`nrnivmodl mod`) in `ISCRA_IH_CODE` once, on the
login node, if `x86_64/special` is missing or older than a `.mod`. Then `bash t3_submit.sh submit`.

- Phase-3 probe (opt-in): `T3_PHASE3_B=2 bash t3_submit.sh submit` adds two bootstrap replicates (D-007 C5's 100/30)
  to the middle cell's 24-core run; its own stamps keep the fit's time separate. See the results file on why.
- After the jobs (within PBS's history window): `bash t3_submit.sh report` -> `t3/t3_summary.md`: `T_wall`, `T_cpu`,
  `u = T_cpu / (n_cores T_wall)`, mem, the search / refinement split (`[t3-timing]` stamps), evaluations.
- Walltime 96 h (`T3_WALLTIME`); memory not requested (`T3_MEM=48gb` adds it). Each job also writes `qstat -f` at
  its end (`runs/<label>/qstat_end.txt`) in case `qstat -fx` has forgotten the job.

Cost **[reasoning]**: if a fit takes the 33 h of the Class C bound, 3 x 24 x 33 = 2,376 core-hours plus the 8-core run.

## T4 -- disk per cell

```bash
cd /davinci-1/home/ldellamea/TEEG/wt-iscra/hpc/iscra_c_tests && python3 t4_disk.py --archive "/davinci-1/home/ldellamea/Human Neurons Fitting" --out-root /davinci-1/home/ldellamea/iscra_c_tests
```

Archive per cell (the I_h fit's inputs), one ih5 fit's outputs, T2's prepared inputs and fit outputs per node x N_250,
and the image data from Colab's `t2_machine.json` per node x N_250 (an upper bound: neighbouring nodes share crops).

## Verification done here (2026-12-13)

| Check | Result |
|---|---|
| `tests/test_smoke_iscra.py`, all 25 tests with `ISCRA_SLOW=1` (`ISCRA_DIAM_WS` = `sci/diameter-pipeline` `48eecf1`'s workstream; `ISCRA_IH_CODE` = a compiled copy of `sci/twins` `4c64661`'s `Ih Fit`; NEURON 9.0.1): 364 s | OK **[run, sandbox]**; output in `tests/smoke_2026-12-13.out` |
| slow: `t2_time_node.py` on the pipeline's synthetic cell (`--cov-fine-factor 32`): node 8 converged, d 0.8135 um (true 0.8), fit 92.1 s + error bars 112.8 s, 8 fine-lattice calls, 18 evaluations, 628 MB | **[run, sandbox]** |
| slow: T3 end to end on 3 synthetic archive cells (picker: 2, 4, 6 trained bundles for 3, 5, 7 steps; a timed fit with a smoke budget; the report with a stub qstat) | **[run, sandbox]** |
| `bash -n`, no CR byte in `.sh`/`.pbs`, every `.py` pure ASCII | in the suite |
| the job scripts run with stub conda/python/qsub: right command, finished work skipped, refusals (exit 2, 3, 4) | in the suite |

Not run here: anything on davinci or PBS (`qsub`, `qstat -fx`, `NCPUS`, `-k eo`), the Colab cell (Allen's server,
Drive), the real archive's files, the real pilot's SWC.
