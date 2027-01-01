# Handoff: the defocus kernel table built on davinci from all the eligible cells (D-170) (clearance chat -> next chat)

| Date | Change |
|---|---|
| 2026-11-18 | Created at the user's request (17:38, D-170) for the chat that starts the construction of the defocus table on davinci. Branch `sci/diameter-pipeline` at `1fb63c4` (code) and the commit that adds this file; decision log on `main` at `30ed363` (next free IDs D-171, I-006). This chat did not run anything on davinci and did not change the calibration code. |
| 2026-11-18 (later) | The defocus-table chat (18:40, after the user's answers): section 7 settled by **D-174** and **D-175** (log on `main`, `a703319`); section 5's D-117 row corrected (the loop is not built); section 6 gains the pool job's cost at 158 cells and the near fit's bias on thick phantoms (`checks/defocus_pool_2026-11-18/`); section 8's suites rerun; new section 9, the run and its commands. No code changed. |
| 2026-11-18 (later, 2) | The defocus-table chat (21:40): D-174's held diameter is implemented at `513ad9e` (D-178, main's log at `44b285f`), so section 9's row 6 -- the `nodes` and `calibration` steps -- no longer waits for it and follows the alignment array (row 5); section 7's P5 notes the commit. Evidence: `git log` of `sci/diameter-pipeline` (`513ad9e`, "the first stage holds the diameter at Allen's for every user"). |
| 2026-11-19 | P4 (section 7): the clearance chat's kernel check on node 5353 noted in the row (in-focus width against heavier tails); nothing decided. |
| 2026-11-23 | The defocus-table chat (09:01): **D-226** (user) changes the plan -- the calibration's nodes are chosen by the user from per-node images (focus and $k^* \pm 3$ for the near set, $k^* \pm 1$ to $\pm 16$ for the far set) of the cells of the passive + I_h fit only, with diameters set by eye in a Colab notebook. A status note added under the title; sections 2, 5, 7 and 9 are kept as the record of the 158-cell plan, superseded for the cell set and the choice of nodes. Log on `main` at `cfcd1ae`. |
| 2026-11-23 (later) | The status note gains D-227 (user, 09:05): beside each plane's image, the intensity profile along the node's measuring line. Log on `main`. |
| 2026-11-27 | The defocus-table chat (10:00): **D-261** (user) -- the image at focus also shows Allen's diameter; the user chooses the nodes on its agreement with the image and on clean backgrounds across planes; no diameter is set by eye (D-226.4 and its Colab notebook withdrawn); the chosen nodes go to steps 1 and 2, step 2's twins carrying Allen's diameter as the true one. Status note updated. Log on `main` at `69fc18e`. |
| 2026-11-27 (night) | The step-2 implementation chat: **D-278** (user) -- the screening export of D-226, D-227 and D-261 is built (SPEC Blocks 61 and 62; the step `screening` of `scripts/survey_cells.py`). New section 10: the screening run on the 18 L3_exc cells, command by command. Not run on real images yet. |
| 2026-11-28 | The step-2 implementation chat (13:05): **D-281** (user) -- the screening run covers all the cells of the archive (every `specimen_<id>` under `L<n>_exc` and `L<n>_inh`, 68 in the user's listing of 2026-11-28), not the 18 L3_exc cells. Section 10: the opening paragraph marked corrected; rows 4 to 8 rewritten (the pick from all the groups, `selection_all.csv`; the probe on the pilot 529878215 by `DIAM_CELLS`; the array `-J 0-67`); the new pick and the job script's dry runs checked on a stand-in of the archive tree (68 picked, 69 lines; task 67 accepted, task 68 refused with exit 4). The marks of Allen's diameter are segments since `066e603` (D-280). |
| 2026-11-28 (later) | The step-2 implementation chat (13:18): section 10 gains the checks of step 3 (the job's record, the log's lines, and the archive's 68 cells against the pool and the acquisition check), tested on a stand-in of the archive with the job's own `pool`, `check` and `select` commands and on a broken variant; row 3 points to them. No decision. |
| 2026-11-28 (later, 2) | The step-2 implementation chat (13:24): section 10 gains a status note -- step 3's first run (job 2105296) exited 6 at the network check, `http://api.brain-map.org` answering 403 Forbidden through `module load proxy` -- and the login-node probe that tells who refuses (tested against stubs of the module and of curl). |
| 2026-11-28 (later, 3) | The step-2 implementation chat (13:35): section 10's status note gains the probe's result -- the cluster's proxy refuses `api.brain-map.org` by its access rules over http and https, and the login node has no direct route; the run waits for the proxy's administrators or another route. |
| 2026-11-28 (later, 4) | The step-2 implementation chat (14:10): **D-283** (user) -- the run goes through Colab. New section 11 (the notebook `notebooks/screening_colab_2026-11-28`, the parallel runner of SPEC Block 63, where the outputs land, what comes back to davinci); section 10's status note marked superseded for steps 3 to 8. |
| 2026-12-01 | The step-2 implementation chat: section 11 gains "Runtime and workers" -- units are charged per hour by the runtime's type; the High-RAM CPU runtime with 8 workers to start, sized by the progress line's new load and memory parts (SPEC Block 63, amendment 1); the notebook's workers default to one per CPU. |
| 2026-12-01 (later) | The step-2 implementation chat (10:05): section 11 records the first parallel run's numbers -- 16 workers on 2 CPUs, load about 17, 3.9 GiB, no cell finished in an hour: the run waits on CPUs or disk, not on downloads; one worker per CPU. |
| 2026-12-01 (later, 2) | The step-2 implementation chat (10:25): section 11 gains the run's diagnosis from its files on Drive (D-286) -- the 8 failures one bug (the SWC path in `cell.json` pointed into a lost cache; fixed at `36221da`), the 4 set-aside cells with their ratios, the per-step times (CPU-bound: about 0.4 cells an hour on 2 CPUs), the restart; the 8-worker advice and the CPU-or-disk question marked corrected. |
| 2026-12-31 | The step-2 implementation chat (10:41), after a month's pause: section 11 gains the state of the run and of the user's choice, read on Drive -- 50 of 68 cells done, 14 unfinished (layers 5 and 6), 4 set aside; 219 nodes chosen in 24 cells, 12 finished cells not looked at yet. No decision changed. |
| 2027-01-01 | The step-2 implementation chat: section 11's figures of Colab's machines corrected to late 2026 (no 96-CPU runtime any more; half of the CPUs shown are physical cores), and the state after the user's run of 2026-12-31 (51 of 68 cells done; 2 failed because Allen's server was unavailable). Log on `main` at `beb83cf`; next free IDs D-289, I-008. Branch at `6cea9f8` before this row. |
| 2027-01-01 (later, 17:14) | **D-289** (user): davinci can no longer be reached; the calibration runs in Colab only. Sections 1 to 10 are kept as history; section 11, the Colab run, is the part in use, and its copy to davinci is dropped. Log on `main` at `425d38a`; next free IDs D-290, I-008. |

**Status [2027-01-01, D-289]:** davinci can no longer be reached. Sections 1 to 10 are history; section 11 (the Colab run) is the part in use.

**Status [updated 2026-11-23, D-226]:** the run below -- every eligible cell of the 158 (D-175.1), the nodes chosen by Block 10's rules -- is superseded for the cell set and the choice of nodes. The screening runs on davinci only on the cells of the passive + I_h fit (in the assistant's reading the 18 L3_exc cells, to be confirmed) and exports, for every apt node, its image at focus with $k^* \pm 3$ (near set) or $k^* \pm 1$ to $k^* \pm 16$ (far set, `far_offsets_planes`, D-074.1), each plane's image beside its intensity profile along the node's measuring line (D-227); the user picks the clearest nodes and sets their diameters by eye in a Colab notebook [corrected 2026-11-27, D-261: no diameter is set by eye and there is no such notebook; the image at focus also shows Allen's diameter, and the user picks the nodes whose Allen's diameter agrees with that image and whose background is clean across planes]; the calibration then runs on the picked nodes (steps 1 and 2, step 2's twins at Allen's diameter, D-261). None of this is built yet; sections 2, 5, 7 and 9 stay as the record of the 158-cell plan.

Basis tags: **[user]** said or decided by the user; **[log]** the decision log on `main`
(`docs/project/TEEG_decisions_and_ideas_log.md`); **[src]** read today in the named file at `1fb63c4`;
**[run, sandbox]** executed in the handing-over chat's sandbox; **[data]** from files the user uploaded;
**[reasoning]** the assistant's inference; **[open]** neither decided nor verified; **[not read]** exists, not opened
by this chat.

## 1. First actions in the next chat

1. Read this file; in the decision log D-085, D-088, D-099, D-117 to D-121, D-165, D-170 and the changelog rows of
   2026-11-18 (read the last rows again before taking an ID: two other chats log there).
2. Find out whether the survey has already run on davinci (section 4): ask the user for
   `<survey>/status.csv` or `results_<RUN_TAG>.tgz`. This chat does not know.
3. Settle section 7 with the user before changing code or submitting jobs.
4. For anything shipped to the cluster apply the skills `hpc-python-compat` and `hpc-git-delivery`; job scripts
   of roadmap stages keep their marker lines (the `subproject-roadmap` skill).

## 2. What the user asked (D-170)

"FInally write an handoff for another chat that will start the construction of the defocusing table on the Da Vinci
with all the eligible cells. So that we avoid using a single noisy table" **[user, 2026-11-18 17:38]**.

The "single table" in use: the pilot cell 529878215's own calibration (notebook Cell 7), kernel widths 0.080,
0.1536, 0.3924, 0.5620 um at defocus 0, 0.28, 0.56, 0.84 um, continued beyond with the configured slope 0.79 (a
diagnostic far fit on two nodes of the pilot gave 0.397) **[log; the pipeline theory document of 2026-11-17,
section 3.2]**. Every fit of the cleaning and clearance chats used it.

## 3. What the table is, and where it is used

| Quantity | Config field | How it is obtained today **[src: `analysis/calibration.py`, `scripts/calibrate_kernel.py`]** |
|---|---|---|
| Growth of the kernel's variance with defocus, $G(\delta)$ (um$^2$) at knots $\delta_m = m \cdot 0.28$ um | -- | `fit` (the near field, SPEC Block 10, Eq. 4): over the near-set nodes, minimise $\sum_{i,k}[c_i + G(z_{{\rm ax},i} - z_k) - \omega_{i,k}]^2$, $\omega_{i,k}$ the squared width (um$^2$) of a Gaussian fitted to the core of node $i$'s dip in plane $k$, $c_i$ a constant per node, $z_{{\rm ax},i}$ the node's axis depth. |
| Table $\sigma_{\rm r}(\delta_m) = [\sigma_{\rm r}(0)^2 + G(\delta_m)]^{1/2}$ (um), cut at 0.84 um | `renderer.kernel_table_delta_um`, `kernel_table_sigma_um` | `calibration.kernel_from_growth`. |
| In-focus width $\sigma_{\rm r}(0)$ (um) | `renderer.sigma_r0_um` = 0.080 | **Configured.** `config.py`: "never identified by the stacks"; `kernel_from_growth`: "it is not identified by the scan". |
| Slope beyond the table (um of width per um of defocus) | `renderer.kernel_continuation_slope` | `far-fit` (Block 15) on the far-set nodes; written as a production kernel only when both sets hold at least `calib_min_nodes_per_set` = 10 nodes. |

Consumers: the renderers (`model/kernel.py::sigma_r`), hence every fit. The Colab notebook's `cleaning_config`
(Cell 16) reads `OUT/calibration/calibration_<S>.json` (key `kernel`: the three fields above) and
`far_fit_<S>.json` (`kernel.kernel_continuation_slope`) **[src: `notebooks/cleaning_pilot_2026-11-14.py`]**. Since
`f6504b0`, `kernel.with_in_focus_width` and `clean_cell.py --sigma-r0-um` re-anchor a table at another in-focus
width, keeping $G$.

## 4. What exists for davinci (S3 across cells; SPEC Blocks 16 to 19; D-099)

Three jobs, submitted from the workstream directory
`/davinci-1/home/ldellamea/TEEG/Towards-EEG/Passive Features/Diameter Re-measurement` **[src: the headers of the
three job scripts]**:

```
qsub -v RUN_TAG=v1 scripts/pbs/survey_prepare.pbs            # the pool, the acquisition check, the selection; prints the -J to use
qsub -J 0-50 -v RUN_TAG=v1 scripts/pbs/survey_cells.pbs      # one array task per selected cell: align,nodes,radius,registration,camera,calibration
qsub -v RUN_TAG=v1 scripts/pbs/survey_pool.pbs               # the pooled analyses; DIAM_POOL=calibration for the kernel alone
```

Each accepts `DIAM_DRYRUN=1` (prints the commands only). Defaults: conda env `spine_env`; survey directory
`/davinci-1/home/ldellamea/Human Neurons Fitting/diameter_survey/<RUN_TAG>`; a module `proxy` opens the network for
the jobs that fetch images. The array is resumable: a step with a marker in `<survey>/<cell>/done/` is skipped.

| Step | Code | Writes |
|---|---|---|
| Pool, acquisition check, selection | `scripts/cell_pool.py` (`pool`, `check`, `select`, `pick`) | `pool.csv`, `acquisition.csv`, `selection.csv` |
| Per cell: alignment, node sample, calibration scans | `scripts/survey_cells.py run --task-index i --steps ...` | `<cell>/align/`, `<cell>/nodes/pilot_<sid>.csv`, `<cell>/calibration/scans_<sid>.json` |
| Pooled kernel | `scripts/survey_cells.py pool --what calibration`, then `calibrate_kernel.py fit` and `far-fit` on the pooled scans | under `<survey>/s3c/`; the archive `<survey>/results_<RUN_TAG>.tgz` |

Status as far as this chat can see:
- The roadmap (`specs/roadmap/diameter-pipeline.md`, rendered at `1fb63c4`) shows S3c "pushed", not running or done,
  and I19 (the pooled kernel) "pushed" with no tester report covering the current commit; the repository has no
  `hpc-status` branch **[src]**. So no cluster run of the pooled calibration is recorded. Whether one happened
  without a marker: **[open]**, ask the user.
- The Colab run of 2026-10-28 covered the pool, the acquisition check and a selection of 51 cells **[log, row
  2026-10-28 (later, 4)]**.
- `docs/project/claude/TEEG_diameter_HPC_paths_reference.md` (on `sci/diameter-pipeline`) and
  `docs/TEEG_diameter_calibration_handoff_2026-10-29.md` exist **[not read]** by this chat beyond the latter's
  headings.

## 5. Decisions in force for the pooled calibration **[log]**

| ID | Content | State |
|---|---|---|
| D-085 | The cell programme: 5 cells per class and layer, all when fewer; plane spacing and pixel size checked first. The pool: 158 human cells with a reconstruction, all 158 at 0.28 um and 0.1144 um per pixel; 51 selected. | Implemented; D-170 asks for all the eligible cells instead (section 7, P1). |
| D-088, D-118 | Up to 30 scans per cell and set (near, far); the pool takes every cell's, no cap in all; at least 10 nodes per set for a production kernel. | Implemented. |
| D-118.3 | The pooled standard errors resample cells from 10 cells; with 2 to 9 cells the larger of the node and cell SEs. | Implemented. |
| D-119 | The growth fit with a sparse Jacobian. | Implemented. |
| D-120.2 | The pooled fits weight nodes so that every cell carries the same total weight. | Implemented. |
| D-120.3 | A cell whose mean residual is too rare under the between-cell Gaussian leaves the pool. | Implemented; open finding: the rule removes a clean cell in 0.08 to 0.33 of simulated datasets instead of 0.05 (SPEC 19.8). |
| D-121.1 | A depth check: the near law fitted on the shallow and the deep half of the pooled nodes, flagged when a knot differs by more than 2 SE family-wise. | **Not implemented.** |
| D-121.2 | The calibration loop over the pool: each round reruns the cells' calibration step with the previous round's law, all rounds submitted at once, stopped below one SE or after 5 rounds. | **Not implemented.** |
| D-117 | Cell 7's loop on one cell (at most 3 rounds). | ~~Implemented (Colab).~~ [corrected 2026-11-18 (later): **not implemented** -- no SPEC 10.L, no loop in Cell 7 (`notebooks/phase2_colab.py`), and D-117's status still reads "D-117.2 next" **[src, log]**; the pilot's table is one pass under the configured law] |

## 6. What the next chat must know before trusting a pooled table

- **The in-focus width is not measured by this calibration.** Only $G$ is. A node's fitted diameter is confounded
  with $\sigma_{\rm r}(0)$: on synthetic tubes fitted with 0.080 um, a true in-focus width of 0.22 / 0.30 um makes a
  0.5 um tube come out at 0.81 / 1.03 um with a misfit under 1 gl, and the inflation falls with size (x 1.61, 1.26,
  1.10, 1.04 at 0.5, 0.8, 1.2, 2.0 um under 0.22 um) **[run, sandbox: `checks/kernel_2026-11-18/`]**. A pooled
  table over many cells averages the noise of $G$; it does not settle $\sigma_{\rm r}(0)$ (D-165 left that open).
- **How much the table's other errors matter:** a growth of the variance 0.5 to 2 times the table's moves a clear
  node's fitted diameter by -5 to +5 %; a halo of 10 to 30 % of the kernel at 3 sigma by +1 to +15 %
  **[run, sandbox: `kernel_sensitivity_check.py`]**. Synthetic, one flat tube.
- **The near set is chosen by Allen's diameter** (at most `node_allen_diameter_max_um` = 0.6 um, "thin") **[src:
  SPEC Block 10]**. On the pilot, clear nodes with Allen diameters of 0.45 to 0.54 um were fitted at 0.77 to
  1.09 um, and a node of Allen 1.2 um shows a dip about 2 um wide **[data: the user's Colab uploads of
  2026-11-18; figures read by eye]**. If the "thin" nodes are that thick, their depth extent is comparable to the
  plane spacing, and Eq. 4's reading of the width's growth as the kernel's alone is strained **[reasoning, not
  tested]**. SPEC section 8 already records a bias of the first stage near focus of about 0.01 um$^2$ in $G$ on
  thin phantoms and a second calibration step that is not built.
- **Pollution.** Three of five nodes that the trace calls clear carried untraced dark structures on their line
  **[data, 17:25]**. The calibration's own isolation test reads the trace and the predicted shadows of traced
  neighbours **[src: `calibrate_kernel.py` docstring, 10.I]**; whether it rejects such nodes was not checked.

- [added 2026-11-18 (later)] **The pool job's cost at 158 cells.** On synthetic pooled scans of 158 cells x (30
  near, 2 far), the pool job's calibration (`survey_cells.pooled_fits`) takes about 5 h per pass at 1000 cell
  resamples: the far fit keeps a dense Jacobian (D-119 made only the near fit sparse) and one far fit takes 18 s at
  316 far nodes; a cell removed by Block 19.8 runs both fits again. The header's 2 h is not enough; D-175.3 sets 48 h
  **[run, sandbox: `checks/defocus_pool_2026-11-18/pool_timing.py`, `split_timing.py`]**.
- [added 2026-11-18 (later)] **The near fit is biased under the pipeline's own forward model, and the bias depends
  on thickness.** Flat phantoms rendered with the pilot's table as the truth (16 per range), fitted by Block 10:
  sigma_r at 0.28 / 0.56 / 0.84 um off by -15.6 / -4.3 / -10.6 % (true d 0.15-0.25 um), -30.8 / -14.1 / -4.6 %
  (0.45-0.55) and +11.8 / -24.1 / -7.8 % (0.75-0.95). A pooled table removes the noise, not this; step 2 (NS1) would
  **[run, sandbox: `checks/defocus_pool_2026-11-18/thick_near_check.py`]**. Whether step 2 belongs to this chat:
  asked (D-175.4).

## 7. Points to settle with the user before running

| # | Point | State and suggestion |
|---|---|---|
| P1 | What "all the eligible cells" means. | The pool has 158 cells, all at the configured spacing and pixel size; D-085 took 51. Candidates for "eligible": all 158; those whose automatic alignment is not set aside; those that reach `calib_min_nodes_per_set`. Suggestion: every cell of the pool whose alignment passes, the count reported before the array is submitted. Changing the selection is `cell_pool.py select` with a larger `survey.cells_per_group`, or a selection file listing every pool cell **[src]**. |
| P2 | Whether all cell classes are pooled into one kernel. | Today one kernel for all; the law by cell is plotted (19.5) and outlier cells leave (19.8). Confirm. |
| P3 | Whether D-121's depth check and loop are built before the run. | Suggestion: run the existing one-pass pool first on all cells, read it, then decide. |
| P4 | The in-focus width. | Not obtained by this run (section 6). Options put to the user on 2026-11-18, not decided: the narrowest in-focus dips of a cell as an upper bound; a fit on thick dendrites with the width free. Decide whether it belongs to this chat. [2026-11-19, the clearance chat: on the pilot's clear node 5353 the fit's $\chi^2/N$ changes by at most 0.6 between in-focus SDs of 0.080 and 0.25 um while $\hat d$ moves from 0.77 to 0.45 um, and heavier-tailed kernels at 0.080 um fit worse; its narrowest dip (0.58 um at half depth) caps the in-focus SD near 0.25 um (`checks/kernel_tails_2026-11-19/`; `TEEG_clear_node_fit_handoff_2026-11-19.md` section 7) **[run, sandbox]**.] |
| P5 | Which steps run on the new cells. | The calibration step needs `align` and `nodes` first. Suggestion: `DIAM_STEPS=align,nodes,calibration`. |
| P6 | Cost. | The calibration step took 964 s on the pilot in Colab **[log, D-121]**; 158 array tasks in parallel. Walltime and cores to confirm against davinci's limits. |
| P7 | What is delivered. | Suggestion: the pooled `calibration.json` and `far_fit.json`, the law-by-cell figures, the table's values with their SEs, and a config JSON the cleaning runs can take with `--config-json`. |

**Settled 2026-11-18, about 18:40 [user; log on `main`, `a703319`]:** P1 -- every pool cell with a class, alignment-
gated, the few-node cells decided at the pool step (D-175.1). P2 -- one kernel for all cells stands (D-088.1); the
residuals by cell are read by class and layer afterwards. P3 -- round 1 under the configured law, round 2 by hand
under the pooled law to D-121.2's stop rule; D-121.1 on the returned scans (D-175.2). P4 -- the in-focus width stays
0.080 um (D-172; D-175.5). P5 -- `align,nodes,calibration` (D-175.4); `nodes` and `calibration` wait for the first
stage with the diameter held at Allen's, the default once built (D-174; built at `513ad9e`, D-178). P6 -- at most 100 one-core tasks at once,
48 h walltime (D-175.3). P7 -- as suggested, `DIAM_POOL=calibration` only; this chat on the kernel only (D-175.4).

## 8. Not checked

- Nothing was run on davinci by this chat; the job scripts were read, not executed.
- [corrected 2026-11-18 (later): rerun at `2de4bf3` by the defocus-table chat -- the 14 suites of Blocks 10, 15, 16, 17, 19 and the survey jobs pass, design skips only **[run, sandbox]**] ~~The suites of Blocks 10, 15, 16 and 19 were not rerun on 2026-11-18;~~ the last tester report covering Block 10 is
  of 2026-11-13.
- Whether the pool's `fit` and `far-fit` have ever run on more than the pilot's scans.
- The literature on the bright-field kernel's shape: three PubMed queries on 2026-11-18 returned nothing usable.

## 9. The run as settled (D-174, D-175) [added 2026-11-18 (later)]

Run tag `allcells1`; one configuration for every job, `configs/survey_allcells1.json` (`{"survey":
{"cells_per_group": 1000}}`: every cell of each class and layer), copied to a path without spaces. A value with
commas goes to `qsub -v` by name, exported, never inline (PBS splits `-v` at commas). Submit from the workstream
directory. Expected lines are those of section 4's scripts.

| # | When | Command (login node) | Expect |
|---|---|---|---|
| 1 | now | `cd "/davinci-1/home/ldellamea/TEEG/Towards-EEG/Passive Features/Diameter Re-measurement" && git fetch origin && git checkout sci/diameter-pipeline && git pull --ff-only && git log -1 --oneline && bash -n scripts/pbs/survey_common.sh scripts/pbs/survey_prepare.pbs scripts/pbs/survey_cells.pbs scripts/pbs/survey_pool.pbs && echo "OK: bash -n"` | the commit pushed with this section, `OK: bash -n` |
| 2 | now | `mkdir -p ~/diam && cp configs/survey_allcells1.json ~/diam/ && cat ~/diam/survey_allcells1.json` | `{"survey": {"cells_per_group": 1000}}` |
| 3 | now | `qsub -v DIAM_DRYRUN=1,RUN_TAG=allcells1,DIAM_CONFIG_JSON=$HOME/diam/survey_allcells1.json scripts/pbs/survey_prepare.pbs`, then the same without `DIAM_DRYRUN=1,` | dry run: four `DRYRUN` lines with `--config-json`; real: `api.brain-map.org reachable`, `pool: ...`, `select: ... cells selected (seed 20261026, 1000 per group)`, `next: qsub -J 0-<N-1> ...` |
| 4 | after 3 | `qsub -v RUN_TAG=allcells1,DIAM_STEPS=align,DIAM_CONFIG_JSON=$HOME/diam/survey_allcells1.json,ROADMAP_DISABLE=1 scripts/pbs/survey_cells.pbs` (the probe: row 0 only) | `api.brain-map.org reachable`, one alignment line, `task 0 ... done` |
| 5 | after 4 | `qsub -J 0-<N-1>%100 -v RUN_TAG=allcells1,DIAM_STEPS=align,DIAM_CONFIG_JSON=$HOME/diam/survey_allcells1.json,ROADMAP_DISABLE=1 scripts/pbs/survey_cells.pbs` (alignment of every cell; at most 100 at once) | if qsub refuses `%100`: `-J 0-99` now, `-J 100-<N-1>` after it; then `status.csv` and the overlays of the set-aside cells to judge (D-098.5) |
| 6 | after 5; D-174's held diameter is in the code since `513ad9e` (D-178) [updated 2026-11-18, was: "after D-174 is in the code"] -- `git pull --ff-only` first, `git log -1` at `513ad9e` or later | `DIAM_STEPS=align,nodes,calibration qsub -v RUN_TAG=allcells1,DIAM_STEPS,DIAM_DRYRUN=1,DIAM_CONFIG_JSON=$HOME/diam/survey_allcells1.json scripts/pbs/survey_cells.pbs`, then `DIAM_STEPS=align,nodes,calibration qsub -J 0-<N-1>%100 -l walltime=48:00:00 -v RUN_TAG=allcells1,DIAM_STEPS,DIAM_CONFIG_JSON=$HOME/diam/survey_allcells1.json scripts/pbs/survey_cells.pbs` | dry run: `steps align,nodes,calibration`; the array: `align` skipped (done), the two steps per cell |
| 7 | after 6 | `cd "/davinci-1/home/ldellamea/Human Neurons Fitting/diameter_survey/allcells1" && python3 -c 'import json,glob; r=[json.load(open(f)) for f in sorted(glob.glob("*/done/calibration.json"))]; [print(x["specimen_id"], x["summary"].get("n_near"), x["summary"].get("n_far"), int(x["seconds"])) for x in r]; print(len(r), "cells with the calibration step done")'` | one line per cell: near and far scans, seconds -- the counts on which D-175.1's minimum is chosen |
| 8 | after 7 | `qsub -l walltime=48:00:00 -v RUN_TAG=allcells1,DIAM_POOL=calibration,DIAM_CONFIG_JSON=$HOME/diam/survey_allcells1.json scripts/pbs/survey_pool.pbs` (with `DIAM_SELECTION=<a filtered selection, path without spaces>` if a minimum is set) | `pooled near field: ...`, `growth fit ...`, the table, the anchor and its cell SE, the far fit, the cell test, then `results_allcells1.tgz` |

Round 2 (D-175.2), after reading round 1: keep `s3c/` as `s3c_round1/`; a second configuration adds round 1's pooled
law (`renderer.kernel_table_delta_um`, `kernel_table_sigma_um`, `sigma_r0_um`, `kernel_continuation_slope`); the
array again with `DIAM_FORCE=calibration` (only the calibration step reruns), then step 8; stop when the anchor and
the far slope each move by less than one SE, at most 5 rounds.

## 10. The screening run (D-226, D-227, D-261, D-278) [added 2026-11-27]

**Status [2026-11-28, 13:15]: blocked at step 3.** **[superseded 2026-11-28, 13:35, D-283: the run goes through Colab, section 11; steps 3 to 8 below are not run on davinci]** The prepare job (job 2105296, dvnode002) stopped at its network check after 19 s (exit 6, `Exit_status = 6`): the RMA query to `http://api.brain-map.org` (specimen 529878215) through `module load proxy` was answered `403 Client Error: Forbidden` four times; nothing was written. This is the first diameter job to reach for Allen's server from davinci (D-099.4 (i), unverified until now; the decision log's D-099 note). Steps 4 to 8 wait for the probe below, run on the login node: it prints the job's log (credentials in a proxy address masked) and, with the proxy module loaded, the response headers to the same query over http and https, through the proxy and direct; the headers say who refuses (a proxy's error headers, or Allen's server).

```bash
O=$(ls -t "$HOME"/diam_survey_prep.o* | head -1) && echo "== $O" && sed -E "s#//[^/@]*@#//<credentials>@#" "$O" && ( module load proxy && echo "== $(hostname): module proxy loaded"; env | grep -i "_proxy=" | sed -E "s#//[^/@]*@#//<credentials>@#"; T=$(mktemp); for u in http https; do for r in proxy direct; do echo "== $u, $r"; X=""; [ "$r" = direct ] && X="--noproxy api.brain-map.org"; curl -sS --connect-timeout 10 -m 30 $X -D - -o "$T" "$u://api.brain-map.org/api/v2/data/query.json?criteria=model::Specimen,rma::criteria,%5Bid%24eq529878215%5D" | tr -d '\r'; echo "-- body: $(head -c 400 "$T" | tr -d '\r\n')"; : > "$T"; done; done; rm -f "$T" ) 2>&1 | tee "$HOME/allen_net_probe_login.txt"
```

**Probe result [2026-11-28, 13:29]: the proxy refuses Allen's host.** On dvlogin02 the proxy (`squid/5.5`, `ProxyW2_L00301C001319`, 10.17.16.110:8080 -- the address the compute node's job got) answered `403 Forbidden` with `X-Squid-Error: ERR_ACCESS_DENIED 0` to the http request and to the https `CONNECT` alike; directly, the login node cannot resolve `api.brain-map.org` (`Could not resolve host`). The proxy's access rules refuse the host whatever the scheme, and there is no other route out: switching the code to https does not help, only the proxy's administrators can open it (`api.brain-map.org`, port 443, and port 80 while `allen_image_io.API` is http; that one host serves the RMA queries, `image_download` and `well_known_file_download`). Steps 3 to 8 wait for that, or for another route (the user's decision). Step 2's fit needs no network: it renders its twins and reads the scans files.


**[corrected 2026-11-28, D-281: the run covers every cell of the archive -- each `specimen_<id>` under `L<n>_exc` and `L<n>_inh` of `/davinci-1/home/ldellamea/Human Neurons Fitting`, 68 cells in the user's listing of 2026-11-28 (L2 exc 10, inh 1; L3 exc 18, inh 11; L4 exc 6, inh 2; L5 exc 8, inh 5; L6 exc 5, inh 2) -- not the 18 L3_exc cells this paragraph names; one task per cell, 1 core each.]**

What it does: on the 18 L3_exc cells of the passive + I_h fit (D-124.2: the cells under
`/davinci-1/home/ldellamea/Human Neurons Fitting/L3_exc/specimen_*`), per cell: the alignment, the node sample, the
calibration scans of every apt node (the cap of 30 scans per cell and set lifted by `configs/survey_screen1.json`),
then the step `screening`, which writes under `<survey>/<sid>/screening/` one sheet per apt node
(`near_<node>.png`, `far_<node>.png`: each plane's image beside its profile along the measuring line, Allen's
diameter marked on the plane at focus, a far node's sheet opening with that plane zoomed), `screening_<sid>.npz`,
`screening_index_<sid>.csv` and `candidates_<sid>.csv`. Run tag `screen1`; survey directory
`/davinci-1/home/ldellamea/Human Neurons Fitting/diameter_survey/screen1`. A value with commas goes to `qsub -v` by
name, exported; paths given to `qsub -v` have no spaces (section 9).

Checked in the sandbox **[run]**: `test_smoke_s3b.py` runs the four steps on a synthetic cell (one sheet, the files,
the candidates read back by step 2's reader); `test_smoke_survey_pbs.py` (the job script against stubs);
`py_compile`, `bash -n`, no non-ASCII byte and no CR in the files touched. Not checked: a run on real images (it
needs Allen's server), the time one cell takes with the cap lifted **[open]** -- the probe of step 5 measures it.

| # | Command (login node, one line each) | Expect |
|---|---|---|
| 1 | `cd "/davinci-1/home/ldellamea/TEEG/Towards-EEG/Passive Features/Diameter Re-measurement" && git fetch origin && git checkout sci/diameter-pipeline && git pull --ff-only && git log -1 --oneline && bash -n scripts/pbs/survey_common.sh scripts/pbs/survey_prepare.pbs scripts/pbs/survey_cells.pbs && python3 -m py_compile scripts/survey_cells.py src/allen_diameter/analysis/screening.py src/allen_diameter/loading/screening_io.py src/allen_diameter/plotting/screening_figures.py && python3 -c "import sys; b=[p for p in sys.argv[1:] if any(c>127 or c==13 for c in open(p,'rb').read())]; print('OK: bytes' if not b else 'BAD: %s' % b)" scripts/survey_cells.py scripts/pbs/survey_cells.pbs scripts/pbs/survey_common.sh src/allen_diameter/analysis/screening.py src/allen_diameter/loading/screening_io.py src/allen_diameter/plotting/screening_figures.py && grep -c "def step_screening" scripts/survey_cells.py` | the commit that carries this section or a later one; `OK: bytes`; `1` |
| 2 | `mkdir -p ~/diam && cp configs/survey_screen1.json ~/diam/ && cat ~/diam/survey_screen1.json` | `{"survey": {"calib_scans_per_cell": 100000}}` |
| 3 | `qsub -v RUN_TAG=screen1,DIAM_CONFIG_JSON=$HOME/diam/survey_screen1.json scripts/pbs/survey_prepare.pbs` | in its log: `api.brain-map.org reachable`, `pool: ...`, `select: ...` (the selection it writes is replaced in step 4); when it has finished, the three checks below the table [2026-11-28] |
| 4 | after 3, with the environment of the jobs active (`conda activate spine_env`); every cell of the archive (D-281): `A="/davinci-1/home/ldellamea/Human Neurons Fitting" && SV="$A/diameter_survey/screen1" && IDS=$(ls -d "$A"/L?_exc/specimen_* "$A"/L?_inh/specimen_* \| sed 's/.*specimen_//' \| sort -un \| paste -sd, -) && echo "$IDS" \| tr ',' '\n' \| wc -l && python3 scripts/cell_pool.py pick --pool "$SV/pool.csv" --cells "$IDS" --out "$HOME/diam/selection_all.csv" && wc -l < "$HOME/diam/selection_all.csv" && grep -c "^529878215," "$HOME/diam/selection_all.csv"` | `68`; `pick: 68 cells -> ...` and the cells by group; `69` (the header and 68 rows); `1` (the pilot is in the selection). A cell outside the pool stops the pick with `pick_cells: specimen <id> is not in the pool`: report it |
| 5 | the dry run, then the probe on the pilot 529878215 (a cell whose earlier steps are known, so a failure is the new step's): `export DIAM_STEPS=align,nodes,calibration,screening && qsub -v RUN_TAG=screen1,DIAM_STEPS,DIAM_DRYRUN=1,DIAM_CELLS=529878215,DIAM_SELECTION=$HOME/diam/selection_all.csv,DIAM_CONFIG_JSON=$HOME/diam/survey_screen1.json scripts/pbs/survey_cells.pbs` and, after reading its log, `export DIAM_STEPS=align,nodes,calibration,screening && qsub -l walltime=48:00:00 -v RUN_TAG=screen1,DIAM_STEPS,ROADMAP_DISABLE=1,DIAM_CELLS=529878215,DIAM_SELECTION=$HOME/diam/selection_all.csv,DIAM_CONFIG_JSON=$HOME/diam/survey_screen1.json scripts/pbs/survey_cells.pbs` | dry run: `cells 529878215` and a `DRYRUN: python3 scripts/survey_cells.py run` line with `--steps align,nodes,calibration,screening`, `--cells 529878215` and `--config-json`; probe: a line with `near-field, ... far-field scans` (the calibration) and one with `sheets:` (the screening), then `cells 529878215 done`; note the walltime and the memory it used (`qstat -xf <jobid>`) |
| 6 | after the probe: `SV="/davinci-1/home/ldellamea/Human Neurons Fitting/diameter_survey/screen1" && S=529878215 && ls "$SV/$S/screening" \| head -5 && ls "$SV/$S/screening" \| grep -c png && wc -l < "$SV/$S/screening/candidates_$S.csv" && du -sh "$SV/$S/screening"` | sheet names `near_<node>.png` / `far_<node>.png`; the number of sheets; that number plus one; the size of one cell's sheets (times 68 for the run) |
| 7 | after 6 looks right: `export DIAM_STEPS=align,nodes,calibration,screening && qsub -J 0-67 -l walltime=48:00:00 -v RUN_TAG=screen1,DIAM_STEPS,DIAM_SELECTION=$HOME/diam/selection_all.csv,DIAM_CONFIG_JSON=$HOME/diam/survey_screen1.json scripts/pbs/survey_cells.pbs` | 68 tasks of 1 core each, each ending with `task <i> ... done` (the pilot's task finds its steps done and skips them); in `status.csv` a cell whose step failed shows `pending` and is rerun by the same command; a cell set aside at the alignment shows `skipped:set_aside` and has no sheets (D-085.2) -- list them, the user decides whether they run with `DIAM_INCLUDE_SET_ASIDE=1` (D-098.5) |
| 8 | after 7: `cd "/davinci-1/home/ldellamea/Human Neurons Fitting/diameter_survey/screen1" && ls -d */screening \| wc -l && grep -c "skipped:set_aside" status.csv; tar -czf screening_screen1.tgz */screening && ls -lh screening_screen1.tgz` | the cells with sheets (68 less the cells set aside or failed); the count of set-aside cells; the archive to download (binary transfer) |

**Checking step 3 when it has finished** [added 2026-11-28]. Three one-line commands on the login node; the job
keeps its logs in `$HOME` (`#PBS -k eo`). Tested here on a stand-in of the archive with the job's own `pool`, `check`
and `select` commands, and on a broken variant (a cell missing from the pool, two with another layer or class, one at
another plane spacing, a traceback in stderr), which they report; `qstat` only against a stub of its record.

(a) The job's record, from the newest `diam_survey_prep.o*` in `$HOME`; the `survey` line it prints must end in
`/screen1`, or the log is an older run's:

```bash
O=$(ls -t "$HOME"/diam_survey_prep.o* | head -1) && J=${O##*.o} && echo "log $O (job $J)" && grep -m1 "survey  " "$O" && qstat -xf "$J" | sed ':a;N;$!ba;s/\n\t//g' | grep -E 'job_state|Exit_status|resources_used\.(walltime|mem)|comment'
```

Expect `job_state = F` and `Exit_status = 0`.

(b) The lines of the log that must appear:

```bash
O=$(ls -t "$HOME"/diam_survey_prep.o* | head -1) && J=${O##*.o} && grep -E 'commit |reachable|^pool:|by class and layer|without a class|^check: |^select:|\[proj\] [0-9]+ specimens|prep\] done|FATAL|ERROR|Error|Traceback' "$O"; echo "per-cell acquisition lines: $(grep -c ': dz ' "$O")"; echo "--- stderr, last 5 lines:"; tail -n 5 "${O%.o*}.e$J"
```

Expect `commit <sha>`; `api.brain-map.org reachable: specimen 529878215`; `pool: <n> Homo Sapiens cells with a
reconstruction` ($n$ = 158 on 2026-10-28, D-085's status note; Allen may have added cells since); `check: <n> cells,
0 failed; ... <n> match the configuration (dz 0.2800 um, pixel 0.1144 um, ...)`; a `select:` line (its selection is
not used: step 4 replaces it); `[proj] ... specimens listed`; `[diam-survey-prep] done`; `per-cell acquisition lines:
<n>`; stderr empty or warnings only, no `Traceback`.

(c) The archive's cells (D-281) against the pool and the acquisition check:

```bash
python3 -c 'import csv,json,os,re,sys; A=sys.argv[1]; SV=os.path.join(A,"diameter_survey","screen1"); pool={int(r["specimen_id"]):r for r in csv.DictReader(open(os.path.join(SV,"pool.csv")))}; checked={int(r["specimen_id"]) for r in csv.DictReader(open(os.path.join(SV,"acquisition.csv")))}; mis={int(k):v for k,v in json.load(open(os.path.join(SV,"acquisition.json")))["mismatch"].items()}; cls={"spiny":"exc","aspiny":"inh"}; arch=[(g,int(d[9:])) for g in sorted(os.listdir(A)) if re.match(r"L[0-9]_(exc|inh)$",g) and os.path.isdir(os.path.join(A,g)) for d in sorted(os.listdir(os.path.join(A,g))) if re.match(r"specimen_[0-9]+$",d) and os.path.isdir(os.path.join(A,g,d))]; n=len(arch); out=[i for g,i in arch if i not in pool]; diff=["%s:%d(Allen layer %s, %s)"%(g,i,pool[i]["layer"],pool[i]["dendrite_type"]) for g,i in arch if i in pool and (str(pool[i]["layer"]).strip()!=g[1] or cls.get(str(pool[i]["dendrite_type"]).strip().lower())!=g[3:])]; unchk=[i for g,i in arch if i in pool and i not in checked]; bad=["%d(%s)"%(i,mis[i]) for g,i in arch if i in mis]; print("archive cells: %d (%s)"%(n,", ".join("%s %d"%(G,sum(1 for g,i in arch if g==G)) for G in sorted(set(g for g,i in arch))))); print("in the pool: %d of %d; missing: %s"%(n-len(out),n," ".join(map(str,out)) or "none")); print("Allen layer and class as the folder: %d of %d; differing: %s"%(n-len(out)-len(diff),n-len(out)," ".join(diff) or "none")); print("acquisition checked: %d of %d; not checked: %s"%(n-len(out)-len(unchk),n-len(out)," ".join(map(str,unchk)) or "none")); print("acquisition matching (dz and pixel): %d of %d; not matching: %s"%(n-len(out)-len(unchk)-len(bad),n-len(out)-len(unchk)," ".join(bad) or "none"))' "/davinci-1/home/ldellamea/Human Neurons Fitting"
```

Expect `archive cells: 68 (L2_exc 10, L2_inh 1, L3_exc 18, L3_inh 11, L4_exc 6, L4_inh 2, L5_exc 8, L5_inh 5, L6_exc 5,
L6_inh 2)` and 68 of 68 on each of the four lines after it. A cell missing from the pool stops step 4's pick; a cell
that does not match the acquisition was imaged at another plane spacing or pixel size, and the run's configuration
(dz 0.28 um, 0.1144 um per pixel for every cell) would place its planes at wrong depths: either goes to the
orchestrator before step 4. A layer or class that differs from the folder's does not block the run (the selection
takes Allen's labels); it is reported for the record.

What comes back from the user (D-261.2, D-275.3): one file `chosen_nodes.csv` with the header `specimen_id,node_id`
once and the chosen nodes' rows, made from the `candidates_<sid>.csv` files by deleting the rows not wanted. Step 2
reads it with `step2_io.read_chosen_nodes`; the cells' scans files (`<sid>/calibration/scans_<sid>.json`, now with
the full configuration in `meta`) are step 2's other input.


## 11. The screening run in Colab (D-283, D-284) [added 2026-11-28]

Why: davinci's proxy refuses Allen's server over http and https (section 10's status note; the decision log, D-099's
notes of 2026-11-28), so the run of section 10 goes through Colab with the same cells (`configs/screen1_cells.csv`,
the 68 of D-281), steps (align, nodes, calibration, screening) and configuration (`configs/survey_screen1.json`).
Section 10's steps 3 to 8 are superseded; its steps 1 and 2 are not needed.

The notebook: `notebooks/screening_colab_2026-11-28.ipynb` (its twin `.py` in jupytext percent form), opened in
Colab from GitHub:
`https://colab.research.google.com/github/Leonardodm00/Towards-EEG/blob/sci/diameter-pipeline/Passive%20Features/Diameter%20Re-measurement/notebooks/screening_colab_2026-11-28.ipynb`.
Each cell's text says what must appear in its output. In short: Cells 0 and 1 in every session; Cell 2 the pool,
the acquisition check over the pool and the pick of the 68 with `--require-match` (`pick: 68 cells`; a cell outside
the pool or imaged at other settings stops it); Cell 3 the probe on the pilot 529878215 (its four step lines and the
`[cell 3]` line come back to the chat: they set the number of workers and give the run's length); Cell 4 every cell
with `scripts/survey_parallel.py` (SPEC Block 63), `WORKERS` at a time, resumable; Cell 5 the status; Cell 6
`candidates_all.csv` and `screen1_scans.tgz`.

Where things land: on Drive `MyDrive/diameters/survey_screen1/<id>/` (the sheets `screening/near_<node>.png`,
`screening/far_<node>.png`, the scans file `calibration/scans_<id>.json`, the markers `done/<step>.json`,
`errors.log`), the workers' logs in `survey_screen1/logs/`; the crop cache on the runtime's disk,
`/content/allen_cache_screen1/<id>/`, lost with the runtime and fetched again for a cell stopped in the middle of a
step (D-284.2).

What comes back [superseded 2027-01-01 by D-289: nothing goes to davinci; step 2 reads the scans files where they are, on
Drive, and `chosen_nodes.csv` beside them]: `chosen_nodes.csv`, cut down from `survey_screen1/candidates_all.csv` (D-261.2, D-275.3), and
`MyDrive/diameters/screen1_scans.tgz`, copied to davinci as a binary file and unpacked in
`/davinci-1/home/ldellamea/Human Neurons Fitting/diameter_survey/` (it creates `screen1/selection.csv` and
`screen1/<id>/calibration/scans_<id>.json`), where step 2's davinci run (D-274) reads them; its entry point is wave
2's and not built yet.

Checked in the sandbox **[run]**: `tests/smoke/test_smoke_survey_parallel.py` 7 pass, 1 skip; the survey suites that
touch the runner rerun, all pass; the notebook's cells executed in order against a stand-in archive with Colab's
Drive and display replaced, `pool` and `check` replaced by copies of their outputs and Cell 3's survey run by fake
outputs, Cell 4 through the parallel runner with a stub survey runner: the pick of the 68, the probe's summary, the
run, the status and Cell 6's two files as expected; a cell imaged at another plane spacing stops Cell 2 at the
pick. Not run here: Cell 1's clone (the October notebook's code) and everything that reads Allen's server **[open]**.

Runtime and workers [2026-12-01]. Colab charges compute units per hour by the runtime's type, not by the work done
on it, so more workers on one runtime cost nothing extra; a bigger runtime costs more per hour and runs more cells at
a time. Measured by a third party in 2024 (Colab shows the current rate): the standard CPU runtime 2 CPUs, 13 GB,
about 0.07 units an hour; CPU with High-RAM 8 CPUs, 51 GB, about 0.14; the TPU runtime 96 CPUs, 335 GB, about 1.76.
[corrected 2027-01-01: measured by a third party in late 2026 (README of github.com/jouyang4/AgenticColab, read that
day): standard CPU 2 CPUs (1 physical core), 12.7 GiB, 0.08 units an hour, which the user's Colab also showed on
2026-12-01; High-RAM CPU 8 CPUs (4 cores), 51 GiB, 0.26; TPU v5e-1 24 CPUs (12 cores), 47 GiB, 2.92; TPU v6e-1 44 CPUs
(22 cores), 173 GiB, 4.08, and 6.09 by another site on 2026-11-25. The 96-CPU machine is not in that list. By the same
source a CPU-bound run speeds up with the physical cores, not with the CPUs shown.]
On the High-RAM runtime start with `WORKERS = 8` [corrected 2026-12-01: the run is CPU-bound -- use the runtime with the most CPUs and `WORKERS` = the CPUs; see "Diagnosis" below]; the progress line now ends with the load and the memory in use
(SPEC Block 63, amendment 1): a load well under 8 with memory under half means more workers help (stop Cell 4, raise
`WORKERS`, run it again: it resumes); memory near the total means fewer, since a runtime out of memory restarts and
loses the cells in progress. Beyond that, Allen's server is the likely limit: HTTP 429 or 503 in a cell's
`errors.log` means fewer workers.

Observed 2026-12-01 **[run, Colab]**: 16 workers on the standard runtime (2 CPUs, 12.7 GiB) gave a load of 16 to 17
and 3.9 GiB in use (about 0.2 GiB a worker), and no cell finished in an hour (14 done, 4 set aside, 8 failed, 42 to
go before and after): processes waiting on downloads sleep and do not count in the load, so the run waits on the
CPUs or on disk (which of the two: `vmstat`, asked of the user) [corrected 2026-12-01: the CPUs -- the markers' times below; `vmstat` was not needed], not on Allen's server. Workers beyond one per CPU
then only slow every cell down; memory allows far more workers than the High-RAM runtime has CPUs.

Diagnosis 2026-12-01 (D-286) **[data inspected]**, from the run's files on Drive read through the Drive connector
(the workers' logs `survey_screen1/logs/parallel_*`, the markers `<sid>/done/<step>.json` with their `seconds`, the
set-aside cells' `cell.json`):
- The 8 failed cells are one bug, fixed at `36221da`: each was aligned (some also measured) in an earlier runtime
  -- the runs of 2026-11-29 08:58Z, 11-30 09:02Z and 12-01 07:35Z each started in a new one -- and the later steps
  opened the SWC path stored in `cell.json`, a file in the cache on a disk the new runtime no longer had
  (`FileNotFoundError` on `/content/allen_cache_screen1/<sid>/<file>.swc`): at `nodes` 531520401, 531523484,
  537297470, 548473051, 571430815; at `calibration` 508282493, 537313600, 541545716. The steps after `align` now
  fetch the SWC again under the same name (SPEC Block 16.2 (g), amendment 2). A new runtime after Cells 0 and 1
  retries them.
- Set aside at the alignment, all `low_score_ratio` (score ratio against D-089's 2.0): 571464200 (exc L2, MTG; 1.79),
  526785799 (exc L3, TemL; 1.92; coarse flip with a shift of (992, -1840) px), 569844159 (exc L3, MTG; 1.99),
  576084692 (inh L3, MFG; 1.66). Their overlays are in `<sid>/align/`; whether they run is the user's (D-281.3).
- The run is CPU-bound. The pilot alone (2026-11-28, 2 CPUs): 47 s align, 6345 s nodes (91 nodes), 2686 s
  calibration, 97 s screening -- about 2.5 h of one CPU per cell. With 4 workers on 2 CPUs: nodes 6877 to 32289 s per
  cell (48 to 120 nodes), calibration 2981 to 12830 s, screening 119 to 1351 s; about 10 cells finished in the first
  24 h, about 0.4 cells an hour, as the pilot alone. With 16 workers, align 296 to 1242 s against 37 to 284 s with 4.
- Done [on 2026-12-01; the state on 2026-12-31 is below]: 14 cells (all four steps). Left: 50 (68 - 14 - 4 set aside), about 125 h on 2 CPUs, about 30 h on 8 (beyond
  a session's 24 h: Cell 4 resumes in the next), a few hours with 50 CPUs or more (the longest cell then sets the
  time). Each worker now runs one numerical-library thread (Block 63, amendment 2); with `WORKERS` = the CPUs the
  load at the CPUs is the expected state.

Restart (D-286): stop Cell 4; Runtime > Change runtime type > the type with the most CPUs; Cells 0 and 1 (Cell 0
prints the CPUs; `WORKERS` defaults to them; Cell 1 pulls `36221da`), then Cell 4. Expect the line `[parallel] <W>
workers on <N> cpus, 1 thread each (...)`, then the 8 cells' logs going past `nodes` or `calibration` without
`FileNotFoundError`.

State on 2026-12-31 **[data inspected]** (the run's markers, sheets and logs on Drive, and the user's list of nodes,
read through the Drive connector, 10:30 to 10:41 Rome; the counts by a script on those files):
- The run. Last written 2026-12-11 20:17Z. All four steps done for 50 of the 68 cells, the 8 cells of D-286 among
  them; no new entry in any `errors.log` since 2026-12-01 07:54Z. Sheets of the 50: 3372 (2265 near, 1107 far).
  Not finished: 14 cells, all of layers 5 and 6 (L5 inh 5, L6 exc 5, L6 inh 2, L5 exc 2) -- 571642127 lacks the end
  of `screening`; 571666289 lacks `calibration` and `screening`; 528687520, 530081951, 576095991 are aligned only;
  548494556, 558211203, 569825715, 571429412, 587710671, 596052605, 613396614, 613468354, 614635228 not started. The
  sessions of 2026-12-08 to 12-11 finished 26 cells in 58.3 h (0.45 cells an hour): about 27 h for the 12 cells that
  still need `nodes` **[estimate]**. Set aside: the same 4; the user has not said what to do with them (D-281.3).
- The user's choice (D-261). Kept in a Google Sheet on the user's Drive, "Choosen nodes defocusing calibration"
  (one row per cell, entries `near_<node>` / `far_<node>`), last edited 2026-12-15 16:28Z, not in `chosen_nodes.csv`
  form. 219 different nodes in 24 cells: 152 near (19 cells), 67 far (16 cells). 20 entries repeat an earlier one
  (`step2_io.read_chosen_nodes` refuses a repeated node). Row 31 has no cell id; its four sheets (far_5523, far_8690,
  near_4008, near_4025) are in 541563728's folder, and are counted there. 16 listed cells have no node chosen. Cell
  539640410 gives 49 of the 152 near and 18 of the 67 far nodes; D-118.1's cap of 30 per cell and set is the pooled
  step 1's, step 2 has none **[open]**. Not in the list: 12 finished cells with 712 sheets -- 529898751, 571691416,
  571709783, 576107598, 576120017, 576132767, 595562635, 601958555, 611610514, 614659629, 637034000, 643582610.
  The nodes were not checked against each cell's `candidates_<id>.csv` yet.
- Cell 6 has not been run: no `candidates_all.csv` or `screen1_scans.tgz` on Drive, so nothing is on davinci yet.

State on 2027-01-01 **[data inspected]** (the output saved in the user's notebook, the workers' logs and `errors.log`, read
through the Drive connector). The user's run of 2026-12-31, started 10:16Z at `6cea9f8` with 4 workers on 2 CPUs, stood
after 3.34 h at 51 of 68 cells done (571642127 is the new one), 4 set aside, 2 failed, 11 to go. The two failures are
Allen's server answering `503 Service Unavailable` at 13:18Z, after the code's 4 attempts: 569825715 at `nodes`, 571666289
at `calibration`. Cell 4 run again retries them. The user's list of nodes has not changed since 2026-12-15.
