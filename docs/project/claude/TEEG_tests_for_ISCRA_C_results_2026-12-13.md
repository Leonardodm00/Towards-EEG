# TEEG -- tests for the ISCRA Class C: what the record already answers, and the scripts for the rest (2026-12-13)

| Date | Change |
|---|---|
| 2026-12-13 | First version, by a Towards-EEG chat, answering `HANDOFF_2026-12-13_TEEG_tests_for_ISCRA_C.md` (the HPC-proposals thread; the user's upload, not in the repository). No test has run on davinci or in Colab yet: sections 2 to 6 give what the repository, the decision log and the sandbox already establish, then the scripts and commands. Scripts on branch `sci/iscra-c-tests` from `4cd26ca`, folder `hpc/iscra_c_tests/` (runbook: its `README.md`); smoke suite 25 of 25 pass, the two slow tests included, and again on a fresh clone of the pushed branch **[run, sandbox]**. This file sits on the same branch until it is merged into `main`'s `docs/project/claude/` (the push to `main` was held for the user's word). |

Tags: **[log]** decision log on `main` (`2956b70`), with the ID; **[src]** read in the code, `sci/diameter-pipeline`
`48eecf1` or `sci/twins` `4c64661`; **[data]** the user's uploads as recorded in a handoff; **[run, sandbox]** executed
in this chat's sandbox (Intel Xeon 2.10 GHz, shared; Python 3.13, NumPy 2.5.3, SciPy 1.18.1, NEURON 9.0.1,
scikit-optimize 0.10.2); **[calc]** arithmetic run in this chat on the numbers cited; **[reasoning]** not checked;
**[handoff]** the HPC-proposals handoff, not verified here. Not used: PubMed, bioRxiv, data repositories -- every
claim here is about this project's code, decisions and runs.

## 0. State, and what each item changes in the Class C

| Item | State | What it changes |
|---|---|---|
| A. The pilot's node times in the request | answered from the record (section 1.1) | the per-node row's 24.86 min is not the decided setting; at D-171's setting with D-224's error bars, about 5x |
| B. Phase 3 of the I_h fit | answered from the record (section 1.2) | a cost the Class C rows do not hold; **a decision of yours** |
| C. 24 cores per fit | partly answered (section 1.3) | likely more cores than the fit can use; T3 measures `u` |
| D. Where the node fits can run | answered from the code (section 1.4) | Q6: the preparation needs Allen's server; the fit does not |
| T1 | script ready; pilot numbers known **[log]** | the 5,509 per cell and "about 50" become per-cell numbers |
| T2 | scripts ready (Colab + davinci); tested on the pipeline's synthetic cell | the per-node time with its class structure |
| T3 | scripts ready; tested end to end on synthetic archive cells; D-285.4 not needed for it | the 33 h and the 24 cores |
| T4 | script ready; nothing measured on disk yet | the 400 GB / 100 GB lines |
| T5 | answered from the code (section 6) | no restart exists in either fit; what one would need |
| Q1-Q6 | answered from the record where it can (section 7); Q2, Q6 and B are yours | |

## 1. Findings from the record that change the numbers before any test runs

### 1.1 The per-node fit: the request uses run 2's times; the decided setting is run 1's, and the error bars double it

- The five pilot timings of the request (2.7 to 49.3 min, mean 24.86 min) are **run 2** of notebook Cell 20 on
  2026-11-19, with `WEIGHT_KAPPA` 0.5 **[data: clear-node handoff, section 4, the user's uploads]**. Run 1, identical
  except `WEIGHT_KAPPA` 1.25: 46.7, 5.9, 86.1, 52.6, 111.0 min, mean **60.46 min** **[data; calc]**.
- D-171.1 **[log, user]**: the weights' width is "slightly larger than the FWHM" expected from Allen's diameter, i.e.
  kappa > 1; D-171.7 **[log, orchestrator, PROVISIONAL]** set kappa = 1.25, the notebook's default today **[src:
  `notebooks/cleaning_pilot_2026-11-14.py` Cell 20]**. Run 2's kappa 0.5 narrows the weights below the FWHM: a test,
  not the decided setting. Its fits also reached smaller diameters (2669: 1.566 against 2.728 um), and the fit's time
  grows with the diameter it reaches **[data; handoff section 3]**.
- Both runs predate the error bars of D-224.2 **[log]** (the model's Jacobian at `line_fine_factor` 32), the default
  since wave 7 (2026-11-23; D-233.6) and `COV_FINE_FACTOR = 32` in Cell 20 today **[src]**. Their cost relative to the
  fit alone: 107 -> 223 s (x 2.08) with Cell 26's settings on a 0.8 um synthetic node **[clear-node handoff 15.2, run in
  that chat]**; here, with Cell 20's settings on the pipeline's synthetic cell (true d 0.8 um), the fit 110.2 s and
  the error bars 134.2 s, x 2.22, peak memory 625 MB, 18 evaluations of the fit **[run, sandbox: `t2_time_node.py`]**;
  two more runs of the same node 90.2 + 111.7 s and 92.1 + 112.8 s (x 2.24, x 2.23) on the shared CPU.
- Recomputed with the request's own rule, `round(t_node x 5509 / 60)` core-hours per cell, then x 50 **[calc]**:

  | Basis | t_node (min) | core-h per cell | core-h, 50 cells |
  |---|---|---|---|
  | the request: run 2 mean (kappa 0.5, no error bars) | 24.86 | 2,283 | 114,150 |
  | run 2 mean x 2.08 (error bars) | 51.8 | 4,757 | 237,850 |
  | run 1 mean (kappa 1.25, D-171), no error bars | 60.46 | 5,551 | 277,550 |
  | run 1 mean x 2.08 (error bars, the decided chain) | 126.0 | 11,569 | 578,450 |
  | run 1 max (111.0 min) x 2.08 | 231.3 | 21,241 | 1,062,050 |

  Five nodes of one cell, timed on Colab's shared CPUs, not on an HPC core; T2 replaces every line. The last row is
  only the request's "every unit cost at its upper bound" applied to run 1 **[calc]**.

### 1.2 Phase 3 of the I_h fit is part of the real-cell protocol, and the Class C rows hold no cost for it

- D-006 (iv) **[log, user]**: "Phase 3 (bootstrap CIs) is used and must be generalised to the new vector"; D-007 C5
  **[log]**: B = 200 replicates of 100 calls (30 initial) each. The real cells' submitter bootstraps half of each
  group by default (`PHASE3_SUBSET=frac:0.5`) **[src: `submit_ih_fit.sh`]**; Phase 3 runs its replicates on one worker
  (`n_workers=1` in `_run_phase3_subset`) plus a GP profile of the envelope **[src: `run_ih_fit.py`]**. No later
  decision drops it **[log: searched "Phase 3", "bootstrap"]**; the twins' runs pass `--phase3-subset none` by
  default (`run_ih_recovery`) **[src]**.
- Order of magnitude **[calc; reasoning]**: `tw1` took a median 11 h per twin for 200 calls on one core (D-217's Why
  **[log]**), about 198 core-s per evaluation, GP overhead included; 200 x 100 = 20,000 evaluations is then about
  1,100 core-hours per bootstrapped cell, and about 1,100 hours of wall time on its one worker -- beyond any queue.
  The loss, the parameters and the cell differ from `tw1`'s, so this says only that Phase 3 as decided is larger than
  the fit itself (the request's bound: 792 core-h).
- **Your decision**: keep Phase 3 as D-006/D-007 set it (then the Class C needs a row for it and a parallel
  bootstrap), reduce it (B, the subset), or leave it out of the Class C for the real cells. T3 has an opt-in probe that
  times two replicates on the middle cell (`T3_PHASE3_B=2`).

### 1.3 The 24 cores per fit

- `--n-workers` = "processes computing the sweeps of one loss evaluation" (SPEC 2.9 (c)) **[src: `run_ih_fit.py`]**:
  the parallelism of an evaluation is at most its number of training bundles. Under D-207's role rule (the arm `ih5`)
  a cell with n hyperpolarising long steps trains on n - 2 of them (n >= 3) plus its brief SS bundle(s): 2, 4 and 6
  bundles for n = 3, 5, 7 **[run, sandbox: `t3_pick_cells.py` on three synthetic archive cells, the fit's own
  loader]**. D-244 **[log]**: 8 workers gave a factor of 3.0 to 4.3 on twins training on 3 to 4 long steps.
- The least-squares refinement's evaluations are serial calls of the residual function, each of them parallel over
  the bundles; with five parameters and finite differences, one iteration costs about 6 simulations: on the fixture,
  2 starts x `max_nfev` 3 gave 36 evaluations **[run, sandbox]**. D-267's cap is then up to 5 x 60 x 6 = 1,800
  evaluations against the search's 300; `tw5` needed 25 to 28 iterations per start **[log: D-267; calc]**.
- So a cell with 4 to 6 training bundles keeps 18 to 20 of 24 cores idle **[reasoning]**: T3 reports
  `u = T_cpu / (n_cores T_wall)` at 24 cores and the middle cell again at 8.

### 1.4 What the per-node chain needs from the network (for Q6, Leonardo, and T2's design)

- The preparation (`clean_cell.py clean`) calls Allen's API for the plane table (`allen_image_io.list_images`, not
  cached) and for the SWC (`fetch_swc` queries the API before it looks in its cache), and fetches every crop through a
  byte cache keyed by the exact request (`HttpFetcher`) **[src]**. On a machine that cannot reach
  `api.brain-map.org` it cannot run as built; davinci's proxy refuses it (D-283 **[log]**), and Leonardo's compute
  nodes are said to have no internet **[handoff, not verified]**.
- The fit (`infer_nodes.py real`) reads only the preparation's files **[src]**; T2 runs it on davinci from a Colab
  preparation.
- Ways out **[reasoning]**: the preparation where Allen is reachable, its outputs staged (T2's route; T4 measures the
  bytes), or a code change that reads the plane table and the SWC from files and refuses network access.

### 1.5 Smaller points

- D-210's count has no committed script of its own: it was computed in the gallery chat from the pilot's
  `reconstruction.swc`; the same rule is the loop of `checks/area_vs_axial_2026-11-22/node_spacing.py` (same chat,
  same day), which T1 copies; T1's gate checks it reproduces 8,496 / 5,509 **[src: grep for the numbers on both
  branches; log D-210]**.
- The liable set: 68 cells in the archive (D-281.1, from the user's directory listing **[log]**) minus the 4 set aside
  at the alignment (571464200, 526785799, 569844159, 576084692, all `low_score_ratio`; D-286 **[log]**) = 64. No
  recorded criterion gives "approximately 50" **[log: not found]**: T1 takes your exclusions as a CSV.
- The node timings come from the clear-node path (`--no-clean`, D-169: no cleaning of neighbours). The cleaning rounds
  of D-129 for contaminated nodes are not in any timing (Q3).

## 2. T1 -- nodes within 250 um, per cell

Known **[log, D-210]**: on the pilot 529878215, 5,509 of 8,496 dendrite nodes lie within 250 um of path (all 3,141
basal, 2,368 of 5,355 apical); 3,628 within 150 um. Node spacing within 250 um: median 1.15 um (10-90 %: 1.13-1.24;
max 2.55) **[run in the gallery chat: `node_spacing.out`]**. Nothing is known for the other cells.

Script: `t1_run.sh` -> `t1_node_counts.py` (login node, about a minute or two, no queue). It writes, per cell,
specimen id, group, layer, class, N_dend, N_250 (basal, apical, and thin / middle / thick by the pilot's terciles of
Allen's diameter), and which of the I_h fit's input files the folder lacks (Q4); then the sum, median and maximum of
N_250 over the liable set, and the reason each other cell is out. Gate: the pilot must give 8,496 / 5,509 / 3,141 /
2,368, else nothing is written (exit 3). Tested on fixture archives with exactly D-210's counts (gate passes) and with
one node moved beyond 250 um (gate fails, nothing written) **[run, sandbox]**.

Command and pass line: the runbook, section "T1".

## 3. T2 -- the per-node fit, timed as it would run in production

Design: steps 1-2 in Colab (the sample and the preparation, which need Allen's server, section 1.4), step 3 on
davinci (one PBS subjob per node, one core), step 4 the statistics.

- Sample: the pilot's nodes within 250 um (D-210's rule), split at the terciles of Allen's d_A = 2 r over them;
  33 thin, 33 middle, 34 thick drawn by `numpy.random.default_rng(20261213).choice` without replacement.
- Preparation timed per node twice: cold (crops downloaded into a fresh cache) and warm (cache full: the compute an
  HPC with staged crops would spend), from `clean_cell.py`'s per-node log lines.
- Fit per node: `infer_nodes.py real --nodes <id>` with Cell 20's settings today -- weights `allen`, kappa 1.25
  (D-171), bump cut 2 noise SDs (D-171.3), starts 1.0 and 1.6, error bars at `cov_fine_factor` 32 (D-224.2), in-focus
  width fixed at 0.080 um (D-172), Gaussian kernel only (D-242) -- wrapped by `t2_time_node.py`, which counts and
  times the calls of the fit's forward model and of the error bars' fine-lattice model without changing the pipeline.
- Per node i: t_i = t_prep,i + t_fit,i + t_cov,i (s), with t_prep,i the warm preparation and t_fit,i + t_cov,i the
  pipeline's own `seconds`; also process wall and CPU time, peak memory, the fit's evaluations, the outcome
  (converged / at a bound / failed).
- The cost of a cell c: T_cell(c) = sum over k in {thin, middle, thick} of N_250,k(c) x tbar_k, where N_250,k(c) is
  the number of c's dendrite nodes within 250 um whose Allen diameter falls in class k (the pilot's thresholds) and
  tbar_k the mean of t_i over the sampled nodes of class k; its standard error SE(c) = [sum_k N_250,k(c)^2 s_k^2 /
  n_k]^(1/2), with s_k the SD and n_k the number of sampled nodes of class k (times (1 - n_k / N_250,k) inside the sum
  on the pilot, whose nodes were the population sampled). Over several cells the class means are shared, so the SE of
  the sum adds per class: [sum_k (sum_c N_250,k(c))^2 s_k^2 / n_k]^(1/2). The bound uses each class's 95th percentile.

What already ran **[run, sandbox]** (the pipeline's synthetic cell, one straight 0.8 um dendrite, 14 nodes; not a
real node):

| Node | outcome | d_hat (um) | t_fit (s) | t_cov (s) | seconds | fine-lattice calls | fit evaluations | peak memory |
|---|---|---|---|---|---|---|---|---|
| 8 (run 1) | converged | 0.8135 +- 0.0019 | 110.2 | 134.2 | 244.4 | 8 | 18 | 625 MB |
| 8 (run 2, the smoke suite) | converged | 0.8135 | 90.2 | 111.7 | 201.9 | 8 | 18 | 626 MB |
| 8 (run 3, the smoke suite on the final code) | converged | 0.8135 | 92.1 | 112.8 | 204.9 | 8 | 18 | 628 MB |

Preparation of the synthetic cell's 6 nodes: 10.0 to 17.6 s each, no download **[run, sandbox]**. The real pilot's
nodes were 6 to 111 min per fit on Colab (run 1, section 1.1).

Cost of the test **[reasoning]**: about 100 nodes x 6 to 111 min x about 2 (error bars) = 100 to 250 core-hours on
davinci; 2 to 3 hours of Colab for the two preparation passes.

## 4. T3 -- one real-cell ih5 fit, timed

Known **[log]**: `tw1` (six parameters, 200 calls of which 100 random, no local refinement, one core per twin) took a
median 11 h and at most 29 h per twin (D-217's Why); `tw5`'s three least-squares starts took 5 to 28 iterations
against a cap of 30 (D-267); 8 workers sped twins up by 3.0-4.3 (D-244). The request's 33 h = "slowest twin fit,
9.9 h, times 300/90" **[handoff]** has no counterpart in the log **[log: searched]**.

D-285.4 does not block T3: the real cells' submitter (`submit_ih_fit.sh`: arm `ih6` by default, refuses `ih5`, passes
no refinement option, runs a whole group on one core, Phase 3 on half the cells) is not used; `t3_run_timed.py` calls
`run_ih_fit.main` with the twins' fit options (`run_twin_recovery.fit_argv` with `run_ih_recovery`'s defaults: F 1.9
for L3 per D-007 C4, dt 0.1 ms, the gbar box 1e-5 to 1e-3, tau_h_pk in 50 to 1000 ms), `--arm ih5` (D-282), D-267's
budget, `--n-workers` = the cores, `--phase3-subset none`. D-285.4 stays open for the production run.

- Cells: the three L3_exc cells with the fewest, a middle and the most trained bundles, counted by the fit's own
  loader and D-207's role rule (`t3_pick_cells.py`).
- Measured per job: `resources_used.walltime`, `.cput`, `.mem`, `Resource_List.ncpus`, `u`, `Exit_status` (`qstat -fx`,
  else the job's own `qstat -f` at its end); the global search's and the refinement's wall times (stamps around
  `fit_one_cell` and `refine_trf`); the evaluations (300 + `refine_n_evals`); the middle cell again on 8 cores.
- Tested end to end **[run, sandbox]**: three synthetic archive cells built by the fit's own generator with 3, 5 and
  7 hyperpolarising steps -> the picker gives 2, 4 and 6 trained bundles (D-207's rule: n - 2 long steps plus the SS
  bundle); a timed fit with a smoke budget (8 calls, 2 starts x 3 iterations, 2 workers): `fit_one_cell` 3.1 s, of
  which `refine_trf` 1.7 s, 36 refinement evaluations; `t3_report.py` on a stub `qstat` record gives u = 1.000 for
  12 s of CPU over 2 cores x 6 s. Not a timing of a real cell.

Cost of the test **[reasoning]**: at the Class C's 33 h bound, 3 x 24 x 33 = 2,376 core-hours, plus the 8-core run.

## 5. T4 -- disk per cell

Nothing on disk has been measured **[log, src: not found]**. Recorded memory, not disk: about 0.2-0.25 GiB per survey
worker in Colab (D-284, D-286 **[log]**); 625 MB peak for one node fit on the synthetic cell **[run, sandbox]**.
`t4_disk.py` (after T1-T3) sizes: every cell's archive folder (the ih5 fit's inputs), one ih5 fit's outputs, T2's
prepared inputs and fit outputs per node x N_250 (median and max over T1's liable cells), and the image data the
preparation downloaded per node (Colab's `t2_machine.json`) x N_250, an upper bound since neighbouring nodes share
crops.

## 6. T5 -- what a 24 h walltime breaks (answered from the code)

| Question | Answer | Basis |
|---|---|---|
| Can an ih5 fit restart from a saved optimiser state? | **No.** `fit_one_cell` calls `skopt.gp_minimize` with no `callback`, no `x0`/`y0`; nothing is saved during the search or the refinement; `phase2_results.csv` is written once, after the job's last cell, so a fit killed at 24 h leaves nothing of it. | **[src]** `passive_fitting_hpc_fixed.fit_one_cell`; `run_ih_fit.main`; `local_refine` (no checkpoint, resume or pickle anywhere) |
| Can the global search and each refinement start be separate jobs? | **Not as built.** The refinement chooses its starts from the search's `x_iters` / `func_vals` in memory (`wrap_minimizer_trf` -> `refine_trf`). | **[src]** `local_refine.wrap_minimizer_trf` |
| What would it take? | Save the search's evaluated points as it goes (`skopt.callbacks.CheckpointSaver`, or a callback writing `x_iters`/`func_vals`), resume a search with `gp_minimize(x0=..., y0=...)`, and a mode that runs `refine_trf` from a saved search; the five starts are independent and could each be a job. Both skopt hooks exist in scikit-optimize 0.10.2. A resumed GP search is not bit-identical to an uninterrupted one. | **[run, sandbox]** the hooks' signatures; **[reasoning]** the rest; the proposal's "restart built in month 1" **[handoff]** is this work |
| Resume at the level of cells? | The twins' runner does it: a twin killed by the walltime keeps its archive and the same command refits only the twins without results. The real cells' submitter runs a group's cells in one process, so a kill loses the cell in progress and every cell after it. | **[log]** D-217's Why; **[src]** `submit_ih_fit.sh`, `run_ih_fit.main` |
| Can a per-node task be killed and resumed at its node? | One node per process (as T2 runs it) makes the node the unit: `t2_fit_node.pbs` skips a node whose result exists. Within one process, `infer_nodes.py real` writes its table and JSON after its last node, and `clean_cell.py clean` after its last node too: a killed multi-node run leaves nothing. `clean_cell.py survey` checkpoints every `--checkpoint-every` nodes; the Colab survey runner resumes by step markers (D-284.1). | **[src]**; **[log]** D-284 |

## 7. Questions without a run

**Q1. Were the control twins without I_h ever run through the refined five-parameter fit?** No **[log]**. The
`active_fit` twins (traces without I_h, D-011 (ii), D-188.4) ran in `tw1` (arm `ih6`, 200 calls, no refinement: gbar
on its lower bound in 3 of 10, C_m 0.49, both FAIL; D-204) and in `tw2` (arm `ih5`, 200 calls, no local refinement;
D-217). The local refinement came after `tw2` (D-234, then TRF by D-245); every later run -- `tw3a`/`tw3b`, `tw4`,
`tw5`, `tw6`, `tw7`, `tw8` (planned) -- used twins with I_h only (`full`; `full_no_noise` in `tw3a`/`tw3b`) (D-244,
D-268, D-285.2).

**Q2. Every traced node within 250 um, or every second or third with interpolation?** D-216.4 **[log, user]**: the
diameters within 250 um are measured at every traced node first; midpoints only where neighbouring diameters jump.
Changing it is your decision. Evidence for it: the nodes are 1.15 um apart (median) **[run, gallery chat]**; each
node's fit reads the measuring line through that node on the planes k* +- 4, with a model tube of about 5 to 6 um each
way along the stretch (`inference.tube_half_length_um` 5.0, PROVISIONAL, D-137.3 **[src: `config.py`]**; 5.9 um in the
synthetic cell's log **[run, sandbox]**). Not
measured: how much the diameter changes between neighbouring nodes, which is what decides the interpolation error
-- a fit of consecutive nodes along a few stretches would measure it **[reasoning]**. The cost is linear in the
number of nodes fitted.

**Q3. Steps of a cell's correction that the per-node row leaves out** **[log; handoffs]**:

| Step | Per cell? | Cost recorded | Basis |
|---|---|---|---|
| the soma fit (NC5; D-216.1-3, D-251: the model gets the fitted soma) | yes | one render 5.4 s and 380 MB; one fit 50-100 renders, 8-21 min on 2 shared CPUs; a grid of four values of c in Colab plus a refinement on the HPC (D-252, D-256) | clear-node handoff 14.4 **[run in that chat]**; **[log]** |
| the preparation (crops, first stage, line, noise) | yes, per node | Colab, cold: 7.7 min for 5 nodes (2026-11-19) | clear-node handoff section 4 **[data]**; T2 measures cold and warm |
| the same-node clearance product after each fit | yes, per node | 5 s on the synthetic node (with the figures) | **[run, sandbox]** |
| the cleaning rounds of D-129 (contaminated nodes) | per node, where needed | not measured on real cells; D-169 fits clear traces only, one pass, no cleaning, "for now" | **[log]** D-129, D-166, D-169 |
| the defocus-kernel calibration (steps 1-2), the in-focus width | no: an acquisition property, pooled over cells (D-170, D-175, D-210's "sigma0 belongs to the acquisition") | the screening that feeds it: per cell 47 s align, 6,345 s nodes (91 nodes), 2,686 s calibration, 97 s screening on 2 CPUs (the pilot); about 2.5 CPU-hours per cell (D-286) | **[log]** |

**Q4. Do the ih5 fit's inputs exist for all liable cells, or for the 18 L3_exc only?** The fit reads, per cell, the
Phase-0 archive folder: `metadata.json`, `reconstruction.swc`, `ss_pulses.npz`, `ls_sweeps.npz` **[src:
`load_cells_from_archive`]**; it reads no noise model (the noise columns of its output are computed from residuals;
the per-cell noise law of D-017/D-033 serves the twins only) **[src: grep of `run_ih_fit.py`]**. The archive holds 68
cells in ten groups (D-281.1, from the directory listing, the files not checked **[log]**); T1's
`ih_inputs_missing` column checks the four files per cell. One more input differs by group: F = 1.9 is the default for
`L2_exc` and `L3_exc`; the other groups take the per-group table of `submit_all_groups_biological.sh` (D-007 C4
**[log]**). T3 fits L3_exc cells only, with F 1.9.

**Q5. Overtaken by decisions after 1 Dec not in the repository?** Nothing found. The branch heads are those the
handoff read: `main` `2956b70` (the log's last entry D-286, 2026-12-01; next free D-287, I-008) and
`sci/diameter-pipeline` `48eecf1`; `sci/twins` is at `4c64661` (2026-11-28) **[run: `git ls-remote`, 2026-12-13]**.
The project's past-chat search lists no chat after 2026-12-01 12:00 UTC **[tool]**; the HPC-proposals thread is not
in this project's search scope.

**Q6. On which system will the correction run, and does it reach Allen's server?** Yours. What the chain needs:
section 1.4.

## 8. How to run, and what to send back

Runbook: `hpc/iscra_c_tests/README.md` on `sci/iscra-c-tests` (one-time worktrees, the byte checks and smoke suite on
davinci, each test's commands, dry runs, pass lines). Order: T1 (minutes), T2's Colab cell (hours) then its array,
T3 (`pick`, dry run, `submit`, `report`), T4 last. Send back: `t1/t1_summary.txt` and `t1/t1_node_counts.csv`; the
`[t2-colab]` lines and `t2/t2_summary.md` with `t2/t2_nodes.csv`; `t3/t3_summary.md`; `t4/t4_disk.md`.

## 9. Not checked

Anything on davinci or PBS (`qsub`, `qstat -fx` fields and history, `NCPUS`, `-k eo`), the Colab cell against Allen's
server and Drive, the archive's real files, the real pilot's SWC (Allen's `_m.swc` against the archive's
`reconstruction.swc` D-210 counted: T2's gate will tell), Leonardo's or another system's network rules, the 9.9 h
twin time the request cites.
