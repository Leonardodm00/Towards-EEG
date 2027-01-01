# What the inventory of the identification codes found (2027-01-01)

| Date | Change |
|---|---|
| 2027-01-01 | Written with Block 64 (D-293), on the code of commit `3279490`. |

To give every equation a code, nine independent readers (Opus) read the whole package, line by line: 129 files, 39,612 lines.
They changed nothing. On the way they listed (1) where the code does something else than `specs/SPEC.md` or its own
docstring says, (2) which equations are written in more than one place, and (3) which settings still select an older form
of a model beside the current one. This file keeps the three lists, so that each item can be decided and then closed. Nothing
here has been corrected: the adoption of the codes changes no result.

How to read an item: the file and line are those of `3279490`; the codes in square brackets are those of the lines cited
(`specs/REGISTER.md` says what each is, `python3 scripts/check_codes.py --list CODE` where it stands now); `[run]` means the
reader confirmed it by running the code. The readers read and, where said, ran the code; four items were read again by the
orchestrator, as marked. The sorting into the three groups of part 1 is the orchestrator's. Status of every item: open.

## 1. The code and its description disagree (93)

### 1.1 A number can depend on it (30)

Which of the two is right has to be decided before the code or the SPEC is changed.

**Model: geometry, kernel, absorption, renderer, camera, configuration**

- F3. analysis/phantoms.py:205: a phantom's grid is the block plus 2 um; SPEC Block 4 (line 465) and render.py:16-18 say the tube's footprint enters too. Measured at d 1 um, 30 deg: tau moves by up to 0.007 in the block and 0.0015 on the measuring strip. [`TAB-REPLICATE`]
- F8. config.py:212: pad_um ">= 3 sigma_r of the farthest slab" holds only up to 0.92 um of defocus, and nothing checks it. [`CFG-GRID`]

**Measurement chain of a node, phantoms and table, cell level**

- F19. phantoms.py:148 with node_pipeline.py:201: a phantom's focus window uses the noisy radius d/2 + eps. SPEC.md:70-71 and focus.py:3-4 say the true radius. [`TAB-PHANTOM`, `NOD-PASS`]
- F24. focus.py:122, node_pipeline.py:421: strict `<`, so at `edge_margin_planes` = 1 only the end plane itself is flagged. SPEC.md:486 and config.py:166 say "within"; test_smoke_block13.py:426-427 pins the code's reading. [`NOD-KSTAR`, `NOD-ITERFLAGS`, `NOD-MEASURE`, `CFG-FLAGS`]
- F25. node_pipeline.py:196: the plane range widens by the pass's own tilt. SPEC.md:485 writes the raw tilt. [`NOD-PASS`, `NOD-MEASURE`]
- F26. cell.py:93: the prepended parent is tested against fixed types (3, 4). SPEC.md:540 names `dendrite_swc_types`. [`CEL-BRANCH`]

**Line renderers, neighbours' shadow, the per-node fit**

- F30. analysis/node_inference.py:465-467: keeps the lowest cost among *converged* runs, and uses the others only if none converged. SPEC Block 30 (line 1028) and the docstring (:13) say the lowest cost. [read; confirmed with forced solver statuses] [`INF-RUNS`]
- F31. analysis/coarse_fit.py:134-141: a fit out of evaluations returns "failed" with its last parameters. SPEC Block 29 Status (line 1023) says NaN parameters. [run] [`INF-COARSE`]
- F34. model/shadow.py:473: both prefilters assume sigma_r is piecewise linear, and SPEC line 1147 calls them exact. Under `renderer.kernel_family` "gaussian_table_spline" the true maximum exceeds the bound by up to 0.3 % on the default table. [run] [`SHA-FAR`]
- F39. SPEC Block 49 (line 2165) marks the SGT option dropped, its code to be removed (D-242). It is still there and selectable: model/line_sgt.py, model/line_fast.py:304-309, analysis/node_inputs.py:553-561, analysis/node_inference.py:183-212. [`INF-FORWARD`, `INF-BOX`]

**The defocus kernel's calibration, and the in-focus width's**

- F40. calibration.py:189, step2_twins.py:53: omega is documented as "NaN unless status ok". A far plane ending at_bound or not_converged keeps a finite omega (far_field.py:89-93, 98-99, copied at 193-195), so twin_statistics (step2_measure.py:137-144) and median_by_offset (calibration.py:708-710) average it [run] [`KCA-FARCORE`, `KC2-STATS`, `KCA-MEDIAN`] **Read again by the orchestrator: true.**
- F41. calibration.py:1147-1149 and SPEC 10.A: a failed fit is dropped from the anchor's bootstrap. The code drops only a ValueError (1161-1165), so a growth fit with success False is kept [run: 10 of 10 kept]; far_field.py:475 does drop such fits [`KCA-BOOTNEAR`, `KCA-BOOTFAR`] **Read again by the orchestrator: true.**
- F42. far_field.py:459-460: a draw with fewer than two distinct nodes is dropped. The code counts copies as nodes (375), so one node drawn three times is fitted [run] [`KCA-BOOTFAR`]
- F43. calibration.py:864-865 and SPEC Block 10 (Growth fit): the knot count M comes from the largest offset scanned, or offsets_planes. The code uses the largest offset with a finite width (899, 906); with none at +-3 planes M is 3, not 4 [run]
- F50. calibration_scene.py:547-548: depth 0.0 for any neighbour beyond 6 sigma; a soma disc has no such cut (578) [`KCA-ISODEPTH`]
- F52. SPEC Block 56: p is all the free unknowns; step2_fit.py:257, 272 leaves out those whose Jacobian column is all zero [`KC2-CLUSTER`, `KC2-CLASSIC`]

**Cleaning, clearness, survey, alignment, image access**

- F56. allen_image_io.py:147-150: SPEC section 3 has plane_index = section_number - min(section_number); the code takes the minimum after dropping failed planes, so a failed first section moves the origin. [`IMG-PLANES`] **Read again by the orchestrator: true.**

**The soma**

- F63. scripts/fit_soma.py:509-514: SE(V) is NaN as soon as an axis is held, so for every c-grid fit delivered [run]. SPEC section 6 (line 3106) promises SE(V) in the summary. SE(S) is instead conditional on the held axis (soma_fit.py:809-816). [`SOM-SEVOL`, `SOM-SEAREA`]
- F65. scripts/show_soma.py:80-82: "the primary dendrites' first nodes" (SPEC Block 44, lines 1339 and 1346; soma_figures.py:7 and :166) also takes the axon's first node. [`SOM-ROOTS`]
- F67. Not a breach, but a consequence SPEC does not state, soma_fit.py:417-421: the default region (1.2 r_s, D-255) ends inside `start_far_radii` (1.5 r_s). B_far is therefore always SPEC's fallback, the median of the whole region, 70 % of it soma. On a noise-free test soma B_far read 52 gl against 110, and mu_0 was 0.031 against 0.2 /um [run]. It sets only the start. [`SOM-STARTBG`]

**Entry points: survey, calibrations, table**

- F81. scripts/camera_calibration.py:84-89: with no JPEG tables in the cache, the noise match uses renderer.jpeg_qtables when it is set. The docstring (lines 16-17) and SPEC Block 11 say the configured quality, and the record says "quality N" (confirmed by running it). [`RUN-CAMNOISE`]
- F83. scripts/pbs/build_table.pbs:68: SPEC 14.6 gives n_draws as the default, but the job uses the literal 100000 even when DIAM_CONFIG_JSON sets another phantom.n_draws (48 in configs/gate2_reduced.json). [`RUN-JOBDRAWS`]
- F84. scripts/survey_cells.py:531: phantom rows enter the coverage band by their stored in_S. SPEC Block 17's notation (D-098.3) has S recomputed in the pooled analyses of 17.3. [`RUN-PHBAND`]
- F85. scripts/survey_cells.py:267 with :849: under `--cache-per-cell` (the survey array and the parallel runner) the camera step reads the cell's own crops. SPEC 18.3 speaks of a cache every cell shares.
- F86. scripts/calibrate_kernel.py:105-106: the docstring says offsets and depth are drawn "as in the table's design". They are drawn even with phantom.subpixel_offset or axis_depth_jitter false, where the table gives 0 (confirmed by running it). [`RUN-CALDRAW`]

**Entry points: cleaning, per-node fits, comparisons**

- F88. plane_differences.py:179, 260, 325, 726: the docstrings and SPEC Block 11 call d_hat "the pilot's fitted diameter". With the default `measure.pilot_diameter` = "allen" (D-178) it is Allen's 2r, held: the d-line, the blend's weight w(d_hat) and the iteration's comparison line k_Gd are sized from Allen's diameter. Run on the synthetic cell: 0.6000 um (= 2r), against 0.8491 um under "free". [`EXP-SQUARE`, `EXP-DLMIN`, `EXP-BLEND`, `EXP-PKITER`]
- F89. plane_differences.py:451, 457: `pick_summary` counts nodes without a sharpest plane (k_star = -1), while its docstring says "over the nodes with both planes". Run: one such node gives |diff| = 119 planes. [`EXP-PDSUM`]
- F91. clean_cell.py:1039-1049: with `--sigma-r0-um`, the base renderer recorded for infer_nodes.py is the table already re-anchored. SPEC Block 36 am. 22 defines the base as the table before any re-anchoring. Run: a later "calibrated" gives the same table, and "fixed" keeps s0. [`EXP-WIDTH`]
- F92. clean_cell.py:842: a node refined in an earlier round whose last fit failed is recorded own = "not_refined". SPEC Block 36 am. 11 (iii) makes the product for every row that is `refined`, and the row stays `refined`. [`EXP-OWNEST`]
- F93. clean_cell.py:727-730: SPEC Block 36 am. 6 (F3) puts every work-list node with a finite pilot at its pilot's values. The code also requires d_hat > 0 and mu_hat > 0. [`EXP-ROUND0`]

### 1.2 A figure, or what a figure says it shows (13)

**The defocus kernel's calibration, and the in-focus width's**

- F44. calibration_report.py:89, 117-118 against SPEC 10.F (1): the far law is not reduced by sigma_0^2 [`KCA-STAGELAW`, `KCA-LAWRES`]

**The soma**

- F62. soma_fit_figures.py:291 (panel title), :4 and :208 (docstrings) say "model B_k tau_k". The model passed is (b0 + b1 u + b2 v) tau_k (scripts/fit_soma.py:420; SPEC Block 51 (5), line 2119). SPEC line 2004 still has the old form. [`SOM-PLANERMS`]

**Figures**

- F68. calibration_figures.py:153-158: the example node's widths are drawn at k - k*, but "its curve" is drawn at (z_k - z_ax)/dz. Exact data therefore miss their own curve whenever the fitted axis is not at k* (confirmed by running it on synthetic input; SPEC 10.F (2)). **Read again by the orchestrator: true.**
- F69. calibration_figures.py:101: panel (b)'s medians are drawn at k - k*, while the axis label (121-122) and the title say offset from the fitted axis. [`FIG-AXISOFF`]
- F70. calibration_figures.py:103: the law is drawn at -delta/dz; SPEC 10.F (1) says delta/dz. [`FIG-AXISOFF`]
- F71. calibration_figures.py:102-103, far stage: the near table inside |delta| < delta_0 (SPEC 10.F (1), 15.7) is not drawn. [`FIG-AXISOFF`]
- F72. calibration_figures.py:103, far stage: the law (from analysis/calibration_report.py:89) lacks the "- sigma_0^2" of SPEC 10.F (1). SPEC 15.4's definition of c_j supports the code. [`FIG-AXISOFF`, `KCA-STAGELAW`]
- F73. calibration_figures.py:212-214 and 187: the "last pass's window" is centred on the fitted centre. The fit centred it on the pass's start (analysis/calibration.py:149, analysis/far_field.py:79). [`FIG-CORE`, `KCA-OMEGA`, `KCA-FARWINDOW`]
- F74. calibration_figures.py:413: a soma that was not evaluated is drawn solid grey; SPEC 10.F (5) asks for dashes, as for segments. [`FIG-SHADOWED`]
- F75. calibration_figures.py:475: bar width is 0.2 + 0.6 W/W_max; the SPEC and the docstring say as wide as W relative to the grid's largest. [`FIG-STRIPEBARS`]
- F77. cleaning_figures.py:468: without half_length_um the edges run 1.5 zoom_um; the docstring (415) and SPEC Block 31 amendment 3 say zoom_um. [`FIG-FOCALVIEW`]
- F79. survey_figures.py:162: the docstring (144) says boxes at 5-25-50-75-95 %. matplotlib ends the whiskers on the outermost data point inside 5-95 %, not on the percentiles (confirmed by running it). [`FIG-DIAMBOX`]
- F80. figures.py:683: the axis label says "fraction per grey level", but line 679 draws the fraction per bin. The two agree only for 1 gl bins (`--entropy-bin-gl`).

### 1.3 Only the text is wrong or out of date (50)

The code is as decided; the SPEC, a docstring or a comment has to follow.

**Model: geometry, kernel, absorption, renderer, camera, configuration**

- F1. config.py:79: S has neither faint nor dark; SPEC 2.2 (lines 136-141) still lists both (dropped by D-030, D-096). [`CFG-SELECT`]
- F2. render.py:339-340, scene_render.py:334-335: the FFT pads by 6 sigma_max/h samples; SPEC 2.3 (lines 195-197) says twice the grid. SPEC Block 4 agrees with the code. [`REN-FFT`, `REN-SCFFT`]
- F4. config.py:292, 267-268: isolation depth 0.3 gl, tilts 10 and 15 deg; SPEC Block 10's parameter list (line 598) says 0.03 and 5. [`CFG-PATCH`, `CFG-NEARCAL`]
- F5. config.py:460-467: the SGT option is still there; SPEC Block 49 (line 2165) says dropped, its code to be removed (D-242). [`CFG-SGTPSF`]
- F6. tube_model.py:82: scipy's roots_legendre; SPEC Block 3 names numpy's leggauss (same rule). [`PRO-QUAD`]
- F7. analysis/camera_fit.py:6-7: says 3 gl injected reads about 1.5 gl after the chain; run: 2.14 (SPEC Block 11: 2.13).
- F9. config.py:266: the far set's "scan is not built"; analysis/far_field.py:146 builds it. [`CFG-NEARCAL`, `KCA-FARSCAN`]
- F10. config.py:276: "S itself keeps the flag" faint; config.py:79 does not. [`CFG-NEARCAL`, `CFG-SELECT`]
- F11. config.py:330: the cap of 30 "pooled: S3c"; analysis/calibration_pool.py:63-64 uses the survey's caps (no pooled cap, D-118.2). [`CFG-SETSIZE`, `KCA-POOL`]
- F12. config.py:89: light direction "matters only through the partition"; hybrid.py:127-131 uses it too. [`CFG-ACQ`, `ABS-BACK`]
- F13. config.py:203, kernel.py:110-111: sigma_r(0) "never identified by the stacks"; Block 42 (config.py:494-516) fits it on thick nodes. [`CFG-KERNEL`, `KER-ANCHOR`, `CFG-SIGMA`]
- F14. config.py:5-6: "nothing in model/ or analysis/ reads a number" from outside config; blur_kernels.py:66-72, analysis/camera_fit.py:22, 36, 42-48 and analysis/fit_variants.py:56-59 hold their own. [`KER-SHAPES`, `CAM-CLIPSD`, `CAM-MATCH`, `NOD-VARSET`]
- F15. kernel.py:68: "not available before Block 10"; Block 10 exists, "empirical" is still not built, and validate() accepts the name. [`KER-SIGMA`]
- F16. config.py:50, 57, 106-109: cite D-030 for the focus rule; the log's ID is D-035 (SPEC line 387). [`CFG-CHOICES`]

**Measurement chain of a node, phantoms and table, cell level**

- F17. phantoms.py:160 (flags at config.py:79): S has no faint or dark criterion. SPEC.md:136-141 (2.2) still lists both; Block 14.1 agrees with the code. [`TAB-SELECT`, `CFG-SELECT`, `CFG-FIT`]
- F18. node_pipeline.py:167: the background masks only the node's own branch. SPEC.md:118-120 (2.2) and config.py:124 say any SWC segment; Block 5 and D-064 agree with the code. [`NOD-BBLOCK`, `CFG-BBAR`]
- F20. node_pipeline.py:186, :299: the pilot holds d at twice the branch radius by default. SPEC.md:127 (eq. 3) fits d; only SPEC.md:1235 states the change. [`NOD-HELDD`, `NOD-REDRAW`]
- F21. Same lines: this is a fifth use of a phantom's branch radius. phantoms.py:25 and SPEC.md:679 (14.2) say four.
- F22. plane_iteration.py:253-254 and SPEC.md:621: "at k* the fit is the pilot's". That is false at the default `pilot_diameter`: a small run gave 0.600 um for the pilot and 1.003 um for the refit. SPEC.md:1237 has it right. [`NOD-REFIT`]
- F23. focus.py:23-24: the docstring says the parabola goes through the three best scores. The code uses k* and its two neighbours (focus.py:137). [`NOD-KSTAR`]
- F27. loading/table_io.py:106: the table file holds axes, grid arrays and support. SPEC.md:325 still says spline weights, tau grid, failure grid.
- F28. fit.py:273: the docstring says "the deliverable fit". Since Block 13 the deliverable is the SGT fit (SPEC.md:146-147). [`NOD-FITSTART`]
- F29. config.py:255: the comment says every draw comes from `default_rng(seed)`. phantoms.py:83, :107, :124 use `[seed, g]`, `[seed, g, r, 1]`, `[seed, g, r]`. [`CFG-PHANTOM`, `TAB-FEATURES`, `TAB-BRANCHR`, `TAB-NUISANCE`]

**Line renderers, neighbours' shadow, the per-node fit**

- F32. analysis/coarse_fit.py:80-81: docstring says `at_bound` comes from the solver's `active_mask`. The code (:131-133) also flags within 1e-3 of the box (D-236). [`INF-COARSE`]
- F33. analysis/coarse_fit.py:5 and SPEC Block 29 (line 1015): name `stretch_profiles` as the pipeline's predictor. analysis/node_inputs.py:519 uses `line_fast.line_profiles` (D-138.4, SPEC line 1082). [`INF-PREDICT`]
- F35. model/shadow.py:46 and :360: say `_SHARE` = False renders every neighbour. The prefilters (:766-769) still skip some unless `_PREFILTER` is False too. [`SHA-SWITCH`, `SHA-IMAGE`]
- F36. analysis/node_inputs.py:227: docstring puts the stand-in stretch 1 km from the patch. The code (:235) puts it 1000 um away; no effect, its mu is 0. [run] [`INF-SHADOWALL`]
- F37. src/allen_diameter/config.py:445: says the tube reaches "at most this far each way". analysis/node_inputs.py:94-99 goes to the first node beyond `tube_half_length_um` (SPEC Block 36, amendment 3). [`CFG-LINEMOD`, `INF-OWN`]
- F38. model/line_sgt.py:48: docstring says TABLE_THETA nodes. The code (:256) uses TABLE_THETA + 1. [`LIN-SGTUNIT`]

**The defocus kernel's calibration, and the in-focus width's**

- F45. sigma_calibration.py:73-74: the docstring says within 1e-6 of a bound; the code (57, 352) and the SPEC say 1e-3
- F46. calibration.py:15-17: the module docstring says the far scan is not built; scan_node runs it (597)
- F47. calibration.py:21-23: the module docstring measures the dip against the node's own background rule; the code uses the planar background (376-385)
- F48. calibration.py:497-501: the docstring gives only the square's isolation test; the default runs the stripe's (513-514)
- F49. calibration_scene.py:251 and SPEC 10.I: 16 quadrature nodes; the code takes 16 to 512 (226), as SPEC 10.S says [`KCA-SHADOW`]
- F51. SPEC Block 15, Public API: fit_far_slope(..., sigma0_fixed=True); the code has weights, k_star and cells instead (far_field.py:356)

**Cleaning, clearness, survey, alignment, image access**

- F53. allen_image_align.py:147: the docstring calls swc_to_full_px "the one place the transform is computed"; it is computed again at the places listed above. [`ALI-TRANSFORM`]
- F54. allen_image_align.py:307, 321: the docstring lists ON, ALONGSIDE and NOT ON; the code also returns FAR (421-422). [`ALI-REGCHECK`]
- F55. node_features.py:220, SPEC Block 23: max_relative_change is said to give the stop rule's inputs; only tests call it, and run_rounds computes its own change over the refined nodes (clean_iteration.py:331-336). [`CLN-RELCHG`, `CLN-ITER`]
- F57. cell_alignment.py:250: the tile side is max(2, round(b0/rho_c)); SPEC 16.2 (c) has no floor of 2 (no effect at the defaults). [`ALI-RATIO`]
- F58. survey.py:14-15, SPEC Block 11: "the share the dark flag removes"; the flag is only a label since D-030 (not in SELECTION_FLAGS, config.py:79). The number (survey.py:138, 153) is the share of converged nodes above alpha_dark_flag. [`CFG-SELECT`, `SUR-SUMMARY`]
- F59. cell_selection.py:6: the docstring gives the classes exc, inh or None; class_map has a third, sparsely_spiny (config.py:344). [`CFG-CELLS`]
- F60. allen_image_measure.py:8-11: "every function below works on darkness", background minus I with the background from the profile's ends; centre_of_dark_mass uses max(I) - I (124).
- F61. SPEC Block 0 lists allen_image_measure.perpendicular_profile and fwhm_um as used downstream; no other module in src/ or scripts/ calls them.

**The soma**

- F64. soma_render.py:259 and SPEC Block 45 (lines 1574-1575) say `with_kernel` refuses every family but "gaussian_table". It also accepts "gaussian_table_spline" (kernel.py:40, :145) [run]. [`KER-SPLINE`, `KER-SCALE`]
- F66. soma_view.py:44-45: the docstring says the side is rounded up to whole pixels; the code adds one more pixel, as SPEC does. [`SOM-CROP`]

**Figures**

- F76. calibration_figures.py:117: the median residual per offset is computed here; the module docstring and SPEC 10.F say the module computes nothing. [`FIG-RESMED`]
- F78. clearness_figures.py:92: the docstring says it returns vmin and vmax; line 100 returns the pixels in view. [`FIG-PAGEVIEW`]

**Entry points: survey, calibrations, table**

- F82. SPEC section 6 (lines 3087-3088): gives `DIAM_N_TOTAL` and `--start/--stop`; the code reads `DIAM_N_DRAWS` (pbs/build_table.pbs:68) and `--draw-start/--draw-stop` (build_table.py:161-162). In a dry run, the 2-replicate probe as written there asks task 0 for draws 1-50000. [`RUN-JOBDRAWS`]
- F87. scripts/survey_parallel.py:175-176: the docstring (lines 4-5) says every cell whose steps are not all done is split among the workers. Set-aside cells are not, without `--include-set-aside`; SPEC Block 63 agrees with the code. [`RUN-TODO`]

**Entry points: cleaning, per-node fits, comparisons**

- F90. infer_nodes.py:102-105, 249-279, 285-291, 421-425: the SGT stage and its options are still in the code. SPEC Block 36 am. 23 and Block 49 mark them DROPPED (D-242). [`EXP-KSWITCH`, `EXP-SGTFIT`]

## 2. One equation written in several places (176)

Each place has its own code. When one of them is changed, the others named with it have to be looked at; where the two should be
one, a single function is safer.

**Model: geometry, kernel, absorption, renderer, camera, configuration**

- E1. Plane loop (direct, coarse-grid, FFT): render.py:289-362 and scene_render.py:286-357; its FFT part also in soma_render.py:277-306 [`REN-DIRECT`, `REN-SCDIRECT`, `SOM-FFTBOX`]
- E2. Chord of a line in the tube: geometry.py:247-296 and hybrid.py:80-132 [`GEO-CHORD`, `ABS-BACK`]
- E3. Light history h: hybrid.py:152-170 and scene_render.py:99-115 [`ABS-HISTORY`, `ABS-JOINT`]
- E4. Hybrid booking a_j h(zbar_j): hybrid.py:185-192, scene_render.py:157-169, line_fast.py:422-430 [`ABS-HYBRID`, `ABS-SCENE`, `LIN-ABSORB`]
- E5. Partition booking T_<j (1 - e^-a_j): render.py:177-179, scene_render.py:151-155, shadow.py:171-172 and 198-199, line_render.py:244-246, line_fast.py:422-432, soma_render.py:289-290 [`ABS-MODES`, `ABS-SCENET`, `SHA-SLABS`, `SHA-SOMA`, `LIN-REF`, `LIN-ABSORB`, `SOM-ABSORB`]
- E6. Slab lattice over the grid's columns: render.py:135-142, render.py:271, scene_render.py:87-96, shadow.py:190, line_render.py:205, line_fast.py:370 and 573 [`GEO-LATTICE`, `REN-PAIRS`, `GEO-SCENELAT`, `SHA-SOMA`, `LIN-REFGRID`, `LIN-SETUP`, `LIN-SPLIT`]
- E7. Synthetic block's steps: render.py:386-391, scene_render.py:375-381, analysis/step2_render.py:105-110 [`REN-BLOCK`, `REN-SCBLOCK`, `KC2-RENDER`]
- E8. Padding ceil(pad_um / p_x): analysis/phantoms.py:205, analysis/step2_render.py:105, scripts/calibrate_kernel.py:121 [`TAB-REPLICATE`, `KC2-RENDER`, `RUN-CALSYN`]
- E9. Fine grid's origin: render.py:116-118 and shadow.py:253-255 [`GEO-BLOCKGRID`, `SHA-LATTICE`]
- E10. Local coordinates (S1): geometry.py:122-130, ray_world.py:99-101, shadow.py:140 (u only) [`GEO-FRAME`, `REN-RAY`, `SHA-SLABS`]
- E11. Profile quadrature (B3.1): tube_model.py:136-146 and 175-183 [`PRO-BLUR`, `PRO-KERNEL`]
- E12. Table re-anchored at another sigma_r(0): kernel.py:121-127 and 152-159 (c = 1); sqrt(sigma_0^2 + G) also in analysis/calibration.py:999-1002 [`KER-ANCHOR`, `KER-SCALE`, `KCA-TABLE`]
- E13. Continuation slopes: kernel.py:76-88 and analysis/contamination.py:350-351 [`KER-SLOPE`, `CLN-BOUND`]
- E14. Spline of the variance's growth, tangent beyond: kernel.py:44-55 with 92-97, and analysis/calibration.py:764-808 [`KER-SPLINE`, `KER-SIGMA`, `KCA-BASIS`]
- E15. SGT two-piece stretch: blur_kernels.py:254-257 and 270-277 [`KER-SGT`]
- E16. Factor 2 sqrt(2 ln 2): blur_kernels.py:73, line_sgt.py:98, analysis/line_weights.py:29, analysis/calibration.py:70, analysis/fit.py:150 (squared) [`KER-SHAPES`, `LIN-SGTCONST`, `INF-FWHM`, `KCA-FWHM`, `NOD-FITSTART`]
- E17. alpha = mu d / cos(phi): tube_model.py:61 and scripts/calibrate_kernel.py:150 [`PRO-ALPHA`]
- E18. <1/s_z> = 1.447: ray_world.py:67-69 (computed) and config.py:505 (typed) [`ABS-CONE`, `CFG-SIGMA`]
- E19. JPEG-table check: config.py:1169-1178 and loading/jpeg_tables.py:44-53 [`CFG-RANGES`]
- E20. Numbers typed more than once: pixel pitch 0.1144: config.py:87, 120, 205, 206; sigma_r(0): config.py:200 and 203 (validate() compares them); stretch allowance 2.1: config.py:55 and line_sgt.py:112; SGT box: config.py:144-146 and 462-464; (0.1, 2.0) um, 1e-4 um, 30: config.py:143, 148, 149 and analysis/fit_variants.py:57-59; END_CUTS: config.py:65 and geometry.py:44 [`CFG-ACQ`, `CFG-LINE`, `CFG-GRID`, `CFG-KERNEL`, `CFG-CHOICES`, `LIN-SGTCONST`, `CFG-SGTFIT`, `CFG-SGTPSF`, `NOD-VARSET`]

**Measurement chain of a node, phantoms and table, cell level**

- E21. Point-to-segment distance: background.py:16 = contamination.py:95, :329 = cleaning.py:110, :180 = soma_view.py:186 [`NOD-SEGDIST`, `CLN-POLLUTION`, `CLN-RANK`, `CLN-TIER`, `SOM-TUBEMASK`]
- E22. Raw direction over the path window: node_pipeline.py:141 = candidate_search.py:121 = contamination.py:78 [`NOD-RAWDIR`, `KCA-TRACEDIR`, `CLN-TRACELINE`]
- E23. Path length along nodes: node_pipeline.py:60 = cell.py:104 = node_inputs.py:76 [`NOD-PATHLEN`, `CEL-BRANCH`, `INF-BRANCH`]
- E24. Measuring axis from theta: path.py:50 = plane_iteration.py:195, :235 = node_pipeline.py:321 = survey.py:179 = calibration.py:231 [`NOD-ANGLES`, `NOD-LINEPROF`, `NOD-PLANEIN`, `NOD-REDRAW`, `SUR-ATNODE`, `KCA-LINE`]
- E25. Centre weights: fit_variants.py:224 = line_weights.py:58 = coarse_fit.py:91 = contamination.py:174 [`NOD-CWEIGHT`, `INF-WEIGHT`, `INF-COARSE`, `CLN-INDEX`]
- E26. Reweighting loop: fit_sgt.py:279 = fit_variants.py:302 = node_inference.py:570 (at the cap: status failed / status kept / `converged` False) [`NOD-SGTIRLS`, `NOD-VARIRLS`, `INF-RECENTRE`]
- E27. Run kept, at_bound, status: fit.py:190 = fit.py:250 = fit_variants.py:248, :279 = fit_sgt.py:188, :258 (a shape at its bound sets the status in fit_variants, not in fit_sgt) [`NOD-QUICKFIT`, `NOD-HELDFIT`, `NOD-VARFREE`, `NOD-SGTSTATUS`, `NOD-SGTFIRST`]
- E28. SGT objective: fit_sgt.py:169 = fit_sgt.py:178 [`NOD-SGTMODEL`]
- E29. Focus smoothing: focus.py:41 = node_pipeline.py:227 [`NOD-SCOREIN`, `NOD-DIPFLAGS`]
- E30. End-of-range test: focus.py:122 = node_pipeline.py:421 [`NOD-KSTAR`, `NOD-ITERFLAGS`]
- E31. Masked-median block: node_pipeline.py:155 = survey.py:250 (there about the fitted centre) [`NOD-BBLOCK`, `SUR-BGSTATS`]
- E32. Request bounds: node_pipeline.py:267 = survey.py:171 [`NOD-REQUEST`, `SUR-ATNODE`]
- E33. Line fits the square: plane_iteration.py:347 = scripts/variant_iteration.py:106 [`NOD-GRADITER`, `EXP-SQREUSE`]
- E34. Segments meeting a block: plane_iteration.py:429 = calibration_scene.py:87 (there with a reach) [`NOD-SCENE`, `KCA-SEGMENTS`]
- E35. Selection S: phantoms.py:156 = phantoms.py:180 (object, stored row; one code) [`TAB-SELECT`]
- E36. By-draw sandwich: table.py:363 = table.py:389 (by factors, by pairs; one code) [`TAB-SANDWICH`]
- E37. Nodes along a tube's axis: phantoms.py:143 = step2_measure.py:77 [`TAB-PHANTOM`, `KC2-BRANCH`]
- E38. Sub-pixel offset and axis-depth laws: phantoms.py:126 = scripts/calibrate_kernel.py:105 (another seed key) [`TAB-NUISANCE`, `RUN-CALDRAW`]
- E39. Frustum area: loading/swc_io.py:269 = cell.py:120 (they differ at the soma: parent's radius / node's own radius) [`CEL-FRUSTUM`, `CEL-AREA`]
- E40. SWC to image frame: cell.py:56 = src/allen_image_align.py:148 [`CEL-FRAME`, `ALI-TRANSFORM`]
- E41. Half-depth width: fit.py:101 = src/allen_image_measure.py:67 (there with its own background) [`NOD-FITSTART`, `IMG-FWHM`]
- E42. Constants: plane_iteration.py:53, :313 = config.py:155, :156, :158; fit_variants.py:57-59 = config.py:143, :148, :149 [`NOD-LINEMULT`, `NOD-GRADITER`, `CFG-ITER`, `NOD-VARSET`, `CFG-SGTFIT`]

**Line renderers, neighbours' shadow, the per-node fit**

- E43. Exact pixel mean of a Gaussian: model/line_render.py:123 and model/line_fast.py:185 [`LIN-PIXMEAN`, `LIN-TOEPLITZ`]
- E44. Pixel box: model/line_render.py:182-187 and model/line_fast.py:211 [`LIN-REFGRID`, `LIN-GRID`]
- E45. Fine lattice over the footprint: model/line_render.py:190-202 and model/line_fast.py:222 [`LIN-REFGRID`, `LIN-GRID`]
- E46. Slabs, widths, reach, kept samples: model/line_render.py:205-222 and model/line_fast.py:370-386 [`LIN-REFGRID`, `LIN-SETUP`]
- E47. Slab lattice laid again for the split: model/line_fast.py:370 and model/line_fast.py:572-574 (mismatch caught at :596) [`LIN-SETUP`, `LIN-SPLIT`]
- E48. Light absorbed per slab: model/line_render.py:239-249, model/line_fast.py:422-434, model/render.py:171-181 and model/shadow.py:168-172; vertical partition only: model/shadow.py:198-199 and model/soma_render.py:289-290 [`LIN-REF`, `LIN-ABSORB`, `ABS-MODES`, `SHA-SLABS`, `SHA-SOMA`, `SOM-ABSORB`]
- E49. tau = 1 - read: model/line_render.py:259-263 and model/line_fast.py:439-445 [`LIN-REF`, `LIN-BLUR`]
- E50. Sample points of the line: model/line_render.py:95-97, model/shadow.py:821-823 and analysis/profiles.py:51-52 [`LIN-PIXELS`, `SHA-STRETCH`, `NOD-PROFILE`]
- E51. Skewed SGT kernel, even part: model/line_sgt.py:454 and :549; stretched radii: :463-466 and :555-558 [`LIN-SGTSKEW`, `LIN-SGTXFER`]
- E52. 2 sqrt(2 ln 2): model/line_sgt.py:98, analysis/line_weights.py:29 and model/blur_kernels.py:73 [`LIN-SGTCONST`, `INF-FWHM`, `KER-SHAPES`]
- E53. Rule "kept in the sum": model/shadow.py:638-653 and :779-790 [`SHA-KEPT`, `SHA-IMAGE`]
- E54. Footprint pasted on the patch: model/shadow.py:432 and :579 [`SHA-BOXED`]
- E55. Neighbour's radius and widened depth range: model/shadow.py:482-497 and :538-549 [`SHA-FAR`, `SHA-BOUND`]
- E56. Footprint's bounding box: model/shadow.py:350 and :484-487 [`SHA-BOX`, `SHA-FAR`]
- E57. Own segment or neighbour: model/shadow.py:221-234, analysis/cleaning.py:155-158 and analysis/contamination.py:305-306 [`SHA-NEIGH`, `CLN-TIER`, `CLN-RANK`]
- E58. At a bound (1e-3 of the box): analysis/node_inference.py:262 and analysis/coarse_fit.py:131-133; without the solver's mask: analysis/soma_fit.py:596 and analysis/sigma_calibration.py:350 [`INF-ATBOUND`, `INF-COARSE`, `SOM-ATBOUND`, `SIG-ATBOUND`]
- E59. (J^T J)^-1: analysis/node_inference.py:272, analysis/soma_fit.py:570 and analysis/sigma_calibration.py:324 (the last two with a pseudo-inverse fallback) [`INF-COV`, `SOM-COVAR`, `SIG-COV`]
- E60. near_end: analysis/node_inputs.py:113 and :411 [`INF-OWN`, `INF-BUILD`]
- E61. Planar background with one MAD trim: analysis/node_inputs.py:276-291 and analysis/calibration_scene.py:171-178 (the first centres residuals on their median, the second does not) [`INF-BACKGR`, `KCA-BGPLANE`]
- E62. Unshaded pixels, rows and reach: analysis/node_inputs.py:340-351 and analysis/calibration.py:259-273 [`INF-UNSHADED`, `KCA-SUPPORT`]
- E63. Strip mask of the line: analysis/node_inputs.py:666-670 and analysis/profiles.py:64-73 (the first adds one pixel of margin) [`INF-LINEMASK`, `NOD-STRIP`]
- E64. Weight exp(-|v - v_c|/lambda): analysis/line_weights.py:58, analysis/fit_variants.py:224, analysis/coarse_fit.py:91 and analysis/contamination.py:174 [`INF-WEIGHT`, `NOD-CWEIGHT`, `INF-COARSE`, `CLN-INDEX`]

**The defocus kernel's calibration, and the in-focus width's**

- E65. Shadow integral: calibration_scene.py:238-244, :260-265, contamination.py:269-273. Its node count: calibration_scene.py:226, :290, contamination.py:251 [`KCA-SHADOW`, `KCA-SHADOWVEC`, `CLN-DIPS`, `KCA-QUADRULE`, `KCA-RHOTAU`]
- E66. Growth read by the not-a-knot cubic with tangent continuation: calibration.py:770-779 + 802-807, model/kernel.py:52-55 + 95-97 (kernel.py also floors G at 0) [`KCA-BASIS`, `KER-SPLINE`, `KER-SIGMA`]
- E67. Far law sigma_0 + gamma(|delta| - delta_0): far_field.py:391-394, calibration_report.py:89, :117-118, :173, :217, model/kernel.py:91 [`KCA-FARMODEL`, `KCA-STAGELAW`, `KCA-LAWRES`, `KCA-LAWCURVES`, `KCA-POOLLAW`, `KER-SIGMA`]
- E68. sqrt(sigma_r(0)^2 + G): calibration.py:999-1003, :1040-1043 [`KCA-TABLE`, `KCA-ANCHKNOT`]
- E69. Scan loop and flattened profile: calibration.py:369-392, far_field.py:173-197 [`KCA-NEARSCAN`, `KCA-FARSCAN`]
- E70. Peak and depth of the dip: calibration.py:130-136, far_field.py:114-122 (wider smoothing) [`KCA-PEAK`, `KCA-FARPEAK`]
- E71. Jacobian and SE of the Gaussian core: calibration.py:92-98, far_field.py:310-317 [`KCA-CORESE`, `KCA-SEMODEL`]
- E72. Residual RMS by plane offset: calibration.py:842-848, far_field.py:348-353 [`KCA-NEARRMS`, `KCA-FARRMS`]
- E73. Bootstrap plan: calibration.py:1131-1139, far_field.py:486-494. SD of the resamples: calibration.py:1154-1168, far_field.py:466-478 [`KCA-ANCHORSE`, `KCA-GAMMASE`, `KCA-BOOTNEAR`, `KCA-BOOTFAR`]
- E74. Band of the far fit's planes: far_field.py:272, candidate_search.py:199, calibration_report.py:398. step2_twins.py:266-267 takes the same band from another field (step2.far_planes) [`KCA-FARSNR`, `KCA-FEWPLANES`, `KCA-FITPLANES`, `KC2-PLANES`]
- E75. Band of the dip's area: far_field.py:264, calibration_report.py:397-398 [`KCA-DIPAREA`, `KCA-FITPLANES`]
- E76. Flatness bound per set: calibration.py:463-464, candidate_search.py:171 [`KCA-TILT`, `KCA-TRACETILT`]
- E77. Soma blur, sigma_r at half the stage's span: calibration_scene.py:135-136, :414-415, :574-575, calibration.py:537-540, candidate_search.py:178 [`KCA-FARMASK`, `KCA-SOMASHADE`, `KCA-ISODEPTH`, `KCA-VERDICT`, `KCA-KTRSTRIPE`]
- E78. Geometric margin r + n_sigma sigma_r: calibration_scene.py:110-111, :369 with :373-376 [`KCA-MARGIN`, `KCA-FALLBACK`, `KCA-TUBES`]
- E79. Pixel window of a box: calibration_scene.py:324-327, :381-384 [`KCA-PIXWIN`, `KCA-PRECULL`]
- E80. Trimmed planar background: calibration_scene.py:171-179, node_inputs.py:277-291 (only the second centres the residuals on their median) [`KCA-BGPLANE`, `INF-BACKGR`]
- E81. Segments meeting a crop: calibration_scene.py:87-99, plane_iteration.py:429-440 (no reach) [`KCA-SEGMENTS`, `NOD-SCENE`]
- E82. Direction of the trace: candidate_search.py:121-125, node_pipeline.py:142-146 [`KCA-TRACEDIR`, `NOD-RAWDIR`]
- E83. Pilot-table rows in S: candidate_search.py:135-140, scripts/calibrate_kernel.py:176-181 [`KCA-TYPICAL`, `RUN-CALROWS`]
- E84. Offsets of the line: far_field.py:141-143, profiles.py:26-28 [`KCA-FARGRID`, `NOD-PROFILE`]
- E85. Axes of the line: calibration.py:231-232, calibration_scene.py:485-486, path.py:50 [`KCA-LINE`, `KCA-STRIPEUV`, `NOD-ANGLES`]
- E86. Straight trace: step2_measure.py:75-80, phantoms.py:143-148 [`KC2-BRANCH`, `TAB-PHANTOM`]
- E87. Rendering up to the camera: step2_render.py:106-110, model/render.py:388-391 [`KC2-RENDER`, `REN-BLOCK`]
- E88. sigma_calibration.py and soma_fit.py: Jacobian 293-321 and 539-567; covariance 324-347 and 570-593; bound test 350-353 and 596-599 (bound test also in node_inference.py:266-267, coarse_fit.py:131-132) [`INF-ATBOUND`, `INF-COARSE`]

**Cleaning, clearness, survey, alignment, image access**

- E89. Nearest point of a segment in projection: background.py:16-25, cleaning.py:110-119 and 179-186, contamination.py:95-103 and 328-334 [`NOD-SEGDIST`, `CLN-TIER`, `CLN-POLLUTION`, `CLN-RANK`]
- E90. Blurred-tube dip and its Gauss-Legendre node count: calibration_scene.py:222-244 and 258-265, contamination.py:249-274 [`KCA-QUADRULE`, `KCA-SHADOWVEC`, `CLN-DIPS`]
- E91. TLS direction of the trace within L/2: node_pipeline.py:141-146, candidate_search.py:121-125, contamination.py:77-81 [`NOD-RAWDIR`, `KCA-TRACEDIR`, `CLN-TRACELINE`]
- E92. Neighbour = a segment with an end outside own_ids: model/shadow.py:221-228, cleaning.py:155-158, contamination.py:304-306 [`SHA-NEIGH`, `CLN-TIER`, `CLN-RANK`]
- E93. Footprints meeting in projection (different windows): cleaning.py:163-172 with 189-196, contamination.py:144-162 [`CLN-TIER`, `CLN-OVERLAP`]
- E94. Largest relative change of d: node_features.py:231, clean_iteration.py:333 [`CLN-RELCHG`, `CLN-ITER`]
- E95. B S (light added back): cleaning.py:101, clean_iteration.py:279 [`CLN-ADDBACK`, `CLN-ROUND`]
- E96. Deepest sample within a window of the centre: clearness.py:121-125, line_weights.py:102-106 [`CLN-DIP`, `INF-BUMP`]
- E97. Half-depth width by linear interpolation: clearness.py:71-81 with 129-133, fit.py:101-124, allen_image_measure.py:81-97 [`CLN-DIP`, `NOD-FITSTART`, `IMG-FWHM`]
- E98. 1.4826 MAD: s3_inputs.py:26, survey.py:264, cell_alignment.py:254, allen_image_align.py:285 and 374 (+1e-6), calibration_scene.py:163, scripts/registration_survey.py:73 [`SUR-RSD`, `SUR-BGSTATS`, `ALI-RATIO`, `ALI-SLIDE`, `ALI-REGNULL`, `KCA-BGSD`, `RUN-REGSUM`]
- E99. Masked median of the node's square: survey.py:250-263, node_pipeline.py:155-173 [`SUR-BGSTATS`, `NOD-BBLOCK`]
- E100. Crop of a node's request: survey.py:171-174, node_pipeline.py:267-270 [`SUR-ATNODE`, `NOD-REQUEST`]
- E101. k = round(z/dz): survey.py:237, contamination.py:84, node_pipeline.py:150, 266 and 490, candidate_search.py:160, node_inputs.py:735, calibration_report.py:341, scripts/run_node.py:82 [`SUR-KSWC`, `CLN-TRACELINE`, `NOD-PLANES`, `NOD-REQUEST`, `NOD-MEASURE`, `KCA-JUDGE`, `INF-WORK`, `KCA-ISOVIEW`]
- E102. SWC um to full-resolution pixels: allen_image_align.py:146-152 and 69-71, allen_image_plot.py:149-153, cell.py:52-61 [`ALI-TRANSFORM`, `ALI-MASK`, `IMG-OVERLAY`, `CEL-FRAME`]
- E103. Array shift times the factor: allen_image_align.py:139-143, cell_alignment.py:97 [`ALI-TRANSFORM`, `ALI-COARSE`]
- E104. FFT search and its window M: allen_image_align.py:115-118, cell_alignment.py:93 with 121-122 [`ALI-XCORR`, `ALI-COARSE`, `ALI-NULL`]
- E105. Crop's outer pixel edges (the two y in the other order): screening.py:184-189, plotting/figures.py:62-73 [`SUR-EXTENT`, `FIG-EXTENT`]
- E106. Projection slice at offset (a, b): projection_check.py:87 and 93, projection_check.py:163 [`ALI-SHIFT`]
- E107. Order near set first, then id: screening.py:80, loading/screening_io.py:117
- E108. SWC types (3, 4) as literals: cell_alignment.py:35, allen_image_align.py:31, allen_image_plot.py:139, survey.py:298 and 335, config.py:90 [`ALI-TYPES`, `ALI-DEND`, `SUR-STRETCH`, `SUR-SUGGEST`, `CFG-ACQ`]

**The soma**

- E109. RMS over n_samples: soma_profile.py:138-142 and scripts/fit_soma.py:138-142 [`SOM-GRIDRMS`, `SOM-FITRMS`]
- E110. usable fit: soma_profile.py:41-47 and scripts/fit_soma.py:145-147 [`SOM-USABLE`, `SOM-CHECKABLE`]
- E111. conditions on the c grid (plumbing): soma_profile.py:50-63 and scripts/fit_soma.py:122-135
- E112. region radius: soma_fit.py:724-727 and scripts/fit_soma.py:254-255 [`SOM-REGION`, `SOM-SUPPORT`]
- E113. half-width plane_half_um about the start depth: soma_fit.py:722 and scripts/fit_soma.py:258 [`SOM-DEPTHWIN`, `SOM-FETCH`]
- E114. disk: soma_fit.py:728 and soma_view.py:70 [`SOM-REGION`, `SOM-DISK`]
- E115. nearest valid plane: soma_fit.py:187-194 and soma_view.py:113-115 [`SOM-NEARPLANE`, `SOM-REFPLANE`]
- E116. pixel centres: soma_fit.py:180-184, soma_view.py:67-68 and :184-185; also calibration_scene.py:72-77, background.py:34-35 [`SOM-PIXEL`, `SOM-DISK`, `SOM-TUBEMASK`, `KCA-PIXEL`, `NOD-BBAR`]
- E117. stems' first nodes: soma_morphology.py:265-272 and scripts/show_soma.py:80-82 [`SOM-STEMS`, `SOM-ROOTS`]
- E118. rotation into the ellipsoid's axes: soma_render.py:109-122 and soma_morphology.py:178-181 [`SOM-COLUMN`, `SOM-FRAME`]
- E119. tilted background, as columns and as a plane: soma_fit.py:312-313 and :376-379; also calibration_scene.py:183-186 [`SOM-VPTILT`, `SOM-BGPLANE`, `KCA-BGLINE`]
- E120. parameter order: soma_fit.py:60 and soma_profile.py:20 [`SOM-PARAMS`, `SOM-THETAIDX`]
- E121. SE(r_eq): scripts/fit_soma.py:436 and :482 [`SOM-SEREQ`]
- E122. Allen's 4 pi r^2: scripts/fit_soma.py:386, 398, 437 and 469 [`SOM-SEREQ`]
- E123. crop's box for the trace: scripts/fit_soma.py:293 and scripts/show_soma.py:131
- E124. partition absorption: soma_render.py:289-290 and render.py:177-179, line_render.py:244-246, line_fast.py:431-432, shadow.py:171-172, 198-199, scene_render.py:145-155 [`SOM-ABSORB`, `ABS-MODES`, `LIN-REF`, `LIN-ABSORB`, `SHA-SLABS`, `SHA-SOMA`, `ABS-SCENE`]
- E125. Jacobian rule: soma_fit.py:539-567 and sigma_calibration.py:293-321 [`SOM-JACOBIAN`, `SIG-JACOBIAN`]
- E126. covariance or pseudo-inverse: soma_fit.py:570-593 and sigma_calibration.py:324-347 [`SOM-COVAR`, `SIG-COV`]
- E127. at a bound: soma_fit.py:596-599 and sigma_calibration.py:350-353; also coarse_fit.py:131-133 and node_inference.py:262-269, which add active_mask [`SOM-ATBOUND`, `SIG-ATBOUND`, `INF-COARSE`, `INF-ATBOUND`]
- E128. AT_BOUND_REL = 1e-3: soma_fit.py:68, sigma_calibration.py:57, coarse_fit.py:29, node_inference.py:70 [`SOM-FITTOL`, `SIG-CONST`, `INF-CBOX`, `INF-TOLS`]
- E129. point-to-segment distance: soma_view.py:186-189 and background.py:16-25 [`SOM-TUBEMASK`, `NOD-SEGDIST`]
- E130. column interval, sphere's case: soma_render.py:101-127 and shadow.py:183-187 [`SOM-COLUMN`, `SHA-SOMA`]
- E131. mean soma depth: soma_view.py:37 and scripts/clean_cell.py:237-244 [`SOM-TRACED`, `EXP-SOMAZ`]

**Figures**

- E132. Pixel edges in um: figures.py:73 = calibration_figures.py:173 = calibration_figures.py:392 = analysis/screening.py:189 = scripts/show_focal.py:88 [`FIG-EXTENT`, `FIG-EXIMAGE`, `FIG-PATCHEXT`, `SUR-EXTENT`, `EXP-FOCAXIS`]
- E133. One grey range (percentiles 1 to 99.5) over the valid planes: figures.py:292-293 = 424-425 = 641-642 = 737-738 [`FIG-DIFFGREY`, `FIG-AREAGREY`, `FIG-ENTGREY`, `FIG-PLANEROW`]
- E134. Patch grey range (percentiles 0.5 to 99.8): calibration_figures.py:174 = 514 = 611 [`FIG-EXIMAGE`, `FIG-ISOGREY`, `FIG-ISOTHUMB`]
- E135. Percentile grey range with hi = lo + 1 when flat: cleaning_figures.py:110-121 = screening_figures.py:51-57 = plane_viewer.py:69-74 [`FIG-GREYRANGE`, `FIG-SHEETGREY`, `FIG-PLANEGREY`]
- E136. Pixels overlapping the view: cleaning_figures.py:455-460 = clearness_figures.py:95-99 = sigma_figures.py:113-118 (figures.py:1814-1820 uses pixel centres instead) [`FIG-FOCALVIEW`, `FIG-PAGEVIEW`, `FIG-FITVIEW`, `FIG-VIEWGREY`]
- E137. Min-max rescaling: figures.py:538-543 = figures.py:1161-1168 = analysis/focus.py:365-381 [`FIG-ENTUNIT`, `FIG-PICKUNIT`, `NOD-BLEND`]
- E138. G over its own maximum: figures.py:867 = 1071 [`FIG-GREL`, `FIG-ITERGREL`]
- E139. Fitted edges v0 -+ d/2: figures.py:1431 = 1754 (also 1422-1423 and 1739-1740 for the axis limits) = 200 [`FIG-CALIPER`, `FIG-STACKEDGE`]
- E140. A tube's two edges on an image: cleaning_figures.py:396-404 = clearness_figures.py:118-123 [`FIG-EDGES`, `FIG-PAGEALLEN`]
- E141. Neighbour shadow above the threshold (strict >): calibration_figures.py:401 = 413 = 450 = 623 = analysis/calibration.py:519 = analysis/calibration_report.py:370 [`FIG-SHADOWED`, `FIG-ISOTHUMB`, `KCA-ISOLATED`, `KCA-ISOVIEW`]
- E142. Usable node: survey_figures.py:71-72 = analysis/coverage.py:80-81 [`FIG-COVNODES`, `SUR-COVER`]
- E143. Band ln mu + ln d: survey_figures.py:88-89 = analysis/coverage.py:112-113 [`FIG-MUDBAND`, `SUR-COVER`]
- E144. A_(k+1) - A_k: figures.py:478 = analysis/focus.py:210 [`FIG-AREADIFF`, `NOD-AREA`]
- E145. Lookup of the requested planes (plumbing): cleaning_figures.py:91-104 = inference_figures.py:72-85 = own_clearance_figures.py:95-108

**Entry points: survey, calibrations, table**

- E146. Scan order `default_rng([calib_order_seed, specimen])`: scripts/survey_cells.py:309 and scripts/calibrate_kernel.py:435 (the caps differ: survey.calib_scans_per_cell, calibration.calib_max_nodes_per_set) [`RUN-CALCELL`, `RUN-CALREAL`]
- E147. Node measurement and background columns: scripts/survey_cells.py:199-205 and scripts/run_node.py:59-66 [`RUN-NODES`, `RUN-PILOT`]
- E148. xy candidates and the chosen projection: scripts/survey_cells.py:155-160 and scripts/projection_check.py:69-79 [`RUN-ALAUTO`, `RUN-PROJLIST`]
- E149. Default step list: scripts/survey_cells.py:395-396 and scripts/pbs/survey_cells.pbs:77 [`RUN-STEPS`, `RUN-JOBSTEPS`]
- E150. Cells = all-digit folders in text order: scripts/survey_cells.py:490-491 and :516-517 [`RUN-POOLED`]
- E151. A cell's largest Allen diameter and its node: scripts/survey_cells.py:229-235 and analysis/s3_inputs.py:40-46 [`RUN-RADIUS`, `SUR-DMAX`]
- E152. Robust SD, 1.4826 MAD: scripts/registration_survey.py:73 and analysis/s3_inputs.py:26 (also analysis/survey.py:264) [`RUN-REGSUM`, `SUR-RSD`, `SUR-BGSTATS`]
- E153. S read from a table's fit_status and flags: scripts/calibrate_kernel.py:176-180 and analysis/candidate_search.py:135-140 [`RUN-CALROWS`, `KCA-TYPICAL`]
- E154. Laws of d, theta, lateral offset and depth of a phantom: scripts/calibrate_kernel.py:99-106 and analysis/phantoms.py:86-94, 126-127 (streams and the law of mu differ) [`RUN-CALDRAW`, `TAB-FEATURES`, `TAB-NUISANCE`]
- E155. Render padding ceil(pad_um / p) and the phantom's block provider: scripts/calibrate_kernel.py:121-125 and analysis/phantoms.py:205-209 (padding also analysis/step2_render.py:105) [`RUN-CALSYN`, `TAB-REPLICATE`, `KC2-RENDER`]
- E156. Constants written more than once: 15, 4, 4: registration_survey.py:85 and :137-139; 500 files: camera_calibration.py:52 and :110; 100000 draws: pbs/build_table.pbs:68 and config.py:240; pilot 529878215: projection_check.py:46, pbs/survey_prepare.pbs:56, config.py:86 [`RUN-REGRUN`, `RUN-JOBDRAWS`, `CFG-PHANTOM`, `CFG-ACQ`]

**Entry points: cleaning, per-node fits, comparisons**

- E157. Nodes visited and seeded order (seed + 1): clean_cell.py:299-313 and clean_cell.py:485-497 [`EXP-SVORDER`, `EXP-RKORDER`]
- E158. Half-open bins of Allen's diameter: clean_cell.py:431-432 and show_clear_gallery.py:82-84. Validity of the bin edges: clean_cell.py:391-396 and show_clear_gallery.py:72-75 [`EXP-CLEAR`, `EXP-GALBIN`]
- E159. Refinement box: clean_cell.py:592-596 and analysis/coarse_fit.py:33-41 [`EXP-CLIP`, `INF-CBOX`]
- E160. v0 = offset . y_hat, dz = offset_z: clean_cell.py:846-848, infer_nodes.py:141-144 and analysis/clean_iteration.py:217-221 [`EXP-OWNEST`, `EXP-START`, `CLN-START`]
- E161. Axis on the line at v0 - v_t: infer_nodes.py:231-232, show_focal.py:93 and analysis/node_inputs.py:171, 620 [`EXP-NODEFIT`, `EXP-FOCAXIS`, `INF-TUBE`, `INF-OWNSPLIT`]
- E162. Mean position of the soma nodes: clean_cell.py:237-244 and analysis/soma_view.py:37 [`EXP-SOMAZ`, `SOM-TRACED`]
- E163. Half-length m d / 2: plane_differences.py:207, 181 and analysis/plane_iteration.py:108 [`EXP-DLINE`, `EXP-SQUARE`, `NOD-ITERATE`]
- E164. Fewer than 3 samples on a line: plane_differences.py:262 and analysis/plane_iteration.py:350 [`EXP-DLMIN`, `NOD-GRADITER`]
- E165. A square holds a line (h + 2p): variant_iteration.py:106 and analysis/plane_iteration.py:347 [`EXP-SQREUSE`, `NOD-GRADITER`]
- E166. Last round that picked a plane: iteration_fits.py:80-84, variant_iteration.py:176, 188 and analysis/plane_iteration.py:130 [`EXP-SELRND`, `EXP-VSELECT`, `NOD-ITERATE`]
- E167. Record's planes must be k_SWC +- n: iteration_fits.py:97-101 and variant_iteration.py:89-93 [`EXP-REBUILD`]
- E168. Offset s and the edges s + v0 -+ d/2: iteration_fits.py:139-140, 151-152 and variant_iteration.py:181-182, 194-195 [`EXP-CALIPER`, `EXP-VSELECT`]
- E169. d equal to the record's d_iter to the last bit: iteration_fits.py:146, fit_variants.py:73 and variant_iteration.py:209 [`EXP-CALIPER`, `EXP-FVINPUT`, `EXP-REFCMP`]
- E170. Skip rule for Cell 4j records: iteration_fits.py:194, variant_iteration.py:329 and fit_variants.py:246 [`EXP-VORDER`, `EXP-FVBASE`]
- E171. Marks x, *, ~: fit_variants.py:78-83 and variant_iteration.py:251-257 [`EXP-FVFLAG`, `EXP-VFLAG`]
- E172. k_star != k_star_depth: node_planes.py:66-67 and analysis/survey.py:109-110 [`EXP-NPDIFFER`, `SUR-SUMMARY`]
- E173. Image extent: show_focal.py:88 and src/allen_diameter/plotting/figures.py:73 [`EXP-FOCAXIS`, `FIG-EXTENT`]
- E174. Mean chi2_k/N: infer_nodes.py:283 and infer_nodes.py:305 [`EXP-CHI2AV`]
- E175. All-NaN failed fit: infer_nodes.py:120-131 and analysis/node_inference.py:247
- E176. Same default values written twice: plane_differences.py:877-923 and its signatures at lines 279, 307-308, 358, 370, 400, 517-520 [`EXP-PDDEF`]

## 3. Settings that select another form of a model or a method (80)

Since 2026-12-23 two forms of a model stay side by side only when the user has decided that both are wanted. The first two
(W1, W2) still have the older form as their default: D-231 (the hybrid absorption as the default) is decided and not on this
branch, D-272.1 (the spline between the knots) waits for it. Which of the others go is the user's decision, one by one; a
reference kept for the tests, or a labelled comparison, can be a reason to keep one.

**Model: geometry, kernel, absorption, renderer, camera, configuration**

- W1. DEFAULT STILL THE OLDER FORM: renderer.absorption config.py:204 (render.py:154-182, 258, 278; scene_render.py:148-169): default partition_vertical (D-024); hybrid is the one to use (D-084; D-231 makes it the default, not in this checkout); also linear, ray_world [`CFG-ABSORB`, `ABS-MODES`, `REN-STACK`, `ABS-SCENE`]
- W2. DEFAULT STILL THE OLDER FORM: renderer.kernel_family config.py:198 (kernel.py:67-69, 89-94): default gaussian_table; gaussian_table_spline decided (D-272.1); empirical not built [`CFG-KERNEL`, `KER-SIGMA`]
- W3. renderer.kernel_continuation config.py:201 (kernel.py:76-88): linear (D-024, D-265.3) | frozen | proportional | tangent (step 2's near stage only, D-265.1) [`CFG-KERNEL`, `KER-SLOPE`]
- W4. renderer.backend config.py:213 (also an argument, render.py:230): fft | direct (reference) [`CFG-GRID`, `REN-STACK`]
- W5. renderer.end_cut config.py:210 (geometry.py:143, 167, 280; hybrid.py:112): axial (PROVISIONAL) | vertical (impl-handoff S5) [`CFG-GRID`, `GEO-INSIDE`, `GEO-COLUMN`, `GEO-CHORD`, `ABS-BACK`]
- W6. renderer.jpeg_qtables config.py:232: () = quality 85 | Allen's tables, meant to replace it [`CFG-CAMERA`]
- W7. step2.weights config.py:594: inverse_variance (D-273.1) | none [`CFG-STEP2`]
- W8. step2.fit_sigma0 config.py:604: False (D-274.3) | True (read by no code yet) [`CFG-STEP2`]
- W9. Labelled comparisons, not older forms: calibration.statistic config.py:271, origin_convention config.py:272, growth_interp config.py:282; survey.nodes_mode config.py:369 [`CFG-NEARCAL`, `CFG-SAMPLE`]

**Measurement chain of a node, phantoms and table, cell level**

- W10. `focus_rule`, config.py:107 (read at node_pipeline.py:208): `gradient_energy` current (D-030 in the SPEC, D-035 in the log); `dip_depth` = handoff Eq. 1 [`CFG-FOCUS`, `NOD-PASS`]
- W11. `pilot_diameter`, config.py:129, and argument `d_fixed`, node_pipeline.py:365: `allen` current (D-178); `free` = before 2026-11-18 [`CFG-FIT`]
- W12. `fit_at`, plane_iteration.py:314: None = the free Gaussian refit (D-042, diagnostics); `sgt_at_plane` current for the measurement (D-052.2, passed at node_pipeline.py:502) [`NOD-GRADITER`, `NOD-MEASURE`]
- W13. `min_first_samples`, plane_iteration.py:314: None = before D-069; 3 current (config.py:159) [`NOD-GRADITER`, `CFG-ITER`]
- W14. `form`, fit.py:165 (`fit_profile_alpha`, fit.py:283): `mu` current (D-019.1); `alpha` = D-018.2 [`NOD-QUICKFIT`]
- W15. `response_estimator`, config.py:174 (read at table.py:671): `local_linear` current (D-063.2); `tps_spline` = Block 6 [`CFG-TABLE`]
- W16. `failure_rate_ignore`, config.py:186 (read at table.py:156): `()` current (D-057.1); `("dark",)` = before [`CFG-CORRECT`, `TAB-ROWS`]
- W17. Labelled comparisons, the default being current: config.py: `focus_grad_window` :108, `focus_bg_rule` :111, `subplane_depth` :113, `bbar_region` :123, `fit_start_rule` :135, `table_phi_axis` :189, `fill_policy` :190, `design` :239 [`CFG-FOCUS`, `CFG-BBAR`, `CFG-FIT`, `CFG-CORRECT`, `CFG-PHANTOM`]
- W18. Not a switch: `shortcut`, invert.py:57, is the handoff's older correction; only a test calls it [`TAB-SHORTCUT`]

**Line renderers, neighbours' shadow, the per-node fit**

- W19. `absorption` argument / `inference.absorption` (model/line_render.py:151, model/line_fast.py:314): "hybrid" (D-130.O10); "partition_vertical", "linear" [`LIN-REF`]
- W20. `cleaning.shadow_absorption` (model/shadow.py:133): "hybrid" (D-132.1); "partition_vertical", which the work list forces at analysis/node_inputs.py:696 [`SHA-SLABS`, `INF-WORK`]
- W21. `cleaning.background_support` (analysis/node_inputs.py:435-460): "model" (D-144.1); "unshaded" (D-143), "square" (D-141), "stripe" (D-101.3) [`INF-SUPPORT`]
- W22. `cleaning.work_rank` (analysis/node_inputs.py:719): "line" (D-149.2); "patch" [`INF-WORK`]
- W23. `kernel` (model/line_fast.py:304), `kernel_family` (analysis/node_inputs.py:535), `shape0` (analysis/node_inference.py:183): None / "gaussian" (D-242); SGTKernel / "sgt" (dropped) [`INF-FORWARD`, `INF-BOX`]
- W24. `inference.sgt_skew` (analysis/node_inference.py:192): "off", "fit"; read only with the dropped SGT [`INF-BOX`]
- W25. `inference.cov_fine_factor` (analysis/node_inputs.py:567): 32 (D-224.2); 0 = the solver's own Jacobian [`INF-FORWARD`]
- W26. `weights` argument (analysis/node_inference.py:425): array (D-169.4, the clear-node path); None = unweighted, still the rule for a cleaned run (D-166) [`INF-RESID`]
- W27. `m_sd` / `inference.bump_sd` (analysis/line_weights.py:153): 2 (D-171.3); 0 = no cut [`INF-MASK`]
- W28. `cleaning.shadow_bin_sigmas` (model/shadow.py:313): 8 (D-146.4); 0 = the exact blur [`SHA-BLUR`]
- W29. `_PREFILTER`, `_SHARE` (model/shadow.py:359-360): True (D-146.1, D-150.3); False = the reference path [`SHA-SWITCH`]

**The defocus kernel's calibration, and the in-focus width's**

- W30. calibration.background_support (calibration.py:264, 513): "stripe" (D-101.3) | "square" (D-078.1, D-081.1) [`KCA-SQUARE`, `KCA-ISOLATED`]
- W31. calibration.growth_jacobian (calibration.py:914, 940, 952, 967): "sparse" (D-119) | "dense" [`KCA-JACOBIAN`, `KCA-START`, `KCA-SOLVER`]
- W32. calibration.growth_interp (calibration.py:792, 913): "cubic" (default, PROVISIONAL) | "linear" [`KCA-LINEAR`]
- W33. calibration.origin_convention (calibration.py:752, 873): "symmetric" (default) | "min_origin" (refused at 991 and 1033) [`KCA-INTERVAL`]
- W34. calibration.statistic (calibration.py:214-219): "gaussian_core_width2" (procedure s.3.4) | "windowed_variance" [`KCA-READ`]
- W35. calibration.node_alpha_check (calibration.py:466): False (D-094) | True (D-067.4) [`KCA-ALPHA`]
- W36. calibration.node_faint_flag_check (calibration.py:476, 485): False (D-094, D-096) | True [`KCA-FLAGS`]
- W37. calibration.node_straight_check (calibration.py:506): False (D-093) | True (D-081.3) [`KCA-STRAIGHT`]
- W38. calibration.gof_check (calibration.py:322): True (D-117.3) | False; forced False for the twins (step2_measure.py:102, Block 55 amendment 3) [`KCA-GOF`, `KC2-NOGOF`]
- W39. calibration.pool_weighting (calibration.py:1054): "cell" (D-120.2) | "node" [`KCA-CELLWEIGHT`]
- W40. calibration.bootstrap_unit (calibration.py:1076): "cell" (D-118.3) | "node" [`KCA-BOOTPLAN`]
- W41. survey.calib_pool_max_per_set (calibration_pool.py:64, 72): None (D-118.2) | an integer (30 in D-088.3) [`KCA-POOL`]
- W42. calibration.cell_outlier_removal (cell_outliers.py:80): True (D-120.3) | False [`KCA-OUTLIER`]
- W43. fit_far_slope(weights=) (far_field.py:356, 431): "model" (D-078.3) | "none"; per_sign and quadratic (384) are labelled comparisons (D-081.6) [`KCA-IRLS`]
- W44. Anchor read two ways: anchor_from_growth, the reported value (calibration.py:1011) | anchor_value, the bootstrap's (calibration.py:1024, D-117.4) [`KCA-ANCHOR`, `KCA-ANCHKNOT`]
- W45. step2.kernel_family (step2_render.py:64): "gaussian_table_spline" (D-272) | "gaussian_table"; sigma_calibration.py:151 accepts only "gaussian_table" [`KC2-TRIAL`, `SIG-FORWARD`]
- W46. step2.absorption (step2_render.py:65): "hybrid" (D-270.3) | the renderer's other modes [`KC2-TRIAL`]

**Cleaning, clearness, survey, alignment, image access**

- W47. clearness.judge_along (config.py:491; read at clearness.py:265, 276): False is current (D-198); True is D-194's verdict, which also judges the lines along the dendrite. [`CFG-CLEAR`, `CLN-VERDICT`]
- W48. background_fn of round_once and run_rounds (clean_iteration.py:229, 251, 296): a function refits the backgrounds every round and is current (D-144, set by cleaning.background_support = "model", config.py:431); None keeps the node's fixed backgrounds (before D-144). [`CLN-ROUND`, `CLN-ITER`, `CFG-CLEANBG`]
- W49. _BRANCH_AND_BOUND (contamination.py:243; read at 380, 386): True is current (D-150.2); False evaluates every tier-1 neighbour that passes the bound (same worst neighbour, the tests' reference).
- W50. choose_projection's rule (cell_alignment.py:74-78, type from config.py:360), automatic: "type" is current (D-098.2); "darkest" (D-089.2) is used only when no candidate has that type. [`ALI-PROJ`, `CFG-ALIGN`]
- W51. node_table's source of S (coverage.py:53-58), automatic: "recomputed" is current (D-098.3); the stored in_S is used only for rows without fit_status or flags. [`SUR-RECOMP`]

**The soma**

- W52. `soma_fit.background` (config.py:548; `--background`): 'tilted' is current (D-254.1), 'constant' is the older form (D-219.3). [`CFG-SOMAFIT`]
- W53. `soma_fit.far_slope` (config.py:553; `--far-slope`): 'fixed' is current (D-240), 'fit' is the older default (D-218.1). [`CFG-SOMAFIT`]
- W54. `soma_fit.region_radius_um` (config.py:546): None is current, 1.2 x the traced radius (D-255). A number is the older disk, 13 um (D-219.4). [`CFG-SOMAFIT`]
- W55. `soma_fit.mask_widen_um` (config.py:552): 0.0 is current (D-241), 2.0 is the older form (D-219.4). [`CFG-SOMAFIT`]
- W56. Alternatives rather than older forms: `soma_fit.sigma0` ('fixed' current, 'fit' a labelled parallel analysis, D-258); `--kernel-width` ('fixed' default, 'calibrated' the other, D-221.1).
- W57. The soma's absorption has no switch: soma_render.py never reads renderer.absorption, so it is always the partition [run].

**Figures**

- W58. `view["stripe"]`, `view["stripe_planes"]`, `view["support"]` (calibration_figures.py:443, 515, 550, 585, 615), set by `calibration.background_support` (config.py:294): "square" (no stripe) is the older rule (D-078.1, D-081.1); "stripe" is current (D-101.3). [`FIG-ISOTHUMB`, `CFG-PATCH`]
- W59. `percentiles` (cleaning_figures.py:110, 133, 407; clearness_figures.py:129, 241): None gives the full min-max range used before D-150.1; (1, 99) is current (D-150.1). [`FIG-GREYRANGE`]
- W60. `result.focus_rule` (figures.py:31, 34, 46, 212), set by `measure.focus_rule` (config.py:107): "dip_depth" is the older handoff Eq. 1, kept as the comparison; "gradient_energy" is current (the SPEC's D-030, the log's D-035). [`CFG-FOCUS`]

**Entry points: survey, calibrations, table**

- W61. calibration.near_candidates, far_candidates (calibrate_kernel.py:229-232, 357): "cell" current (D-112, D-109) | "table" [`RUN-CALCAND`]
- W62. calibration.background_support (calibrate_kernel.py:242, 468): "stripe" current (D-101.3) | "square"
- W63. calibration.node_alpha_check, node_faint_flag_check (calibrate_kernel.py:176, 181): False current (D-094) | True [`RUN-CALROWS`]
- W64. calibration.pool_weighting (calibrate_kernel.py:484): "cell" current (D-120.2) | "node"
- W65. calibration.bootstrap_unit (calibrate_kernel.py:524, 583): "cell" current (D-118.3) | "node" [`RUN-NEARFIT`, `RUN-FARFIT`]
- W66. calibration.cell_outlier_removal (survey_cells.py:773): True current (D-120.3) | False [`RUN-POOLFIT`]
- W67. survey.calib_pool_max_per_set (survey_cells.py:691): None current (D-118.2) | integer M, the cap of D-088.3 [`RUN-CALPOOL`]
- W68. correction.response_estimator (build_table.py:141): "local_linear" current (D-063) | "tps_spline"
- W69. `--alpha-range` of end_to_end.py:109, 55-61: absent current (D-030, SPEC 14.6) | lo,hi [`RUN-GATEPHAN`]
- W70. Alternatives, neither one older: `--kernel-width` (kernel_width.py:24): fixed, the default (D-221.1) | calibrated (D-222.3); survey.nodes_mode (survey_cells.py:194): "stratified", the default (D-089) | "all" [`RUN-NODES`]

**Entry points: cleaning, per-node fits, comparisons**

- W71. `--pilot-diameter` (clean_cell.py:1031, read at 681) / `measure.pilot_diameter` (config.py:129): allen is current (D-178), free is older. [`CFG-FIT`]
- W72. `cleaning.background_support` (config.py:431, read at clean_cell.py:800): model is current (D-144); unshaded, square and stripe are older. [`CFG-CLEANBG`, `EXP-BGROUND`]
- W73. `--weights` (infer_nodes.py:410, read at 184) / `inference.weights`: allen is current for a `--no-clean` run (D-169). none is the older unweighted fit, still the default for a cleaned run (D-166).
- W74. `--bump-sd` (infer_nodes.py:416): 0 is the older uncut fit.
- W75. `--cov-fine-factor` (infer_nodes.py:428) / `inference.cov_fine_factor`: 32 is current (D-224.2); 0 is the older form, the fit's own Jacobian.
- W76. `--kernel`, `--sgt-skew` (infer_nodes.py:421, 424) / `inference.kernel_family`: gaussian is current, sgt is dropped (D-242).
- W77. `--kernel-width` (applied at clean_cell.py:1049 and infer_nodes.py:98): fixed is the default (D-172, D-221.1); calibrated is the alternative (D-222.3). [`EXP-WIDTH`, `EXP-KSWITCH`]
- W78. `--entropy-pick` (plane_differences.py:911, rule at 134-146): min is current (D-037 as annotated 2026-10-08), dip is older. [`EXP-PDDEF`]
- W79. `--line-mult` (plane_differences.py:891, resolved at 541): 3 is current for iterate (D-044), 2 was its former value; 2 is current for gradient and blend (D-040). [`EXP-PDDEF`]
- W80. `--judge-along` (show_clear_gallery.py:236, set at 250) / `clearness.judge_along`: False is current (D-198); True is the older verdict of D-194.
