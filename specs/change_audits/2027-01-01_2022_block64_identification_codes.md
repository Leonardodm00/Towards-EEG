# Change audit report -- 2027-01-01

Base: 3279490aa216087ac32e8cca8c5e90426d1a7344   Head: bc233b5837550b4ca12d8bd997fe2c558335be2f
Declared change: the "Change scope" of Block 64 in `specs/SPEC.md` at the head commit (D-293)

## Verdict

UNDECLARED DIFFERENCES

Every changed line belongs to the declared change. With the marker comments and the calls that record the codes taken out of
the new version, the old version comes back statement for statement, one docstring and one equivalent assignment aside. No old
behaviour is lost, and no number, table, figure, configuration hash or random draw differs in any run compared here. But some
of the new calls have side effects, and the declaration says that exit codes and printed lines do not change. Six commands
that failed when the folder of their output file did not exist now make the folder and succeed; a seventh does so in one
setting (F1, MAJOR). Four scripts that print their JSON record print one line more (F2, MINOR). Some refused runs now leave an
output folder behind (F3, MINOR). None of the three changes a number.

## The declaration, as read

Written down before any diff was opened. Changes:

- D1: marker comments of the codes in every file of `src/` and `scripts/` (job scripts included) that holds an equation or an
  algorithm.
- D2: new files `src/allen_diameter/codes.py`, `scripts/check_codes.py`, `tests/smoke/test_smoke_codes.py`,
  `specs/REGISTER.md`.
- D3: `codes.require()` as the first statement after the arguments in every `main()` of `scripts/`; it ends the program when
  source and register disagree. Not in `check_codes.py`, `colab_bootstrap.py` and `survey_cells.py status`.
- D4: a file `codes_<digest>.json` in the output folders, and a key `codes` in the JSON records the entry lists.
- D5: `survey_io.write_marker` takes `codes` (default: the empty string) and writes it.
- D6: `specs/SPEC.md`: the codes in every block's entry, sections 0, 2, 4 and 6, the note in Block 0.
- D7: `test_smoke_clearness_figures.py` expects the new file in the gallery's folder.
- D8: the findings document, a note in the soma-fit and in the step-2 handoff, the roadmap's stage I64.

Must not change:

- U1: every number, array, table, figure and CSV of any function or entry point, at every setting.
- U2: every existing key and value of the JSON records.
- U3: the command lines, the exit codes, the printed lines.
- U4: the configuration, its defaults and its hashes.
- U5: the random numbers.
- U6: the syntax tree of every module of `src/` but `loading/survey_io.py`, there `write_marker` only.
- U7: the syntax tree of every function of `scripts/` but those that D3 and D4 name.

The declaration has a full "must not change" part, so the audit is a strong one. Its weak points are in the last section.

## Files

`git diff --stat -M`: 128 files, 123 changed and 5 added, none deleted or renamed; 6,156 lines added, 21 removed.
Paths are relative to `Passive Features/Diameter Re-measurement/` unless they start with `specs/`.

| File | +/- lines | Change | Expected | Covered by |
|---|---|---|---|---|
| `docs/TEEG_codes_adoption_findings_2027-01-01.md` | +503 / -0 | added | yes | D8 |
| `docs/TEEG_kernel_calibration_step2_implementation_handoff_2026-11-24.md` | +1 / -0 | changed | yes | D8 |
| `docs/TEEG_soma_fit_handoff_2026-11-24.md` | +27 / -0 | changed | yes | D8 |
| `scripts/allen_radius_distribution.py` | +11 / -0 | changed | yes | D1, D3, D4 |
| `scripts/build_table.py` | +8 / -0 | changed | yes | D1, D3, D4 |
| `scripts/calibrate_kernel.py` | +36 / -1 | changed | yes | D1, D3, D4 |
| `scripts/calibrate_sigma.py` | +16 / -1 | changed | yes | D1, D3, D4 |
| `scripts/camera_calibration.py` | +10 / -1 | changed | yes | D1, D3, D4 |
| `scripts/cell_pool.py` | +12 / -2 | changed | yes | D1, D3, D4 |
| `scripts/check_codes.py` | +90 / -0 | added | yes | D2 |
| `scripts/clean_cell.py` | +49 / -3 | changed | yes | D1, D3, D4 |
| `scripts/end_to_end.py` | +9 / -0 | changed | yes | D1, D3, D4 |
| `scripts/fit_soma.py` | +40 / -1 | changed | yes | D1, D3, D4 |
| `scripts/fit_variants.py` | +13 / -0 | changed | yes | D1, D3, D4 |
| `scripts/infer_nodes.py` | +26 / -0 | changed | yes | D1, D3, D4 |
| `scripts/iteration_fits.py` | +9 / -0 | changed | yes | D1, D3, D4 |
| `scripts/kernel_width.py` | +2 / -0 | changed | yes | D1 |
| `scripts/list_stretches.py` | +6 / -0 | changed | yes | D1, D3, D4 |
| `scripts/node_planes.py` | +7 / -0 | changed | yes | D1, D3, D4 |
| `scripts/pbs/build_table.pbs` | +4 / -0 | changed | yes | D1 |
| `scripts/pbs/survey_cells.pbs` | +4 / -0 | changed | yes | D1 |
| `scripts/pbs/survey_common.sh` | +2 / -0 | changed | yes | D1 |
| `scripts/pbs/survey_pool.pbs` | +2 / -0 | changed | yes | D1 |
| `scripts/pbs/survey_prepare.pbs` | +2 / -0 | changed | yes | D1 |
| `scripts/plane_differences.py` | +45 / -0 | changed | yes | D1, D3, D4 |
| `scripts/projection_check.py` | +12 / -0 | changed | yes | D1, D3, D4 |
| `scripts/registration_survey.py` | +9 / -0 | changed | yes | D1, D3, D4 |
| `scripts/run_cell.py` | +6 / -1 | changed | yes | D1, D3, D4 |
| `scripts/run_node.py` | +6 / -1 | changed | yes | D1, D3, D4 |
| `scripts/show_clear_gallery.py` | +12 / -1 | changed | yes | D1, D3, D4 |
| `scripts/show_focal.py` | +9 / -0 | changed | yes | D1, D3, D4 |
| `scripts/show_soma.py` | +8 / -0 | changed | yes | D1, D3, D4 |
| `scripts/survey_cells.py` | +44 / -4 | changed | yes | D1, D3, D4 |
| `scripts/survey_parallel.py` | +10 / -0 | changed | yes | D1, D3 |
| `scripts/variant_iteration.py` | +23 / -0 | changed | yes | D1, D3, D4 |
| `src/allen_diameter/analysis/background.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/calibration.py` | +120 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/calibration_pool.py` | +6 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/calibration_report.py` | +26 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/calibration_scene.py` | +54 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/camera_fit.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/candidate_search.py` | +18 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/cell.py` | +12 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/cell_alignment.py` | +20 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/cell_outliers.py` | +8 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/cell_selection.py` | +8 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/clean_iteration.py` | +10 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/cleaning.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/clearness.py` | +10 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/coarse_fit.py` | +6 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/contamination.py` | +24 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/coverage.py` | +12 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/far_field.py` | +60 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/fill.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/fit.py` | +8 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/fit_sgt.py` | +14 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/fit_variants.py` | +16 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/focus.py` | +20 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/invert.py` | +8 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/line_weights.py` | +8 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/node_features.py` | +6 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/node_inference.py` | +28 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/node_inputs.py` | +38 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/node_pipeline.py` | +24 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/own_clearance.py` | +6 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/path.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/phantoms.py` | +12 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/plane_iteration.py` | +20 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/profiles.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/projection_check.py` | +10 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/registration.py` | +2 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/s3_inputs.py` | +8 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/s3_nodes.py` | +2 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/screening.py` | +8 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/sigma_calibration.py` | +38 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/soma_fit.py` | +70 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/soma_morphology.py` | +30 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/soma_profile.py` | +26 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/soma_view.py` | +22 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/step2_fit.py` | +22 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/step2_measure.py` | +16 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/step2_render.py` | +8 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/step2_twins.py` | +14 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/survey.py` | +18 / -0 | changed | yes | D1 |
| `src/allen_diameter/analysis/table.py` | +32 / -0 | changed | yes | D1 |
| `src/allen_diameter/codes.py` | +421 / -0 | added | yes | D2 |
| `src/allen_diameter/config.py` | +104 / -0 | changed | yes | D1 |
| `src/allen_diameter/loading/cell_pool.py` | +6 / -0 | changed | yes | D1 |
| `src/allen_diameter/loading/jpeg_tables.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/loading/sigma_io.py` | +2 / -0 | changed | yes | D1 |
| `src/allen_diameter/loading/step2_io.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/loading/survey_io.py` | +4 / -3 | changed | not by the list (it holds no equation); covered by D5 | D5 |
| `src/allen_diameter/loading/swc_io.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/blur_kernels.py` | +18 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/camera.py` | +10 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/geometry.py` | +18 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/hybrid.py` | +6 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/kernel.py` | +10 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/line_fast.py` | +22 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/line_render.py` | +8 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/line_sgt.py` | +22 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/ray_world.py` | +6 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/render.py` | +24 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/scene_render.py` | +18 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/shadow.py` | +38 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/soma_render.py` | +28 / -0 | changed | yes | D1 |
| `src/allen_diameter/model/tube_model.py` | +10 / -0 | changed | yes | D1 |
| `src/allen_diameter/plotting/calibration_figures.py` | +22 / -0 | changed | yes | D1 |
| `src/allen_diameter/plotting/cleaning_figures.py` | +10 / -0 | changed | yes | D1 |
| `src/allen_diameter/plotting/clearness_figures.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/plotting/figures.py` | +44 / -0 | changed | yes | D1 |
| `src/allen_diameter/plotting/inference_figures.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/plotting/own_clearance_figures.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/plotting/plane_viewer.py` | +8 / -0 | changed | yes | D1 |
| `src/allen_diameter/plotting/screening_figures.py` | +2 / -0 | changed | yes | D1 |
| `src/allen_diameter/plotting/sigma_figures.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/plotting/soma_figures.py` | +4 / -0 | changed | yes | D1 |
| `src/allen_diameter/plotting/soma_fit_figures.py` | +6 / -0 | changed | yes | D1 |
| `src/allen_diameter/plotting/survey_figures.py` | +14 / -0 | changed | yes | D1 |
| `src/allen_image_align.py` | +34 / -0 | changed | yes | D1 |
| `src/allen_image_io.py` | +12 / -0 | changed | yes | D1 |
| `src/allen_image_measure.py` | +10 / -0 | changed | yes | D1 |
| `src/allen_image_plot.py` | +6 / -0 | changed | yes | D1 |
| `tests/smoke/test_smoke_clearness_figures.py` | +3 / -2 | changed | yes | D7 |
| `tests/smoke/test_smoke_codes.py` | +427 / -0 | added | yes | D2 |
| `specs/REGISTER.md` | +2448 / -0 | added | yes | D2 |
| `specs/SPEC.md` | +269 / -0 | changed | yes | D6 |
| `specs/roadmap/diameter-pipeline.yaml` | +9 / -0 | changed | yes | D8 |

## Hunks

1,240 hunks. 1,068 hold marker comments and nothing else; they are counted per file below. The other 172 are listed one by
one, except the 61 of `specs/SPEC.md`. By its own text no hunk is UNDECLARED; where a declared line has a side effect that is
not declared, the row names the finding.

How the marker-only hunks were checked: every line of the form `# [[CODE-NN]] text` or `# [[/CODE]]` was dropped from the new
files, and the rest was compared with the old files. 92 files are then identical byte for byte. All marker lines stand at
statement level: none is inside a bracket or a string, none follows a line continuation (the example in the docstring of
`codes.py` is text, not a marker). No code file holds a non-ASCII
character, a tab or a carriage return that was not there before. The five job scripts parse to the same commands
(`bash --pretty-print`, blank lines aside) and keep the same `#PBS` lines. Nothing in `src/`, `scripts/` or the notebooks
reads source text, line numbers or a hash of a source file, apart from the new `codes.py`; the tests that read `config.py`'s
`# source:` tags pass.

| File | Lines old -> new | Class | Declared item, or the reason |
|---|---|---|---|
| `docs/TEEG_codes_adoption_findings_2027-01-01.md` | -0,0 -> +1,503 | DECLARED | D8: a document, skimmed |
| `docs/TEEG_kernel_calibration_step2_implementation_handoff_2026-11-24.md` | -16,6 -> +16,7 | DECLARED | D8: a document |
| `docs/TEEG_soma_fit_handoff_2026-11-24.md` | -13,6 -> +13,7 | DECLARED | D8: a document |
| `docs/TEEG_soma_fit_handoff_2026-11-24.md` | -336,3 -> +337,29 | DECLARED | D8: a document |
| `scripts/allen_radius_distribution.py` | 4 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `scripts/allen_radius_distribution.py` | -46,10 -> +46,13 | CONSEQUENCE + DECLARED | the import D3 and D4 need; D1, 2 marker lines |
| `scripts/allen_radius_distribution.py` | -140,6 -> +149,7 | DECLARED | D3 |
| `scripts/allen_radius_distribution.py` | -153,6 -> +163,7 | DECLARED | D4: the file beside the results; side effect not declared: F1 |
| `scripts/build_table.py` | 2 hunks, 2 marker lines | DECLARED | D1: marker comments only |
| `scripts/build_table.py` | -47,6 -> +47,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/build_table.py` | -70,13 -> +71,16 | DECLARED | D4: the file beside the results; D1, 2 marker lines |
| `scripts/build_table.py` | -140,6 -> +146,7 | DECLARED | D4: the key `codes` in a record; see F5 |
| `scripts/build_table.py` | -167,6 -> +174,7 | DECLARED | D3 |
| `scripts/calibrate_kernel.py` | 16 hunks, 22 marker lines | DECLARED | D1: marker comments only |
| `scripts/calibrate_kernel.py` | -77,13 -> +77,16 | CONSEQUENCE + DECLARED | the import D3 and D4 need; D1, 2 marker lines |
| `scripts/calibrate_kernel.py` | -139,7 -> +148,8 | DECLARED | D4: the key `codes` in a record; side effect not declared: F1 |
| `scripts/calibrate_kernel.py` | -443,6 -> +463,7 | DECLARED | D4: the key `codes` in a record; side effect not declared: F1 |
| `scripts/calibrate_kernel.py` | -529,11 -> +551,15 | DECLARED | D4: the key `codes` in a record; D1, 3 marker lines; side effect not declared: F1 |
| `scripts/calibrate_kernel.py` | -602,8 -> +631,10 | DECLARED | D4: the key `codes` in a record; D1, 1 marker line; side effect not declared: F1 |
| `scripts/calibrate_kernel.py` | -640,6 -> +671,7 | DECLARED | D4: the file beside the results |
| `scripts/calibrate_kernel.py` | -695,6 -> +729,7 | DECLARED | D3 |
| `scripts/calibrate_sigma.py` | 7 hunks, 10 marker lines | DECLARED | D1: marker comments only |
| `scripts/calibrate_sigma.py` | -34,6 -> +34,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/calibrate_sigma.py` | -192,13 -> +199,14 | DECLARED | D4: the key `codes` in a record; D1, 1 marker line |
| `scripts/calibrate_sigma.py` | -236,12 -> +245,15 | DECLARED | D3; D4: the file beside the results; D1, 1 marker line |
| `scripts/camera_calibration.py` | 2 hunks, 5 marker lines | DECLARED | D1: marker comments only |
| `scripts/camera_calibration.py` | -44,6 -> +44,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/camera_calibration.py` | -51,9 -> +52,10 | DECLARED | D4: the key `codes` in a record; D1, 1 marker line; side effect not declared: F2 |
| `scripts/camera_calibration.py` | -110,8 -> +117,10 | DECLARED | D3; D4: the file beside the results; side effect not declared: F3 |
| `scripts/cell_pool.py` | 3 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `scripts/cell_pool.py` | -40,6 -> +40,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/cell_pool.py` | -64,7 -> +65,10 | DECLARED | D4: the file beside the results; D1, 2 marker lines; side effect not declared: F1 |
| `scripts/cell_pool.py` | -102,7 -> +108,7 | DECLARED | D4: the key `codes` in a record |
| `scripts/cell_pool.py` | -122,6 -> +128,7 | DECLARED | D4: the key `codes` in a record |
| `scripts/cell_pool.py` | -146,7 -> +153,7 | DECLARED | D4: the key `codes` in a record |
| `scripts/cell_pool.py` | -189,6 -> +196,7 | DECLARED | D3 |
| `scripts/check_codes.py` | -0,0 -> +1,90 | DECLARED | D2: new file, read in full |
| `scripts/clean_cell.py` | 31 hunks, 37 marker lines | DECLARED | D1: marker comments only |
| `scripts/clean_cell.py` | -64,6 -> +64,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/clean_cell.py` | -188,16 -> +191,18 | DECLARED + NEUTRAL | D4: the key `codes` in a record; D1, 1 marker line; the docstring |
| `scripts/clean_cell.py` | -288,6 -> +300,7 | DECLARED | D4: the file beside the results |
| `scripts/clean_cell.py` | -448,7 -> +465,7 | DECLARED | D4: the key `codes` in a record |
| `scripts/clean_cell.py` | -471,6 -> +488,7 | DECLARED | D4: the file beside the results |
| `scripts/clean_cell.py` | -633,11 -> +657,13 | DECLARED | D4: the file beside the results; D1, 1 marker line |
| `scripts/clean_cell.py` | -1032,9 -> +1075,11 | DECLARED | D3; D1, 1 marker line |
| `scripts/end_to_end.py` | 1 hunks, 1 marker lines | DECLARED | D1: marker comments only |
| `scripts/end_to_end.py` | -40,11 -> +40,13 | CONSEQUENCE + DECLARED | the import D3 and D4 need; D1, 1 marker line |
| `scripts/end_to_end.py` | -70,10 -> +72,13 | DECLARED | D4: the file beside the results; D1, 2 marker lines; side effect not declared: F1 |
| `scripts/end_to_end.py` | -110,10 -> +116,13 | DECLARED | D3; D1, 2 marker lines |
| `scripts/fit_soma.py` | 14 hunks, 34 marker lines | DECLARED | D1: marker comments only |
| `scripts/fit_soma.py` | -55,6 -> +55,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/fit_soma.py` | -192,6 -> +203,7 | DECLARED | D3 |
| `scripts/fit_soma.py` | -228,11 -> +242,14 | DECLARED | D4: the file beside the results; D1, 2 marker lines |
| `scripts/fit_soma.py` | -480,7 -> +515,7 | DECLARED | D4: the key `codes` in a record |
| `scripts/fit_variants.py` | 7 hunks, 10 marker lines | DECLARED | D1: marker comments only |
| `scripts/fit_variants.py` | -44,6 -> +44,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/fit_variants.py` | -337,6 -> +348,7 | DECLARED | D3 |
| `scripts/fit_variants.py` | -357,6 -> +369,7 | DECLARED | D4: the file beside the results |
| `scripts/infer_nodes.py` | 14 hunks, 21 marker lines | DECLARED | D1: marker comments only |
| `scripts/infer_nodes.py` | -40,6 -> +40,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/infer_nodes.py` | -164,6 -> +171,8 | DECLARED | D4: the file beside the results; D1, 1 marker line |
| `scripts/infer_nodes.py` | -374,6 -> +398,7 | DECLARED | D4: the key `codes` in a record |
| `scripts/infer_nodes.py` | -429,6 -> +454,7 | DECLARED | D3 |
| `scripts/iteration_fits.py` | 4 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `scripts/iteration_fits.py` | -46,6 -> +46,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/iteration_fits.py` | -272,6 -> +279,7 | DECLARED | D3 |
| `scripts/iteration_fits.py` | -287,6 -> +295,7 | DECLARED | D4: the file beside the results |
| `scripts/kernel_width.py` | 2 hunks, 2 marker lines | DECLARED | D1: marker comments only |
| `scripts/list_stretches.py` | 1 hunks, 1 marker lines | DECLARED | D1: marker comments only |
| `scripts/list_stretches.py` | -34,6 -> +34,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/list_stretches.py` | -57,10 -> +59,12 | DECLARED | D4: the key `codes` in a record; D1, 1 marker line; see F5 |
| `scripts/list_stretches.py` | -89,6 -> +93,7 | DECLARED | D3 |
| `scripts/list_stretches.py` | -97,6 -> +102,7 | DECLARED | D4: the file beside the results |
| `scripts/node_planes.py` | 3 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `scripts/node_planes.py` | -46,6 -> +46,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/node_planes.py` | -156,6 -> +161,7 | DECLARED | D3 |
| `scripts/node_planes.py` | -177,6 -> +183,7 | DECLARED | D4: the file beside the results |
| `scripts/pbs/build_table.pbs` | 2 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `scripts/pbs/survey_cells.pbs` | 3 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `scripts/pbs/survey_common.sh` | 2 hunks, 2 marker lines | DECLARED | D1: marker comments only |
| `scripts/pbs/survey_pool.pbs` | 1 hunks, 2 marker lines | DECLARED | D1: marker comments only |
| `scripts/pbs/survey_prepare.pbs` | 1 hunks, 2 marker lines | DECLARED | D1: marker comments only |
| `scripts/plane_differences.py` | 28 hunks, 42 marker lines | DECLARED | D1: marker comments only |
| `scripts/plane_differences.py` | -99,6 -> +99,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/plane_differences.py` | -929,6 -> +972,7 | DECLARED | D3 |
| `scripts/plane_differences.py` | -971,6 -> +1015,7 | DECLARED | D4: the file beside the results; side effect not declared: F3 |
| `scripts/projection_check.py` | 4 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `scripts/projection_check.py` | -38,6 -> +38,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/projection_check.py` | -193,6 -> +200,7 | DECLARED | D4: the key `codes` in a record; see F5 |
| `scripts/projection_check.py` | -213,13 -> +221,16 | DECLARED | D3; D1, 2 marker lines |
| `scripts/projection_check.py` | -227,6 -> +238,7 | DECLARED | D4: the file beside the results |
| `scripts/registration_survey.py` | 1 hunks, 2 marker lines | DECLARED | D1: marker comments only |
| `scripts/registration_survey.py` | -40,9 -> +40,12 | CONSEQUENCE + DECLARED | the import D3 and D4 need; D1, 1 marker line |
| `scripts/registration_survey.py` | -116,11 -> +121,13 | DECLARED | D4: the key `codes` in a record; D1, 1 marker line; side effect not declared: F2 |
| `scripts/registration_survey.py` | -140,12 -> +147,14 | DECLARED | D3; D4: the file beside the results; side effect not declared: F3 |
| `scripts/run_cell.py` | 1 hunks, 1 marker lines | DECLARED | D1: marker comments only |
| `scripts/run_cell.py` | -34,6 -> +34,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/run_cell.py` | -52,7 -> +53,7 | DECLARED | D4: the key `codes` in a record; side effect not declared: F2 |
| `scripts/run_cell.py` | -77,6 -> +78,7 | DECLARED | D3 |
| `scripts/run_cell.py` | -91,10 -> +94,12 | DECLARED | D4: the file beside the results; D1, 1 marker line; side effect not declared: F3 |
| `scripts/run_node.py` | 1 hunks, 1 marker lines | DECLARED | D1: marker comments only |
| `scripts/run_node.py` | -47,6 -> +47,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/run_node.py` | -64,7 -> +66,8 | DECLARED | D4: the key `codes` in a record; D1, 1 marker line; side effect not declared: F2 |
| `scripts/run_node.py` | -101,6 -> +104,7 | DECLARED | D3 |
| `scripts/run_node.py` | -113,6 -> +117,7 | DECLARED | D4: the file beside the results |
| `scripts/show_clear_gallery.py` | 4 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `scripts/show_clear_gallery.py` | -44,6 -> +44,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/show_clear_gallery.py` | -236,12 -> +243,14 | DECLARED | D3; D1, 1 marker line |
| `scripts/show_clear_gallery.py` | -252,9 -> +261,11 | DECLARED | D4: the file beside the results; D1, 1 marker line |
| `scripts/show_clear_gallery.py` | -315,7 -> +326,7 | DECLARED | D4: the key `codes` in a record |
| `scripts/show_focal.py` | 4 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `scripts/show_focal.py` | -32,6 -> +32,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/show_focal.py` | -125,6 -> +132,7 | DECLARED | D3 |
| `scripts/show_focal.py` | -159,6 -> +167,7 | DECLARED | D4: the file beside the results |
| `scripts/show_soma.py` | 1 hunks, 1 marker lines | DECLARED | D1: marker comments only |
| `scripts/show_soma.py` | -34,6 -> +34,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/show_soma.py` | -61,6 -> +62,7 | DECLARED | D3 |
| `scripts/show_soma.py` | -71,15 -> +73,19 | DECLARED | D4: the file beside the results; D1, 3 marker lines |
| `scripts/show_soma.py` | -154,6 -> +161,7 | DECLARED | D4: the key `codes` in a record |
| `scripts/survey_cells.py` | 27 hunks, 32 marker lines | DECLARED | D1: marker comments only |
| `scripts/survey_cells.py` | -69,6 -> +69,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/survey_cells.py` | -296,7 -> +309,8 | DECLARED | D4: the key `codes` in a record |
| `scripts/survey_cells.py` | -467,10 -> +490,11 | DECLARED | D4: the key `codes` in a record; D1, 1 marker line |
| `scripts/survey_cells.py` | -584,7 -> +614,8 | DECLARED | D4: the key `codes` in a record |
| `scripts/survey_cells.py` | -647,6 -> +680,7 | DECLARED | D4: the key `codes` in a record |
| `scripts/survey_cells.py` | -689,9 -> +724,10 | DECLARED | D4: the key `codes` in a record; D1, 1 marker line |
| `scripts/survey_cells.py` | -835,6 -> +873,7 | DECLARED | D3 |
| `scripts/survey_cells.py` | -847,6 -> +886,7 | DECLARED | D4: the file beside the results; side effect not declared: F3 |
| `scripts/survey_parallel.py` | 3 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `scripts/survey_parallel.py` | -44,9 -> +44,11 | CONSEQUENCE + DECLARED | the import D3 and D4 need; D1, 1 marker line |
| `scripts/survey_parallel.py` | -154,11 -> +161,13 | DECLARED | D3; D1, 1 marker line |
| `scripts/variant_iteration.py` | 14 hunks, 20 marker lines | DECLARED | D1: marker comments only |
| `scripts/variant_iteration.py` | -55,6 -> +55,7 | CONSEQUENCE | the import D3 and D4 need |
| `scripts/variant_iteration.py` | -436,6 -> +457,7 | DECLARED | D3 |
| `scripts/variant_iteration.py` | -456,6 -> +478,7 | DECLARED | D4: the file beside the results |
| `src/allen_diameter/analysis/background.py` | 3 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/calibration.py` | 55 hunks, 120 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/calibration_pool.py` | 3 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/calibration_report.py` | 18 hunks, 26 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/calibration_scene.py` | 29 hunks, 54 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/camera_fit.py` | 3 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/candidate_search.py` | 10 hunks, 18 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/cell.py` | 8 hunks, 12 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/cell_alignment.py` | 13 hunks, 20 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/cell_outliers.py` | 6 hunks, 8 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/cell_selection.py` | 6 hunks, 8 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/clean_iteration.py` | 6 hunks, 10 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/cleaning.py` | 3 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/clearness.py` | 7 hunks, 10 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/coarse_fit.py` | 5 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/contamination.py` | 16 hunks, 24 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/coverage.py` | 7 hunks, 12 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/far_field.py` | 24 hunks, 60 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/fill.py` | 3 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/fit.py` | 5 hunks, 8 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/fit_sgt.py` | 8 hunks, 14 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/fit_variants.py` | 10 hunks, 16 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/focus.py` | 12 hunks, 20 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/invert.py` | 4 hunks, 8 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/line_weights.py` | 6 hunks, 8 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/node_features.py` | 5 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/node_inference.py` | 22 hunks, 28 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/node_inputs.py` | 21 hunks, 38 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/node_pipeline.py` | 14 hunks, 24 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/own_clearance.py` | 4 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/path.py` | 3 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/phantoms.py` | 7 hunks, 12 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/plane_iteration.py` | 11 hunks, 20 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/profiles.py` | 3 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/projection_check.py` | 8 hunks, 10 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/registration.py` | 2 hunks, 2 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/s3_inputs.py` | 6 hunks, 8 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/s3_nodes.py` | 2 hunks, 2 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/screening.py` | 5 hunks, 8 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/sigma_calibration.py` | 17 hunks, 38 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/soma_fit.py` | 29 hunks, 70 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/soma_morphology.py` | 18 hunks, 30 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/soma_profile.py` | 12 hunks, 26 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/soma_view.py` | 10 hunks, 22 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/step2_fit.py` | 10 hunks, 22 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/step2_measure.py` | 8 hunks, 16 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/step2_render.py` | 5 hunks, 8 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/step2_twins.py` | 10 hunks, 14 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/survey.py` | 10 hunks, 18 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/analysis/table.py` | 19 hunks, 32 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/codes.py` | -0,0 -> +1,421 | DECLARED | D2: new file, read in full |
| `src/allen_diameter/config.py` | 39 hunks, 104 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/loading/cell_pool.py` | 5 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/loading/jpeg_tables.py` | 4 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/loading/sigma_io.py` | 2 hunks, 2 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/loading/step2_io.py` | 2 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/loading/survey_io.py` | -87,11 -> +87,12 | DECLARED | D5: the argument `codes=""` and its key; the docstring says so |
| `src/allen_diameter/loading/swc_io.py` | 4 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/blur_kernels.py` | 12 hunks, 18 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/camera.py` | 5 hunks, 10 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/geometry.py` | 9 hunks, 18 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/hybrid.py` | 4 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/kernel.py` | 7 hunks, 10 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/line_fast.py` | 16 hunks, 22 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/line_render.py` | 6 hunks, 8 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/line_sgt.py` | 15 hunks, 22 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/ray_world.py` | 4 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/render.py` | 16 hunks, 24 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/scene_render.py` | 11 hunks, 18 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/shadow.py` | 24 hunks, 38 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/soma_render.py` | 10 hunks, 28 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/model/tube_model.py` | 7 hunks, 10 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/plotting/calibration_figures.py` | 15 hunks, 22 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/plotting/cleaning_figures.py` | 8 hunks, 10 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/plotting/clearness_figures.py` | 3 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/plotting/figures.py` | 30 hunks, 44 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/plotting/inference_figures.py` | 2 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/plotting/own_clearance_figures.py` | 2 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/plotting/plane_viewer.py` | 6 hunks, 8 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/plotting/screening_figures.py` | 2 hunks, 2 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/plotting/sigma_figures.py` | 3 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/plotting/soma_figures.py` | 2 hunks, 4 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/plotting/soma_fit_figures.py` | 4 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `src/allen_diameter/plotting/survey_figures.py` | 11 hunks, 14 marker lines | DECLARED | D1: marker comments only |
| `src/allen_image_align.py` | 18 hunks, 34 marker lines | DECLARED | D1: marker comments only |
| `src/allen_image_io.py` | 12 hunks, 12 marker lines | DECLARED | D1: marker comments only |
| `src/allen_image_measure.py` | 5 hunks, 10 marker lines | DECLARED | D1: marker comments only |
| `src/allen_image_plot.py` | 4 hunks, 6 marker lines | DECLARED | D1: marker comments only |
| `tests/smoke/test_smoke_clearness_figures.py` | -52,6 -> +52,7 | CONSEQUENCE | the import D7 needs |
| `tests/smoke/test_smoke_clearness_figures.py` | -250,8 -> +251,8 | DECLARED | D7 |
| `tests/smoke/test_smoke_codes.py` | -0,0 -> +1,427 | DECLARED | D2: new file, read in full |
| `specs/REGISTER.md` | -0,0 -> +1,2448 | DECLARED | D2: new file, its 925 rows compared by program, read by eye in part |
| `specs/SPEC.md` | 61 hunks, insertions only | DECLARED | D6: the codes in the entries of section 5, sections 0, 2, 4, 6, the note in Block 0, Block 64's own entry |
| `specs/roadmap/diameter-pipeline.yaml` | -920,6 -> +920,15 | DECLARED | D8 |

## Removed or replaced behaviour

All 21 removed lines. None is LOST, and the declaration removes nothing.

| Old location | What it did | In the new code |
|---|---|---|
| `scripts/calibrate_kernel.py:142` | the synthetic scans' meta: source, set, seed, n, d_range_um | done at 151-152, `codes` added |
| `scripts/calibrate_sigma.py:195` | the record's specimen, cleaning_dir, nodes | done at 202, `codes` added |
| `scripts/camera_calibration.py:56` | the record's specimen, n_files, renderer, notes | done at 58, `codes` added |
| `scripts/cell_pool.py:105` | `summary["pool"] = pool_path` | done at 111, as `summary.update(pool=pool_path, codes=...)` |
| `scripts/cell_pool.py:149` | `pick`'s summary: picked, cells_per_group, class_map | done at 156, `codes` added |
| `scripts/clean_cell.py:191` | first line of a docstring | 194-195, reworded |
| `scripts/clean_cell.py:196` | the record's config and kernel_width | done at 200, `codes` added |
| `scripts/clean_cell.py:451` | example_ids and classes of the clear nodes | done at 468, `codes` added |
| `scripts/fit_soma.py:483` | the record's stems, swc_out, slope0, settings | done at 518, `codes` added |
| `scripts/run_cell.py:55` | the summary's specimen, area_ratio, n_nodes | done at 56, `codes` added |
| `scripts/run_node.py:67` | the summary's specimen, estimator_hash | done at 70, `codes` added |
| `scripts/show_clear_gallery.py:318` | the record's specimen, cleaning_dir | done at 329, `codes` added |
| `scripts/survey_cells.py:299` | the meta of a surveyed cell's scans | done at 312-313, `codes` added |
| `scripts/survey_cells.py:470` | the marker of a finished step, five arguments | done at 493, the digest as the sixth |
| `scripts/survey_cells.py:587` | the coverage record's bins, verdict, per_cell, outside_S, selection | done at 617-618, `codes` added |
| `scripts/survey_cells.py:694` | the pooled scans' meta: source, cells | done at 730, `codes` added |
| `src/allen_diameter/loading/survey_io.py:90, 91, 94` | `write_marker`'s signature, docstring, last key | done at 90-92 and 95, `codes` added (D5) |
| `tests/smoke/test_smoke_clearness_figures.py:253-254` | the exact list of the five files of a gallery | done at 254-255, the same five and the new file (D7) |

## Path inventory

56 functions differ in their syntax tree: 55 in 25 scripts, and `write_marker` in `src/`. All other functions, classes and
module-level statements of the 149 old modules are equal, docstrings included (123 modules are equal as a whole). Apart from
`from allen_diameter import codes`, no module-level statement was added; no old script used the name `codes`.

For the 25 scripts I took the inserted calls and keys out of the new syntax trees and compared with the old ones. 22 scripts are then
equal. What is left in the other three is a docstring (`clean_cell.config_sections`), one assignment written as `update`
(`cell_pool.run_check`) and one argument (`survey_cells.run`). So no branch, loop, return, default, condition or order of the
old code changed. No equation, template, configuration table or command sequence held in a string changed.

| Unit | Old paths, all found in the new version in the same order and on the same conditions | Added |
|---|---|---|
| `scripts/allen_radius_distribution.main` | `--swc`, `--archive-root` (none found: exit) or `--fetch`; summary CSV `--out`, node CSV `--out-nodes`, tables printed | `codes.require()` after the arguments; `codes.beside(--out)` before the first CSV: the folder of `--out` is made (F1) |
| `scripts/build_table.run` | refuses a bad draw range; makes the folder; one process or a pool; a line per replicate; `rows_<hash>_<a>_<b>.csv` | `codes.begin(out_dir)` after the folder is made |
| `scripts/build_table.merge` | no rows, other configuration, a pair twice: exit; `bias_table_<hash>.npz/.json`, `draws_<hash>.csv`, warnings printed | `table.meta["codes"]`, set after `fit_table`, before the table is saved (F5) |
| `scripts/build_table.main` | `run`, `merge` | `codes.require()` |
| `scripts/calibrate_kernel.run_synthetic` | one process or a pool; scans JSON, then the example node's patches NPZ | `codes` in the scans' meta; `beside(out)` makes the folder (F1) |
| `scripts/calibrate_kernel.run_real` | candidate search CSV and JSON (for a set searched over the cell), scans JSON, patches NPZ, isolation figures unless switched off | `codes` in the scans' meta; where neither the search nor the figures come first, the folder is made (F1) |
| `scripts/calibrate_kernel.run_fit` | near scans only; a fit that cannot be made: exit; kernel or its error, anchor; calibration JSON | `codes` in the record's meta; the folder made (F1) |
| `scripts/calibrate_kernel.run_far_fit` | no anchor, or a fit that cannot be made: exit; production kernel or why not; far-fit JSON | `codes` in the record's meta; the folder made (F1) |
| `scripts/calibrate_kernel.run_figures` | scans, calibration, far fit, patches read; the folder made; the figures | `codes.begin(out_dir)` |
| `scripts/calibrate_kernel.main` | `synthetic`, `real`, `fit`, `far-fit`, `figures` | `codes.require()` |
| `scripts/calibrate_sigma.write_outputs` | `sigma_<S>.csv`, `sigma_<S>.json` after every node and at the end (`summary` null until then) | key `codes` |
| `scripts/calibrate_sigma.main` | the folder made; nodes not prepared: exit 1; one worker or a pool; a failed node recorded; no node fitted: exit 1 | `codes.require()`, `codes.begin(out)` |
| `scripts/camera_calibration.run` | the folder made; JPEG tables, background, noise when present; `camera_<S>.json`; the record returned | key `codes`, so also printed by `main` (F2) |
| `scripts/camera_calibration.main` | reads the configuration, runs, prints the record | `codes.require()`; `codes.begin(out_dir)` before the configuration is read (F3) |
| `scripts/cell_pool.run_pool` | the API or a CSV; pool CSV; counts printed | `codes.beside(out)` before the CSV: the folder made (F1) |
| `scripts/cell_pool.run_check` | resumes from an existing CSV unless `--fresh`; CSV every 10 cells and at the end; summary JSON with `pool` | `summary["pool"] = ...` became `summary.update(pool=..., codes=...)`, after the CSV |
| `scripts/cell_pool.run_select, run_pick` | selection CSV, then the summary JSON | key `codes`, after the CSV: a missing folder still fails as before |
| `scripts/cell_pool.main` | `pool`, `check`, `select`, `pick` | `codes.require()` |
| `scripts/clean_cell.config_sections` | cleaning, inference, full configuration, kernel width | key `codes`; docstring |
| `scripts/clean_cell.run_survey, run_rank, run_clean` | the folder made; trace, images and examples read; tables, records, NPZ files and figures; 0, or 1 when no node can be prepared or the rounds stop on an error; a stopped survey writes what it has | `codes.begin(out)` right after the folder is made |
| `scripts/clean_cell.run_clear` | `rank`'s files missing, or no node qualifies: 1; `examples_clear_<S>.json` from `examples_tier1_<S>.json` | key `codes` (replaces the one of `rank`'s file) and the file beside |
| `scripts/clean_cell.main` | `survey`, `rank`, `clear`, `clean` | `codes.require()` |
| `scripts/end_to_end.run_phantoms` | one process or a pool; rows CSV `--out` | `codes.beside(out)` before the CSV: the folder made (F1) |
| `scripts/end_to_end.main` | `phantoms`; `evaluate` (exit 1 when the gate fails) | `codes.require()` |
| `scripts/fit_soma.main` | refusals by `ap.error`; the folder made; figures, `soma_fit_<S>.json`, SWC; 0 or 1 | `codes.require()`, `codes.begin(out)`, key `codes` |
| `scripts/fit_variants.main, iteration_fits.main, variant_iteration.main, node_planes.main` | refusals by `ap.error` (`node_planes.main`: no node, 0); records and images read; `run` | `codes.require()` after the arguments, `codes.begin(out_dir)` just before `run`, which makes the folder first |
| `scripts/plane_differences.main` | as above, `--nodes thin`, `bydiameter` or ids; `run` refuses some settings before it makes the folder | `codes.require()`, `codes.begin(out_dir)` before `run` (F3) |
| `scripts/infer_nodes.run_real` | kernel switches refused: 2; the folder made; per node NPZ and figures; CSV, JSON, two figures | `codes.begin(out)` after the folder; key `codes` |
| `scripts/infer_nodes.main` | `real` | `codes.require()` |
| `scripts/list_stretches.run, main` | the folder made; `stretches_<S>.csv`, `.json`; the suggestion printed | key `codes` (F5); `codes.require()`, `codes.begin(out_dir)` |
| `scripts/projection_check.run, main` | the folder made; per cell a figure and `projections_<S>.json`; `projection_types.csv`; `--center` refused: 2 | key `codes` (F5); `codes.require()`, `codes.begin(out_dir)` |
| `scripts/registration_survey.run` | the folder made; per node a check and, with `--figures`, a figure; `registration_<S>.json`, `registration_summary_<S>.json` | key `codes` in the summary, so also printed by `main` (F2) |
| `scripts/registration_survey.main` | reads the trace and the planes, parses `--nodes`, runs, prints the summary | `codes.require()`; `codes.begin(out_dir)` before `--nodes` is parsed (F3) |
| `scripts/run_cell.write_outputs` | the folder made; nodes CSV, corrected SWC, `summary_<S>.json` | key `codes`, so also printed by `main` (F2) |
| `scripts/run_cell.main` | table, its hash checked; registration; measures; writes; prints the summary | `codes.require()`; `codes.begin(out_dir)` before the measurement (F3) |
| `scripts/run_node.run` | the folder made; pilot CSV, `pilot_summary_<S>.json`; figures, background on request | key `codes`, so also printed by `main` (F2) |
| `scripts/run_node.main` | trace, planes, registration; `--nodes all` or ids | `codes.require()`, `codes.begin(out_dir)` |
| `scripts/show_clear_gallery.main` | refusals: 2; the folder made; nothing to screen: 1; pages, sheet, CSV, JSON | `codes.require()`, `codes.begin(out_dir)`, key `codes` |
| `scripts/show_focal.main` | nothing to show: 1; the figure (its folder made by `save`), the CSV | `codes.require()`, `codes.beside(out)` before the figure |
| `scripts/show_soma.main` | the folder made; refusals; two figures, `soma_<S>.json`, block NPZ | `codes.require()`, `codes.begin(out)`, key `codes` |
| `scripts/survey_cells.step_calibration` | no candidate: an empty scans file; else scans with nodes and reasons | `codes` in the scans' meta, in both cases |
| `scripts/survey_cells.run` | unknown step, bad task index: ValueError before the folder is made; per cell and step: done, forced, skipped, set aside, failed; markers, `status.csv` | the digest passed to `write_marker` |
| `scripts/survey_cells.pool_coverage, pool_inputs, pool_calibration` | no finished cell: RuntimeError; `s3a`, `s3b`, `s3c` and their files | key `codes` and the file, in each folder |
| `scripts/survey_cells.main` | `run`, `status`, `pool` | `codes.require()` but for `status`; `codes.begin(out_dir)` before `run` (F3) |
| `scripts/survey_parallel.main` | refusals: 2; nothing to do: 0; workers, their logs, SIGTERM: 130; a worker failed: 1 | `codes.require()` |
| `src/allen_diameter/loading/survey_io.write_marker` | `done/<step>.json`: step, specimen_id, summary, seconds, config_hash, finished_utc | argument `codes=""` after `config_hash`, key `codes`; the callers that do not pass it write an empty string |

## Identification codes

The old commit has no register, no marker and no check. At the new commit the source and the register hold the same 925 codes,
all at revision 01. So no code was raised, retired or lost, and all 925 appeared (D1, D2). Section 1 of `specs/REGISTER.md`
lists them; two, `COD-TOKENS` and `COD-FPRINT`, stand in the new `codes.py`, the other 923 on old code.

| Code | Old revision | New revision | Region changed | Named by the declaration |
|---|---|---|---|---|
| 916 codes on old code | none | 01 | no: every line of the region is a line of the old file | D1 |
| `RUN-TABJOBS`, `RUN-CAMTAB`, `RUN-GATEPHAN`, `EXP-LSCOUNT`, `RUN-REGRUN`, `RUN-CELLRUN`, `RUN-RESUME` | none | 01 | one line each, the one that records the codes; the fingerprint holds it | D1, D4 |
| `COD-TOKENS`, `COD-FPRINT` | none | 01 | new code | D2 |

The repository's check:

- New: `python3 scripts/check_codes.py` prints "925 codes in 118 files agree with specs/REGISTER.md; digest 4923b1421d63",
  exit 0. `test_smoke_codes.py`: 7 pass, 1 skip.
- Old: there is no check to run. The new check's own functions, given the old source and the new register, find no marker in
  the 129 files and report all 925 codes as missing. `check_codes.py --since 3279490...` ends with "no register at
  3279490...", exit 1.

I also read the markers and computed the fingerprints with a reader of my own, written from Block 64's text. Under Python
3.11, 3.12 and 3.13 it finds the same 925 codes and the same 925 fingerprints, and no malformed, open or crossing marker. Each
code is named in exactly one entry of `specs/SPEC.md`. No finding comes from this step.

## Behavioural comparison

There is no switch for the codes, so step 6a does not apply and both commits were run and compared (6b). They were cloned to
a scratch folder. Every command was its own process, with the same arguments, seeds and input files for both versions. Where a
script reaches Allen's server, a stand-in for the `requests` library answered it with three synthetic cells, the same bytes to
both versions, so the real download, cache and crop code ran. The comparison is exact: JSON key by key, CSV cell by cell,
NPZ arrays bit by bit, PNG pixel by pixel, all else byte by byte, and the printed text line by line. Only elapsed times,
clock times and the version's name in a path were masked. "Same" means: no difference but the new key `codes` and the new file
`codes_<digest>.json`.

| Entry points run | Commands | Result files compared | Result |
|---|---|---|---|
| `allen_radius_distribution.py`: files, an archive, a download, default paths | 4 | 8 | same |
| `list_stretches.py` | 2 | 4 | same |
| `cell_pool.py`: `pool`, `check`, `select`, `pick` | 7 | 10 | same |
| `projection_check.py` | 4 | 9 | same |
| `survey_cells.py`: `run` with all seven steps on two cells, resumed, forced, as one array task; `status`; `pool` of coverage, inputs and calibration | 11 | 102 | same |
| `survey_parallel.py`, two workers, then again with nothing to do | 5 | 20 | same; `status.csv`, see below |
| `run_node.py`, `camera_calibration.py`, `registration_survey.py`, `node_planes.py`, `plane_differences.py` (six evaluations), `iteration_fits.py` | 15 | 69 | same but for F2's printed line (3 commands); two of the 15 named an unknown kernel family and were refused alike |
| `fit_variants.py`, `variant_iteration.py` | 2 | 13 | same |
| `calibrate_kernel.py`: `real`, `fit`, `far-fit`, `figures` | 4 | 50 | same |
| `calibrate_kernel.py`: `synthetic` near and far, `fit`, `far-fit`, `figures` | 5 | 15 | same |
| `build_table.py`: `run`, `merge`; `end_to_end.py`: `phantoms`, `evaluate`; `run_cell.py` | 7 | 10 | same but for F2's printed line (1 command) |
| `clean_cell.py`: `survey`, `rank`, `clear`, `clean`; `infer_nodes.py`; `show_clear_gallery.py`; `show_focal.py`; on the tests' synthetic cell | 10 | 37 | same |
| `clean_cell.py`: `rank`, `clear`, `clean`; `show_clear_gallery.py`; on a cell of the stand-in server | 4 | 12 | same |
| `calibrate_sigma.py`; the calibrated kernel read back from its result (same configuration hash) | 4 | 16 | same; one figure's elapsed time, see below |
| `show_soma.py`, `fit_soma.py` | 4 | 18 | same |
| 24 refused, missing or empty inputs, over 19 scripts | 24 | - | same messages and exit codes; folders left behind: F3 |
| output files in a folder that does not exist, unknown step, missing selection | 15 | 3 | 6 commands end with 0 instead of 1: F1; folders left behind: F3 |

In all, 127 commands and 396 result files (a few counted twice, where one set of runs starts from another's results):
285 are identical byte for byte, 33 but for times or the version in a path, 76 but for the key `codes` and times. The last
two are not differences between the versions:

- `status.csv` of a parallel survey holds the rows of the worker that wrote last (`survey_io.write_status` says so), and the
  workers ended in a different order. Four runs of the old version alone gave both contents.
- `sigma_node5.png` prints the fit's elapsed time ("58 in 149 s" against "58 in 154 s"); only those digits differ.

82 files exist only in the new results: 74 are `codes_4923b1421d63.json`, 8 are what the commands of F1 now write. No file is
missing. The random draws are the same (U5): every phantom, noise stack, bootstrap and selection above is equal.

Other comparisons:

- Configuration (U4): `default_config()`, the 35 constants of `config.py`, and the three hashes of the default and of the
  JSON files in `configs/` are identical (estimator `16be09f944e45972`, simulation `dc84ed2e89bcfea6`, full `42f7a7e5a6d13436`).
- Command lines (U3): `--help` of the 26 scripts with a `main()` is identical, and the syntax trees show no change in any
  argument or default.
- Start-up: `allen_radius_distribution.py` on one trace takes 0.13 s of processor time in the old version and 3.0 s in the new.

The old version's own tests, run against the new code (6c): 74 of the 82 smoke suites and 8 of the 51 specification test
files ran; 519 and 227 of their checks pass. One check fails: `test_contract` of `test_smoke_clearness_figures.py` lists the
files of a gallery exactly and now finds `codes_4923b1421d63.json` as well. That is the edit D7 declares; the edited test
passes on the new code.

### Commands

Run from the package root as `python3 scripts/...`, each with the old and with the new version. `$O` is the output folder of a set;
`$W` the synthetic data: the traces of specimens `$P` (529878215), 601 and 602, and `short.swc`, the first with 13 nodes per
dendrite; `$T` stands for `--swc $W/short.swc --cache-dir $O/cache`. `$C` holds reduced settings: `survey.json` (6 nodes per bin, 2 scans
per set, 12 resamples, patches of 16 um), `boot.json` (8 resamples), and the settings `test_smoke_pilot_run.py`, `test_smoke_table.py`
and `test_smoke_far_field.py` use for their own runs (`fast.json`, `table.json`, `far.json`). `$H` is `ea73958df7294417`. Outside these sets I ran
the reproducers below; F1's seventh command, as the second command of `kernel_real` with both candidate settings at "table" and
`--no-isolation-figures`; and `plane_differences.py --evaluation iterate --max-rounds 0`.

```
# radius
#   two traces copied to $O/arch/a/specimen_<S>/reconstruction.swc
allen_radius_distribution.py --swc $W/601.swc $W/602.swc --out $O/s.csv --out-nodes $O/n.csv
allen_radius_distribution.py --archive-root $O/arch --types 3 --out $O/s3.csv --out-nodes $O/n3.csv
allen_radius_distribution.py --fetch 601 602 --cache-dir $O/cache --out $O/sf.csv --out-nodes $O/nf.csv
(in $O/here) allen_radius_distribution.py --swc $W/601.swc
# stretches
list_stretches.py --specimen $P --out-dir $O/a --swc $W/$P.swc --include 20
list_stretches.py --specimen 601 --out-dir $O/b --cache-dir $O/cache --per-type 1
# pool
cell_pool.py pool --out $O/pool.csv
cell_pool.py pool --out $O/pool2.csv --from-csv $O/pool.csv
cell_pool.py check --pool $O/pool.csv --out $O/acq.csv --max-cells 2
cell_pool.py select --pool $O/pool.csv --out $O/sel.csv --per-group 1
cell_pool.py select --pool $O/pool.csv --acquisition $O/acq.csv --require-match --out $O/sel_m.csv
cell_pool.py pick --pool $O/pool.csv --cells 601,$P --out $O/pick.csv --summary $O/picked.json
cell_pool.py pick --pool $O/pool.csv --cells 12345 --out $O/none.csv
# projection
cell_pool.py pool --out $O/pool.csv
cell_pool.py pick --pool $O/pool.csv --cells 601 --out $O/sel.csv
projection_check.py --selection $O/sel.csv --check $P --cache-dir $O/cache --out-dir $O/proj
projection_check.py --specimens 602 --check '' --cache-dir $O/cache --out-dir $O/proj2
# survey
cell_pool.py pool --out $O/pool.csv
cell_pool.py pick --pool $O/pool.csv --cells 601,602 --out $O/sel.csv
survey_cells.py run --selection $O/sel.csv --out-dir $O/sv --cache-dir $O/cache --cache-per-cell --steps align,nodes,radius,registration,camera,calibration,screening --config-json $C/survey.json
survey_cells.py status --out-dir $O/sv --selection $O/sel.csv
survey_cells.py pool --out-dir $O/sv --what coverage --selection $O/sel.csv --config-json $C/survey.json
survey_cells.py pool --out-dir $O/sv --what inputs --selection $O/sel.csv --config-json $C/survey.json
survey_cells.py pool --out-dir $O/sv --what calibration --config-json $C/survey.json
survey_cells.py run --selection $O/sel.csv --out-dir $O/sv --cache-dir $O/cache --cache-per-cell --steps align,nodes,radius --config-json $C/survey.json
survey_cells.py run --selection $O/sel.csv --out-dir $O/sv --cache-dir $O/cache --cache-per-cell --steps camera --force camera --cells 601 --config-json $C/survey.json
survey_cells.py run --selection $O/sel.csv --out-dir $O/sv2 --cache-dir $O/cache --cache-per-cell --steps align --task-index 1
survey_cells.py status --out-dir $O/sv2
# parallel
cell_pool.py pool --out $O/pool.csv
cell_pool.py pick --pool $O/pool.csv --cells 601,602 --out $O/sel.csv
survey_parallel.py --workers 2 --selection $O/sel.csv --out-dir $O/sv --cache-dir $O/cache --steps align,radius --poll-s 400
survey_parallel.py --workers 2 --selection $O/sel.csv --out-dir $O/sv --cache-dir $O/cache --steps align,radius --poll-s 400
survey_parallel.py --workers 0 --selection $O/sel.csv --out-dir $O/sv --cache-dir $O/cache --steps align
# pilot
run_node.py --specimen $P --nodes 50,2 --out-dir $O/pilot $T --background --figures
camera_calibration.py --specimen $P --cache-dir $O/cache --out-dir $O/camera --pilot-summary $O/pilot/pilot_summary_$P.json
registration_survey.py --specimen $P --nodes 55,8 --out-dir $O/reg $T --figures
node_planes.py --specimen $P --nodes 56,8 --pilot-csv $O/pilot/pilot_$P.csv --out-dir $O/planes $T
node_planes.py --specimen $P --nodes differ --pilot-csv $O/pilot/pilot_$P.csv --out-dir $O/planes2 $T
plane_differences.py --specimen $P --nodes 56 --out-dir $O/pd_profile --evaluation profile $T
plane_differences.py --specimen $P --nodes 56 --out-dir $O/pd_image --evaluation image --band-um 1 $T
plane_differences.py --specimen $P --nodes 56 --out-dir $O/pd_entropy --evaluation entropy $T
plane_differences.py --specimen $P --nodes bydiameter --per-bin 1 --add-nodes 56 --pilot-csv $O/pilot/pilot_$P.csv --out-dir $O/pd_gradient --evaluation gradient $T
plane_differences.py --specimen $P --nodes bydiameter --per-bin 1 --add-nodes 56 --pilot-csv $O/pilot/pilot_$P.csv --out-dir $O/pd_blend --evaluation blend $T
plane_differences.py --specimen $P --nodes thin --max-nodes 2 --pilot-csv $O/pilot/pilot_$P.csv --out-dir $O/pd_thin --hide-line $T
plane_differences.py --specimen $P --nodes 56,8 --out-dir $O/it --evaluation iterate $T
iteration_fits.py --specimen $P --iter-json $O/it/planeiter_$P.json --out-dir $O/fits $T
fit_variants.py --specimen $P --iter-json $O/it/planeiter_$P.json --out-dir $O/fitvar --nodes 56 --families sgt --lambdas 0.5 $T
variant_iteration.py --specimen $P --iter-json $O/it/planeiter_$P.json --out-dir $O/variter --nodes 56 --families sgt --lambdas 0.5 $T
# variants
#   starts from the iteration and the crops of `pilot`
fit_variants.py --specimen $P --iter-json $O/it/planeiter_$P.json --out-dir $O/fitvar --nodes 56 --families skewnorm --lambdas 0.5 $T
variant_iteration.py --specimen $P --iter-json $O/it/planeiter_$P.json --out-dir $O/variter --nodes 56 --families skewnorm --lambdas 0.5 $T
# kernel_real
#   starts from the pilot table and the crops of `pilot`
#   $O/cal made
calibrate_kernel.py real --specimen $P --nodes-csv $O/pilot/pilot_$P.csv --out $O/cal/S.json --config-json $C/survey.json $T
calibrate_kernel.py fit --scans $O/cal/S.json --out $O/cal/C.json --config-json $C/survey.json
calibrate_kernel.py far-fit --scans $O/cal/S.json --calibration $O/cal/C.json --out $O/cal/F.json --config-json $C/survey.json
calibrate_kernel.py figures --scans $O/cal/S.json --calibration $O/cal/C.json --far-fit $O/cal/F.json --out-dir $O/figs --config-json $C/survey.json
# kernel_syn
calibrate_kernel.py synthetic --set near --n 2 --seed 5 --out $O/S_near.json --config-json $C/far.json
calibrate_kernel.py fit --scans $O/S_near.json --out $O/C.json --config-json $C/far.json
calibrate_kernel.py synthetic --set far --n 2 --seed 7 --workers 2 --out $O/S_far.json --config-json $C/far.json
calibrate_kernel.py far-fit --scans $O/S_far.json --calibration $O/C.json --out $O/F.json --config-json $C/far.json
calibrate_kernel.py figures --scans $O/S_near.json $O/S_far.json --calibration $O/C.json --far-fit $O/F.json --patches $O/S_near_patches.npz --out-dir $O/figs --config-json $C/far.json
# table
build_table.py run --draw-start 1 --draw-stop 3 --out-dir $O/tab --config-json $C/table.json
build_table.py run --draw-start 3 --draw-stop 4 --workers 2 --out-dir $O/tab --config-json $C/table.json
#   200 synthetic draws of test_smoke_table.py's fixture copied to $O/tab
build_table.py merge --out-dir $O/tab --config-json $C/table.json
build_table.py run --draw-start 0 --draw-stop 1 --out-dir $O/tab0 --config-json $C/table.json
end_to_end.py phantoms --d 1,2 --reps 1 --seed 777 --alpha-range 0.15,0.9 --out $O/test.csv --config-json $C/table.json
end_to_end.py evaluate --table $O/tab/bias_table_$H --rows $O/test.csv --config-json $C/table.json
run_cell.py --specimen $P --table $O/tab/bias_table_$H --nodes 50 --out-dir $O/cell --config-json $C/table.json $T
# cleaning
clean_cell.py survey --synthetic --specimen 7 --B 210 --mu 1.0 --out $O/a --config-json $C/fast.json
clean_cell.py clean --synthetic --specimen 7 --examples $O/a/examples_7.json --out $O/a --rounds 1 --config-json $C/fast.json
infer_nodes.py real --synthetic --specimen 7 --cleaning-dir $O/a --out $O/a/inf
show_focal.py --cleaning-dir $O/a --specimen 7 --inference-dir $O/a/inf
clean_cell.py rank --synthetic --specimen 7 --B 210 --mu 1.0 --out $O/b --config-json $C/fast.json
clean_cell.py clear --synthetic --specimen 7 --out $O/b --n 2 --min-soma-um 4 --config-json $C/fast.json
clean_cell.py clean --no-clean --synthetic --specimen 7 --examples $O/b/examples_clear_7.json --out $O/c --config-json $C/fast.json
show_clear_gallery.py --cleaning-dir $O/c --specimen 7 --fill-to 2
show_focal.py --cleaning-dir $O/c --specimen 7 --plane axis --out $O/c/other.png
infer_nodes.py real --synthetic --specimen 7 --cleaning-dir $O/c --out $O/c/inf --starts 1.0 --cov-fine-factor 0 --no-own
# cleaning_real
clean_cell.py rank --specimen $P --B 210 --mu 1.0 --max-nodes 12 --out $O/r --config-json $C/fast.json $T
clean_cell.py clear --specimen $P --out $O/r --n 1 --min-soma-um 8 --d-bins 0.4,0.6,0.8 --config-json $C/fast.json $T
clean_cell.py clean --no-clean --specimen $P --examples $O/r/examples_clear_$P.json --out $O/p --config-json $C/fast.json $T
show_clear_gallery.py --cleaning-dir $O/p --specimen $P --judge-along
# sigma
#   starts from folder c of `cleaning`
calibrate_sigma.py --cleaning-dir $O/c --specimen 7 --workers 1
calibrate_sigma.py --cleaning-dir $O/c --specimen 7 --nodes 99
fit_soma.py --specimen 7 --synthetic --slope0 -1 --out $O/e --kernel-width calibrated --sigma-json $O/c/sigma/sigma_7.json
show_focal.py --cleaning-dir $O/c --specimen 7 --out $O/newfolder/x.png
# soma
show_soma.py --specimen 7 --synthetic --out $O/v
show_soma.py --specimen 7 --synthetic --out $O/v2 --soma-k 2 --soma-k-range -3 5
show_soma.py --specimen $P --out $O/v3 $T
fit_soma.py --specimen 7 --synthetic --out $O/f
# errors
run_cell.py --specimen $P --table $O/nothing --nodes 50 --out-dir $O/e1 $T
run_node.py --specimen $P --nodes 50 --out-dir $O/e2 --registration-json $O/none.json $T
camera_calibration.py --specimen $P --cache-dir $O/cache --out-dir $O/e3 --pilot-summary $O/none.json
camera_calibration.py --specimen $P --cache-dir $O/cache --out-dir $O/e3b --config-json $O/none.json
clean_cell.py clear --synthetic --specimen 7 --out $O/e4
clean_cell.py clean --synthetic --specimen 7 --examples $O/none.json --out $O/e5
infer_nodes.py real --specimen 7 --cleaning-dir $O/none --out $O/e6
show_clear_gallery.py --cleaning-dir $O/none --specimen 7
show_clear_gallery.py --cleaning-dir $O/none --specimen 7 --zoom-um -1
show_focal.py --cleaning-dir $O/none --specimen 7
calibrate_sigma.py --cleaning-dir $O/none2 --specimen 7
fit_soma.py --specimen 7 --synthetic --slope0 -1 --out $O/e7
build_table.py merge --out-dir $O/none3
iteration_fits.py --specimen $P --iter-json $O/none.json --out-dir $O/e8 --ncol 0
iteration_fits.py --specimen $P --iter-json $O/none.json --out-dir $O/e8
fit_variants.py --specimen $P --iter-json $O/none.json --out-dir $O/e9 --lambdas -1
variant_iteration.py --specimen $P --iter-json $O/none.json --out-dir $O/e10 --width-modes other
plane_differences.py --specimen $P --nodes thin --out-dir $O/e11
plane_differences.py --specimen $P --nodes '' --out-dir $O/e12
projection_check.py --specimens 601 --check '' --center 3 --cache-dir $O/cache --out-dir $O/e13
registration_survey.py --specimen $P --nodes x --out-dir $O/e14 $T
node_planes.py --specimen $P --nodes differ --out-dir $O/e15 $T
survey_cells.py pool --out-dir $O/e16 --what inputs --selection ''
list_stretches.py --specimen 1 --swc $O/none.swc --out-dir $O/e17
# missing
allen_radius_distribution.py --swc $W/601.swc --out $O/no1/s.csv --out-nodes $O/n.csv
cell_pool.py pool --out $O/no2/pool.csv
cell_pool.py pool --out $O/pool.csv
cell_pool.py check --pool $O/pool.csv --out $O/no3/acq.csv --max-cells 1
cell_pool.py select --pool $O/pool.csv --out $O/no4/sel.csv
cell_pool.py pick --pool $O/pool.csv --cells 601 --out $O/no5/sel.csv
calibrate_kernel.py fit --scans $C/S_near.json --out $O/no6/C.json --config-json $C/boot.json
calibrate_kernel.py far-fit --scans $C/S_far.json --calibration $C/C.json --out $O/no7/F.json --config-json $C/boot.json
cell_pool.py pick --pool $O/pool.csv --cells 601 --out $O/sel.csv
survey_cells.py run --selection $O/sel.csv --out-dir $O/no8 --cache-dir $O/cache --steps wrong
survey_cells.py run --selection $O/nosel.csv --out-dir $O/no9 --cache-dir $O/cache --steps align
survey_cells.py run --selection $O/sel.csv --out-dir $O/no10 --cache-dir $O/cache --steps align --task-index 9
calibrate_kernel.py fit --scans $C/S_far.json --out $O/no11/C.json --config-json $C/boot.json
# missing_slow
calibrate_kernel.py synthetic --set near --n 1 --seed 5 --out $O/no1/S.json --config-json $C/far.json
end_to_end.py phantoms --d 1 --reps 1 --seed 777 --alpha-range 0.15,0.9 --out $O/no2/test.csv --config-json $C/table.json
```

## Findings

| ID | Severity | Old location | New location | What differs | Evidence | Reproducer |
|---|---|---|---|---|---|---|
| F1 | MAJOR | `scripts/allen_radius_distribution.py:156`, `scripts/cell_pool.py:68`, `scripts/calibrate_kernel.py:147, 445, 533, 606`, `scripts/end_to_end.py:73` | `src/allen_diameter/codes.py:409`, called at `allen_radius_distribution.py:166`, `cell_pool.py:71`, `calibrate_kernel.py:151, 466, 558, 637`, `end_to_end.py:75` | When the folder of `--out` does not exist, `allen_radius_distribution.py`, `cell_pool.py pool`, `calibrate_kernel.py synthetic`, `fit` and `far-fit`, and `end_to_end.py phantoms` ended with FileNotFoundError, exit code 1 and no result. Now `codes.beside()` makes the folder, they write their results there and end with 0. `calibrate_kernel.py real` does the same when both sets' candidates come from the pilot table and no isolation figure is drawn; otherwise it makes the folder or fails as before. A mistyped path is no longer refused. U3 says exit codes do not change | all seven run with both versions: exit 1 before, 0 now. `cell_pool.py check`, `select` and `pick` still fail as before, because they write their CSV first | with any trace `t.swc`: `python3 scripts/allen_radius_distribution.py --swc t.swc --out /tmp/not_there/s.csv --out-nodes /tmp/n.csv; echo $?` |
| F2 | MINOR | `scripts/run_node.py:67`, `scripts/run_cell.py:55`, `scripts/registration_survey.py:118`, `scripts/camera_calibration.py:56` | `run_node.py:70`, `run_cell.py:56`, `registration_survey.py:124`, `camera_calibration.py:58` | These four print their JSON record, so each now prints one line more, `"codes": "4923b1421d63",`. U3 says printed lines do not change | all four run with both versions: that line is the only difference in the printed text. No script, job or notebook reads that text | `mkdir /tmp/empty; python3 scripts/camera_calibration.py --specimen 1 --cache-dir /tmp/empty --out-dir /tmp/cam` |
| F3 | MINOR | `scripts/survey_cells.py:434`, `scripts/registration_survey.py:91`, `scripts/camera_calibration.py:53`, `scripts/run_cell.py:52`, `scripts/plane_differences.py:556` | `survey_cells.py:889`, `registration_survey.py:157`, `camera_calibration.py:123`, `run_cell.py:97`, `plane_differences.py:1018` | `codes.begin()` runs before checks that used to come before the output folder was made. A refused run now leaves that folder with `codes_<digest>.json` in it, where it left nothing: an unknown step, a missing selection or a bad task index (`survey_cells.py run`), a node list that is not numbers (`registration_survey.py`), a configuration file that cannot be read (`camera_calibration.py`), a setting such as `--max-rounds 0` (`plane_differences.py`). Message and exit code are as before | run with both versions, except `run_cell.py` (a measurement that fails), which is from reading only | `python3 scripts/survey_cells.py run --selection /tmp/none.csv --out-dir /tmp/new_run; ls /tmp/new_run` |
| F4 | NOTE | every `main()` of `scripts/` | `codes.require()`; `src/allen_diameter/codes.py:215, 249-256` | The Change scope does not say what the check needs (the block's data flow names the register and the sources). An entry point now ends at once when there is no `specs/REGISTER.md` above the package, or when any Python file in `src/` or `scripts/` cannot be parsed, even one it does not use. Each start costs about 2.9 s of processor time more | a copy of `src/` and `scripts/` alone: `list_stretches.py` exits 0 in the old version, 1 in the new. With one unreadable file added to `scripts/` of a full copy: 1 | copy `src/` and `scripts/` to an empty folder and run `scripts/list_stretches.py --specimen 1 --swc t.swc --out-dir out` there |
| F5 | NOTE | none | `scripts/build_table.py:149`, `scripts/projection_check.py:203`, `scripts/list_stretches.py:62` | The key `codes` is also in three records that D4's list does not name: `bias_table_<hash>.json`, `projections_<S>.json`, `stretches_<S>.json`. The sentence that opens the list ("Every JSON record of a run that is an object") covers them, but then these objects lack the key: `alignment_<S>.json`, `cell.json`, `registration_<S>.json`, `near_search_<S>.json`, `far_search_<S>.json`, `cell_outliers.json`, and the `pilot_summary_<S>.json` of a survey | the JSON files all runs wrote | the files of a survey run |
| F6 | NOTE | `specs/roadmap/` | `specs/roadmap/diameter-pipeline.yaml` and every file with a marker | `roadmap.py status` compares commits, and the markers touch every block's files: 39 stages go from done or tested back to pushed ("no tester report covers commit bc233b5"). The rendered page `diameter-pipeline.md` does not show I64 yet | `roadmap.py status` at both commits: 38 done, 1 tested, 30 pushed before; 70 pushed after | `python3 specs/roadmap/roadmap.py status --yaml specs/roadmap/diameter-pipeline.yaml` |

F1 is rated MAJOR because a folder that does not exist yet is an ordinary case and the declaration names exit codes. The
results written there are the ones the old version writes when the folder exists.

## Not compared, and why

- Allen's server and the cluster (SPEC section 7) cannot be reached here. The stand-in server took the place of the first. The
  job scripts were compared as parsed commands and by the old tests with their stubs; none was submitted.
- Old suites not run against the new code, because they would take hours here. Smoke: `robustness_registration`,
  `calibration_scene`, `line_fast`, `line_render`, `line_sgt`, `node_pipeline`, `pilot_run`, `sgt_fit`. Specification tests:
  all but `block01_config_cleaning`, `block08_swc_io_edit`, `block11_colab_bootstrap`, `block36_calibrate_sigma`,
  `block36_calibrate_sigma_am20`, `block36_calibrate_sigma_am21`, `block40_clearness`, `block52_step2_io`. Most of them test
  modules of `src/` whose syntax tree is the old one. The others call scripts that the side-by-side runs cover; I searched
  those tests for exact lists of files or keys, which the new file or key would break, and found none.
- The notebooks, `configs/` and the dated scripts in `checks/` are unchanged by the commit and were not run. I read the
  notebooks for the output folders they use and the printed text they take.
- Whether the register's statements describe the code, and whether `codes.py` meets Block 64, is the tester's task. The
  findings document of D8 was skimmed, not checked.

## Weaknesses of the declaration

- It contradicts itself. Exit codes and printed lines "must not change", while D3 and D4 add calls that can end a program, make a
  folder and add a line to a printed record (F1, F2).
- It does not say when the record is written, nor that writing it makes the folder (F1, F3).
- D4 names kinds of records, not files, so the list cannot be checked against the code without interpretation (F5).
- U7 exempts the functions "that (3) and (4) name", but they name none. I took the list from the diff (56 functions) and checked
  instead that nothing but the declared calls and keys was put into them.
- It does not mention what the entry points now need, the start-up time, or the effect on the roadmap (F4, F6).

## Settlement (the orchestrator, 2027-01-02)

| ID | Outcome | What was done |
|---|---|---|
| F1 | reverted | `codes.beside()` makes no folder: without one it returns the digest alone, and the script stops at its own output as before. Check `test_no_trace` |
| F2 | declared | Change scope of Block 64: one line more in the printed record of these four scripts |
| F3 | reverted | `codes.begin()` stands after the checks: in `survey_cells.py` and `plane_differences.py` inside `run`, where the folder is made; in `registration_survey.py` and `camera_calibration.py` after the arguments are read; in `run_cell.py` after the measurement. Check `test_no_trace` (two of the five run) |
| F4 | declared | Change scope: the whole repository is needed, each start takes about 3 s more |
| F5 | declared | the entry names the files that hold the key, and says what covers the others |
| F6 | declared | the stages return to done or tested with the next tester report |

One old test that the auditor had not run, `test_smoke_sgt_fit.py`, fails on this machine (`test_reference`: the
diameter of one stored draw differs by 1.3e-6 um, the tolerance is 1e-6). It fails in the same digits at `3279490`, so it is not
this change; numpy 2.5.3 and scipy 1.18.1 here are newer than the versions the stored draws were made with [my reading].
