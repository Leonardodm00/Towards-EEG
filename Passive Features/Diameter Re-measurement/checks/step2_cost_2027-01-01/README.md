# What one evaluation of step 2 costs on a real cell, and two ways to cut it (2027-01-01)

Made to answer the user's question whether the kernel calibration can run in Colab. Code under test: Blocks 52 to 55 at
`6cea9f8`. Data: `scans_571624532.json`, the Colab screening run's scans of cell 571624532 (on the user's Drive, not in
the repository), and two nodes the user chose in it: near 19937, far 22622. One CPU per twin, two twins at a time, the
step-2 chat's sandbox (2 CPUs, numpy 2.5.3, scipy 1.18.1). What follows from it: section 7.5 of
`docs/TEEG_kernel_calibration_step2_implementation_handoff_2026-11-24.md`.

| script | what it does | output |
|---|---|---|
| `time_one.py` | seconds of one render against the number of planes, the configured +-25 um patch | `output_time_one.txt` |
| `patch_size.py` | seconds of the absorbed light and of the rest, and the core widths, by patch size | `output_patch_size.txt` |
| `near_small_patch.py` | +-8 against +-25 um for the near twin: pixels, absorbed light under two tables and two depths, core widths | `output_near_small_patch.txt` |
| `far_small_patch.py` | +-14 against +-25 um for the far twin, three planes: pixels and the measuring line | `output_far_small_patch.txt` |
| `estimate.py` | CPU-hours and Colab units for the 219 nodes chosen by 2026-12-15 | `output_estimate.txt` |

Run from the package root, for example
`python3 checks/step2_cost_2027-01-01/patch_size.py "$PWD" <scans json> 571624532 19937 8,12,25`; the others take the same
first four arguments, then the planes (`time_one.py`: `1,7`) or the two half-sizes (`near_small_patch.py`: `8 25`;
`far_small_patch.py`: `14 25`).

Not covered: the far scan itself on the small patch (only the intensities along its line), the twins' noise on the small
patch, more than one twin per set, Colab's own CPUs.
