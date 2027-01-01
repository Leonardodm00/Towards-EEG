# A twin prepared once, then rendered cheaply at every trial (2027-01-01)

A trial of step 2 changes only the blur: the table, the slope, or the twin's axis depth. What costs the time in Block
54's render does not depend on them: each slab's absorbed light, and its Fourier transform. `fast_twin.py` computes both
once per twin; a trial multiplies the kept transforms by the blurs' Gaussians (only at the frequencies where these exceed
1e-8), sums the slabs and transforms back to the pixels, averaged over each pixel as `render.pixel_integrate` does. The
model is unchanged: the hybrid absorption, one Gaussian per slab and plane, the full image. A prototype for wave 2, not
pipeline code.

Code under test: `91fd942`. Data: `scans_571624532.json` (the Colab screening run; on the user's Drive, not in the
repository). One CPU per run, two runs at a time, the step-2 chat's sandbox (2 CPUs, numpy 2.5.3, scipy 1.18.1).

| script | what it does | output |
|---|---|---|
| `compare.py` | prepared against `step2_render.render_twin` on the same patch: seconds, transmittance, core widths, at the start table and at another table and depth | `output_compare.txt` |
| `where_the_time_goes.py` | one near trial of the present renderer split into the absorbed light, its transforms and the rest; the prepared trial with and without the cut by each blur | `output_where_the_time_goes.txt` |
| `recovery.py` | four near twins with a known table and depths, noisy camera, real scan, Block 56's solver: the evaluations it needs and the table it returns | `output_recovery.txt` |
| `estimate.py` | CPU-hours and Colab units for the 219 nodes chosen by 2026-12-15 | `output_estimate.txt` |

Results. A trial takes 0.3 to 0.9 s for a near twin (62 to 81 s now, on the same patch) and 2.8 to 4.7 s for a far one
(325 to 353 s now); the transmittance agrees to 8.8e-8 and the core widths to all printed digits, on three twins.
Preparing takes 46 to 67 s (near, +-8 um) and 258 s (far, +-14 um), and keeps 250 to 350 MB and 940 MB per twin. The
recovery took 38 evaluations and returned 0.1462, 0.3540, 0.6083 um for 0.140, 0.350, 0.600, with cluster SEs of 0.0032,
0.0046, 0.0048 from only four nodes.

Where the time of one near trial goes (19937, the present renderer, 68.6 s): 50.3 s the absorbed light and 6.3 s its
transforms, which no trial changes; 0.4 s the inverse transforms; 11.7 s weighing every frequency by every blur, which the
cut at 1e-8 brings, inverse included, to 0.42 s. So of the 18.4 s of blurring that the estimate of
`checks/step2_cost_2027-01-01/` still repeats at every trial, the kept transforms save about 6 s and the cut about 11 s.

Run from the package root:
`python3 checks/step2_prepared_twin_2027-01-01/compare.py "$PWD" <scans json> 571624532 19937 8` (the patch's half-size
last; 14 for the far node 22622), `.../recovery.py "$PWD" <scans json> 571624532 4 8` (4 twins).

Left for wave 2: the memory of 114 near twins (28 to 39 GB as kept here; less with a cut at 0.08 um, or on the local
disk); the slope's fit can also keep the part of the image within 0.84 um of focus; the knots came back 0.9 to 1.9 SE
high, from one dataset, so whether they are biased needs more datasets; more than one far twin.
