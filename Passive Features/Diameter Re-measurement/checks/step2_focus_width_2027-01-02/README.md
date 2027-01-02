# Is one width in focus enough for the chosen nodes? (2027-01-02)

| Date | Change |
|---|---|
| 2027-01-02 (12:41) | Section 0b: is the sharpest plane really the sharpest? [the user's question]. It is to within one plane for the sheet's nodes; for about a fifth of all near candidates it is not, and these raise section 0's median [corrected there]. |
| 2027-01-02 (12:25) | **Correction [user, D-295]: the user has not chosen the calibration nodes yet.** "Chosen nodes" in this file means the nodes of the user's working sheet of 2026-12-15. Section 0 added: the finding does not depend on that list; and the mechanism, with its figure (`mechanism.py`). |
| 2027-01-02 | Created: the evidence for the question put to the user on step 2 (SPEC, "Step 2, wave 2", the OPEN point). |

**Question.** Step 2 gives every twin Allen's diameter (D-261.5) and one blur in focus for all nodes, $\sigma_{\rm r}(0)$ = 0.080 um, held or
fitted (D-274.3). Do the chosen nodes allow that?

**Answer.** No. In focus the real nodes are wider than their twins, by an amount that differs from node to node and grows with the node's depth
in the stack; the fit takes this up by moving the twins out of focus, and its knots then describe no blur. A width in focus of each node's own
removes the error.

Commands (from `Passive Features/Diameter Re-measurement/`; SURVEY: the survey's folder with `<id>/calibration/scans_<id>.json`):

```
python3 checks/step2_focus_width_2027-01-02/focus_width.py depth SURVEY configs/step2_chosen_nodes_2027-01-01.csv OUT.csv
python3 checks/step2_focus_width_2027-01-02/focus_width.py simulated
python3 checks/step2_focus_width_2027-01-02/focus_width.py fits SURVEY configs/step2_chosen_nodes_2027-01-01.csv OUT.json --nodes 16
python3 checks/step2_focus_width_2027-01-02/mechanism.py SURVEY configs/step2_chosen_nodes_2027-01-01.csv OUT.json
python3 checks/step2_focus_width_2027-01-02/sharpest_plane.py SURVEY configs/step2_chosen_nodes_2027-01-01.csv
```

![One blur in focus does not fit the chosen nodes](one_blur_in_focus.png)

(a) 71 chosen nodes of 15 cells: the blur in focus that makes Allen's diameter give the node's width; line: robust (Theil-Sen) trend of the squared excess. (b) 12 simulated sets
of 114 near nodes with a known kernel, their blur in focus and the scatter of their planes as in the real nodes; marks: mean, bars: SD over the sets (`figure.py DEPTH.csv`).

## 0. It does not depend on which nodes are chosen; and how the fit goes wrong [data inspected; run; `output_mechanism.txt`]

| near candidates with a scan, 15 cells | nodes | width in focus, and 0.28 um away (medians, um) | blur in focus that makes Allen's diameter right: 5, 50, 95 % (um) | above 0.080 um | with depth, Spearman |
|---|---|---|---|---|---|
| all | 730 | 0.332, 0.376 | 0.087, 0.294, 0.982 | 95 % | 0.57 |
| those of the sheet | 54 | 0.283, 0.311 | 0.102, 0.225, 0.338 | 96 % | 0.44 |
| the others | 676 | 0.344, 0.387 | 0.088, 0.306, 0.989 | 95 % | 0.57 |

![Why the fit fails](why_the_fit_fails.png)

(a) One node and its twin (Allen's diameter, 0.080 um in focus, the starting kernel). (b) The 16 nodes of section 3: squares, the kernel the fit returns; dots, 0.080 um in focus plus the median growth of the squared
width from the sharpest plane outwards (0.139, 0.259, 0.396 um). The 16 nodes need a blur of 0.230 um in focus (median). The fit may not give it there, so it moves the twins' axes away from the plane, by 0.122 um (median), and bends the kernel up
so that it reaches 0.230 um already 0.115 um from focus. Read off the planes, the kernel reaches it at 0.497 um.

Step 1 has no such problem: its growth fit gives every node a squared width in focus of its own, $c_i$ (SPEC, Block 10, "Growth fit").

## 0b. Is the sharpest plane really the sharpest? [data inspected; `output_sharpest_plane.txt`]

$k^*$ is the plane with the steepest edges of the profile, among the 3 planes each side of the traced depth (`focus_rule` = gradient_energy). Two other signs of focus, over the scanned planes:

| nodes | narrowest profile: at $k^*$, within one plane | deepest dip: at $k^*$, within one plane | blur needed in focus: in $k^*$, in the narrowest plane instead (medians, um) |
|---|---|---|---|
| near, the sheet's 54 | 74 %, 100 % | 81 %, 98 % | 0.225, 0.225 |
| near, all 692 candidates with $k^*$ and both neighbours measured | 53 %, 86 % | 62 %, 89 % | 0.291, 0.280 |
| far, the sheet's 18 (16 planes each side) | - | 72 %, 100 % | - |
| far, all 214 candidates | - | 64 %, 99 % | - |

Where the three signs agree (289 near candidates) the blur needed is 0.239 um in the median, above 0.080 um in 92 %; in the 128 near candidates (18 %) where the narrowest or the deepest plane is two or more planes from $k^*$ it is 0.570 um. So section 0's
median of 0.294 um is raised by nodes whose $k^*$ is not in focus [corrected 2027-01-02]; the finding itself stands. In the sheet one near node is two planes off: 8154 of cell 526714733 (its deepest dip).

The planes are 0.28 um apart, so the focus can lie between two of them. Read from a parabola through the squared width in the narrowest plane and its two neighbours, it is 0.11 um from $k^*$ in the median for the sheet's 54 near nodes (95 % within 0.26 um), and the
blur needed there is 0.221 um (above 0.080 um in 94 %); for 637 of all near candidates 0.12 um (0.50 um), and 0.266 um (93 %). Node 19937 of cell 571624532: the focus is 0.13 um from $k^*$ towards the plane before it, the width there 0.276 um against its twin's
0.193 um in focus.

## 1. The real widths in focus [data inspected: 15 of the 24 chosen cells, those whose scans file could be read here; `output_depth.txt`]

A width is the SD of the Gaussian fitted to the core of the dark profile across the dendrite. The twin's width in focus is 0.362 times its
diameter at 0.080 um [median of the 16 rendered twins of section 3].

| nodes | real width, its twin's (medians, um) | ratio | blur in focus that would make Allen's diameter right: 5, 50, 95 % (um) |
|---|---|---|---|
| near, 54 in 13 cells | 0.282, 0.175 | 1.55 | 0.103, 0.225, 0.338 |
| far, 17 in 8 cells | 0.352, 0.240 | 1.48 | 0.094, 0.278, 0.392 |

- The excess (real squared width minus the twin's) grows with the node's depth in its stack: Spearman 0.46 over the 54 near nodes; inside the cells
  (ranks, each cell's mean taken out) r = 0.54, permutation p = 0.0005, 44 nodes of 6 cells; near and far together r = 0.55, 65 nodes of 10 cells.
  As a line: a blur in focus of 0.191, 0.244 and 0.287 um at 20, 40 and 60 um of depth. The depth is counted from the stack's first plane; which
  face of the slice that is was not looked up.
- The squared width grows with the squared diameter as a twin's does (slope 0.148 [0.034, 0.249] against 0.131) and keeps an intercept of 0.041 um2. So
  the data are those of Allen's diameters with a wider blur in focus; a wrong diameter of each node is not excluded [reasoning].

## 2. What one width for all does to the fit [run: simulated nodes, a formula in place of the rendering; `output_simulated.txt`]

True knots 0.1536, 0.3924, 0.5620 um; mean error over 12 sets of 114 nodes (um):

| simulated nodes | as agreed | $\sigma_{\rm r}(0)$ fitted, one for all | a width of each node's own |
|---|---|---|---|
| all at 0.080 um in focus | 0.000, 0.000, 0.000 | 0.001, 0.000, 0.000 | 0.001, 0.000, 0.000 |
| differing in focus as the real ones | +0.168, -0.023, -0.032 | +0.147, -0.007, -0.021 | 0.000, -0.001, 0.000 |
| the same, and the planes scattered as the real ones | +0.172, -0.008, -0.053 | +0.174, -0.010, -0.055 | see below |

With the planes' scatter (0.03 um2 on a squared width, against a camera noise of 0.001 in focus) the weights matter too: a width of each node's own with the
agreed weights, 1 / camera noise variance, gives -0.072, +0.007, -0.005 (the first knot at its lower bound in every set); with equal weights -0.007,
-0.004, -0.001; with weights that count the noise and the scatter -0.012, -0.003, -0.001 (spread of one set about 0.026, 0.006, 0.003).

## 3. The same on rendered twins of 16 chosen nodes in 13 cells [run; `output_fits.txt`]

| fit | blur in focus (um) | knots at 0.28, 0.56, 0.84 um (um), SE by twin | misfit: RMS residual width in focus, and over all planes (um) | cost |
|---|---|---|---|---|
| as agreed | 0.080 | 0.407 +- 0.041, 0.386 +- 0.029, 0.465 +- 0.016 | 0.034, 0.098 | 17477 |
| $\sigma_{\rm r}(0)$ fitted, one for all | 0.141 | 0.371 +- 0.034, 0.395 +- 0.022, 0.505 +- 0.038 | 0.043, 0.098 | 17816 |
| each node's own, the agreed weights | own; median 0.209 | 0.217 +- 0.019, 0.244 +- 0.018, 0.453 +- 0.025 | 0.005, 0.059 | 865 |
| each node's own, equal weights | own; median 0.221 | 0.253 +- 0.018, 0.217 +- 0.019, 0.425 +- 0.013 | 0.052, 0.045 | (other weights) |

- As agreed the blur jumps to 0.41 um at 0.28 um from focus and hardly grows to 0.84 um: the fit has moved the twins' axes by 0.17 um (RMS) out of the plane of focus to make
  them wide enough there. Fitting one $\sigma_{\rm r}(0)$ for all does not lower the cost (it stopped in a slightly worse solution).
- With a width in focus of each node's own the cost is 20 times lower with the same weights. What is left is still far above the camera's noise: the planes' own
  scatter, about 0.045 um of width at every distance (the equal weights' line).
- 16 nodes: the knots show the size of the effect, they are not the calibration.

## 4. The remedy proposed (not applied; the user decides)

1. Every twin has two unknowns of its own in place of one: its axis depth $z_i$ and its blur in focus $\sigma_{0,i}$ (um). Its table is
   $\sigma_i(\delta)^2 = \sigma_{\rm r}(\delta)^2 - \sigma_{\rm r}(0)^2 + \sigma_{0,i}^2$ (D-165.4's rule): the common table holds the growth with defocus and stays anchored at
   $\sigma_{\rm r}(0)$ = 0.080 um (D-172, D-221). Allen's diameters stay the true ones (D-261.5). It costs no new rendering: a prepared twin takes any table.
2. The planes' weights count the scatter of the real planes as well as the camera's noise.
3. The near fit with one $\sigma_{\rm r}(0)$ fitted for all (D-274.3) goes: the widths $\sigma_{0,i}$ take its place, and their list against depth is a result of its own, the
   blur in focus that D-165 left open.

Blocks concerned: 58 (the two fits, the depths, the joint covariance, the validation), 59 and 60 (the widths $\sigma_{0,i}$ and their figure), 65. The other way, a diameter of
each node's own held near Allen's (I-006), needs every twin rendered at several diameters and sets D-261.5 aside.

## 5. Not checked

- The nine cells whose scans file is above 10 MB could not be read here: 97 of the 152 near nodes and 49 of the 67 far ones are not in these numbers.
- Whether the growth with defocus also changes with depth. Whether the far planes scatter in the same way.
- The cause of the blur's growth with depth (the optics through the slice is the plain candidate [reasoning]).
