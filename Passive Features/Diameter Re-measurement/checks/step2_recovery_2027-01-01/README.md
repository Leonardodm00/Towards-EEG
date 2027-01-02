# Does step 2 give back a known kernel? (2027-01-01)

| Date | Change |
|---|---|
| 2027-01-02 | Created. The study on rendered twins is not finished: it is to be made on the form of the near fit that the user's answer to SPEC's OPEN point gives. |

| script | what it does | state |
|---|---|---|
| `recovery.py near` / `far` | simulated sets on real nodes' settings (rendered twins, the noisy 8-bit JPEG camera, the real scan), fitted by Block 58's stages and compared with the truth | 6 near sets of 6 twins ran on the code of 2027-01-02, their twins sharing one draw of noise: true knots 0.140, 0.350, 0.600 um, mean error +0.005, +0.003, +0.006 um. The shared draw is an error common to the 6 sets, so this shows no bias; now every set draws the twins' noise anew. To run again |
| `one_kernel.py` | how far the near stage's tangent past 0.84 um (D-265) moves the kernel when the true one turns there to its slope; widths by a formula, 112 near and 50 far twins, no noise | done: with slope 0.79 the knots move by +0.009, -0.007, +0.015 um and the slope by -0.006 um per um; with 0.60 by +0.005, -0.003, +0.008 and -0.003; with 1.00 by +0.013, -0.010, +0.023 and -0.009; without the turn by 0 |

All numbers [run, 2027-01-02, this machine]. The commands are in the scripts' docstrings.
