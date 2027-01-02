"""How a twin's own width in focus is carried beyond the table's last knot: two forms compared (check for the plan of D-296).

Form A: the table re-anchored at the knots (kernel.with_in_focus_width, D-165.4), a linear continuation keeping its slope.
Form B: the same variance, sigma_0i^2 - sigma_r(0)^2, added to the common table's at every defocus.
The two agree up to the last knot (the spline reads the growth of the variance) and differ beyond it.

Run from the package folder:  python3 checks/step2_own_width_2027-01-02/beyond_last_knot.py
Standalone check, not pipeline code. Pure ASCII.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from allen_diameter.analysis import step2_render  # noqa: E402
from allen_diameter.config import DiameterConfig  # noqa: E402
from allen_diameter.model import kernel  # noqa: E402

# ---- settings -------------------------------------------------------------------------------------------------
SIGMA0_UM = 0.080                                  # the common table's width in focus (D-172, D-221)
THETA_UM = (0.217, 0.244, 0.453)                   # knots of the 16 rendered twins with a width of each node's own
                                                   # (checks/step2_focus_width_2027-01-02/output_fits.txt)
SLOPES = (0.30, 0.45)                              # um per um: two slopes for illustration, not fitted values
OWN_UM = (0.122, 0.238, 0.356)                     # 5 %, median, 95 % of the own blurs of the 53 near nodes of the working
                                                   # sheet (checks/step2_downstream_2027-01-02/output_rules.txt)
DELTA_UM = np.array([0.84, 1.12, 1.68, 2.24, 3.36, 4.48])   # the last knot, and the far planes 4, 6, 8, 12, 16


def main():
    cfg = DiameterConfig()
    for gamma in SLOPES:
        common = step2_render.trial_renderer(cfg.renderer, SIGMA0_UM, THETA_UM, gamma, cfg.step2, "far")
        sc = kernel.sigma_r(DELTA_UM, common)
        print("slope %.2f um/um; common table sigma_r at %s um: %s um" % (gamma, DELTA_UM.tolist(), np.round(sc, 4).tolist()))
        for own in OWN_UM:
            a = kernel.sigma_r(DELTA_UM, kernel.with_in_focus_width(common, own))
            b = np.sqrt(sc ** 2 + own ** 2 - SIGMA0_UM ** 2)
            assert abs(a[0] - b[0]) < 1e-12, "the two forms must agree at the last knot"
            print("  own width %.3f um: A - B = %s um; %s %% of B" % (
                own, np.round(a - b, 4).tolist(), np.round(100.0 * (a - b) / b, 1).tolist()))


if __name__ == "__main__":
    main()
