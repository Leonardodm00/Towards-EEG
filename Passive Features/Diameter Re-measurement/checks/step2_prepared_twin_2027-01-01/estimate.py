"""CPU-hours of step 2 on the 219 nodes chosen by 2026-12-15 with prepared twins, from the measured seconds (low, high).
Standalone check."""
NEAR, NEAR_VAL, FAR, FAR_VAL = 114, 38, 50, 17                     # training and validation twins
PREP_NEAR, PREP_FAR = (46.0, 66.5), (257.7, 257.7)                 # s per twin, once (compare.py, recovery.py)
EVAL_NEAR, EVAL_FAR = (0.76, 1.5), (2.76 + 4 * 0.60, 4.71 + 4 * 1.37)  # s per twin and evaluation, 4 noise replicates
KNOTS, KNOTS_SIGMA0, ONE = (38, 110), (46, 132), (10, 20)          # evaluations: 38 measured by recovery.py, the toy's 110; one unknown: a guess
MACHINES = (("standard CPU", 1, 0.08), ("High-RAM CPU", 4, 0.26))  # physical cores, compute units an hour
tot = []
for i in (0, 1):
    parts = {"preparing": (NEAR + NEAR_VAL) * PREP_NEAR[i] + (FAR + FAR_VAL) * (PREP_FAR[i] + PREP_NEAR[i]),
             "near fit": NEAR * KNOTS[i] * EVAL_NEAR[i], "repeat, sigma_r(0) free": NEAR * KNOTS_SIGMA0[i] * EVAL_NEAR[i],
             "far depths": FAR * ONE[i] * EVAL_NEAR[i], "slope": FAR * ONE[i] * EVAL_FAR[i],
             "validation": (2 * NEAR_VAL + FAR_VAL) * ONE[i] * EVAL_NEAR[i] + FAR_VAL * EVAL_FAR[i]}
    tot.append(sum(parts.values()) / 3600.0)
    print("%s: %.1f CPU-hours (%s)" % (("low", "high")[i], tot[i], ", ".join("%s %.1f" % (k, v / 3600.0) for k, v in parts.items())))
for name, cores, rate in MACHINES:
    print("%-13s %4.1f to %4.1f h, %3.1f to %3.1f compute units" % (name, tot[0] / cores, tot[1] / cores, tot[0] / cores * rate, tot[1] / cores * rate))
