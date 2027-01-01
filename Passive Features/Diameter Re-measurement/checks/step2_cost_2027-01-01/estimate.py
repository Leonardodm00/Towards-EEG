"""CPU-hours of step 2 on the 219 nodes chosen by 2026-12-15, from the seconds measured by patch_size.py and time_one.py
on two twins (one CPU each). The iteration counts are assumptions, stated below. Standalone check, not pipeline code."""
N_NEAR, N_FAR, VALIDATION = 152, 67, 0.25
# seconds: (absorbed light, blurring and measuring) per evaluation of one twin
AS_BUILT = dict(near=(131.5, 336.8 * 389.1 / 468.3), far=(243.0, 33 * 17.4), once=False)   # +-25 um; the far line from 1 and 7 planes
SAVINGS = dict(near=(33.9, 20.1 + 4 * 0.57), far=(193.0, 175.4 + 4 * 1.15), once=True)     # +-8 and +-14 um, 4 noise replicates
KNOT_ITERATIONS, ONE_UNKNOWN = (9, 22), (10, 20)        # the toy's 36 to 90 evaluations at 4 per iteration; a guess
MACHINES = (("standard CPU", 1, 0.08), ("High-RAM CPU", 4, 0.26), ("TPU v6e-1 host", 23.2, 4.08), ("the same, dearer", 23.2, 6.09))

va = lambda n: int(VALIDATION * n + 0.5)
def hours(c, iters, one):
    fit = lambda n, t, m: n * ((t[0] + m * t[1]) if c["once"] else m * (t[0] + t[1])) / 3600.0
    tr_n, tr_f = N_NEAR - va(N_NEAR), N_FAR - va(N_FAR)
    parts = [("near fit", fit(tr_n, c["near"], 5 * iters)), ("repeat, sigma_r(0) free", fit(tr_n, c["near"], 6 * iters)),
             ("far depths", fit(tr_f, c["near"], one)), ("slope", fit(tr_f, c["far"], one)),
             ("validation", 2 * fit(va(N_NEAR), c["near"], one) + fit(va(N_FAR), c["near"], one) + fit(va(N_FAR), c["far"], 1))]
    return sum(h for _, h in parts), ", ".join("%s %.0f" % (k, h) for k, h in parts)

for name, c in (("as built", AS_BUILT), ("absorbed light once per twin, smaller patches", SAVINGS)):
    tot = [hours(c, i, o) for i, o in zip(KNOT_ITERATIONS, ONE_UNKNOWN)]
    print("%s: %.0f to %.0f CPU-hours\n   low: %s\n   high: %s" % (name, tot[0][0], tot[1][0], tot[0][1], tot[1][1]))
for name, cores, rate in MACHINES:                       # the SAVINGS row, on each machine's physical cores
    print("%-17s %5.1f to %5.1f h, %4.1f to %4.1f compute units" % (name, tot[0][0] / cores, tot[1][0] / cores, tot[0][0] / cores * rate, tot[1][0] / cores * rate))
