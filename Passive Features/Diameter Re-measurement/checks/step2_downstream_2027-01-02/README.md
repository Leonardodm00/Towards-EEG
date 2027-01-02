# A blur in focus of its own for every node: what does a node of unknown diameter get?

| Date | Change |
|---|---|
| 2027-01-02 (13:40) | Created. The user, 12:52: "let's say we choose an in focus blur that is node-specific and thus fitted for each node. this works because we know the diameter of that node. But think about the downstream task where the actual diameter must be inferred." |

Standalone check, not pipeline code. Nothing in the pipeline was changed. Tags: [data inspected] the saved scans of 15 cells (926 candidate nodes with seven whole planes; 71 of them in the user's working sheet, D-295, which is not the final list);
[run] computed here. "Near": Allen's diameter up to 0.6 um; "far": 0.6 to 0.8 um.

## Answer

The user is right: the blur of a calibration node is read with its diameter known, so the value itself is of no use to a node whose diameter is unknown. What step 2 hands on is the growth of the blur with defocus. The blur in focus has to come from
the node's own images, and whether it can depends on the size:

- **From about 1 um on** the images give blur and diameter together: fit the blur at every node in the re-measurement too.
- **Thinner dendrites**: they do not. No rule learned on other nodes predicts a node's blur well enough; the light the dendrite removes, with the absorption of the cell's other thin nodes, does better. The scale of these diameters stays Allen's.

![The known diameters hidden](hidden_diameter.png)

## 1. Two numbers, three unknowns

In focus, the width $w$ (SD of the Gaussian fitted to the core) of a dendrite of diameter $d \le$ 0.6 um under a blur in focus $\sigma_0$ is $w^2 = 0.096\,d^2 + \sigma_0^2 + 0.0017$ um$^2$, to 0.003 um RMS and 0.012 um at most over $d$ 0.3 to 0.6 um, $\sigma_0$ 0.10 to 0.30 um
and absorption 0.5 to 2.5 /um [run, `fast_tube.py`'s model and `calibration.dip_statistics`]. The light removed $a$ (um; the area of the dark profile over the background) depends on $d$ and the absorption $\mu$ alone. A calibration node has $d$ known: $w$ gives $\sigma_0$, $a$ gives $\mu$.
A new node has $w$ and $a$ for the three of them.

Node 19937 of cell 571624532 (Allen 0.533 um), the same seven planes fitted at blurs of 0.12 to 0.24 um: diameters from 0.81 down to 0.50 um, misfit within 5 % of its least value (3.30 grey levels), light removed 0.299 to 0.307 um [data inspected; run].

## 2. Rules learned on other nodes (`output_rules.txt`)

The re-measurement (Block 30's fit: $d$, $\mu$, lateral position, depth; planes $k^* \pm 3$) on the sheet's 53 near nodes with the known diameters hidden. A blur rule is learned on the nodes of the other cells; "of the cell" on the cell's other nodes (at least 3).

| what is supplied | nodes | inferred over Allen's: median, middle 68 % | within 20 % | the same on all near candidates with a clear focus (277; 259 for the rules of the cell) |
|---|---|---|---|---|
| blur 0.080 um (today, D-172) | 53 | 1.72, 1.34 to 2.06 | 13 % | 10 % |
| one blur for all | 53 | 1.02, 0.38 to 1.70 | 19 % | 11 % |
| blur from the depth | 53 | 1.08, 0.36 to 1.68 | 21 % | 10 % |
| blur from the depth and the cell | 31 | 0.90, 0.36 to 1.68 | 13 % | 17 % |
| absorption of the cell, blur free | 31 | 1.01, 0.83 to 1.14 | 84 % | 53 % |
| no image: the other cells' median diameter | 53 | 1.05, 0.90 to 1.11 | 100 % | 99 % |

Why the blur rules fail: at 0.5 um a blur taken 0.03 um too small or too large moves the diameter by +24 or -44 % (`output_sizes.txt`), and the nodes' own blurs scatter by about 0.06 um about the line in depth. An absorption 20 % too low or 25 % too high moves it by +10 or -9 %.

Limits. 30 of the 31 nodes of the absorption rule are of two cells (548408551: 79 % within 20 %, 529878215: 100 %). The last row: the near nodes are all 0.44 to 0.58 um thick, so their median does as well, and this test cannot show that the light tells a thinner dendrite from a thicker one.

## 3. From which size on the images are enough (`output_separate.txt`, `output_separate_faint.txt`)

Simulated dendrites with the blurs of the real near nodes and the residuals of their fits as noise (204 a size), blur and diameter fitted together; share of nodes within 20 % of the true diameter:

| true diameter (um) | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 | 1.2 | 1.6 | 2.0 |
|---|---|---|---|---|---|---|---|---|
| absorption 0.8 /um | 20 % | 37 % | 49 % | 77 % | 92 % | 98 % | 100 % | 100 % |
| absorption 0.3 /um | 15 % | 32 % | 38 % | 56 % | 76 % | 93 % | 99 % | 100 % |

Below 0.8 um the diameter also comes out too large on average (1.45, 1.18, 1.08 times at 0.4, 0.5, 0.6 um, absorption 0.8 /um). Not checked on real dendrites of 1 um and more: the screening's nodes stop at 0.8 um.

## 4. One absorption a cell? Only among dendrites of like size

At Allen's diameters the far nodes absorb 0.56 to 1.16 times (10 cells, median 0.71) as much per um as the near nodes of their cell. The one thick dendrite fitted so far (node 7 of 529878215, D-201's fit: 2.87 um, blur 0.258 +- 0.022 um, misfit 4.3 per degree of
freedom) has 0.18 /um; the near nodes of that cell 1.26 /um at Allen's diameters (33 nodes, middle 68 % 0.72 to 2.02). So the absorption of thick dendrites cannot be given to thin ones.

## 5. One blur shared by many nodes, no known diameter (`output_rules.txt`, `output_recover.txt`)

The published way out of the same coupling (Barentine et al. 2018, Biophys J 115:951, doi 10.1016/j.bpj.2018.07.028, full text read: one blur for all the tubules, a diameter for each). On the sheet's near nodes the blur of least misfit is 0.20 um (bootstrap 0.18 to 0.22),
the diameters there 1.33 times Allen's (median). Simulated copies with Allen's diameters true give 0.177 +- 0.008 um and 1.37 +- 0.10 times; copies with diameters 1.3 times Allen's true give 0.210 +- 0.011 um and 1.37 +- 0.09 times Allen's (1.05 +- 0.07 times the true ones).
Both look like the scans: **these images do not tell whether the thin dendrites are as thick as Allen says or 1.3 times thicker.** The scale of the thin diameters is Allen's by decision (D-261.5), before and after the re-measurement.

## 6. Put to the user (2027-01-02), nothing applied

1. Step 2: a blur in focus for every calibration node, as proposed on 2027-01-02; only the growth with defocus goes on to the re-measurement.
2. The re-measurement, dendrites from about 1 um on: the blur in focus fitted at every node too (today held at 0.080 um: D-172, D-221).
3. Thinner dendrites keep Allen's diameter (recommended: the absorption rule gives Allen's scale back anyway, and its gain on single nodes is not shown), and the passive fits are also run with them 1.3 times thicker. The alternative: the absorption tied to
   that of the cell's thin calibration nodes (today free at every node: D-023), the blur free.
4. The user's list: also some clean dendrites of 1 um and more, to check section 3 on real images.

Idea, not tested: the cell's thin axon branches as a ruler for the blur in focus. By the formula of section 1 a branch of 0.2 to 0.4 um adds 0.004 to 0.015 um$^2$ to a squared width of about 0.06, so its width gives the blur to about 0.015 um without a known diameter;
whether that blur holds at a dendrite's node of like depth is open.

## Run

```
python3 fast_tube.py                                                                    # the fast model against line_fast.line_profiles
python3 hidden_diameter.py curves SURVEY ../../configs/step2_chosen_nodes_2027-01-01.csv CURVES.json      # 15 min on 2 CPUs
python3 hidden_diameter.py rules CURVES.json
python3 hidden_diameter.py sizes
python3 hidden_diameter.py separate SURVEY ../../configs/step2_chosen_nodes_2027-01-01.csv CURVES.json 0.8
python3 hidden_diameter.py recover SURVEY ../../configs/step2_chosen_nodes_2027-01-01.csv CURVES.json - 6 1.0
python3 figure.py CURVES.json OUT.png
```

Assumptions: the growth of the blur's variance with defocus is the one read off the planes of the near candidates (0.0195, 0.0854, 0.1970 um$^2$ at 0.28, 0.56, 0.84 um), the same for all; straight tubes; a Gaussian blur; residual weights with one length, 0.6 um, for all nodes (the
pipeline's for a 0.5 um node), so that no diameter is used.
