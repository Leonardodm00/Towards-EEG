# A blur in focus of its own for every node: what does a node of unknown diameter get?

| Date | Change |
|---|---|
| 2027-01-02 (13:40) | Created. The user, 12:52: "let's say we choose an in focus blur that is node-specific and thus fitted for each node. this works because we know the diameter of that node. But think about the downstream task where the actual diameter must be inferred." |
| 2027-01-02 (14:55) | Section 3b added (the user, 14:41, asked for Allen's diameters by distance from the soma): by Allen's diameters almost all of an L2/3 cell's dendrite is thinner than 1 um, so point 3 of section 6 would leave it nearly untouched. Points 3 and 4 of section 6 and the idea after them rewritten. |
| 2027-01-02 (15:05) | Section 3: why the fit changes with the size, and the absorption fitted beside the diameter (the user's question, 14:56); `trade_off.py`. |
| 2027-01-02 (15:15) | Section 3: the most that any reader of one node's planes can do (`trade_off.py tell`); section 7, on a learned model in the loop (the user's question, 15:08). No decision. |
| 2027-01-02 (16:15) | Section 2 and the figure: a sixth rule at the user's request (16:05, a comment on the figure's panel b), the blur from the depth and the true diameter; the panel's range widened to 3.4 (two nodes beyond 3.0 had been cut). `output_rules.txt` regenerated: the earlier lines unchanged, eight added. |
| 2027-01-02 (16:26) | `hidden_diameter.py node`: one node followed through the rules of panel b (the user, 16:23: "What does the panel b show?"); `output_node.txt`. |

Standalone check, not pipeline code. Nothing in the pipeline was changed. Tags: [data inspected] the saved scans of 15 cells (926 candidate nodes with seven whole planes; 71 of them in the user's working sheet, D-295, which is not the final list);
[run] computed here. "Near": Allen's diameter up to 0.6 um; "far": 0.6 to 0.8 um.

## Answer

The user is right: the blur of a calibration node is read with its diameter known, so the value itself is of no use to a node whose diameter is unknown. What step 2 hands on is the growth of the blur with defocus. The blur in focus has to come from
the node's own images, and whether it can depends on the size:

- **From about 1 um on** the images give blur and diameter together: fit the blur at every node in the re-measurement too.
- **Thinner dendrites**: they do not. No rule learned on other nodes predicts a node's blur well enough; the light the dendrite removes, with the absorption of the cell's other thin nodes, does better. The scale of these diameters stays Allen's.
  By Allen's diameters these are 92 to 98 % of the dendrite length within 250 um of the soma in four L2/3 cells, 72 and 85 % in two L5 cells (section 3b).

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
| blur from the depth and the TRUE diameter (given to the rule) | 53 | 0.85, 0.35 to 1.65 | 23 % | 11 % |
| absorption of the cell, blur free | 31 | 1.01, 0.83 to 1.14 | 84 % | 53 % |
| no image: the other cells' median diameter | 53 | 1.05, 0.90 to 1.11 | 100 % | 99 % |

The rule with the true diameter [added 2027-01-02, 16:15, at the user's request]: blur squared = a0 + b x depth + c x diameter squared, learned on the other cells' nodes (robust least squares) and evaluated at the node's depth and at its own Allen diameter -- the one that is hidden from
every other rule, so this row is what a blur known by depth and size would be worth, not something a node of unknown diameter can use. It is worth nothing more than the depth alone (23 against 21 % within 20 %; the two rules' ratios correlate 0.96 node by node): the diameter term takes the
left-over spread of the blur squared from 0.029 to 0.025 um$^2$, and these nodes span 0.44 to 0.59 um only. The coefficient c is not fixed by the 53 nodes (-0.15; cells resampled, 5 to 95 %: -0.35 to +0.16); on the 277 near candidates with a clear focus it is -0.16 (-0.24 to -0.04). If Allen's diameters were the true
ones and the blur did not depend on the size, c would be 0; if the image's width in focus did not vary with Allen's diameter, about -0.096 (section 1's formula). So among thin dendrites the images do not get wider where Allen's diameter is larger, which fits sections 3b and 5 (or the blur falls with the size, which these data cannot exclude).

Why the blur rules fail: at 0.5 um a blur taken 0.03 um too small or too large moves the diameter by +24 or -44 % (`output_sizes.txt`), and the nodes' own blurs scatter by about 0.06 um about the line in depth. An absorption 20 % too low or 25 % too high moves it by +10 or -9 %.

Limits. 30 of the 31 nodes of the absorption rule are of two cells (548408551: 79 % within 20 %, 529878215: 100 %). The last row: the near nodes are all 0.44 to 0.58 um thick, so their median does as well, and this test cannot show that the light tells a thinner dendrite from a thicker one.

## 3. From which size on the images are enough (`output_separate.txt`, `output_separate_faint.txt`)

Simulated dendrites with the blurs of the real near nodes and the residuals of their fits as noise (204 a size), blur and diameter fitted together; share of nodes within 20 % of the true diameter:

| true diameter (um) | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 | 1.2 | 1.6 | 2.0 |
|---|---|---|---|---|---|---|---|---|
| absorption 0.8 /um | 20 % | 37 % | 49 % | 77 % | 92 % | 98 % | 100 % | 100 % |
| absorption 0.3 /um | 15 % | 32 % | 38 % | 56 % | 76 % | 93 % | 99 % | 100 % |

Below 0.8 um the diameter also comes out too large on average (1.45, 1.18, 1.08 times at 0.4, 0.5, 0.6 um, absorption 0.8 /um). Not checked on real dendrites of 1 um and more: the screening's nodes stop at 0.8 um.

**Why it depends on the size, and why the absorption comes out worse** (`trade_off.py`, `output_trade_off_shape.txt`, `output_trade_off_both.txt`) [run; the simulation is the one above, same draws]. The fit is the same at every size; what the images hold is not.

- **A thin dendrite gives two numbers for three unknowns.** The light removed, $a(d, \mu) \approx k\,\mu\,d^2$ with $k$ = 1.13 for $\mu d \ll 1$ (section 1's $a$; $k > \pi/4$ because the condenser's oblique rays cross more of the tube), and the width $w(d, \sigma_0)$ of section 1. So a thicker, paler dendrite under a smaller blur gives the same images:
  at 0.5 um and absorption 0.8 /um, 1.3 times the diameter with 0.56 of the absorption and a blur of 0.190 for 0.225 um matches all seven planes to 0.2 grey levels RMS, against 3.4 of noise in the real fits. The dip is a Gaussian to 0.15 grey levels.
- **A thick one gives a third, the shape of the dip.** Its departure from a Gaussian grows from 0.15 to 3.3, 5.9 and 12.5 grey levels at 0.5, 1.0, 1.2 and 1.6 um (absorption 0.8 /um); the same imitation then misses by 4.1, 6.5 and 11.1 RMS.
- **A paler stain shifts this to larger sizes:** the dip, and with it the shape's part, is about half as deep at 0.3 /um (51 against 106 grey levels at 1.0 um), the noise the same.
- **The absorption is what is left once the diameter is known:** the light removed fixes $\mu d^2$, so an error of 10 % in $d$ is one of about 20 to 30 % in $\mu$ (fitted $\mu \sim d^{-2.1}$ to $d^{-3.3}$; steeper than -2 where the dendrite shades itself).

| within 20 % of the truth, at | 0.5 | 0.8 | 1.0 | 1.2 | 1.6 um |
|---|---|---|---|---|---|
| absorption 0.8 /um: diameter | 37 % | 77 % | 92 % | 98 % | 100 % |
| its absorption | 20 % | 41 % | 56 % | 80 % | 93 % |
| absorption x diameter squared | 86 % | 93 % | 94 % | 96 % | 98 % |
| absorption 0.3 /um: diameter | 32 % | 56 % | 76 % | 93 % | 99 % |
| its absorption | 17 % | 27 % | 47 % | 68 % | 81 % |
| absorption x diameter squared | 82 % | 93 % | 95 % | 99 % | 98 % |

The same coupling of size and blur is described for tubules in STED images: both widen the profile and differ only subtly in its shape, which one profile's noise hides (Barentine et al. 2018, doi 10.1016/j.bpj.2018.07.028, full text read).

**What no reader of these planes can do** (`trade_off.py tell`, `output_trade_off_tell.txt`) [run]. Two dendrites of different diameter, each with the absorption, blur, position and depth that suit it best; if the 3.4 grey levels of the real fits' misfit acted as noise independent from sample to sample, the best
possible test on one node's seven planes (the likelihood ratio) names the right one of the two in:

| true diameter (um) | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 | 1.2 |
|---|---|---|---|---|---|---|
| absorption 0.8 /um, against 1.3 times thicker | 56 % | 64 % | 81 % | 100 % | 100 % | 100 % |
| against 1.3 times thinner | 53 % | 57 % | 63 % | 82 % | 98 % | 100 % |
| absorption 0.3 /um, against 1.3 times thicker | 52 % | 56 % | 64 % | 94 % | 100 % | 100 % |
| against 1.3 times thinner | 51 % | 53 % | 56 % | 66 % | 82 % | 96 % |

(50 % is a coin.) A method that does better on a thin dendrite is using something other than these images: a prior, or more of the stack. Several stretches of one branch that share diameter, stain and blur raise $d'$ as the root of their number (textbook, for independent noise): roughly 20 for 93 % at 0.5 um against 1.3 times
thicker, roughly 100 against 1.3 times thinner. Not tested on real images, whose misfit is not independent noise.

## 3b. How much of the dendrite is that? Allen's diameters by distance from the soma (`allen_diameter_by_distance.py`, `output_allen_diameter.txt`)

Six pyramidal cells whose reconstructions were at hand, not a sample of the pool [data inspected: Allen's `_m.swc` files; 529878215 and 541563728 have the node ids and diameters of the scans, 250 and 280 nodes compared]. Basal and apical dendrites together, axon left out;
path distance from the centre of the soma, as in D-210.

![Allen's diameter by distance](allen_diameter_by_distance.png)

| cell | layer | mean +- SD at 10, 50, 150, 250 um (um) | length within 250 um of 1 um or more | membrane | the same if every true diameter were 1.3 times Allen's: length, membrane |
|---|---|---|---|---|---|
| 541563728 | L2 | 0.93 +- 0.46, 0.73 +- 0.34, 0.58 +- 0.18, 0.54 +- 0.09 | 6 % | 14 % | 16, 27 % |
| 529878215 (pilot) | L3 | 0.78 +- 0.40, 0.54 +- 0.15, 0.51 +- 0.14, 0.57 +- 0.08 | 3 % | 8 % | 6, 12 % |
| 541545716 | L3 | 1.20 +- 0.41, 0.58 +- 0.09, 0.49 +- 0.04, 0.47 +- 0.02 | 2 % | 5 % | 5, 9 % |
| 529889679 | L3 | 1.19 +- 0.38, 0.70 +- 0.27, 0.54 +- 0.10, 0.53 +- 0.06 | 8 % | 16 % | 17, 29 % |
| 528636794 | L5 | 2.00 +- 0.93, 0.98 +- 0.38, 0.72 +- 0.19, 0.70 +- 0.16 | 15 % | 26 % | 47, 61 % |
| 529863215 | L5 | 2.26 +- 1.56, 1.02 +- 0.49, 0.86 +- 0.27, 0.71 +- 0.21 | 28 % | 44 % | 53, 68 % |

(SD over the nodes of a 20 um step: the spread between and along the dendrites there, not an error of the mean. The 250 um are D-210's limit, set on the pilot; the other cells' is open.)

**What Allen's diameters are** [data inspected; the reading is an inference]:

- **Interpolated.** They are set at some points and run in straight lines between them: branch points aside, the diameter lies on the line between its neighbours' (to the files' rounding) along 92 to 96 % of the dendrite length. The longest stretch on one line between soma and tip is 98 to 217 um in the median over a
  cell's dendrites (to 0.003 um; 54 to 137 um at 0.001 um); the last 410 um of the pilot's longest dendrite are three lines. At the breaks 7 to 30 % of the diameters are whole multiples of 0.0206 um (0.18 of a pixel), between them on a slope 2 to 3 %, as by chance (2 %).
  So the known diameter of a calibration node (D-261.5) is as a rule not a reading at that node. By the formula of section 1 a dendrite of 0.6 or 0.4 um where Allen says 0.5 gives a blur of 0.200 or 0.243 um in place of 0.225 um: too little to explain the nodes' scatter of 0.06 um.
- **Never below 0.43 um** on a dendrite; the smallest values (0.4324, 0.4530 um) come back in different cells, which looks like a lower limit of the tracing.
- **The axon carries a default:** 0.2288 um, two pixels, at 86 to 100 % of its nodes, by cell.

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
3. Thinner dendrites. As put at 13:40: they keep Allen's diameter (the absorption rule gives Allen's scale back anyway, and its gain on single nodes is not shown), and the passive fits are also run with them 1.3 times thicker. **Section 3b weakens this:** in an L2/3 cell it leaves 84 to 95 % of the dendritic
   membrane within 250 um as Allen traced it. Proposed now: first test whether the cell's own thin axon branches give the blur in focus (below); Allen's diameters, with the run at 1.3 times, are what remains if they do not. The alternative: the absorption tied to
   that of the cell's thin calibration nodes (today free at every node: D-023), the blur free.
4. One small export of images from Colab for two checks that the saved scans do not allow (they hold dendrites of up to 0.8 um): thin axon branches for point 3, clean dendrites of 1 um and more for section 3 on real images.

**The axon as a ruler (idea, not tested).** By the formula of section 1 a branch of 0.2 to 0.4 um adds 0.004 to 0.015 um$^2$ to a squared width of about 0.06, so its width gives the blur to about 0.015 um without a known diameter. What it could give: the cell's blur in focus by depth without Allen's diameters, and with it
whether the thin dendrites are right *on average* (section 5 could not tell 1.0 from 1.3 times). What it could not: a diameter for each thin dendrite, because the nodes' own blurs scatter by 0.06 um about such a line (section 2). With 30 nodes that scatter leaves the mean blur to 0.011 um, about 0.05 um of diameter at 0.5 um.
Open: whether the axon is dark enough to fit, whether its branches are that thin (Allen's 0.2288 um is a default), and whether a blur read on the axon holds for a dendrite at like depth.

## 7. A learned model in the loop? (the user's question, 2027-01-02 15:08; an opinion, no decision)

"A local open source AI model ... integrated in the fitting ... could it interact with both the fitted model and the stacked images to reliably find the most likely soma (ellipse) and dendrite (cylinders) sizes?"

- **Not as what decides a thin dendrite's size.** The limit is in the images (the table of section 3), so whatever a model adds there is a prior; and there is no truth to train or test it on (Allen's diameters are interpolated settings with a floor, section 3b; the scans do not tell them from ones 1.3 times larger, section 5).
  Trained on Allen's diameters it returns Allen's; trained on the renderer it is the fit again, faster.
- **A general vision-language model is the wrong tool for the number.** Open-weight ones fail simple size comparisons of parts they cannot name and gain most when the part is segmented for them, where no such model is needed (Su and Kreshuk 2026, arXiv 2610.41841, preprint, full text read); fine-scale reasoning stays limited
  beyond the size at which perception saturates (Li et al. 2026, arXiv 2606.07861, preprint, full text read). The differences at issue here are of about one pixel (0.1144 um).
- **Where a learned model fits:** (a) triage, with the user's check: which candidate nodes are clean, which fits failed; (b) a starting outline for the soma, which the fit then tests; (c) the fit amortised: a network trained on the renderer's own simulations returns the parameters compatible with the data and the prior in one pass
  (Goncalves et al. 2020, doi 10.7554/eLife.56261, full text read; I-003 names the same method for the kernel), which is speed and an honest width, not more information.
- **In this kind of image** (brightfield stacks of biocytin-filled neurons, mouse) a 3D U-Net trained on manual traces finds where the branches are; the paper assesses the layout of the arbor, not diameters, and names the brightfield's worse depth resolution and complicated point spread function as the obstacle to automated methods (Gliko et al. 2024, doi 10.1038/s41467-024-50728-9, full text read).
- **Admission test for any such model:** the hidden-diameter test of section 2 and simulated nodes with the truth known; it enters only if it does at least as well as the fit there.

## Run

```
python3 fast_tube.py                                                                    # the fast model against line_fast.line_profiles
python3 hidden_diameter.py curves SURVEY ../../configs/step2_chosen_nodes_2027-01-01.csv CURVES.json      # 15 min on 2 CPUs
python3 hidden_diameter.py rules CURVES.json
python3 hidden_diameter.py node CURVES.json 548408551 12698                # one node through the six rules of panel b
python3 hidden_diameter.py sizes
python3 hidden_diameter.py separate SURVEY ../../configs/step2_chosen_nodes_2027-01-01.csv CURVES.json 0.8
python3 hidden_diameter.py recover SURVEY ../../configs/step2_chosen_nodes_2027-01-01.csv CURVES.json - 6 1.0
python3 figure.py CURVES.json OUT.png
python3 trade_off.py shape                                               # 25 s
python3 trade_off.py tell                                                # 20 s
python3 trade_off.py both SURVEY ../../configs/step2_chosen_nodes_2027-01-01.csv CURVES.json 0.8          # 3 min; then 0.3
python3 allen_diameter_by_distance.py selftest
python3 allen_diameter_by_distance.py table SWC_DIR                    # the cells' <cell name>_<reconstruction id>_m.swc files
python3 allen_diameter_by_distance.py figure SWC_DIR OUT.png
```

Assumptions: the growth of the blur's variance with defocus is the one read off the planes of the near candidates (0.0195, 0.0854, 0.1970 um$^2$ at 0.28, 0.56, 0.84 um), the same for all; straight tubes; a Gaussian blur; residual weights with one length, 0.6 um, for all nodes (the
pipeline's for a 0.5 um node), so that no diameter is used.
