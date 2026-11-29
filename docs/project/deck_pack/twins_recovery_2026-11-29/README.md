# Can a fit read a neuron's hidden settings? Tests on synthetic "twins"

**Deck brief for the designer** · Towards-EEG project, the h-current fit of human layer-3 pyramidal cells ·
2026-11-29

| Date | Change |
|---|---|
| 2026-11-29 | Created at the user's request: a plain, image-rich brief and a pack of figures, equations and data for the designer of a presentation on the synthetic ("twin") results. Every number is computed from the runs' result tables by `scripts/deck_numbers.py` (written to `data/key_numbers.json`) and checked against this text by `scripts/check_brief.py`. |

**How to read the tags.** Each claim carries one: **[data]** measured on the runs' result tables; **[computed]**
calculated for this pack from those tables; **[illustration]** a simulation of a simplified neuron made for this pack,
not twin data; **[schematic]** a drawing; **[cartoon]** a made-up example; **[reasoning]** an explanation, not a
measurement; **[code]** the project's code and specification; **[KB]** a paper in the project's library, read in
full; **[decision]** the project's decision log.

---

## 0. For the designer: how to use this pack

**What the talk says, in one sentence.** Before trusting the numbers we fit to real human neurons, we built
synthetic neurons whose answer we know ("twins"), fitted them with the same method, and checked what comes back:
the method works when the model is right, tells us which cells will be hard, and fails in two instructive ways.

**Audience (assumed).** Scientists who are not specialists in neuron modelling (a lab meeting or a thesis
committee). If the talk is for specialists, sections 2 and 6 already hold the extra detail they will ask for.

**What is in the zip.**

| Folder | What | Formats |
|---|---|---|
| `figures/` | 19 figures, one message each (index in section 10) | PNG at slide resolution (3200 px wide) and SVG with live text |
| `equations/` | the 5 equations of section 6 | PNG (transparent, 600 dpi), SVG, PDF, and the LaTeX source `equations.tex` |
| `data/` | the numbers behind every chart, as CSV; `key_numbers.json` holds every number quoted here | CSV, JSON |
| `scripts/` | the code that rebuilds every file from the runs' tables | Python |

**Fonts and colours.** Charts use **Inter** (free, Google Fonts); the SVG text stays editable if Inter is installed.
Each test keeps one colour on every slide; a chart that compares tests always shows the reference test against one
other test.

| Colour | Hex | Means |
|---|---|---|
| blue | `#257de0` (light fill `#cce3fd`) | test 1, the reference: right model, right shape |
| orange | `#f47230` (light `#fde3d6`) | test 2: six settings fitted instead of five |
| aqua | `#00b894` (light `#ccf1e9`) | test 3: a hidden shift of the h-current |
| magenta | `#ee7fac` (dark `#b8467a`, light `#fbe5ee`) | test 4: dendrites too thick |
| grey | `#666666`, bands `#f0f0f0` | neutral: truth lines, pass bands, axes |
| ink | `#191919` | text, the "true value" line |

These pairs were checked for colour-blind readers (each test colour against blue). Orange, aqua and magenta are
lighter than 3:1 against white, so keep their direct labels or legends.

**What you may change.** Restyle freely: fonts, colours (keeping one colour per test), layout, the schematics
(fig01, fig02, fig05, fig15 are drawings: redraw them in the deck's style). **Keep:** the data, the axis scales
(most charts use a ratio scale where ×2 and ÷2 are the same distance from ×1), the ×1 line and the grey pass
bands.

**Words.** Use the plain names on slides ("h-channel density") and the symbol beside it once ($\bar g_h$). The
glossary (section 8) gives every term.

---

## 1. The story in one minute

1. **When the model is right, the fit gets the cell's settings back.** On ten twins the typical error is 4 %
   (membrane capacitance), 6 % (membrane resistance), 8 % (axial resistance), 18 % (h-channel density) and 17 %
   (h-current time scale) **[data]**.
2. **The search is not the weak point.** In every twin the fit found settings that match the data at least as well
   as the true ones; when it misses, the data, not the search, are the limit **[data]**.
3. **Some cells cannot reveal their h-current, and we can tell which in advance:** those whose current steps barely
   open the h-channels **[data, computed]**.
4. **Five settings, not six.** The shift of the h-current's voltage curve cannot be separated from the h-channel
   density; fitting it makes the h-current worse. If a real cell has such a shift, it ends up in the density, while
   the h-conductance at the cell's most negative voltage stays accurate **[data]**.
5. **The cell's shape must be right.** Dendrites 1.5× too thick near the soma shift the membrane settings by close
   to the amounts geometry predicts, and the quality of the fit gives no warning **[data, reasoning]**.

---

## 2. Background in plain words

### 2.1 The model neuron and its five settings

![The model and its settings](figures/fig02_model.png)

*fig02 [schematic]. A stylised pyramidal neuron (not a reconstruction) and the settings the fit estimates.*

The project builds a detailed model of a piece of human cortex in order to compute the EEG it produces. Each neuron
fitted here has the reconstructed shape of a real human neuron, but its **membrane settings** cannot be seen under a
microscope: they must be read from electrical recordings. The fit estimates five of them for each cell
**[decision D-282]**:

- **membrane capacitance $C_m$**: how much charge the membrane stores; it sets how fast the voltage can change;
- **membrane resistance $R_m$**: how leaky the membrane is; it sets how far the voltage moves for a given current;
- **axial resistance $R_a$**: how hard it is for current to flow along the dendrites;
- **h-channel density $\bar g_h$**: how many h-channels there are; they make the "sag" (next section);
- **h-current time scale $\kappa_\tau$**: how fast the h-channels open and close (1 = the published human speed).

A sixth candidate, the **shift of the h-current's voltage curve $\Delta v_h$**, is fixed at zero, the published
human value (section 3.4 shows why).

The h-current is the only active current in the model. Its equation:

![E1](equations/E1_h_current.png)

*Reading.* The h-current $I_h$ at voltage $V$ and time $t$ is the channel density $\bar g_h$ times the fraction of
channels open, $m(t)$, times the driving force $V - E_h$. The open fraction relaxes towards its steady value
$m_\infty(V)$ with a time constant $\kappa_\tau \tau_h(V)$: the published voltage-dependent time constant
$\tau_h(V)$, scaled by $\kappa_\tau$. The steady value is an S-shaped curve of voltage, close to 0 near rest and
close to 1 at very negative voltages; half the channels are open at $v_h + \Delta v_h$ and $k$ sets the steepness.
The constants are those of the human kinetics of Rich et al. (2021) as the model's code holds them:
$v_h = -90.87$ mV, $k = 8.05$ mV, $E_h = -49.85$ mV **[KB; code `mod/Ih_human.mod`]**.

### 2.2 What the fit sees

![What the fit sees](figures/fig03_what_the_fit_sees.png)

*fig03 [illustration]. Long current steps injected at the soma (top) and the voltage response (bottom); a simulation
of a simplified neuron with illustrative settings, plus noise drawn from the project's noise model. The zoom shows
the noise around the noise-free response.*

The recordings are the cell's voltage responses to current steps of 1 second **[illustration; the twins use each real
cell's own steps]**. A negative step pulls the voltage down; after a fraction of a second the voltage creeps partly
back up. That creep is the **sag**: as the voltage falls, h-channels open and their current opposes the change. In
the illustration the sag grows from 0.2 mV to 4.0 mV as the step goes from −30 to −150 pA **[illustration]**. The
h-current is the main source of the sag, and blocking it reduces the sag in human pyramidal neurons
**[KB: Moradi Chameh et al. 2021; Guet-McCreight et al. 2023]**. The fit also uses the responses to very short
current pulses (half a millisecond) **[code: SPEC 2.8 (c) and its data contract]**. Just after such a pulse the
voltage is set mainly by how much charge the membrane stores, so these responses help pin down the capacitance
**[reasoning]**.

### 2.3 Each setting leaves its own fingerprint on the trace

![Fingerprints](figures/fig04_fingerprints.png)

*fig04 [illustration]. How the voltage trace changes when each setting is made 10 % larger (one step of −110 pA).
Each panel has its own scale.*

The fit can only tell the settings apart because each one changes the trace in its own way **[illustration]**:
capacitance acts while the voltage is still moving, in the first tens of milliseconds after the step starts and after
it ends; membrane resistance changes how deep the whole response is; axial resistance also changes the depth, by
less, and a little more in the first tens of milliseconds; the h-channel density changes the sag and the late
level; the h-current time scale changes how fast the sag develops. Where two fingerprints look alike, the fit
struggles to separate those two settings (section 3.4).

### 2.4 How the fit works

![How the fit searches](figures/fig05_how_the_fit_searches.png)

*fig05 [cartoon]. The search, drawn on a made-up problem with two settings; the real fit searches five.*

The fit simulates the cell for a candidate set of settings, compares the simulated responses with the recorded
ones, and repeats, looking for the settings with the smallest mismatch **[code]**:

1. **Global search:** 200 simulations over the whole range of each setting; the first 100 at random, the next 100
   where a statistical model of the mismatch expects good values (Bayesian optimisation, scikit-optimize
   `gp_minimize`).
2. **Three starts:** the best simulations that lie far apart.
3. **Local refinement:** from each start, a least-squares descent (SciPy `least_squares`, trust-region reflective
   method) of up to 30 steps.
4. **Estimate:** the best settings found anywhere.

The mismatch:

![E2](equations/E2_mismatch.png)

*Reading.* $\theta$ is the set of five settings. For each recorded response $b$ (the repeats of one current step, or
of one kind of short pulse, averaged), $\mathrm{RMSD}_b(\theta)$ is the typical difference in millivolts between
model and data, with more weight on the samples that carry the most information (for a long step, the trough and the
sag); dividing by $D_b$, the size of that response, turns it into a fraction, so that small and large responses
count alike.
The weights $c_b$ add up to 1 and give stronger steps more weight. The global search uses $L$; the local descent
uses $L_2$, the same fractions squared, which least-squares methods need. The "mismatch" on the charts of this deck
is $\sqrt{L_2}$, a fraction of the response size **[code: SPEC 2.8, 2.9, 2.10]**.

### 2.5 The twin test

![The twin test](figures/fig01_twin_test.png)

*fig01 [schematic]. The twin test in five steps.*

A fit to a real cell cannot be checked, because nobody knows the cell's true settings. A **twin** makes the check
possible **[code: SPEC 2.7]**:

1. take a real cell: its reconstructed shape, resting voltage, current steps, and the statistics of the noise in its
   recordings;
2. choose "true" settings at random inside physiological ranges (fig19);
3. simulate the twin's recordings with the model, and add noise with the real cell's statistics, sweep by sweep;
4. fit the twin with exactly the method used for real cells, without telling it the true settings;
5. compare the estimate with the truth, setting by setting.

Every test used the **same ten twins**, each built on a different real cell: human cortical layer-3 pyramidal
neurons from the Allen Cell Types Database **[data: the runs' manifests; KB: the project's annual report on the
passive properties]**.

![The ten twins](figures/fig19_the_ten_twins.png)

*fig19 [data]. The true settings of the ten twins inside the ranges they were drawn from. All four tests share the
capacitance, the membrane and axial resistances and the h-channel density of each twin; tests 2 and 3 differ from tests 1 and 4 in the
h-current time scale and add a shift of −5 to +5 mV.*

The error of a setting $p$ is measured as a log ratio, and the test passes on the medians over the ten twins:

![E3](equations/E3_error.png)

*Reading.* $e_p$ is the natural log of estimate over truth: 0 is a perfect estimate, ±0.1 is about 10 % off, and
being twice too high or too low gives the same size of error. The test passes when, over the ten twins, the median
size of the error is at most $\ln 1.25$ (25 %) for capacitance and h-channel density and $\ln 1.5$ (50 %) for the
h-current time scale. These tolerances are the project's defaults **[code: SPEC 2.8 (g); decision D-011]**.

---

## 3. Results

### 3.1 Test 1, the reference: right model, right shape

![Recovery, reference test](figures/fig06_recovery_reference.png)

*fig06 [data]. Estimate ÷ true value for the five settings, ten twins (dots), with the pass bands.*

- The three passive settings come back well in every twin: all ten within 7 % (capacitance), 10 % (membrane
  resistance) and 13 % (axial resistance) **[data]**.
- The h-current settings are good in most twins and far off in a few: the h-channel density is within 25 % in 5
  of the 10 twins, and off by about a factor of two or more in four (one too low, ×0.34; three too high, ×1.95 to
  ×14) **[data]**.
- **The test passes**: median errors 0.037 (capacitance), 0.170 (h-channel density) and 0.157 (time scale), against
  limits of 0.223, 0.223 and 0.405 **[data]**.

![Twin by twin](figures/fig07_twin_by_twin.png)

*fig07 [data, computed]. Each twin and setting: estimate ÷ true value, coloured by the size of the error. Rows are
ordered by how visible the h-current is in that twin's recordings (bars on the right, section 3.3).*

### 3.2 The search is not the bottleneck

![Optimiser check](figures/fig08_optimiser_check.png)

*fig08 [data]. For each twin, the mismatch between model and twin at the true settings (left) and at the fit's
estimate (right).*

The fit's estimate always matches the twin at least as well as the true settings do: lower in 9 twins, equal within
2 % in 1 **[data]**. So when an estimate is off, finding the true settings would not have helped: the noisy data
match the wrong settings at least as well as the right ones. The limit is the information in the data, not the
search. All 30 local descents (3 per twin)
converged, and the three descents of each twin ended within 0.3 % of each other in every setting **[data]**. The
remaining mismatch, 0.6 % to 2.5 % of the response size, is mostly the noise **[data, reasoning]**. Each fit took 1.9 to 7.9
hours with 24 processor cores **[data]**.

### 3.3 Which twins are hard, and why: predictable in advance

![Predicted vs actual](figures/fig09_predicted_vs_actual.png)

*fig09 [data]. For the h-channel density: the spread predicted before any fitting (from how strongly the density
changes the traces and from 200 draws of each twin's noise) against the error the fit actually made.*

![Visible h-current](figures/fig10_visible_h_current.png)

*fig10 [computed]. The same errors against how visible the h-current is: the open h-conductance divided by the leak
conductance, at the most negative voltage the twin's training steps reach (computed with the true settings).*

- A sensitivity analysis that needs no fitting predicts which twins will be hard: the predicted spread of
  the h-channel density ranges from 0.013 (twin 07) to 21.5 (twin 06), and it ranks the actual errors well
  (Spearman correlation 0.78, p = 0.0075). In 9 of 10 twins the actual error is within twice the prediction
  **[data]**.
- The reason is simple **[computed]**: the h-current can only be measured where it is open. When, at the most
  negative voltage the steps reach, the open h-conductance is at least 0.15 of the leak conductance, the density
  comes back within 28 %; below 0.02 it is off by ×1.95 or more. Across the ten twins this ratio ranks the errors
  almost perfectly (Spearman −0.94), better than the depth of the voltage alone (Spearman 0.70; the twins' deepest
  training voltages span −93.3 to −60.0 mV).
- For the h-current time scale the predicted spread does **not** rank the actual errors (Spearman 0.07) **[data]**.

### 3.4 Test 2: six settings instead of five, and why the shift cannot be fitted

![Six settings](figures/fig11_six_parameters.png)

*fig11 [data]. Left: estimate ÷ true value, reference (blue) and six-setting fit (orange). Right: the fitted shift
against the true shift.*

- The fitted shift ends at the edge of its search range (±10 mV) in 8 of 10 twins, and within 3 mV of the truth in
  only 1; the median error is 5.6 mV **[data]**.
- The h-current gets worse: typical error 79 % for the h-channel density (reference 18 %) and 50 % for the time
  scale (reference 17 %). The passive settings are unaffected (4 %, 6 %, 8 %) **[data]**. **The test fails**
  **[data]**, and the project fits five settings **[decision D-282]**.

![Why the shift hides](figures/fig12_why_the_shift_hides.png)

*fig12 [computed, illustration]. Left: the open h-conductance against voltage for the published curve and for curves
shifted by ±5 mV with the channel number adjusted; the ticks mark the deepest voltage each twin's steps reach.
Right: the change of the trace for 10 % more h-channels and for a shift of the curve chosen to match its size.*

Why: at the voltages most steps reach, few h-channels are open, and there a shift of the curve and a change in the
number of channels look identical **[reasoning, computed]**:

![E4](equations/E4_hidden_shift.png)

*Reading.* Well above the half-activation voltage, the open fraction is close to a falling exponential of voltage.
A shift $\Delta v_h$ then multiplies the open conductance by $e^{\Delta v_h/k}$, exactly what a change of the channel
density does, so the data fix only the product $\bar g_h e^{\Delta v_h/k}$. In the illustration the two fingerprints
have the same shape at every step size (similarity ≥ 0.9997 on a scale where 1 is identical); only their relative
size drifts slightly between weak and strong steps (0.95 to 0.78), the one slim handle that could separate them
**[illustration]**. In test 2 the product is recovered with a typical error of 23 %, not far from the 18 % of the density
alone in the reference test **[data]**.

### 3.5 Test 3: a hidden shift goes into the h-channel density

![Hidden shift](figures/fig13_hidden_shift.png)

*fig13 [data]. Left: reference (blue) and twins with a hidden shift fitted with five settings (aqua). Right: the
density's estimate ÷ true value against each twin's hidden shift, with the expected curve $e^{\Delta v_h/k}$.*

What if a real cell does have a shift and we fit only five settings? Test 3 uses the twins of test 2 (shifts between
−5 and +5 mV, positive in 8 of 10) and fits them with the shift fixed at zero **[data]**:

- The passive settings are unaffected (typical error 4 %, 5 %, 8 %) **[data]**.
- The h-channel density absorbs the shift: median estimate ×1.50 of the truth; the median expected from the shifts
  is $e^{0.45}$ ≈ ×1.57 **[data, computed]**. Twin by twin the expected curve is not resolved (correlation 0.07),
  because twins 03 and 06 are as far off as in the reference test **[data]**.
- Five settings do as well as six on the same data: the density's error is smaller with five settings in 6 of 10
  twins, the time scale's in 5 of 10 **[data]**.

![Conductance at the deepest step](figures/fig14_conductance_at_deepest_step.png)

*fig14 [data]. The h-channel density against the h-conductance at the most negative voltage of the training steps,
for the reference, the six-setting fit and the hidden shift.*

The quantity the recordings really pin down survives: the **h-conductance at the deepest step** is recovered with a
typical error of 17 % with a hidden shift, against 18 % in the reference and 20 % with six settings **[data]**.

### 3.6 Test 4: the dendrites are too thick, and the fit does not notice

![Thicker twin](figures/fig15_thicker_twin.png)

*fig15 [schematic]. The twin's recordings are simulated on a cell whose soma and dendrites are 1.5× thicker within
300 µm (path length) of the soma, and fitted on the original shape.*

The project plans to fit real cells on reconstructions whose diameters have been corrected **[decision D-013]**.
Test 4 asks what an uncorrected diameter error would do: the twins of the reference test, same truths and same
noise, simulated on a cell 1.5× thicker near the soma but fitted on the original shape **[data]**.

![Wrong thickness](figures/fig16_wrong_thickness.png)

*fig16 [data, reasoning]. Estimate ÷ true value, reference (blue) and wrong thickness (magenta); dashed: the shift
expected if the whole tree were 1.5× thicker.*

- Every passive setting moves, in every twin, in the same direction: capacitance ×1.50, membrane resistance ×0.71,
  axial resistance ×0.41 (medians) **[data]**. The h-channel density moves too (×1.50); the time scale does not
  (×0.99) **[data]**.
- These are close to the amounts geometry predicts **[reasoning]**:

![E5](equations/E5_thickness.png)

*Reading.* A dendrite of diameter $d$ and length $\ell$ has membrane area $A = \pi d \ell$ and axial resistance
$r_a = 4 R_a \ell / (\pi d^2)$. If the real dendrite is 1.5× thicker than the one the fit is given, the fit can only
reproduce the cell by putting 1.5× more capacitance and 1.5× more channels on each square centimetre, making the
membrane 1.5× leakier, and lowering the axial resistance by $1.5^2$ = 2.25. The observed membrane resistance (×0.71
against ×0.67 expected) falls a little short, because only the first 300 µm were thickened **[reasoning]**.

![Wrong thickness fits well](figures/fig17_wrong_thickness_fits_well.png)

*fig17 [data]. Mismatch between model and twin: the reference fit, the fit on the wrong thickness, and the true
settings on the wrong thickness.*

**The fit gives no warning**: on the wrong shape it still matches the twin's recordings to 1.0 %–4.1 % of the
response size, close to the reference fits (0.6 %–2.5 %), while the true settings on the wrong shape miss by
33 %–67 % **[data]**. A good fit therefore does not mean right settings: the shape must be right first, which is why
the project plans to fit real cells on diameter-corrected reconstructions **[decision D-013]**.

### 3.7 All four tests at a glance

![All tests](figures/fig18_all_tests_at_a_glance.png)

*fig18 [data]. Median estimate ÷ true value (dot), middle half (thick bar) and full range (thin line) of the ten
twins, for each test and setting.*

---

## 4. What it means for the real cells

- The 18 real layer-3 cells will be fitted with **five settings** **[decision D-282]**, with a larger search: 300
  simulations in the global search (200 random) and 5 local descents of up to 60 steps **[decision D-267]**.
- Their h-current numbers would benefit from a per-cell reliability check: the twins show that a cell whose steps
  barely open the h-channels cannot reveal its h-channel density (section 3.3). How to compute such a check from a
  real cell's own estimates is not yet tested, and nothing is decided **[reasoning]**.
- Reporting the h-conductance at the cell's deepest step next to the h-channel density protects the result against a
  possible shift of the h-current's curve (section 3.5). This is an option, not a decision **[reasoning]**.
- The fits need correct dendrite diameters (section 3.6) **[decision D-013]**.

---

## 5. Slide-by-slide storyboard

A proposal: 17 slides and 3 backups. Slide titles are written as the message of the slide.

| # | Slide title (the message) | Visual | On the slide (at most three short lines) | Speaker note |
|---|---|---|---|---|
| 1 | Reading a neuron's hidden settings from its recordings | fig02 (neuron only) | Tests on synthetic twins | Title slide |
| 2 | Each model neuron needs five membrane settings we cannot see | fig02 | real shape from reconstructions; settings from recordings | The EEG model is built from such neurons |
| 3 | The recordings: current steps, and the sag of the h-current | fig03 | the sag appears as the h-channels open | Step 1 s; sag grows with the step |
| 4 | Each setting leaves its own fingerprint | fig04 | settings with similar fingerprints are hard to separate | Each panel has its own scale |
| 5 | The fit: a broad search, then three local descents | fig05 + E2 | 200 simulations, 3 descents, best point wins | E2 only if the audience wants it |
| 6 | A twin: a synthetic neuron whose answer we know | fig01 | same shape, steps and noise as a real cell | Ten twins, ten real cells |
| 7 | When the model is right, the settings come back | fig06 | typical error 4–8 % (passive), 17–18 % (h-current); test passes | E3 gives the pass rule |
| 8 | Twin by twin: a few cells hide their h-current | fig07 | rows ordered by how visible the h-current is | Bottom four rows |
| 9 | The search is not the weak point | fig08 | the fit matches as well as the truth in all 10 twins | 30/30 descents converged |
| 10 | Which cells are hard can be predicted in advance | fig09 + fig10 | the h-current must be open at the deepest step | Spearman 0.78 and −0.94 |
| 11 | A sixth setting cannot be fitted | fig11 | the shift runs to its limits in 8 of 10 twins | Test fails; five settings decided |
| 12 | Why: a shift and more channels look the same | fig12 + E4 | the data fix only a product | Identical fingerprint shapes |
| 13 | A hidden shift goes into the h-channel density | fig13 + fig14 | the conductance at the deepest step survives | ×1.50 median |
| 14 | Wrong dendrite thickness biases every passive setting | fig15 + fig16 + E5 | shifts match geometry: ×1.5, ×0.67, ÷2.25 | Only first 300 µm thickened |
| 15 | …and the fit does not warn us | fig17 | good fit ≠ right settings | Hence diameter correction |
| 16 | Summary | fig18 | the five messages of section 1 | |
| 17 | Next: the 18 real cells | (text) | five settings, larger search, corrected diameters; a reliability check is an open question | Section 4 |
| B1 | Backup: the ten twins | fig19 | truth ranges | |
| B2 | Backup: numbers | table of section 7 | | |
| B3 | Backup: the h-current equation | E1 | | |

---

## 6. The five equations

Only five equations appear in the deck; each is in `equations/` as PNG, SVG and PDF, and its reading is in the
section named.

| File | What it says | Read in |
|---|---|---|
| `E1_h_current` | the h-current and how its channels open | 2.1 |
| `E2_mismatch` | the mismatch the fit minimises | 2.4 |
| `E3_error` | the error measure and the pass rule | 2.5 |
| `E4_hidden_shift` | why a shift and the channel density look the same | 3.4 |
| `E5_thickness` | what a 1.5× thicker dendrite does to the settings | 3.6 |

Symbols: $V$ membrane potential (mV); $t$ time (ms); $I_h$ h-current (mA/cm²); $\bar g_h$ h-channel density (S/cm²);
$m(t)$ fraction of h-channels open; $m_\infty(V)$ its steady value; $\tau_h(V)$ the published time constant (ms);
$\kappa_\tau$ its scale; $v_h$ half-activation voltage (−90.87 mV); $k$ steepness (8.05 mV); $\Delta v_h$ shift of the
curve (mV); $E_h$ reversal potential (−49.85 mV); $\theta$ the five settings; $b$ a recorded response;
$\mathrm{RMSD}_b$ its root-mean-square model–data difference (mV); $D_b$ its size (mV); $c_b$ its weight; $L$, $L_2$
the mismatch and its squared form; $p$ a setting, with $p^{\mathrm{fit}}$ and $p^{\mathrm{true}}$ its estimate and
true value; $e_p$ its error; $C_m$ (µF/cm²), $R_m$ (Ω·cm²), $R_a$ (Ω·cm) the passive settings; $d$ diameter and
$\ell$ length of a dendrite (µm); $A$ its membrane area; $r_a$ its axial resistance.

---

## 7. Numbers at a glance

Typical error: the median over the ten twins of the size of the log error $|e_p|$ (equation E3), written as a
percentage, $100\,(e^{|e_p|} - 1)$; for example the pass limit $\ln 1.25 \approx 0.223$ is 25 % **[data]**.

| | Capacitance | Membrane resistance | Axial resistance | h-channel density | h-current time scale |
|---|---|---|---|---|---|
| Test 1, reference | 4 % | 6 % | 8 % | 18 % | 17 % |
| Test 2, six settings | 4 % | 6 % | 8 % | 79 % | 50 % |
| Test 3, hidden shift | 4 % | 5 % | 8 % | 70 % (median ×1.50) | 47 % |
| Test 4, wrong thickness (median estimate ÷ truth) | ×1.50 | ×0.71 | ×0.41 | ×1.50 | ×0.99 |

| Other numbers | Value |
|---|---|
| twins per test; real cells behind them | 10; 10 different human layer-3 pyramidal cells |
| pass rule: test 1 / 2 / 3 / 4 | pass / fail / fail / fail (tests 3 and 4 measure a wrong model, not the search) |
| fits where the estimate matched at least as well as the truth (test 1) | 10 of 10 (9 better, 1 equal within 2 %) |
| local descents converged: test 1 / 2 / 3 / 4 | 30, 26, 30, 27 of 30 |
| hours per fit (24 cores), test 1 | 1.9 to 7.9 |
| mismatch at the estimate, test 1 | 0.6 % to 2.5 % of the response size |
| predicted spread of the density (sensitivity analysis) | 0.013 to 21.5; ranks the errors with Spearman 0.78 |
| visibility of the h-current (open h ÷ leak at the deepest step) | 0.0017 to 3.8; ranks the errors with Spearman −0.94 |
| fitted shift at the edge of its range (test 2) | 8 of 10 twins |
| h-conductance at the deepest step, typical error, test 1 / 2 / 3 | 18 % / 20 % / 17 % |
| wrong thickness: mismatch of the fit / of the true settings | 1.0 %–4.1 % / 33 %–67 % |

---

## 8. Glossary

- **Twin**: a synthetic copy of a real cell, simulated with settings we choose, so the right answer is known.
- **Truth / true settings**: the settings a twin was built with.
- **Estimate**: the settings the fit returns.
- **Fit**: the procedure that searches for the settings whose simulation best matches the recordings.
- **Mismatch**: how far the simulated responses are from the recorded ones, as a fraction of the response size.
- **Sag**: the partial recovery of the voltage during a negative current step, caused by the h-current.
- **h-current (I_h)**: a current through h-channels (HCN channels) that open when the voltage goes negative.
- **Passive settings**: capacitance, membrane resistance, axial resistance: the membrane without any channels that
  open or close.
- **Pass band**: the range the median error must fall in for the test to pass (±25 % or ±50 %).
- **Sensitivity analysis**: computing, before any fit, how much each setting changes the traces, and from that how
  precisely the noise lets each setting be estimated.
- **Local descent**: from a starting point, repeatedly stepping downhill in mismatch until no step helps.
- **Reconstruction**: the 3-D shape of a real neuron traced from microscope images, with the diameter of each piece.

---

## 9. What not to claim

- The neurons in fig01, fig02 and fig15 are drawings, and the traces in fig03, fig04 and fig12 come from a simplified
  neuron made for this deck: none of them is a twin's data **[schematic, illustration]**.
- Ten twins per test is a small sample: the percentages are medians over ten cells, not precise rates.
- The pass bands (25 %, 50 %) are the project's defaults; nobody has yet worked out what precision the EEG model
  needs **[decision D-011]**.
- The visibility measure (fig07, fig10) uses the true settings. It is a new observation of this pack, on ten twins;
  whether it works when computed from a real cell's estimates is untested **[computed]**.
- The predicted spread works for the h-channel density but not for the h-current time scale (Spearman 0.07).
- Tests 2 and 3 share truths with each other, but their h-current time scale and shift differ from tests 1 and 4:
  comparisons between these two pairs are between different twins, not the same twin twice.
- In tests 3 and 4 the "truth" given to the fit is not the model that made the data, so their fail verdict measures
  the wrong model, not the search.
- The twins were simulated with a time step of 0.025 ms and fitted at 0.1 ms, so even without noise the mismatch at
  the truth is not zero. This small floor may be why twin 07's error (4 %) is above its very small predicted spread
  **[reasoning]**.
- In test 4 only the first 300 µm were thickened; the geometric predictions assume the whole tree **[reasoning]**.
- No real cell has been fitted with these final settings yet.
- The real cells are human cortical layer-3 pyramidal neurons; their brain regions were not checked for this brief,
  so do not name a single region for all of them.

---

## 10. Figure index

| File | Kind | The one message | Drawn from |
|---|---|---|---|
| `fig01_twin_test` | schematic | the twin test in five steps | SPEC 2.7 |
| `fig02_model` | schematic | the neuron and its five settings | SPEC 2.8 (a); D-282 |
| `fig03_what_the_fit_sees` | illustration | current steps, voltage, the sag, the noise | `data/illustration_traces.csv` |
| `fig04_fingerprints` | illustration | each setting changes the trace its own way | `data/illustration_fingerprints.csv` |
| `fig05_how_the_fit_searches` | cartoon | global search, three descents, estimate | made-up 2-D problem |
| `fig06_recovery_reference` | data | test 1: the settings come back; test passes | `data/recovery.csv` (tw5) |
| `fig07_twin_by_twin` | data, computed | twin by twin; hard twins hide their h-current | `recovery.csv`, `identifiability_tw5.csv` |
| `fig08_optimiser_check` | data | the estimate matches as well as the truth | `fit_quality.csv` (tw5) |
| `fig09_predicted_vs_actual` | data | errors predicted before fitting | `identifiability_tw5.csv` |
| `fig10_visible_h_current` | computed | the h-current must be visible | `identifiability_tw5.csv` |
| `fig11_six_parameters` | data | test 2: the shift runs to its limits | `recovery.csv` (tw5, tw6) |
| `fig12_why_the_shift_hides` | computed, illustration | shift and channel number look the same | E4; `illustration_fingerprints.csv` |
| `fig13_hidden_shift` | data | test 3: the shift goes into the density | `recovery.csv`, `fit_quality.csv` (tw8) |
| `fig14_conductance_at_deepest_step` | data | the conductance at the deepest step survives | `fit_quality.csv` (tw5, tw6, tw8) |
| `fig15_thicker_twin` | schematic | test 4: the thickened twin | SPEC 2.11 |
| `fig16_wrong_thickness` | data, reasoning | test 4: shifts as geometry predicts | `recovery.csv` (tw5, tw7); E5 |
| `fig17_wrong_thickness_fits_well` | data | test 4: the fit does not warn | `fit_quality.csv` (tw5, tw7) |
| `fig18_all_tests_at_a_glance` | data | the four tests side by side | `recovery.csv` |
| `fig19_the_ten_twins` | data | the twins' true settings | `truths.csv` |

---

## 11. Files and how to rebuild them

`data/` holds tidy tables built from the runs' result folders: `recovery.csv` (one row per test, twin and setting),
`fit_quality.csv` (one row per test and twin), `truths.csv`, `identifiability_tw5.csv` (the sensitivity analysis),
`refine_starts_tw5.csv`, `gate.csv`, the illustration's `illustration_*.csv`, and `key_numbers.json`.

**Before re-plotting fig04 or fig12 from `illustration_fingerprints.csv`:** its columns `dV_Cm`, `dV_Rm`, `dV_Ra`,
`dV_gbar` and `dV_kappa_tau` are derivatives of the voltage with respect to the natural log of each setting (mV per
unit of log), by central differences; multiply them by $\ln 1.1$ to get the change for a setting 10 % larger, as the
figures do. `dV_dv_h_per_mV` is the change per millivolt of shift, and `V_ms` the voltage of the unchanged cell
during the step of −110 pA (mV). In `recovery.csv`, `ratio` is estimate ÷ truth and `ln_error` its log (the $e_p$
of E3); for the shift fitted in test 2, `error_mV` is estimate − truth in mV instead.

Run names, for whoever goes back to the project's records: test 1 = `tw5`, test 2 = `tw6`, test 3 = `tw8`,
test 4 = `tw7`, sensitivity analysis = `tw5` sensitivity run; all on the L3 excitatory group, code of the branch
`sci/twins` (commits `718c778` for tw5, `8b05c56` for tw6 and tw7, `4c64661` for tw8).

```
cd scripts
python deck_tables.py --tw5 <tw5 dir> --tw5-sens <tw5 sensitivity dir> --tw6 <dir> --tw7 <dir> --tw8 <dir> --out ../data
python deck_illustration.py --ihfit "<repo>/Passive Features/HPC script/Ih Fit" --out ../data   # needs NEURON
python deck_numbers.py --data ../data
python deck_figures.py --data ../data --out ../figures
python deck_schematics.py --out ../figures            # needs Playwright's Chromium
python deck_equations.py --out ../equations           # needs pdflatex and pdftocairo
python check_brief.py --brief ../README.md --numbers ../data/key_numbers.json
```

Requirements: Python 3 with NumPy, SciPy, pandas, matplotlib; NEURON 9 with the project's compiled mechanisms (for
the illustration only); Playwright (Chromium) for the schematics; LaTeX and poppler for the equations; the Inter font.

---

## 12. Sources

- The runs' result tables (manifest, per-twin recovery, fit quality, status, refinement starts, sensitivity
  analysis) of `tw5`, `tw6`, `tw7`, `tw8`, unpacked from the archives the user sent **[data]**.
- The project's repository `Leonardodm00/Towards-EEG`: `Passive Features/HPC script/Ih Fit/specs/SPEC.md` (sections
  2.7 to 2.11), `mod/Ih_human.mod`, the twins' handoff `docs/TEEG_twins_block5_handoff_2026-11-19.md`, and the decision
  log `docs/project/TEEG_decisions_and_ideas_log.md` (D-011, D-013, D-267, D-282, D-285) **[code, decision]**.
- Rich S, Moradi Chameh H, Sekulic V, Valiante TA, Skinner FK (2021). Modeling reveals human–rodent differences in
  h-current kinetics influencing resonance in cortical layer 5 neurons. *Cereb Cortex* 31(2):845–872: the human
  h-current kinetics the model uses **[KB; values as the code holds them]**.
- Moradi Chameh H, Rich S, Wang L, et al. (2021). Diversity amongst human cortical pyramidal neurons revealed via
  their sag currents and frequency preferences. *Nat Commun* 12:2497: blocking the h-current (ZD7288) reduces the
  sag in human layer 2/3 and 5 pyramidal cells **[KB, full text]**.
- Guet-McCreight A, Moradi Chameh H, Mahallati S, Wishart M, Tripathy SJ, Valiante TA, Hay E (2023). Age-dependent
  increased sag amplitude in human pyramidal neurons dampens baseline cortical activity. *Cereb Cortex*
  33:4360–4373: the h-current is the primary contributor to the sag **[KB, full text]**.
- Software: NEURON (simulation); scikit-optimize `gp_minimize` (global search); SciPy `optimize.least_squares` with
  `method="trf"` (local descent).
- PubMed searches run for this brief that returned nothing: "sag h-current human pyramidal neurons";
  "synthetic data parameter recovery compartmental neuron model fitting".
