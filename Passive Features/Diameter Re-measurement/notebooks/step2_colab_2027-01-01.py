# -*- coding: utf-8 -*-
# TEEG diameter pipeline -- the defocus kernel's calibration in Colab (D-292): step 1 and step 2 on the chosen nodes
#
# Jupytext "percent" format: every "# %%" starts a cell, "# %% [markdown]" a text cell. Open the twin
# step2_colab_2027-01-01.ipynb in Colab, or convert this file: pip install jupytext && jupytext --to ipynb <file>.

# %% [markdown]
# # Calibrating the defocus kernel on the nodes you chose
# **What it finds.** How wide the blur of a point is at each distance from focus: the widths at 0.28, 0.56 and 0.84 um
# (from the near nodes) and how fast the width grows beyond (from the far nodes). For every node a synthetic copy of the
# branch, its *twin*, is rendered with a trial blur, photographed by the same camera and measured by the same code as the
# real image; the blur kept is the one under which the twins are as wide as the real nodes in every plane. A quarter of the
# nodes is left out of the fit and checks the result.
#
# **Before you start**
# - Runtime: *Runtime > Change runtime type > CPU*, with **High-RAM** on if your plan offers it: it has 8 processors instead
#   of 2, so Cell 5 takes hours instead of most of a day. The memory of either is enough. No GPU is used.
# - Order: Cells 0 and 1 in every new session; Cells 2 and 3 once; Cell 4, a short trial on six nodes; Cell 5, the whole
#   calibration; Cell 6, the result.
# - Keep the browser tab open while a cell runs. If the session closes, run Cells 0 and 1 again, then the cell that was
#   running: every twin measured so far is on Drive and is not computed again.

# %% [markdown]
# ## Cell 0: Drive and constants
# Expect `[cell 0] ... | 8 cpus | 50 GB of memory` on the High-RAM runtime.

# %%
from google.colab import drive
drive.mount("/content/drive")

import os
OUT = "/content/drive/MyDrive/diameters"
SURVEY = OUT + "/survey_screen1"                 # the screening run: every cell's scans are there
RUN = OUT + "/kernel_step2"                      # this calibration's folder on Drive
S1 = SURVEY + "/s3c_chosen"                      # step 1 on the chosen nodes (Cell 3)
WORKERS = os.cpu_count() or 2
MEMORY_GB = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
os.makedirs(RUN, exist_ok=True)
print("[cell 0] results in %s | %d cpus | %.0f GB of memory" % (RUN, WORKERS, MEMORY_GB))
if WORKERS < 8:
    print("[cell 0] only %d processors: for Cell 5 choose Runtime > Change runtime type > High-RAM, if it is offered" % WORKERS)

# %% [markdown]
# ## Cell 1: code (clone or update) and the `run()` helper
# Expect `[diameter] commit <hash> on sci/diameter-pipeline`, then `<n> codes in <m> files agree with specs/REGISTER.md`:
# the code is the version the register describes. While a calibration begun in Cell 5 is unfinished, this cell goes back to the
# code it began with, whatever was pushed since.

# %%
import importlib, json, shlex, subprocess, sys, time
REPO, BRANCH = "/content/Towards-EEG", "sci/diameter-pipeline"
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "--depth", "50", "-b", BRANCH,
                    "https://github.com/Leonardodm00/Towards-EEG.git", REPO], check=True)
else:      # a clone made earlier in this runtime: update it before importing anything from it
    for step in (["fetch", "--depth", "50", "origin", BRANCH], ["checkout", BRANCH], ["merge", "--ff-only", "FETCH_HEAD"]):
        subprocess.run(["git", "-C", REPO] + step, check=True)
sys.path.insert(0, os.path.join(REPO, "Passive Features", "Diameter Re-measurement", "scripts"))
import colab_bootstrap
colab_bootstrap = importlib.reload(colab_bootstrap)   # this pull's version, if an older one was imported
ENV = colab_bootstrap.bootstrap(REPO, BRANCH)
STARTED = RUN + "/full/commit.txt"                # written by Cell 5: the code the whole calibration began with
if os.path.exists(STARTED) and not os.path.exists(RUN + "/full/step2.json"):
    with open(STARTED) as f:
        commit = f.read().strip()
    for step in (["fetch", "--depth", "50", "origin", commit], ["checkout", "--detach", commit]):
        subprocess.run(["git", "-C", REPO] + step, check=True)
    print("[cell 1] Cell 5 is unfinished: it goes on with the code it began with, %s" % commit[:7])
WS = ENV["workstream"]
CFG = os.path.join(WS, "configs", "survey_screen1.json")                       # the screening run's configuration
CHOSEN = os.path.join(WS, "configs", "step2_chosen_nodes_2027-01-01.csv")      # PROVISIONAL (D-295): your working sheet of 15 December, for the trial only; your final list takes its place


def run(script, *args):
    """Run a script of the package in a fresh Python, stream its output, raise if it fails."""
    cmd = [sys.executable, "-u", script] + [str(a) for a in args]
    print("$ python " + " ".join(shlex.quote(c) for c in cmd[2:]), flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=WS, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
        rc = p.wait()
    except KeyboardInterrupt:                           # stopping the cell stops the script too
        p.terminate()
        p.wait()
        raise
    print("[run] exit %d after %.1f min" % (rc, (time.time() - t0) / 60), flush=True)
    if rc != 0:
        raise RuntimeError("%s exited with %d: the reason is above" % (script, rc))


def starting_kernel():
    """The two files step 2 starts from: step 1's fits on the chosen nodes (Cell 3). When step 1 found no kernel there, the pilot
    cell's table and the configured slope, written to RUN. Step 2 refits all of it but the width in focus, 0.080 um in both."""
    if not os.path.exists(S1 + "/scans_pooled.json"):
        raise RuntimeError("run Cell 3 first")
    files, kernels = [S1 + "/calibration_pooled.json", S1 + "/far_fit_pooled.json"], []
    for path in files:
        if os.path.exists(path):
            with open(path) as f:
                kernels.append(json.load(f).get("kernel"))
    if len(kernels) < 2 or not all(kernels):
        files = [RUN + "/start_pilot.json"] * 2
        kernels = [dict(kernel_table_delta_um=[0.0, 0.28, 0.56, 0.84], kernel_table_sigma_um=[0.080, 0.1536, 0.3924, 0.5620],
                        sigma_r0_um=0.080, kernel_continuation="linear", kernel_continuation_slope=0.79)] * 2
        with open(files[0], "w") as f:
            json.dump(dict(kernel=kernels[0]), f)
        print("step 1 found no kernel on these nodes: step 2 starts from the pilot cell's")
    print("starting kernel: widths %s um at %s um from focus, then %.2f um per um" % (
        [round(x, 3) for x in kernels[0]["kernel_table_sigma_um"]], [round(x, 2) for x in kernels[0]["kernel_table_delta_um"]],
        kernels[1]["kernel_continuation_slope"]))
    return files


run("scripts/check_codes.py")

# %% [markdown]
# ## Cell 2: the nodes -- your sheet against the candidates of each cell
# The list is your sheet as read on 1 January 2027: 219 nodes of 24 cells. The row without a cell id (far_5523,
# far_8690, near_4008, near_4025) is counted in cell 541563728, the one cell of the 24 that has these four candidates.
# Expect `[cell 2] 219 nodes of 24 cells: every one a candidate with a scan`. To change the list, edit the CSV and set
# `CHOSEN` to your copy.

# %%
def rows_of(path):
    with open(path, encoding="utf-8-sig") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    return [tuple(int(x) for x in l.split(",")) for l in lines[1:]]


nodes, missing = {}, []
for sid, nid in rows_of(CHOSEN):
    nodes.setdefault(sid, []).append(nid)
for sid, ids in nodes.items():
    cand = "%s/%d/screening/candidates_%d.csv" % (SURVEY, sid, sid)
    scans = "%s/%d/calibration/scans_%d.json" % (SURVEY, sid, sid)
    known = {n for _, n in rows_of(cand)} if os.path.exists(cand) else set()
    missing += ["%d: node %d" % (sid, n) for n in ids if n not in known]
    missing += [] if os.path.exists(scans) else ["%d: no scans file" % sid]
if missing:
    raise RuntimeError("[cell 2] not among the candidates: " + "; ".join(missing))
print("[cell 2] %d nodes of %d cells: every one a candidate with a scan" % (sum(map(len, nodes.values())), len(nodes)))

# %% [markdown]
# ## Cell 3: step 1 on these nodes -- the starting kernel
# The direct fit on the real nodes, as in October, now on the chosen ones only: where step 2 starts from. A cell whose nodes
# stand out from the others' is left out of the fit and named. Expect `pooled near field: 152 of 152 scans taken`, `pooled far
# field: 67 of 67 scans taken`, and at the end the starting kernel: widths that grow with the distance from focus.

# %%
run("scripts/survey_cells.py", "pool", "--out-dir", SURVEY, "--what", "calibration", "--chosen-nodes", CHOSEN,
    "--config-json", CFG)
starting_kernel()

# %% [markdown]
# ## Cell 4: the trial -- six nodes, everything once
# Four near nodes of two cells and two far nodes of one. It runs the whole of step 2 in miniature, to see that it works on
# this machine and how long it takes; its numbers mean nothing. Expect the lines `[step2 ... min]` to end with
# `done -> .../trial/step2.json`.

# %%
TRIAL = RUN + "/trial"
os.makedirs(TRIAL, exist_ok=True)
pick = []
for which, n_cells in (("near", 2), ("far", 1)):        # two nodes a cell, so that one can be kept for validation
    found = 0
    for sid in sorted(nodes, key=lambda s: len(nodes[s])):
        with open("%s/%d/calibration/scans_%d.json" % (SURVEY, sid, sid)) as f:
            sets = {int(s["node_id"]): s["set"] for s in json.load(f)["scans"]}
        mine = [n for n in nodes[sid] if sets.get(n) == which]
        if len(mine) >= 2 and found < n_cells:
            pick += [(sid, n) for n in mine[:2]]
            found += 1
with open(TRIAL + "/trial_nodes.csv", "w") as f:
    f.write("specimen_id,node_id\n" + "".join("%d,%d\n" % p for p in pick))
print("[cell 4] trial nodes:", pick)
CAL, FAR = starting_kernel()
run("scripts/calibrate_step2.py", "run", "--survey-dir", SURVEY, "--chosen-nodes", TRIAL + "/trial_nodes.csv",
    "--calibration", CAL, "--far-fit", FAR,
    "--out", TRIAL, "--workers", WORKERS)

# %% [markdown]
# ## Cell 5: the whole calibration (resumable)
# All 219 nodes. Each line `[step2 ... min]` says which step it is at. If the session closes, run Cells 0 and 1, then this
# cell again. At the end: the three widths and the slope, each with its error. To start over, delete the folder
# `kernel_step2/full` on Drive first.

# %%
os.makedirs(RUN + "/full", exist_ok=True)
if not os.path.exists(STARTED):
    with open(STARTED, "w") as f:
        f.write(subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout)
CAL, FAR = starting_kernel()
run("scripts/calibrate_step2.py", "run", "--survey-dir", SURVEY, "--chosen-nodes", CHOSEN,
    "--calibration", CAL, "--far-fit", FAR,
    "--out", RUN + "/full", "--workers", WORKERS)

# %% [markdown]
# ## Cell 6: the result
# `step2_kernel.png`: the calibrated blur against step 1's, with its error band. `step2_residuals.png`: how much wider or
# narrower the real nodes are than their twins, plane by plane, for the nodes in the fit and for those kept out.
# `step2_cells.png`: the same, cell by cell. The pages `step2_twins_near_*.png` and `step2_twins_far_*.png` show every
# node's widths with its twin's.

# %%
import glob
from IPython.display import Image, display
with open(RUN + "/full/step2.json") as f:
    result = json.load(f)
print(json.dumps(result["kernel"], indent=1))
for name in ("step2_kernel.png", "step2_residuals.png", "step2_cells.png"):
    display(Image(filename=RUN + "/full/figures/" + name))
print(len(glob.glob(RUN + "/full/figures/*.png")), "figures in", RUN + "/full/figures")
