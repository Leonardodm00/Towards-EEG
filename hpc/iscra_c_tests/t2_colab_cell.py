# -*- coding: ascii -*-
# T2, steps 1 and 2 in Colab -- the sample of about 100 nodes of the pilot within 250 um, and their preparation
# (`clean_cell.py clean --no-clean`, the clear-node path of D-169) timed node by node; T4's image data.
#
# WHERE: the pilot notebook `notebooks/cleaning_pilot_2026-11-14.py` (sci/diameter-pipeline), AFTER its Cells 0, 1
# and 16 (they set SPECIMEN, OUT, ALIGN, CLEAN_CFG, B_GL, MU, WS and the clone). Then, in a new cell:
#
#     import os, subprocess
#     if not os.path.isdir("/content/iscra"):
#         subprocess.run(["git", "clone", "--depth", "1", "-b", "sci/iscra-c-tests",
#                         "https://github.com/Leonardodm00/Towards-EEG.git", "/content/iscra"], check=True)
#     else:
#         subprocess.run(["git", "-C", "/content/iscra", "pull", "--ff-only"], check=True)
#     exec(open("/content/iscra/hpc/iscra_c_tests/t2_colab_cell.py").read())
#
# WHY COLAB: the preparation reads Allen's server (the plane table, the SWC, the crops); davinci's proxy refuses it
# (D-283). The fit itself reads only files, so it runs on davinci (t2_submit.sh), one core per node.
#
# WHAT IT DOES
#   1. the pilot's SWC (allen_image_io.fetch_swc, the file the pipeline reads) into a FRESH crop cache on the
#      runtime's disk, and the sample (t2_sample_nodes.py: D-210's rule, the terciles of Allen's diameter, 33 + 33
#      + 34 nodes, seed 20261213); it stops if the SWC does not give D-210's counts (8496 / 5509);
#   2. the preparation twice, the same command as Cell 20 with these nodes: COLD (every crop downloaded into the
#      empty cache: download + compute) and, with T2_WARM, WARM (the cache full: the compute alone, what a machine
#      with the crops already staged would spend); each node's seconds are read from the log's
#      "node <id>: pilot d ...; <s> s" lines;
#   3. T4: the bytes the cache holds after the cold pass (the image data these nodes read) per node;
#   4. writes into the prepared folder t2_prep_times.csv, t2_machine.json and the examples file, and packs it as
#      OUT/iscra_t2/t2_prep_<S>.tgz -- the file to copy to davinci for step 3 (figures left out).
#
# TIME: about a minute per node cold (Cell 20: 7.7 min for 5 nodes, 2026-11-19), less warm: about 2 to 3 hours for
# both passes. The cache is on the runtime's disk: a new runtime starts the cold pass again.
# SEND BACK: the lines that start with "[t2-colab]" and t2_prep_<S>.tgz (Drive: OUT/iscra_t2/).
# Pure ASCII (hpc-python-compat).
import csv
import json
import os
import platform
import subprocess
import sys
import tarfile
import time

T2_WARM = True                                   # the warm pass (compute alone); False halves the time
T2_SEED = 20261213
T2_N_PER_CLASS = "33,33,34"                      # thin, middle, thick
T2_CACHE = "/content/iscra_t2_cache"             # a FRESH cache: its size after the cold pass is T4's image data
T2_TESTS = "/content/iscra/hpc/iscra_c_tests"

for _name in ("SPECIMEN", "OUT", "ALIGN", "CLEAN_CFG", "B_GL", "MU", "WS"):
    if _name not in globals():
        raise RuntimeError("run Cells 0, 1 and 16 of notebooks/cleaning_pilot_2026-11-14.py first (%s is not set)"
                           % _name)
T2_DIR = OUT + "/iscra_t2"
PREP_COLD, PREP_WARM = T2_DIR + "/prep_cold", T2_DIR + "/prep_warm"
for _d in (T2_DIR, T2_CACHE):
    os.makedirs(_d, exist_ok=True)
if os.listdir(T2_CACHE) and not os.path.exists(PREP_COLD + "/cleaning_%d.json" % SPECIMEN):
    raise RuntimeError("%s is not empty but no cold pass finished: empty it first (T4 measures what the cold pass "
                       "downloads)" % T2_CACHE)


def t2_say(msg):
    print("[t2-colab] " + msg, flush=True)


def run_logged(log_path, *args):
    """A workstream script in a fresh Python (cwd = WS), its output saved to log_path and shown except the
    per-crop download lines (counted); raises on a non-zero exit. Returns (seconds, crops downloaded)."""
    cmd = [sys.executable, "-u"] + [str(a) for a in args]
    t0, fetched = time.time(), 0
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, cwd=WS, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in p.stdout:
                log.write(line)
                if line.startswith("  fetched id="):
                    fetched += 1
                    if fetched % 500 == 0:
                        print("  ... %d crops downloaded" % fetched, flush=True)
                    continue
                print(line, end="", flush=True)
            rc = p.wait()
        except KeyboardInterrupt:
            p.terminate()
            p.wait()
            raise
    if rc != 0:
        raise RuntimeError("%s exited with %d (log: %s)" % (args[0], rc, log_path))
    return time.time() - t0, fetched


# 1. the SWC and the sample
sys.path.insert(0, T2_TESTS)
from t2_prep_log import node_times as _node_times, tree_bytes  # noqa: E402
sys.path.insert(0, os.path.join(WS, "src"))
import allen_image_io as aio                     # noqa: E402
T2_SWC = aio.fetch_swc(int(SPECIMEN), T2_CACHE)
T2_EX = "%s/t2_examples_%d.json" % (T2_DIR, SPECIMEN)
subprocess.run([sys.executable, T2_TESTS + "/t2_sample_nodes.py", "--swc", T2_SWC, "--specimen", str(SPECIMEN),
                "--out", T2_EX, "--seed", str(T2_SEED), "--n-per-class", T2_N_PER_CLASS], check=True)
with open(T2_EX) as f:
    t2_ex = json.load(f)
t2_say("sample: %d nodes %s, thresholds %s um" % (len(t2_ex["example_ids"]), t2_ex["t2"]["n_per_class"],
                                                  ["%.4f" % q for q in t2_ex["t2"]["thresholds_um"]]))

# 2. the preparation, cold then warm (the same command as Cell 20, these nodes)
T2_ARGS = ["scripts/clean_cell.py", "clean", "--specimen", SPECIMEN, "--cache-dir", T2_CACHE, *ALIGN, *CLEAN_CFG,
           "--examples", T2_EX, "--B", B_GL, "--mu", MU, "--no-clean"]
if not os.path.exists(PREP_COLD + "/cleaning_%d.json" % SPECIMEN):
    t_cold, n_fetched = run_logged(T2_DIR + "/prep_cold.log", *T2_ARGS, "--out", PREP_COLD)
    with open(T2_DIR + "/prep_cold_run.json", "w") as f:
        json.dump(dict(seconds=t_cold, crops_downloaded=n_fetched), f)
with open(T2_DIR + "/prep_cold_run.json") as f:
    cold_run = json.load(f)
n_cache_files, cache_bytes = tree_bytes(T2_CACHE)
swc_bytes = os.path.getsize(T2_SWC)
with open(T2_DIR + "/prep_cold.log") as _f:
    cold = _node_times(_f)
warm = {}
if T2_WARM:
    if not os.path.exists(PREP_WARM + "/cleaning_%d.json" % SPECIMEN):
        run_logged(T2_DIR + "/prep_warm.log", *T2_ARGS, "--out", PREP_WARM)
    with open(T2_DIR + "/prep_warm.log") as _f:
        warm = _node_times(_f)
PREP = PREP_WARM if T2_WARM else PREP_COLD

# 3. per-node times, the machine, T4's image data
classes = {int(k): v for k, v in t2_ex["classes"].items()}
with open(PREP + "/t2_prep_times.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["node_id", "class", "t_prep_cold_s", "t_prep_warm_s", "prep_status", "reason"])
    for nid in t2_ex["example_ids"]:
        c = cold.get(nid, ("missing", "", "not in the cold log"))
        ws_ = warm.get(nid, ("missing", "", "")) if T2_WARM else ("", "", "")
        status = (ws_[0] if T2_WARM else c[0]) or "missing"
        w.writerow([nid, classes.get(nid, ""), c[1], ws_[1], status, (ws_[2] if T2_WARM else c[2]) or c[2]])
n_prep = sum(1 for v in (warm if T2_WARM else cold).values() if v[0] == "prepared")


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _mem_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024.0 ** 2, 1)
    except OSError:
        return None


def _commit(path):
    r = subprocess.run(["git", "-C", path, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


img_bytes = cache_bytes - swc_bytes
machine = dict(cpu_model=_cpu_model(), cpus=os.cpu_count(), mem_gb=_mem_gb(), python=sys.version.split()[0],
               ws_commit=_commit(WS), tests_commit=_commit(T2_TESTS), cache_dir=T2_CACHE,
               cache_files=n_cache_files, cache_bytes=cache_bytes, swc_bytes=swc_bytes,
               crops_downloaded=cold_run["crops_downloaded"], cold_seconds=cold_run["seconds"],
               nodes_prepared=n_prep, image_bytes_per_node=(img_bytes / n_prep) if n_prep else None,
               n_250=t2_ex["t2"]["n_250"], date=time.strftime("%Y-%m-%d %H:%M:%S"))
with open(PREP + "/t2_machine.json", "w") as f:
    json.dump(machine, f, indent=1)
with open(T2_EX) as f_in, open(PREP + "/" + os.path.basename(T2_EX), "w") as f_out:
    f_out.write(f_in.read())

# 4. the tarball for davinci (no figures: the fit reads the JSON, the CSV and the node files)
T2_TGZ = "%s/t2_prep_%d.tgz" % (T2_DIR, SPECIMEN)
with tarfile.open(T2_TGZ, "w:gz") as tar:
    for name in sorted(os.listdir(PREP)):
        if not name.endswith(".png"):
            tar.add(os.path.join(PREP, name), arcname=name)


def _stats(vals):
    v = sorted(x for x in vals if isinstance(x, float))
    if not v:
        return "none"
    return "n %d, mean %.1f s, median %.1f s, max %.1f s" % (len(v), sum(v) / len(v), v[len(v) // 2], v[-1])


t2_say("machine: %s, %s CPUs, %s GB; workstream %s, tests %s" % (machine["cpu_model"], machine["cpus"],
                                                                 machine["mem_gb"], machine["ws_commit"],
                                                                 machine["tests_commit"]))
t2_say("cold preparation: %.1f min in all, %d crops downloaded; per node %s"
       % (cold_run["seconds"] / 60, cold_run["crops_downloaded"],
          _stats([v[1] for v in cold.values() if v[0] == "prepared"])))
if T2_WARM:
    t2_say("warm preparation (compute alone): per node %s" % _stats([v[1] for v in warm.values() if v[0] == "prepared"]))
t2_say("prepared %d of %d nodes; dropped: %s" % (n_prep, len(t2_ex["example_ids"]),
       {k: v[2] for k, v in (warm if T2_WARM else cold).items() if v[0] == "dropped"} or "none"))
t2_say("T4 image data: %d files, %.1f MB in the cache (%.1f MB without the SWC), %.2f MB per prepared node; x N_250 "
       "%d = %.2f GB for the pilot (an upper bound: neighbouring nodes share crops)"
       % (n_cache_files, cache_bytes / 1e6, img_bytes / 1e6, (img_bytes / n_prep / 1e6) if n_prep else float("nan"),
          machine["n_250"], (img_bytes / n_prep * machine["n_250"] / 1e9) if n_prep else float("nan")))
t2_say("for davinci: %s (%.1f MB) -> bash t2_submit.sh <that file>" % (T2_TGZ, os.path.getsize(T2_TGZ) / 1e6))
