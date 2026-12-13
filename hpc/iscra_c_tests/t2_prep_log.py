"""t2_prep_log.py -- what T2's Colab cell reads from a `clean_cell.py clean` log, and the size of a folder.

clean_cell.py (sci/diameter-pipeline, Block 36) prints one line per node of the work list, ending in the node's
seconds (pass 1, the pilot, plus pass 2, the patch, line and noise):
    [HH:MM:SS +   39.2 s] node 8: pilot d 0.600 um, mu 1.611 /um, k* 0 (converged); 9 planes ...; 15.4 s
    [HH:MM:SS +   40.0 s] node 9: dropped (ValueError: a one-node stretch) in 0.3 s
Pure standard library. Pure ASCII, LF line endings (hpc-python-compat).
"""
import os
import re

NODE_OK = re.compile(r"\] node (\d+): pilot d .*; ([0-9.]+) s\s*$")
NODE_DROP = re.compile(r"\] node (\d+): dropped \((.*)\) in ([0-9.]+) s\s*$")


def node_times(lines):
    """{node_id: (status 'prepared' | 'dropped', seconds, reason)} from the lines of a clean log (an iterable
    of str, e.g. an open file). A node met twice keeps its last line."""
    out = {}
    for line in lines:
        m = NODE_OK.search(line)
        if m:
            out[int(m.group(1))] = ("prepared", float(m.group(2)), "")
            continue
        m = NODE_DROP.search(line)
        if m:
            out[int(m.group(1))] = ("dropped", float(m.group(3)), m.group(2))
    return out


def tree_bytes(path):
    """(files, bytes) under path, symbolic links not followed."""
    n, b = 0, 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            p = os.path.join(root, name)
            if not os.path.islink(p):
                n += 1
                b += os.path.getsize(p)
    return n, b
