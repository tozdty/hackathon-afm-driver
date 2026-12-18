"""
logbook.py - records what a script did, so every decision can be checked later.

One folder per script run (results/<problem>_<time>/) with
    log.txt        what happened, in plain words
    lines.csv      every scanned line: its settings and the twin's metrics
    summary.json   the result and the instrument numbers
    *.npz          images the script saved
"""
import json
import os
import time

import numpy as np


class Logbook:
    def __init__(self, name, folder="results", quiet=False):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = os.path.join(folder, f"{name}_{stamp}")
        os.makedirs(self.dir, exist_ok=True)
        self.quiet = quiet
        self.summary = {"name": name, "started": stamp}
        self._lines = open(os.path.join(self.dir, "lines.csv"), "w")
        self._lines.write("label,number,row,setpoint_ac,gain,drive_amp,scan_rate,error_rms,trace_retrace_rms,"
                          "phase_mean,attractive_fraction,next_changes\n")
        self._text = open(os.path.join(self.dir, "log.txt"), "w")

    def note(self, msg):
        msg = f"[{time.strftime('%H:%M:%S')}] {msg}"
        if not self.quiet:
            print(msg, flush=True)
        self._text.write(msg + "\n")
        self._text.flush()

    def line(self, label, ld, changes):
        s, m = ld.settings, ld.metrics
        row = [label, ld.number, ld.row, s.get("setpoint_ac"), s.get("gain"), s.get("drive_amp"), s.get("scan_rate"),
               m.get("error_rms"), m.get("trace_retrace_rms"), m.get("phase_mean"), m.get("attractive_fraction"),
               json.dumps(changes).replace(",", ";")]
        self._lines.write(",".join("" if v is None else str(v) for v in row) + "\n")
        self._lines.flush()

    def set(self, key, value):
        self.summary[key] = value

    def save_arrays(self, name, **arrays):
        np.savez_compressed(os.path.join(self.dir, f"{name}.npz"), **arrays)

    def close(self):
        with open(os.path.join(self.dir, "summary.json"), "w") as f:
            json.dump(self.summary, f, indent=2, default=_jsonable)
        self._lines.close()
        self._text.close()
        return self.dir


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
