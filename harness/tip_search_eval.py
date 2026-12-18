"""
Offline check of Problem 5's candidate-tip search (afmkit/tipsearch.py) on the saved scans of known tips.

    python -m harness.tip_search_eval [folder ...]        (default: data and data_fresh)

For each scan it runs p5_tip_estimation.analyse with and without the search and prints the true radius, the
estimate before the search, the knee, the combined radius and its range, then the median radius errors.  Note: the
known tips in data/ trained the learned correction, so their "before" numbers are in-sample (optimistic); the scans
in data_fresh/ were never used for training.
"""
import glob
import json
import os
import sys

import numpy as np

import p5_tip_estimation as p5
from afmkit.logbook import Logbook

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(folders):
    quiet = Logbook("tip_search_eval", "/tmp", quiet=True)
    for folder in folders:
        rows = []
        for path in sorted(glob.glob(os.path.join(folder, "tip_*.npz"))):
            d = np.load(path)
            with open(path[:-4] + ".json") as f:
                c = json.load(f)["case"]
            res = p5.analyse(d["trace"], d["retrace"], float(d["dx"]), float(d["dy"]), c["probe"], quiet)
            t = c["tip_radius"] * 1e9
            s = res.get("search") or {}
            before = s.get("estimate_before_nm", res["radius_nm"])
            knee = s.get("knee_nm", float("nan"))
            bump = (res.get("bump") or {}).get("radius_nm", float("nan"))
            lo, hi = res.get("radius_range_nm") or (float("nan"), float("nan"))
            rows.append((t, before, knee, res["radius_nm"], lo, hi))
            print(f"{os.path.basename(path)}  {c['tip_shape']:6s} true {t:5.1f}  before {before:5.1f}  knee {knee:5.1f}"
                  f"  bump {bump:5.1f}  final {res['radius_nm']:5.1f}  range {lo:5.1f}-{hi:5.1f}  ({res['confidence']})", flush=True)
        if not rows:
            continue
        a = np.array(rows)
        e = lambda col: np.abs(a[:, col] - a[:, 0]) / a[:, 0]
        inside = np.mean((a[:, 0] >= a[:, 4]) & (a[:, 0] <= a[:, 5]))
        print(f"{folder}: {len(a)} scans, median radius error before {np.median(e(1)):.0%}, knee {np.median(e(2)):.0%}, "
              f"final {np.median(e(3)):.0%}; within 50 %: {np.sum(e(3) < 0.5)}/{len(a)}; "
              f"true radius inside the range: {inside:.0%}")
    quiet.close()


if __name__ == "__main__":
    main(sys.argv[1:] or [os.path.join(ROOT, "data"), os.path.join(ROOT, "data_fresh")])
