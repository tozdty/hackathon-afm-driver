"""
collect_tips.py - scans of KNOWN tips for training Problem 5's correction.  Development only (it sets the tip, which
the scripts may never read).

For each random case (probe, sample, scan size, tip radius, half-angle, shape), the harness sets the twin up as the
judges would, Problem 5's own scan (p5_tip_estimation.get_image) runs on a BlindTwin, and the Height trace/retrace,
pixel sizes and the true tip are saved to data/tip_<n>.npz.  harness/train_model.py then fits the correction.

    python -m harness.collect_tips --n 12 --seed 7
"""
import argparse
import json
import os

import numpy as np

from afm_client import Twin
from afmkit import config
from afmkit.blind import BlindTwin
from afmkit.logbook import Logbook
from afmkit.runner import default_opts
from harness.collect_training import DATA
import p5_tip_estimation as p5

SAMPLES = ["TipCheck", "blazed", "lamellar", "stiff/soft", "sinusoidal", "TipCheck"]


def random_case(rng):
    return dict(probe=str(rng.choice(["AC240", "AC160"])), profile=str(rng.choice(SAMPLES)),
                scan_size=float(rng.choice([0.2e-6, 0.5e-6, 1e-6, 2e-6])),
                tip_radius=float(rng.choice([4, 6, 8, 12, 16, 25, 40])) * 1e-9,
                half_angle=float(rng.choice([10, 15, 20, 25, 30, 35])),
                tip_shape=str(rng.choice(["sphere", "punch"])),
                points=int(rng.choice([128, 128, 256])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    full = Twin(config.get_url(), key=config.get_key(), timeout=90)
    blind = BlindTwin(config.get_url(), key=config.get_key(), timeout=90)
    log = Logbook("collect_tips")
    os.makedirs(DATA, exist_ok=True)
    for i in range(a.n):
        c = random_case(rng)
        tag = f"tip_s{a.seed}_{i:02d}"
        if os.path.exists(os.path.join(DATA, tag + ".npz")):
            continue
        try:
            full.reset_parameters()
            full.set(params={"probe": c["probe"]})
            full.set(params=dict(profile=c["profile"], tip_radius=c["tip_radius"], half_angle=c["half_angle"],
                                 tip_shape=c["tip_shape"]),
                     scan=dict(scan_size=c["scan_size"], points=c["points"], lines=c["points"], aspect="1:1"))
            log.note(f"{tag}: {json.dumps(c)}")
            tr, rt, dx, dy, run_id, probe = p5.get_image(blind, log, default_opts(run_id=None))
            np.savez_compressed(os.path.join(DATA, tag + ".npz"), trace=tr, retrace=rt, dx=dx, dy=dy)
            with open(os.path.join(DATA, tag + ".json"), "w") as f:
                json.dump(dict(case=c, run=run_id, probe_seen=probe), f, indent=1)
            res = p5.analyse(tr, rt, dx, dy, probe, log, correct=False)
            log.note(f"{tag}: true {c['tip_radius'] * 1e9:.0f} nm {c['half_angle']} deg {c['tip_shape']}; "
                     f"got {res['radius_nm']:.1f} nm {res['half_angle_deg']:.1f} deg {res['shape']}")
            try:
                full.delete_run(run_id)
            except Exception:
                pass
        except Exception as e:
            log.note(f"FAILED {tag}: {e!r}")
    full.reset_parameters()
    log.close()


if __name__ == "__main__":
    main()
