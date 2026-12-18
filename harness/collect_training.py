"""
collect_training.py - development sweeps for the learned model (harness/train_model.py).  DEVELOPMENT ONLY: it reads
Truth, MaxForce and MinForce, which the scripts may not read at evaluation (allowed for training, Dec 16 email).

For each training case (probe x sample x scan size):
  1. reset the Parameters, load the probe and sample (the judges' job), Auto Tune with afmkit.instrument.prepare;
  2. ONE held image at 64 points that steps through random operating points (free amplitude, setpoint ratio,
     integral gain, scan rate), BLOCK lines each (the first line of a block is a settling line);
  3. save every line, every channel (also Truth, MaxForce, MinForce) and the settings it was scanned with to
     data/train_<probe>_<sample>_<size>_<seed>.npz (+ a .json with the instrument numbers).
The twin keeps only the newest 100 runs, so the data lives in our own files; the runs are deleted on the server.

    python -m harness.collect_training --probes AC240 AC160 --samples all --sizes 0.5 1 2
    python -m harness.collect_training --probes AC55 --samples stiff/soft TipCheck --blocks 20
"""
import argparse
import json
import os
import time

import numpy as np

from afm_client import Twin
from afmkit import config, recipes
from afmkit.heldscan import HeldScan
from afmkit.instrument import prepare
from afmkit.logbook import Logbook

SAMPLES = ["stiff/soft", "lamellar", "sinusoidal", "blazed", "flat", "TipCheck"]
CHANNELS = ("Height", "Amplitude", "Phase", "Deflection", "ZSensor", "Truth", "MaxForce", "MinForce")
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


RANGES = dict(a_eq=(6, 60), ratio=(0.25, 0.92), gain=(2, 95), rate=(0.5, 8))


def random_points(ctx, n, rng, ranges=None):
    """n random operating points: AC240-equivalent free amplitude 6-60 nm (log), ratio 0.25-0.92, gain 2-95 (log),
    rate 0.5-8 Hz (log), unless other ranges are given."""
    rg = dict(RANGES, **(ranges or {}))
    out = []
    for _ in range(n):
        a_eq = float(np.exp(rng.uniform(np.log(rg["a_eq"][0]), np.log(rg["a_eq"][1]))))
        a0 = recipes.amp_ladder(ctx, (a_eq,))[0]
        r = float(rng.uniform(*rg["ratio"]))
        g = float(np.exp(rng.uniform(np.log(rg["gain"][0]), np.log(rg["gain"][1]))))
        rate = float(np.exp(rng.uniform(np.log(rg["rate"][0]), np.log(rg["rate"][1]))))
        op = recipes.operating_point(ctx, a0, r, gain=g, rate=rate)
        op["_a_eq"] = a_eq
        out.append(op)
    return out


class Stepper:
    """Held-scan controller: BLOCK lines per operating point, then the next one; STOP when all are done."""

    def __init__(self, points, block):
        self.points, self.block, self.i, self.n = points, block, 0, 0

    def __call__(self, line, history):
        line.op_index = self.i
        self.n += 1
        if self.n >= self.block:
            self.n = 0
            self.i += 1
            if self.i >= len(self.points):
                return "STOP"
            return recipes.send(self.points[self.i])
        return None


def collect(twin, probe, sample, size, blocks, block_len, seed, log, points=64, ranges=None):
    twin.reset_parameters()
    twin.set(params={"probe": probe})
    twin.set(params={"profile": sample}, scan={"scan_size": size, "points": points, "lines": 64, "aspect": "1:1"})
    ctx = prepare(twin, log)
    rng = np.random.default_rng(seed)
    ops = random_points(ctx, blocks, rng, ranges)
    step = Stepper(ops, block_len)
    lines = min(512, blocks * block_len + 2)
    scan = dict(points=points, lines=lines)
    scan.update(recipes.send(ops[0]))
    hs = HeldScan(twin, scan, step, channels=CHANNELS, log=log, invols=ctx.invols,
                  label=f"train-{probe}-{sample}-{size * 1e9:.0f}")
    t0 = time.time()
    hs.run()
    n = len(hs.lines)
    arr = {}
    for c in CHANNELS:
        for d in ("Trace", "Retrace"):
            arr[f"{c}_{d}"] = np.array([np.asarray(l.data.get(c, {}).get(d, np.full(points, np.nan)), np.float32)
                                        for l in hs.lines])
    keys = ("setpoint_ac", "gain", "drive_amp", "scan_rate")
    for k in keys:
        arr[k] = np.array([float(l.settings.get(k, np.nan)) for l in hs.lines])
    arr["op_index"] = np.array([getattr(l, "op_index", -1) for l in hs.lines])
    arr["row"] = np.array([l.row for l in hs.lines])
    arr["a0_m"] = np.array([ctx.free_amp_m(l.settings["drive_amp"]) for l in hs.lines])
    arr["setpoint_m"] = np.array([l.setpoint_m or np.nan for l in hs.lines])
    tag = f"train_{probe}_{sample.replace('/', '-')}_{size * 1e9:.0f}nm_s{seed}"
    os.makedirs(DATA, exist_ok=True)
    np.savez_compressed(os.path.join(DATA, tag + ".npz"), **arr)
    meta = dict(probe=probe, sample=sample, scan_size=size, points=points, seed=seed, run=hs.run_id, lines=n,
                block_len=block_len, instrument=ctx.describe(), seconds=round(time.time() - t0),
                params=twin.settings().get("params", {}))
    with open(os.path.join(DATA, tag + ".json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    log.note(f"saved {tag}: {n} lines in {time.time() - t0:.0f} s")
    hs.delete()
    return tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", nargs="+", default=["AC240", "AC160"])
    ap.add_argument("--samples", nargs="+", default=["all"])
    ap.add_argument("--sizes", nargs="+", type=float, default=[1.0], help="scan sizes in um")
    ap.add_argument("--blocks", type=int, default=40)
    ap.add_argument("--block-len", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--a-eq", type=float, nargs=2, default=None, help="AC240-equivalent free amplitude range (nm)")
    ap.add_argument("--ratio", type=float, nargs=2, default=None, help="setpoint ratio range")
    ap.add_argument("--gain", type=float, nargs=2, default=None, help="gain range")
    ap.add_argument("--rate", type=float, nargs=2, default=None, help="scan rate range (Hz)")
    a = ap.parse_args()
    samples = SAMPLES if a.samples == ["all"] else a.samples
    twin = Twin(config.get_url(), key=config.get_key(), timeout=90)
    log = Logbook("collect_training")
    seed = a.seed
    for probe in a.probes:
        for size in a.sizes:
            for sample in samples:
                seed += 1
                tag = f"train_{probe}_{sample.replace('/', '-')}_{size * 1e3:.0f}nm_s{seed}"
                if a.skip_existing and os.path.exists(os.path.join(DATA, tag + ".npz")):
                    continue
                try:
                    ranges = {k: v for k, v in dict(a_eq=a.a_eq, ratio=a.ratio, gain=a.gain, rate=a.rate).items() if v}
                    collect(twin, probe, sample, size * 1e-6, a.blocks, a.block_len, seed, log, ranges=ranges)
                except Exception as e:  # keep going: one failed case must not lose the night's sweep
                    log.note(f"FAILED {probe} {sample} {size}: {e!r}")
    twin.reset_parameters()
    log.close()


if __name__ == "__main__":
    main()
