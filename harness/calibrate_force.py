"""
calibrate_force.py - measures the force table the scripts use to predict MaxForce (development only: it reads the
simulation-only MaxForce channel, which the scripts may NOT read at evaluation).

For each probe: Auto Tune, then ONE held image on the stiff/soft sample (1 um, 64 points) that steps through a grid of
free amplitudes x setpoint ratios, 3 lines each.  For every grid point it records the median over the block of the
line maximum of MaxForce (first pixel skipped, as the organizers do), and saves the table to afmkit/force_table.json.
The scripts then use the measured table for that probe instead of the scaled AC240 table.

    python -m harness.calibrate_force --probes AC160 AC240        # about 5 minutes per probe (AC55: about 25)

It changes the sample and probe; it puts the default probe and sample back at the end.
"""
import argparse
import json

import numpy as np

from afm_client import Twin
from afmkit import config, forcemodel, recipes
from afmkit.controllers import BlockPlan
from afmkit.heldscan import HeldScan
from afmkit.instrument import prepare
from afmkit.logbook import Logbook

AMPS_EQ_NM = (10, 15, 20, 27, 34, 41, 48, 55)      # AC240-equivalent free amplitudes
RATIOS = list(forcemodel.RATIOS[::-1])              # 0.9 ... 0.2 (gentle first)


def calibrate(twin, probe, log):
    twin.set(params={"probe": probe})
    twin.set(params={"profile": "stiff/soft"}, scan={"scan_size": 1e-6})
    ctx = prepare(twin, log)
    amps = recipes.amp_ladder(ctx, AMPS_EQ_NM)
    cands = [recipes.operating_point(ctx, a, r, gain=30) for a in amps for r in RATIOS]
    plan = BlockPlan(cands, per_block=3, warmup=2)
    scan = dict(points=64, lines=min(512, plan.total_lines()), scan_rate=2.0)
    scan.update(plan.first_settings())
    hs = HeldScan(twin, scan, plan, channels=("Height", "Amplitude", "Phase", "MaxForce"), log=log,
                  invols=ctx.invols, label=f"calibrate-{probe}")
    hs.run()
    table = {}
    for c, lines in plan.results:
        a0 = ctx.free_amp_m(c["drive_amp"])
        ratio = c["setpoint_ac"] / (c["drive_amp"] * ctx.volts_per_drive)
        fmax = [np.nanmax(np.r_[l.data["MaxForce"]["Trace"][1:], l.data["MaxForce"]["Retrace"][1:]])
                for l in lines[1:]]
        key = f"{a0 * 1e9:.2f}"
        table.setdefault(key, {})[round(ratio, 2)] = float(np.median(fmax)) * 1e9
        log.note(f"{probe}: A0 {a0 * 1e9:5.1f} nm  r {ratio:.2f}  MaxForce line max {np.median(fmax) * 1e9:6.1f} nN")
    # rows in the order of forcemodel.RATIOS
    rows = {a: [row.get(round(float(r), 2), np.nan) for r in forcemodel.RATIOS] for a, row in table.items()}
    rows["0.0"] = [0.0] * len(forcemodel.RATIOS)
    return dict(table=rows, k=ctx.k, Q=ctx.Q, f0=ctx.f0, run=hs.run_id)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", nargs="+", default=["AC240", "AC160"])
    a = ap.parse_args()
    twin = Twin(config.get_url(), key=config.get_key(), timeout=90)
    log = Logbook("calibrate_force")
    data = forcemodel._load_measured()
    for p in a.probes:
        data[p] = calibrate(twin, p, log)
        with open(forcemodel.TABLE_FILE, "w") as f:
            json.dump(data, f, indent=1)
        log.note(f"saved {p} to {forcemodel.TABLE_FILE}")
    twin.set(params={"probe": "AC240", "profile": "stiff/soft"})
    log.close()


if __name__ == "__main__":
    main()
