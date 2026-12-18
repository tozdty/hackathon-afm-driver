"""
run_harness.py - plays the judge: sets up each test case, runs a problem's solve() on a BlindTwin (it cannot see the
case), then grades the result with Truth/MaxForce and writes one row per (problem, case) to results/harness.csv.

    python -m harness.run_harness --problems 1 4 --cases A E          # quick pass
    python -m harness.run_harness --full                              # every problem, every case (hours)
    python -m harness.run_harness --fake --problems 1 2 3 4 5         # offline plumbing test, seconds, no key

The fake twin's numbers mean nothing physically; use it only to check that the code runs.
"""
import argparse
import csv
import importlib
import json
import os
import time
import traceback

from afmkit import config
from afmkit.blind import BlindTwin
from afmkit.logbook import Logbook
from afmkit.runner import default_opts
from harness import cases as C
from harness.scorers import SCORERS

SCRIPTS = {1: "p1_best_image", 2: "p2_repulsive_low_force", 3: "p3_fast_attractive", 4: "p4_gain_tuner",
           5: "p5_tip_estimation"}


def make_twins(fake, case, points=C.POINTS):
    if fake:
        from harness.faketwin import FakeTwin

        class BlindFake(BlindTwin, FakeTwin):
            pass
        c = C.CASES[case]
        kw = dict(profile=c["profile"], probe=c["probe"], tip_radius=c["tip_radius"], half_angle=c["half_angle"],
                  tip_shape=c["tip_shape"], scan_size=c["scan_size"], points=points, lines=points)
        blind = BlindFake(**kw)
        return blind, blind  # the fake keeps hidden channels for the scorer through FakeTwin._call
    from afm_client import Twin
    full = Twin(config.get_url(), key=config.get_key(), timeout=90)
    blind = BlindTwin(config.get_url(), key=config.get_key(), timeout=90)
    return full, blind


class _FakeFull:
    """For the fake twin: the scorer reads hidden channels by going around the BlindTwin filter."""

    def __init__(self, blind):
        self.blind = blind

    def run(self, run_id):
        from harness.faketwin import FakeTwin
        from afm_client import Run
        b = self.blind

        class R(Run):
            def image(self, channel="Height", direction="Trace"):
                r = FakeTwin._call(b, "GET", f"/api/runs/{run_id}/image", params=dict(channel=channel,
                                                                                    direction=direction))
                from afm_client import _f32
                return _f32(r["data"], (r["lines"], r["points"])).astype(float)
        return R(b, run_id)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--cases", nargs="+", default=list(C.QUICK))
    ap.add_argument("--full", action="store_true", help="every case, including the slow AC55 case F")
    ap.add_argument("--fake", action="store_true", help="offline fake twin (plumbing test only)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--points", type=int, default=C.POINTS,
                    help=f"points and lines of the judges' image (default {C.POINTS}; 64 for a quick pass)")
    a = ap.parse_args()
    cases = list(C.FULL) if a.full else a.cases
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "harness_fake.csv" if a.fake else "harness.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "problem", "case", "ok", "wall_s", "score", "result"])
        for case in cases:
            for p in a.problems:
                full, blind = make_twins(a.fake, case, a.points)
                if not a.fake:
                    C.apply_case(full, case, points=a.points, lines=a.points)
                mod = importlib.import_module(SCRIPTS[p])
                log = Logbook(f"harness_p{p}_{case}", a.out)
                t0 = time.time()
                try:
                    res = mod.solve(blind, log, default_opts(run_id=None))
                    scorer_twin = _FakeFull(blind) if a.fake else full
                    sc = SCORERS[p](scorer_twin, res, C.CASES[case],
                                    C.CASES[case]["scan_size"] / a.points)
                    ok = not sc.get("hard_fail", False)
                    log.set("result", res)
                    log.set("score", sc)
                except Exception as e:
                    res, sc, ok = {"error": repr(e)}, {}, False
                    log.note(traceback.format_exc())
                finally:
                    log.close()
                wall = round(time.time() - t0)
                print(f"P{p} case {case}: {'OK ' if ok else 'FAIL'} {wall:5d} s  {json.dumps(sc, default=str)}")
                w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), p, case, ok, wall, json.dumps(sc, default=str),
                            json.dumps({k: v for k, v in res.items() if k != "twin_metrics"}, default=str)])
                f.flush()


if __name__ == "__main__":
    main()
