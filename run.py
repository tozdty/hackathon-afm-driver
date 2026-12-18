"""
run.py - a small launcher for the five problem scripts (handy for demos; the scripts also run on their own).

    python run.py                          a menu: pick a problem 1-5
    python run.py 3                        run Problem 3 on the twin as it is set up now
    python run.py 3 --scan-size 1e-6       first set the scan size (metres), then run Problem 3
    python run.py 1 --sample lamellar --probe AC160 --scan-size 2e-6 --points 128
                                           set up a test case like the judges would, then run Problem 1
    python run.py 5 --quiet                options the launcher does not know are passed on to the script

Setting up the case (--sample, --probe, --tip-radius, --half-angle, --tip-shape, --scan-size, --points, --lines) is
what the judges do before they start a script; the scripts themselves never set the sample or the tip and only see
the channels a real AFM has.  The API key comes from afmkit/config.py (API_KEY) or the AFM_KEY environment variable,
as for the scripts.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = {
    1: ("p1_best_image.py", "Best image with MaxForce at or below 10 nN"),
    2: ("p2_repulsive_low_force.py", "Stable repulsive imaging at the lowest force"),
    3: ("p3_fast_attractive.py", "Fastest attractive-mode scan under 10 nN"),
    4: ("p4_gain_tuner.py", "Self-tuning integral gain, line by line"),
    5: ("p5_tip_estimation.py", "Blind tip estimation: radius, half-angle and shape"),
}
SAMPLES = ("stiff/soft", "lamellar", "sinusoidal", "blazed", "flat", "TipCheck")
PROBES = ("AC240", "AC160", "AC55")


def menu():
    print("AFM digital twin - Microscopy Hackathon challenge 3.1")
    for n, (script, what) in SCRIPTS.items():
        print(f"  {n}. {what}  ({script})")
    while True:
        choice = input("Problem to run (1-5, q to quit): ").strip().lower()
        if choice in ("q", "quit", ""):
            sys.exit(0)
        if choice.isdigit() and int(choice) in SCRIPTS:
            return int(choice)
        print("Please type a number from 1 to 5.")


def set_up(a):
    """Set the test case on the twin (only what was asked for), the way the judges would before a run."""
    params = {k: v for k, v in dict(profile=a.sample, tip_radius=a.tip_radius, half_angle=a.half_angle,
                                    tip_shape=a.tip_shape).items() if v is not None}
    scan = {k: v for k, v in dict(scan_size=a.scan_size, points=a.points, lines=a.lines or a.points).items()
            if v is not None}
    if not (params or scan or a.probe):
        return
    sys.path.insert(0, HERE)
    from afmkit import instrument
    twin = instrument.connect(a.url, a.key)
    if a.probe:
        twin.set(params={"probe": a.probe})     # loads the probe's lever and tip first; the script runs Auto Tune
    if params or scan:
        twin.set(params=params or None, scan=dict(scan, aspect="1:1") if scan else None)
    print("twin set up:", ", ".join(f"{k}={v}" for k, v in {**({"probe": a.probe} if a.probe else {}),
                                                         **params, **scan}.items()))


def main():
    ap = argparse.ArgumentParser(description="Run one of the five problem scripts (see the README).")
    ap.add_argument("problem", nargs="?", type=int, choices=sorted(SCRIPTS), help="1-5 (no number: a menu)")
    ap.add_argument("--sample", choices=SAMPLES, help="set the sample before the run")
    ap.add_argument("--probe", choices=PROBES, help="set the probe before the run")
    ap.add_argument("--scan-size", type=float, help="scan size in metres, e.g. 1e-6")
    ap.add_argument("--points", type=int, help="points per line (and lines, unless --lines is given)")
    ap.add_argument("--lines", type=int, help="lines per image")
    ap.add_argument("--tip-radius", type=float, help="tip radius in metres (for testing Problem 5)")
    ap.add_argument("--half-angle", type=float, help="tip half-angle in degrees (for testing Problem 5)")
    ap.add_argument("--tip-shape", choices=("sphere", "punch"), help="tip shape (for testing Problem 5)")
    ap.add_argument("--url", default=None, help="twin address (default: AFM_URL or the hackathon server)")
    ap.add_argument("--key", default=None, help="API key (default: afmkit/config.py API_KEY or AFM_KEY)")
    a, rest = ap.parse_known_args()
    n = a.problem or menu()
    set_up(a)
    script = os.path.join(HERE, SCRIPTS[n][0])
    extra = rest + (["--url", a.url] if a.url else []) + (["--key", a.key] if a.key else [])
    print(f"running Problem {n}: {SCRIPTS[n][1]}")
    sys.exit(subprocess.call([sys.executable, script] + extra, cwd=HERE))


if __name__ == "__main__":
    main()
