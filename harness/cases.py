"""
cases.py - the test cases the harness sets up, the way the judges would (sample, scan size, probe, tip).

The judges use 5 sets with scan sizes of 200 nm - 2 um; these six cover every sample and probe at least once, and vary
the tip so Problem 5 gets tested.  Case F uses the AC55, which computes about 5x slower: it runs only with --full.
"""
CASES = {
    "A": dict(profile="stiff/soft", scan_size=1e-6, probe="AC240", tip_radius=25e-9, half_angle=20, tip_shape="sphere"),
    "B": dict(profile="lamellar", scan_size=2e-6, probe="AC160", tip_radius=10e-9, half_angle=15, tip_shape="sphere"),
    "C": dict(profile="sinusoidal", scan_size=500e-9, probe="AC240", tip_radius=40e-9, half_angle=25, tip_shape="sphere"),
    "D": dict(profile="blazed", scan_size=200e-9, probe="AC160", tip_radius=15e-9, half_angle=30, tip_shape="punch"),
    "E": dict(profile="TipCheck", scan_size=1e-6, probe="AC240", tip_radius=8e-9, half_angle=20, tip_shape="sphere"),
    "F": dict(profile="flat", scan_size=1e-6, probe="AC55", tip_radius=25e-9, half_angle=20, tip_shape="sphere"),
}
QUICK = ("A", "E")
FULL = ("A", "B", "C", "D", "E", "F")

# the judges' image size for our tests (they may choose others)
POINTS, LINES = 128, 128


def apply_case(twin, case, points=POINTS, lines=LINES):
    """Set the twin up for a case with the FULL client (the judges' job, not the script's)."""
    c = dict(CASES[case])
    scan_size = c.pop("scan_size")
    probe = c.pop("probe")
    twin.set(params={"probe": probe})          # loads the probe's lever and tip values first
    twin.set(params=c, scan={"scan_size": scan_size, "points": points, "lines": lines, "aspect": "1:1"})
    return dict(CASES[case])
