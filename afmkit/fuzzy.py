"""
fuzzy.py - small fuzzy-rule controllers for line-by-line decisions (numpy only).

Each scanned line is described by a few numbers scaled so that 1.0 is "at the limit" (force estimate / 10 nN,
trace-retrace / its limit, predicted error / its limit).  Three fuzzy sets per input (low, medium, high) and a short
rule table turn them into one smooth action, the way an operator would: "if the force or the tracking is near its
limit, ease off; if both are well inside, go faster".  Ji et al. 2026 (fuzzy PI, the design doc's Challenge 4 notes)
uses the same idea for the gain; here it steers the scan rate (#3) and the setpoint (#2).
"""
import numpy as np

LOW_END, MID, HIGH_START = 0.6, 0.85, 1.0      # low: <= 0.6 fully, gone at 0.85; high: from 0.85, full at 1.0


def low(x):
    return float(np.clip((MID - x) / (MID - LOW_END), 0.0, 1.0))


def medium(x):
    if x <= LOW_END or x >= HIGH_START:
        return 0.0
    return float((x - LOW_END) / (MID - LOW_END)) if x <= MID else float((HIGH_START - x) / (HIGH_START - MID))


def high(x):
    return float(np.clip((x - MID) / (HIGH_START - MID), 0.0, 1.0))


def rate_factor(inputs, slow=0.7, fast=1.25, hard=()):
    """Scan-rate multiplier from scaled inputs (each 1.0 = at its limit; None = unknown, left out).  Rules:
    any input high -> slow; any input medium -> hold; all inputs low -> fast.  `hard` holds extra slow-down strengths
    in 0..1 (ringing, lift-off, attractive share falling).  Weighted mean of the three actions (centroid)."""
    xs = [float(x) for x in inputs if x is not None and np.isfinite(x)]
    s_slow = max([high(x) for x in xs] + [float(h) for h in hard] + [0.0])
    s_hold = max([medium(x) for x in xs] + [0.0])
    s_fast = min(low(x) for x in xs) if xs else 0.0
    if not xs:
        return float(slow) if s_slow > 0 else 1.0
    w = s_slow + s_hold + s_fast
    if w <= 0:
        return 1.0
    return float((slow * s_slow + 1.0 * s_hold + fast * s_fast) / w)


def setpoint_step(attractive_share, force_ratio, small=0.03, big=0.10):
    """How much to lower the setpoint ratio after a line with attractive pixels (#2 watchdog).
    attractive_share: fraction of the line in the attractive regime; force_ratio: the line's measured-force estimate /
    the force the watchdog allows (1.0 = at the limit; None = unknown, counted as low).  Rules:
    much attractive (ramp 0.2 -> 0.5) and force low -> big step; some attractive and force low -> small step;
    force medium -> small step; force high -> no step.  Centroid of the three, so the step shrinks smoothly as the force
    nears its limit (the fixed 0.03 / 0.06 / 0.10 table it replaces jumped at 20 % and 50 %)."""
    a = float(attractive_share)
    if a <= 0.01:
        return 0.0
    f = 0.0 if force_ratio is None or not np.isfinite(force_ratio) else float(force_ratio)
    s_much = float(np.clip((a - 0.2) / 0.3, 0.0, 1.0))
    s_big = min(s_much, low(f))
    s_small = max(min(1.0 - s_much, low(f)), medium(f))
    s_none = high(f)
    w = s_big + s_small + s_none
    if w <= 0:
        return 0.0
    return float((big * s_big + small * s_small) / w)


def guard_action(force_ratio, error_ratio, ease_gain=0.8, recover_gain=1.1, max_setpoint_step=0.03):
    """Final-scan guard (#1): (gain multiplier, setpoint-ratio step) after a line.  force_ratio = measured-force
    estimate / 10 nN, error_ratio = trace-retrace / its limit (1.0 = at the limit; None = unknown).  Rules:
    force high -> ease off (lower gain, raise the setpoint ratio a little); force medium -> hold;
    force low and tracking fine -> win back gain that was eased earlier (the caller caps it at the tuned gain);
    force low and tracking poor -> hold (raising the gain past the tuned value could ring)."""
    f = 0.0 if force_ratio is None or not np.isfinite(force_ratio) else float(force_ratio)
    e = 0.0 if error_ratio is None or not np.isfinite(error_ratio) else float(error_ratio)
    s_ease = high(f)
    s_hold = max(medium(f), min(low(f), 1.0 - low(e)))
    s_recover = min(low(f), low(e))
    w = s_ease + s_hold + s_recover
    if w <= 0:
        return 1.0, 0.0
    g = (ease_gain * s_ease + 1.0 * s_hold + recover_gain * s_recover) / w
    return float(g), float(max_setpoint_step * s_ease / w)
