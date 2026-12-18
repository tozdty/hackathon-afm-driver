"""
controllers.py - small objects that decide the settings of the next scan line.

A controller is anything callable as  controller(line, history) -> dict | None | STOP.
    line     the LineData just scanned
    history  every LineData of this scan so far (line is the last one)

    GainTuner      Problem 4 (and the final scans of 1-3): finds the integral gain line by line
    BlockPlan      runs a list of candidate settings, a few lines each, in one held image (exploration)
    chain(a, b)    runs a, then lets b change or veto a's answer
"""
import math

import numpy as np

from . import config, metrics
from .heldscan import STOP


def chain(*controllers):
    """Stack controllers: each one sees (and may change) the answer of the ones before it."""
    def run(line, history):
        answer = {}
        for c in controllers:
            a = c(line, history) if not hasattr(c, "refine") else c.refine(line, history, answer)
            if a == STOP:
                return STOP
            if a:
                answer.update(a)
        return answer
    return run


# ---------------------------------------------------------------------------------------------------------------------
# GainTuner
# ---------------------------------------------------------------------------------------------------------------------
class GainTuner:
    """Self-tuning integral gain, line by line ("ramp until ringing, then back off", the operator's rule written down).

    Each line is judged by a cost that needs no Truth:
        cost = err_rel + 2 * tr_rel
    err_rel: amplitude error RMS / setpoint (how hard the loop is working),
    tr_rel:  trace-retrace RMS / height range of the line (how much of the topography is lag).
    and by a ringing flag (the error's spectrum moves to high frequencies, or the error grows while the gain rises).

    Stages
      ramp:  gain *= 1.5 each line while the cost falls and nothing rings
      back:  when ringing appears (or the cost rises), go to 0.6 x that gain
      trim:  small steps (10 %, then smaller) in whichever direction lowers the cost
      settled: the gain changed less than 5 % for 4 lines in a row (the line number is recorded)
    Lift-off (amplitude near the free amplitude on many pixels: the tip lost the surface) raises the gain at once.
    """

    def __init__(self, gain0, gain_max=100.0, gain_min=0.5, a_free_m=None, warmup=1, log=None, ramp=1.5):
        self.gain = float(gain0)
        self.gain_max = gain_max
        self.gain_min = gain_min
        self.a_free_m = a_free_m
        self.warmup = warmup          # lines ignored at the start of the image (start-up transient)
        self.log = log
        self.ramp = ramp
        self.stage = "ramp"
        self.best = None              # (cost, gain)
        self.prev_cost = None
        self.ring_ref = None
        self.err_ref = None
        self.step = 0.10
        self.direction = +1
        self.gains = []               # gain used on every line
        self.settled_at = None
        self.ring_gain = None

    def cost(self, s):
        e = s.get("err_rel", np.nan)
        t = s.get("tr_rel", np.nan)
        e = 0.0 if not np.isfinite(e) else e
        t = 0.0 if not np.isfinite(t) else t
        return e + 2.0 * t

    def _ringing(self, s):
        """Ringing: the amplitude error alternates from pixel to pixel (negative lag-1 autocorrelation), or its power
        moved to high frequencies, while the error is clearly above the best seen."""
        if self.ring_ref is None:
            return False
        worse = s["err_rms"] > 1.3 * self.err_ref
        alternating = s["ac1"] < config.RING_AC1
        high_freq = s["ring"] > max(config.RING_LIMIT, 1.6 * self.ring_ref)
        return worse and (alternating or high_freq)

    def __call__(self, line, history):
        s = metrics.line_stats(line, self.a_free_m)
        line.stats = s
        self.gains.append(self.gain)
        if len(history) <= self.warmup:
            return {"gain": self.gain}
        c = self.cost(s)
        if self.ring_ref is None:
            self.ring_ref, self.err_ref = s["ring"], s["err_rms"]
        else:
            self.ring_ref = min(self.ring_ref, s["ring"]) if not self._ringing(s) else self.ring_ref
            self.err_ref = min(self.err_ref, s["err_rms"])
        ringing = self._ringing(s)
        lifted = s.get("liftoff_frac", 0.0) > 0.15
        old = self.gain

        if self.stage == "ramp":
            if ringing:
                self.ring_gain = self.gain
                self.gain *= 0.6
                self.stage = "trim"
                self.direction = -1
            elif self.prev_cost is not None and c > 1.15 * self.prev_cost and not lifted:
                # got worse without ringing: past the best point
                self.gain /= math.sqrt(self.ramp)
                self.stage = "trim"
                self.direction = -1
            else:
                self.gain *= self.ramp
                if self.gain >= self.gain_max:
                    self.gain = self.gain_max
                    self.stage = "trim"
                    self.direction = -1
        elif self.stage in ("trim", "settled"):
            if ringing:
                self.ring_gain = self.gain if self.ring_gain is None else min(self.ring_gain, self.gain)
                self.gain *= 0.8
                self.direction = -1
            elif lifted:
                self.gain *= 1.2
            else:
                if self.prev_cost is not None and c > self.prev_cost * 1.02:
                    self.direction *= -1
                    self.step = max(self.step * 0.6, 0.02)
                self.gain *= (1 + self.direction * self.step)
            if self.ring_gain:
                self.gain = min(self.gain, 0.85 * self.ring_gain)

        if self.best is None or c < self.best[0]:
            self.best = (c, old)
        self.gain = float(np.clip(self.gain, self.gain_min, self.gain_max))
        self.prev_cost = c

        # settled: |change| < 5 % for SETTLE_LINES lines in a row
        g = self.gains[-config.SETTLE_LINES:] + [self.gain]
        if self.settled_at is None and len(g) > config.SETTLE_LINES and self.stage != "ramp":
            rel = [abs(g[i + 1] - g[i]) / g[i] for i in range(len(g) - 1)]
            if max(rel) < config.SETTLE_TOL:
                self.settled_at = line.number
                self.stage = "settled"
                if self.log:
                    self.log.note(f"gain settled at {self.gain:.2f} on line {line.number}")
        return {"gain": self.gain}


# ---------------------------------------------------------------------------------------------------------------------
# Exploration in blocks of lines
# ---------------------------------------------------------------------------------------------------------------------
class BlockPlan:
    """Scan candidate settings one after another in blocks of `per_block` lines, in ONE held image.

    candidates: list of dicts of scan settings (setpoint_ac, drive_amp, gain, scan_rate ...).
    After the scan, .results is a list of (candidate, [LineData of its block]).
    early_stop(candidate, lines) -> True ends a block early (e.g. the force is clearly too high).
    """

    def __init__(self, candidates, per_block=4, warmup=2, early_stop=None, on_block=None):
        self.cands = list(candidates)
        self.per = per_block
        self.warmup = warmup
        self.early_stop = early_stop
        self.on_block = on_block
        self.i = 0
        self.block = []
        self.results = []
        self.n_warm = 0

    def first_settings(self):
        return {k: v for k, v in self.cands[0].items() if not k.startswith("_")} if self.cands else {}

    def total_lines(self):
        return self.warmup + self.per * len(self.cands) + 1

    def __call__(self, line, history):
        if self.n_warm < self.warmup:
            self.n_warm += 1
            return None
        self.block.append(line)
        done = len(self.block) >= self.per or (self.early_stop and self.early_stop(self.cands[self.i], self.block))
        if not done:
            return None
        self.results.append((self.cands[self.i], self.block))
        if self.on_block:
            extra = self.on_block(self.cands[self.i], self.block, self)
            if extra:
                self.cands.extend(extra)
        self.block = []
        self.i += 1
        if self.i >= len(self.cands):
            return STOP
        return {k: v for k, v in self.cands[self.i].items() if not k.startswith("_")}
