"""
gptuner.py - Problem 4's tuner, the staged version: warm start -> Gaussian process -> fuzzy guard, with the plain
GainTuner (controllers.py) as the last fallback.

Stages, each one a fallback for the next:
  1. Warm start.  The first ID_LINES lines are scanned at a safe start gain.  They are also used to recognise the
     sample (sampleid.py); if it is recognised, the learned gain for that sample x probe (model_params.json
     "presets") becomes the next gain.  Unknown sample or no JSON: the start gain is kept.
  2. Gaussian process.  Every line gives one point (log gain -> cost).  A small GP (numpy, squared-exponential
     kernel) models cost against log gain; the next gain is the one with the lowest  mean - KAPPA x uncertainty
     (try where it looks good or where little is known; the "little is known" bonus fades over 6 lines), inside [gain_min, 0.85 x the ringing gain].
     cost = amplitude error / setpoint + 2 x trace-retrace / height range + 0.02 x SPIDER shift (pixels), averaged over the last two lines, so one
     rough stretch of sample is not mistaken for bad settings (the relative numbers already divide by roughness).
  3. Fuzzy guard (after Ji et al., Ultramicroscopy 2026, fuzzy PI).  The error E and its change dE are scaled to
     -5..+5 with cut-offs learned offline (model_params.json "tuner"); a 3 x 3 rule table says whether the gain may
     go up, down or both on this line, and the step is limited to x0.6 .. x1.5.
        E large, rising   -> must go up         E large, falling -> may not go down
        E small, rising   -> may not go up (the first sign of ringing)
  Ringing (controllers.GainTuner._ringing) caps the gain at once; lift-off raises it.
  Settled: the gain changed less than 5 % for 4 lines in a row; from then on the gain is held (only ringing or
  lift-off move it), so the image does not wander.
If anything in stages 1-3 raises an error, the tuner hands over to the plain GainTuner for the rest of the image.
"""
import math

import numpy as np

from . import config, learned, metrics, sampleid
from .controllers import GainTuner

ID_LINES = 3
KAPPA = 1.0
EXPLORE_POINTS = 6    # the exploration bonus fades to zero over this many GP points
LENGTH = 0.6          # GP length scale in ln(gain) units (x1.8 in gain)
SIGNAL = 0.5          # GP prior standard deviation of the cost
NOISE = 0.15          # GP noise standard deviation (line-to-line scatter of the cost)
STEP_UP, STEP_DOWN = 1.5, 0.6
SHIFT_W = 0.02        # cost per pixel of SPIDER shift (metrics.spider_shift)


class GP1D:
    """A Gaussian process in one variable, numpy only."""

    def __init__(self, length=LENGTH, signal=SIGNAL, noise=NOISE):
        self.l, self.s, self.n = length, signal, noise
        self.x, self.y = [], []

    def add(self, x, y):
        self.x.append(float(x))
        self.y.append(float(y))

    def _k(self, a, b):
        a = np.asarray(a)[:, None]
        b = np.asarray(b)[None, :]
        return self.s ** 2 * np.exp(-0.5 * (a - b) ** 2 / self.l ** 2)

    def predict(self, xs):
        xs = np.asarray(xs, float)
        if not self.x:
            return np.zeros_like(xs), np.full_like(xs, self.s)
        X = np.array(self.x)
        y = np.array(self.y)
        m0 = y.mean()
        K = self._k(X, X) + self.n ** 2 * np.eye(X.size)
        ks = self._k(X, xs)
        alpha = np.linalg.solve(K, y - m0)
        mu = m0 + ks.T @ alpha
        v = np.linalg.solve(K, ks)
        var = np.maximum(self.s ** 2 - np.sum(ks * v, axis=0), 1e-12)
        return mu, np.sqrt(var)


def fuzzy_allow(e_rel, de_rel, cut):
    """The rule table: returns (may_go_down, may_go_up, must_go_up)."""
    e_scale = cut.get("e_scale", 0.2)
    e_small = cut.get("e_small", 0.03)
    de_scale = cut.get("de_scale", 0.05) or 0.05
    E = float(np.clip(5 * (e_rel - e_small) / max(e_scale - e_small, 1e-9), -5, 5))
    dE = float(np.clip(5 * de_rel / de_scale, -5, 5))
    # E is 0 at the training error's 25th percentile (e_small) and 5 at its 90th (e_scale).  "small" was E < -1,
    # which needs a negative RMS error and never fired (found Dec 17); E < 0 = below the 25th percentile.
    big, rising, falling, small = E > 2.5, dE > 1.5, dE < -1.5, E < 0.0
    if big and rising:
        return False, True, True
    if big and falling:
        return False, True, False
    if small and rising:
        return True, False, False
    return True, True, False


class StagedTuner:
    def __init__(self, gain0, probe, gain_max=100.0, gain_min=0.5, a_free_m=None, log=None, use_presets=True,
                 scan_size=1e-6):
        self.scan_size = scan_size
        self.gain = float(gain0)
        self.gain0 = float(gain0)
        self.probe = probe
        self.gain_max, self.gain_min = gain_max, gain_min
        self.a_free_m = a_free_m
        self.log = log
        self.use_presets = use_presets
        self.cut = learned.get("tuner", default={}) or {}
        self.gp = GP1D()
        self.fallback = None
        self.helper = GainTuner(gain0, gain_max=gain_max, a_free_m=a_free_m)   # for its ringing test only
        self.sample = None
        self.stage = "warm"
        self.gains = []
        self.costs = []
        self.errs = []
        self.ring_gain = None
        self.settled_at = None
        self.best = None

    def note(self, msg):
        if self.log:
            self.log.note(msg)

    # -----------------------------------------------------------------------------------------------------------------
    def __call__(self, line, history):
        if self.fallback is not None:
            return self.fallback(line, history)
        try:
            return self._step(line, history)
        except Exception as e:      # never let a bug in the fancy stages stop the image
            self.note(f"staged tuner failed ({e!r}); plain GainTuner takes over at gain {self.gain:.1f}")
            self.stage = "fallback"
            self.fallback = GainTuner(self.gain, gain_max=self.gain_max, a_free_m=self.a_free_m, log=self.log)
            self.fallback.ring_gain = self.ring_gain
            self.fallback.stage = "trim"
            return self.fallback(line, history)

    def _cost(self, s):
        e = s.get("err_rel", np.nan)
        t = s.get("tr_rel", np.nan)
        # + the SPIDER shift (retrace shifted sideways from trace, pixels): an extra sign of slow feedback
        sh = abs(s.get("shift_px", 0.0))
        return (0.0 if not np.isfinite(e) else e) + 2.0 * (0.0 if not np.isfinite(t) else t) + SHIFT_W * sh

    def _step(self, line, history):
        s = metrics.line_stats(line, self.a_free_m)
        line.stats = s
        self.gains.append(self.gain)
        c = self._cost(s)
        self.costs.append(c)
        self.errs.append(s["err_rel"] if np.isfinite(s["err_rel"]) else 0.0)
        n = len(history)
        if n <= 1:                    # start-up transient of the image
            return {"gain": self.gain}

        # ringing check (the GainTuner's rule: error well above the best seen, and alternating or high-frequency)
        h = self.helper
        if h.ring_ref is None:
            h.ring_ref, h.err_ref = s["ring"], s["err_rms"]
        ringing = h._ringing(s)
        if not ringing:
            h.ring_ref = min(h.ring_ref, s["ring"])
        h.err_ref = min(h.err_ref, s["err_rms"])
        lifted = s.get("liftoff_frac", 0.0) > 0.15
        old = self.gain
        if self.best is None or c < self.best[0]:
            self.best = (c, old)

        if ringing:
            self.ring_gain = old if self.ring_gain is None else min(self.ring_gain, old)
            self.gain = old * STEP_DOWN
            self.note(f"line {line.number}: ringing at gain {old:.1f}, cap {0.85 * self.ring_gain:.1f}")
        elif self.stage == "warm":
            if n >= ID_LINES + 1:
                self._warm_start(history)
                self.stage = "gp"
            else:
                return {"gain": self.gain}
        elif self.stage == "settled":
            if lifted:
                self.gain = old * 1.2
                self.stage = "gp"
        else:
            self._gp_step(line, lifted)

        hi = self.gain_max if self.ring_gain is None else min(self.gain_max, 0.85 * self.ring_gain)
        self.gain = float(np.clip(self.gain, self.gain_min, max(hi, self.gain_min)))
        self._check_settled(line)
        return {"gain": self.gain}

    def _warm_start(self, history):
        if not self.use_presets:
            return
        lines = [l for l in history[1:]]
        name, conf, _ = sampleid.classify(lines, scan_size=self.scan_size)
        self.sample = name
        g = learned.get("presets", self.probe, name, "p4", "gain") if name else None
        if g:
            self.note(f"sample looks like {name} ({conf:.0%}): warm-start gain {g:.1f} (was {self.gain:.1f})")
            self.gain = float(g)
        else:
            self.note(f"sample not recognised (best guess {conf:.0%}): keep gain {self.gain:.1f}")

    def _gp_step(self, line, lifted):
        # GP data: average cost of the line and the previous one at the same gain (less terrain noise)
        x = math.log(self.gains[-1])
        y = self.costs[-1] if len(self.costs) < 2 or self.gains[-2] != self.gains[-1] else \
            0.5 * (self.costs[-1] + self.costs[-2])
        self.gp.add(x, y)
        hi = self.gain_max if self.ring_gain is None else min(self.gain_max, 0.85 * self.ring_gain)
        grid = np.linspace(math.log(self.gain_min), math.log(max(hi, self.gain_min * 1.01)), 120)
        # normalise the cost scale so the GP's fixed hyper-parameters fit any sample
        ys = np.array(self.gp.y)
        scale = max(np.std(ys), 0.2 * abs(np.mean(ys)), 1e-6)
        gp = GP1D()
        for xi, yi in zip(self.gp.x, ys):
            gp.add(xi, (yi - ys.mean()) / scale)
        mu, sd = gp.predict(grid)
        kappa = KAPPA * max(0.0, 1.0 - len(self.gp.x) / EXPLORE_POINTS)   # explore first, then settle on the best
        target = float(np.exp(grid[int(np.argmin(mu - kappa * sd))]))
        # fuzzy guard
        de = self.errs[-1] - self.errs[-2] if len(self.errs) > 1 else 0.0
        down_ok, up_ok, must_up = fuzzy_allow(self.errs[-1], de, self.cut)
        if lifted:
            down_ok, must_up = False, True
        g = self.gain
        ratio = target / g
        ratio = min(max(ratio, STEP_DOWN), STEP_UP)
        if not down_ok:
            ratio = max(ratio, 1.0)
        if not up_ok:
            ratio = min(ratio, 1.0)
        if must_up:
            ratio = max(ratio, 1.2)
        self.gain = g * ratio

    def _check_settled(self, line):
        g = self.gains[-config.SETTLE_LINES:] + [self.gain]
        if self.stage == "gp" and len(g) > config.SETTLE_LINES and len(self.gp.x) >= 3:
            rel = [abs(g[i + 1] - g[i]) / g[i] for i in range(len(g) - 1)]
            if max(rel) < config.SETTLE_TOL:
                self.stage = "settled"
                if self.settled_at is None:
                    self.settled_at = line.number
                    self.note(f"gain settled at {self.gain:.2f} on line {line.number}")
