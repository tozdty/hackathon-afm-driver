"""
Problem 2: a stable repulsive regime at the lowest MaxForce.

Repulsive means the phase stays below 90 deg on every pixel (the twin's own rule; attractive_fraction = 0).
On the twin the tip only reaches the repulsive branch above a critical free amplitude, and the force rises with the
free amplitude and with how far the setpoint pushes down.  So the lowest repulsive force sits at the SMALLEST free
amplitude that can be repulsive, with the setpoint just low enough to stay there.

What it does:
  1. Auto Tune etc. (prepare).
  2. Regime map in ONE small held image: start at a moderate free amplitude and a gentle setpoint; lower the setpoint
     ratio block by block until a whole block is repulsive; then raise the free amplitude a step, starting again a
     little above the ratio that worked, ...  Every (amplitude, ratio) that was fully repulsive is a candidate.
     Then refine: a few amplitudes between the last never-repulsive one and the first repulsive one (the force rises
     steeply with the free amplitude: 72 nm gave 83 nN on stiff/soft).
  3. Take the smallest repulsive free amplitude (MaxForce is not available at evaluation), then push the setpoint
     3 % lower for a margin against flipping back.
  4. Final image as a held scan with a watchdog: if a line shows attractive pixels, the next line presses 3 % harder.
     The gain is tuned beforehand on a short separate image, so the final image never touches the ringing gain.

Run:   python p2_repulsive_low_force.py
API key: paste it into API_KEY at the top of afmkit/config.py (one place for all five scripts), or set AFM_KEY.
"""
import numpy as np

from afmkit import config, forcemodel, fuzzy, learned, metrics, recipes
from afmkit.instrument import prepare, restore
from afmkit.runner import run_main

AMPS_NM = (2, 3, 5, 8, 11, 15, 22, 30, 38, 46, 54, 62, 72, 85, 100)    # AC240 equivalent, smallest first
DEFAULT_START_NM = 15         # where the map starts when neither the sample nor the probe has a learned preset
# (the stiff AC55 is repulsive at every amplitude and taps at only 2-3 nN at about 2 nm equivalent, 0.4 nm real)
RATIOS = (0.8, 0.7, 0.6, 0.52, 0.45, 0.38, 0.32, 0.27)
REPULSIVE_MAX_ATTR = 0.02     # a block counts as repulsive if at most 2 % of its pixels are attractive
REPULSIVE_MAX_PHASE = 84.0    # ... and its mean phase is at most this (AC160, Dec 17: a block at 89 deg passed the pixel
                              # test, then went 77-100 % attractive in the final image at another gain and rate)
MARGIN = 0.03                 # final setpoint ratio = found ratio - MARGIN (the watchdog handles the rest)
REFINE_STEPS = 2              # amplitudes tried between the last attractive one and the first repulsive one
MAX_FOUND = 1                 # stop the map at the first (smallest-amplitude) repulsive point
WATCHDOG_MAX_DROP = 0.15      # the watchdog lowers the setpoint ratio by at most this much in total
WATCHDOG_FORCE_GROWTH = 1.25  # ... and only while the force (table, and measured from the lines) stays <= 1.25 x the start
FUZZY_STEP = True             # watchdog push size from fuzzy rules (attractive share x measured force); False = fixed table
WATCHDOG_BASE_LINES = 3       # lines whose measured-force estimates set the start value


class Watchdog:
    """Final-scan guard: attractive pixels on a line -> press a little harder on the next one."""

    def __init__(self, ctx, a0, ratio, log):
        self.ctx, self.a0, self.ratio, self.log = ctx, a0, ratio, log
        self.changes = 0
        self.at_limit = False
        # pressing harder raises the force #2 is scored on (an outside review, Dec 17; twin, case B: 17 pushes took
        # the ratio from 0.75 to 0.25).  The floor: a fixed total drop, and the force table's growth.
        self.floor = max(config.RATIO_MIN, ratio - WATCHDOG_MAX_DROP)
        self.f_start = self.force(ratio)
        self.fm_base, self.fm_max = [], None      # measured-force estimates (forcemodel.predict_force_measured)

    def measured(self, line):
        """Peak-force estimate of one scanned line from what it measured (DMT physics + GP), or None."""
        try:
            return forcemodel.block_force_measured([None, line], self.a0, self.ratio, self.ctx.k, self.ctx.Q,
                                                   self.ctx.probe)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None

    def measured_ok(self, fm):
        """True while the line's measured force is within the growth limit of the first lines' (or unknown)."""
        if fm is None or len(self.fm_base) < WATCHDOG_BASE_LINES:
            return True
        return fm <= WATCHDOG_FORCE_GROWTH * float(np.median(self.fm_base))

    def force(self, ratio):
        return forcemodel.predict_max_force(self.a0, ratio, self.ctx.k, self.ctx.Q, self.ctx.probe)

    def next_ratio(self, step):
        """The ratio after a push of `step`, or None when the floor or the force growth limit forbids it."""
        r = max(self.floor, self.ratio - step)
        if r >= self.ratio - 1e-9:
            return None
        if self.f_start and self.force(r) > WATCHDOG_FORCE_GROWTH * self.f_start:
            # the largest push still inside the force limit, in 0.01 steps
            while r < self.ratio - 0.01 and self.force(r) > WATCHDOG_FORCE_GROWTH * self.f_start:
                r += 0.01
            if self.force(r) > WATCHDOG_FORCE_GROWTH * self.f_start or r >= self.ratio - 1e-9:
                return None
        return r

    def __call__(self, line, history):
        st = line.stats or metrics.line_stats(line, self.a0)
        line.stats = st
        fm = self.measured(line)
        if fm is not None:
            self.fm_max = max(self.fm_max or 0.0, fm)
            if len(self.fm_base) < WATCHDOG_BASE_LINES and self.changes == 0:
                self.fm_base.append(fm)
        if st["attr_frac"] > REPULSIVE_MAX_ATTR and self.ratio > config.RATIO_MIN:
            if not self.measured_ok(fm):
                if not self.at_limit:
                    self.log.note(f"line {line.number}: {st['attr_frac']:.0%} attractive, but its measured force "
                                  f"{fm * 1e9:.1f} nN is already over {WATCHDOG_FORCE_GROWTH}x the start: no push")
                    self.at_limit = True
                return None
            # a mostly attractive line needs a bigger push (0.03 per line was too slow on the AC160 and oscillated)
            if FUZZY_STEP:
                # fuzzy rules (afmkit/fuzzy.py): bigger push for a more attractive line, smaller as the measured force
                # nears the growth limit
                allowed = (WATCHDOG_FORCE_GROWTH * float(np.median(self.fm_base))
                           if fm is not None and len(self.fm_base) >= WATCHDOG_BASE_LINES else None)
                step = fuzzy.setpoint_step(st["attr_frac"], fm / allowed if allowed else None)
                if step < 0.005:
                    return None
            else:
                step = 0.03 if st["attr_frac"] <= 0.2 else (0.06 if st["attr_frac"] <= 0.5 else 0.10)
            r = self.next_ratio(step)
            if r is None:
                if not self.at_limit:
                    self.log.note(f"line {line.number}: {st['attr_frac']:.0%} attractive, but the watchdog is at its "
                                  f"limit (ratio {self.ratio:.2f}, floor {self.floor:.2f}): no further push")
                    self.at_limit = True
                return None
            self.ratio = r
            self.changes += 1
            self.log.note(f"line {line.number}: {st['attr_frac']:.0%} attractive -> ratio {self.ratio:.2f}")
            op = recipes.operating_point(self.ctx, self.a0, self.ratio)
            return {"setpoint_ac": op["setpoint_ac"]}
        return None


def solve(twin, log, opts):
    ctx = prepare(twin, log)
    ctx.delete_runs = getattr(opts, "delete_exploration", False)
    amps = recipes.amp_ladder(ctx, AMPS_NM)
    gain = max(ctx.row["gain_start"] * 2, recipes.explore_gain_floor(ctx))
    # case switch: start the map just below the lowest-force repulsive amplitude seen in training for this sample
    recipes.identify_sample(ctx, log)
    pre = recipes.preset(ctx, "p2")
    src = "the recognised sample"
    if not pre:
        # sample not recognised: the smallest repulsive amplitude of this probe over all training samples
        per = [e.get("p2") for k, e in (learned.get("presets", ctx.probe, default={}) or {}).items()
               if isinstance(e, dict) and e.get("p2")]
        if per:
            pre = min(per, key=lambda e: e["a_eq_nm"])
            src = "this probe (any sample)"
    a_start = AMPS_NM.index(DEFAULT_START_NM)
    if pre:
        below = [i for i, a in enumerate(AMPS_NM) if a <= pre["a_eq_nm"]]
        a_start = max(0, (below[-1] if below else 0) - 1)
        log.note(f"preset for {src}: repulsive from about {pre['a_eq_nm']:.1f} nm (equivalent) in training -> map "
                 f"starts at {AMPS_NM[a_start]} nm")
    state = dict(ai=a_start, ri=0, a0=amps[a_start], found=[], tried=[], refine=[], last_fail_a0=None)

    def cand(a0, ri):
        return recipes.operating_point(ctx, a0, RATIOS[ri], gain=gain)

    def on_block(c, lines, plan):
        a0 = state["a0"]
        st = metrics.block_stats(lines, a_free_m=a0, skip_first=1)
        rep = (st["attr_frac_max"] <= REPULSIVE_MAX_ATTR and st.get("liftoff_frac", 0) < 0.02
               and st["phase_mean"] <= REPULSIVE_MAX_PHASE)
        state["tried"].append(dict(a0_nm=a0 * 1e9, ratio=RATIOS[state["ri"]], attr_frac=st["attr_frac"],
                                   phase=st["phase_mean"], repulsive=rep))
        log.note(f"  A0 {a0 * 1e9:5.1f} nm r {RATIOS[state['ri']]:.2f}: attractive {st['attr_frac']:.0%} "
                 f"(max {st['attr_frac_max']:.0%}), phase {st['phase_mean']:.0f} -> {'REPULSIVE' if rep else '-'}")
        if state["refine"] is not None and state["refine"] and state.get("refining"):
            # refinement: amplitudes between the last attractive one and the first repulsive one
            if rep:
                state["found"].append((a0, RATIOS[state["ri"]]))
                state["refine"] = [a for a in state["refine"] if a < a0]     # only smaller ones are worth trying
            else:
                state["ri"] += 1
                if state["ri"] < len(RATIOS):
                    return [cand(a0, state["ri"])]
                state["refine"] = [a for a in state["refine"] if a > a0]
            state["refine"] = [a for a in state["refine"] if a != a0]
            if not state["refine"]:
                return None
            state["a0"] = state["refine"][0]
            state["ri"] = state["rep_ri"]
            return [cand(state["a0"], state["ri"])]
        if rep:
            state["found"].append((a0, RATIOS[state["ri"]]))
            prev = state["last_fail_a0"]
            lower = []
            if prev is None and state["ai"] > 0:
                # repulsive at the very first amplitude (the preset started the map too high, e.g. the AC55):
                # also try the next smaller amplitude of the ladder
                prev = amps[state["ai"] - 1]
                lower = [prev]
            if prev is None or REFINE_STEPS == 0:
                return None
            # refine: the force rises steeply with the free amplitude, so try a few amplitudes between the last one
            # that never went repulsive and this one (largest-gap halving, smallest first)
            mids = [prev * (a0 / prev) ** ((k + 1) / (REFINE_STEPS + 1)) for k in range(REFINE_STEPS)]
            state["refine"] = lower + mids
            state["refining"] = True
            state["rep_ri"] = max(0, state["ri"] - 1)
            state["a0"] = state["refine"][0]
            state["ri"] = state["rep_ri"]
            log.note("refining between " + ", ".join(f"{m * 1e9:.1f}" for m in state["refine"]) + " nm")
            return [cand(state["a0"], state["ri"])]
        state["ri"] += 1
        if state["ri"] >= len(RATIOS):               # never repulsive at this amplitude: go bigger
            if state["ai"] + 1 >= len(amps):
                return None
            state["last_fail_a0"] = a0
            state["ai"] += 1
            state["a0"] = amps[state["ai"]]
            state["ri"] = 2
        return [cand(state["a0"], state["ri"])]

    recipes.explore(ctx, [cand(amps[a_start], 0)], log, per_block=3, label="p2-map", on_block=on_block,
                    n_lines=400)
    log.set("p2_map", state["tried"])

    if state["found"]:
        # smallest free amplitude first, then the gentlest (highest) ratio.  The energy-balance proxy alone ranked
        # A0 100 nm / r 0.8 above 72 nm / 0.45 and gave 364 nN on the twin (Dec 17, stiff/soft): the force grows
        # with the free amplitude much faster than the proxy says.
        ranked = sorted(state["found"], key=lambda p: (p[0], -p[1]))
        a0, r = ranked[0]
        r = max(config.RATIO_MIN, r - MARGIN)
    else:
        log.note("no fully repulsive point found: using the largest amplitude and a low ratio")
        a0, r = amps[-1], 0.3
    log.note(f"chosen: A0 {a0 * 1e9:.1f} nm, ratio {r:.2f}")

    rate = recipes.final_rate(ctx)
    op = recipes.operating_point(ctx, a0, r, gain=gain, rate=rate)
    # Tune the gain on a short separate image: the GainTuner finds the ringing gain by touching it, and on the twin
    # (Dec 17, stiff/soft, 72 nm) the one ringing line of the final image reached 273 nN against ~80 nN elsewhere.
    # The final image then keeps that gain and only the watchdog acts.
    gain, _ = recipes.tune_gain(ctx, op, log, n_lines=16, rate=rate, gain0=gain, label="p2-gain")
    op["gain"] = gain
    dog = Watchdog(ctx, a0, r, log)
    run_id, m, hs = recipes.final_image(ctx, op, log, rate=rate, controller=dog, label="p2-final")
    restore(twin, ctx)
    attr = [l.stats.get("attr_frac", np.nan) for l in hs.lines]
    return dict(problem=2, final_run=run_id, free_amp_nm=a0 * 1e9, setpoint_ratio_start=r,
                setpoint_ratio_end=dog.ratio, watchdog_changes=dog.changes, watchdog_at_limit=dog.at_limit,
                measured_force_max_nN=dog.fm_max * 1e9 if dog.fm_max else None,
                attractive_fraction_mean=float(np.nanmean(attr)) if attr else None,
                force_proxy_nN=forcemodel.repulsive_force_proxy(a0, r, ctx.k, ctx.Q) * 1e9,
                gain_final=gain, scan_rate=rate, twin_metrics=m, probe=ctx.probe)


def add_args(ap):
    pass


if __name__ == "__main__":
    run_main("p2_repulsive_low_force", solve, add_args, description=__doc__)
