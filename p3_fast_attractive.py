"""
Problem 3: the fastest attractive-mode scan that still reaches the fidelity threshold, with MaxForce under 10 nN.

What it does:
  1. Auto Tune etc. (prepare), then find an attractive operating point: a few lines each at the default point
     (15 nm AC240-equivalent free amplitude, setpoint 80 %), then the points that were attractive at low force in
     training (model_params.json "attractive_points"), then fallbacks; the first block with >= 95 % attractive pixels
     and a mean phase >= 93 deg wins.  (The AC160 is repulsive at small amplitudes; it needs a larger one.)
  2. Baseline: tune the gain at 1 Hz and record how well the loop tracks there (trace-retrace difference).
  3. Rate ladder in ONE held image: 1 -> 1.5 -> 2.2 -> 3.3 -> 5 -> 7.5 -> 10 Hz, a few lines per step, with the gain
     raised in proportion to the rate (capped below the ringing gain).  A step passes while
        trace-retrace RMS <= TR_FACTOR x baseline (+0.3 nm), no ringing, no lift-off, still attractive.
     Two failures in a row end the ladder.
     If the learned Truth-free quality model (afmkit/quality.py) beat trace-retrace alone on held-out twin runs, a
     step must also keep its predicted Height-vs-Truth error within 1.3x the 1 Hz value + 0.3 nm.
  4. The final image at the fastest passing rate, at the judges' scan size, points and lines.  With --adaptive the
     rate then changes line by line (x1.15 after a good line, x0.75 after a bad one, up to 1.5x the ladder's rate).

The organizers' fidelity is Height vs Truth (plane fit, RMS); its threshold is not published.  Truth is not available
at evaluation, so the trace-retrace difference stands in for it (it grows as the loop falls behind).  TR_FACTOR sets
how much worse than the slow scan we accept (--tr-factor; smaller = safer fidelity, slower scan).

Run:   python p3_fast_attractive.py [--tr-factor 1.6]
API key: paste it into API_KEY at the top of afmkit/config.py (one place for all five scripts), or set AFM_KEY.
"""
import numpy as np

from afmkit import config, forcemodel, fuzzy, learned, metrics, quality, recipes
from afmkit.instrument import prepare, restore
from afmkit.runner import run_main

A0_NM = 15         # AC240-equivalent free amplitude (first choice: worked on the AC240)
RATIO = 0.8
# tried after the learned attractive points (model_params.json "attractive_points"), if those are missing or fail
FALLBACK_POINTS = ((20, 0.6), (25, 0.45), (30, 0.35), (10, 0.8), (35, 0.6))
GENTLE_AMPS_NM = (1.5, 2.5, 4, 6)   # AC240-equivalent; last resort when no attractive point is under 10 nN
ATTR_PHASE_DEG = 93.0   # an attractive block: >= 95 % attractive pixels and mean phase >= this
RATES = (1.0, 1.5, 2.2, 3.3, 5.0, 7.5, 10.0)
TR_FACTOR = 1.6
TR_ADD_NM = 0.3
Q_FACTOR, Q_ADD_NM = 1.3, 0.3          # learned quality guard: predicted error <= 1.3 x the 1 Hz value + 0.3 nm
RATE_UP, RATE_DOWN = 1.15, 0.75        # adaptive final scan: x1.15 after a good line, x0.75 after a bad one
# fuzzy controller: setpoint-ratio step per line when the force is high at the slowest rate.  Off: on the twin (Dec 18,
# case B, AC160) easing the ratio from 0.5 to 0.85 flipped the image to the repulsive regime (6 % attractive)
RATIO_EASE_STEP = 0.0
RATIO_EASE_MAX = 0.85
FUZZY_RATE = True                     # final image steered line by line by fuzzy rules, starting at the ladder's rate
FUZZY_MAX_UP = 1.5                    # ... and never faster than 1.5x the fastest rate the ladder passed
GENTLER_FALLBACK = True               # when every rate fails on force, try a higher ratio / lower gain
ATTR_FORCE_MARGIN = 0.9               # gain-aware attractive force (90 % quantile) kept under 0.9 x the 10 nN cap


def quality_model_ok():
    """Use the learned Truth-free error prediction only if it beat trace-retrace alone on held-out twin runs."""
    h = learned.get("quality", "holdout") or {}
    return h.get("spearman", 0) >= 0.5 and h.get("spearman", 0) > h.get("spearman_tr_only", 1)


def block_quality(lines, a0):
    vals = [quality.predicted_error_nm(quality.quality_features(l, a0)) for l in lines[1:]]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


class AdaptiveRate:
    """Smartscan-style final scan: the rate changes line by line (the twin applies it at once).  After a line that
    passes the ladder's test (trace-retrace within the limit, no ringing, no lift-off, attractive, and the learned
    quality guard when available) the rate goes up x1.15; after one that fails it goes down x0.75.  It never goes
    above r_max or below r_min.  The gain follows the rate (gain per Hz from the ladder), capped below ringing."""

    def __init__(self, a0, rate, gain, gain_per_hz, gain_cap, tr_limit, q_limit, r_min, r_max, log):
        self.a0, self.rate, self.gain = a0, rate, gain
        self.gph, self.cap, self.tr_limit, self.q_limit = gain_per_hz, gain_cap, tr_limit, q_limit
        self.r_min, self.r_max, self.log = r_min, r_max, log
        self.rates = []

    def __call__(self, line, history):
        self.rates.append(self.rate)
        if len(history) <= 1:
            return None
        st = metrics.line_stats(line, self.a0)
        line.stats = st
        ok = (st["tr_rms"] <= self.tr_limit and st["ac1"] > config.RING_AC1 and st.get("liftoff_frac", 0) < 0.05
              and st["attr_frac"] >= 0.95)
        if ok and self.q_limit is not None:
            pe = quality.predicted_error_nm(quality.quality_features(line, self.a0))
            ok = pe is None or pe <= self.q_limit
        new = self.rate * (RATE_UP if ok else RATE_DOWN)
        new = float(np.clip(new, self.r_min, self.r_max))
        if abs(new - self.rate) < 1e-9:
            return None
        self.rate = new
        self.gain = float(min(self.cap, max(0.5, self.gph * new)))
        return {"scan_rate": self.rate, "gain": self.gain}

    def scan_time(self, n_lines):
        r = self.rates + [self.rate] * max(0, n_lines - len(self.rates))
        return float(np.sum(1.0 / np.array(r[:n_lines])))


class FuzzyRate:
    """Dynamic scan rate for the final image, decided line by line by fuzzy rules (afmkit/fuzzy.py): each line's
    measured-force estimate (/ 10 nN), trace-retrace (/ its limit) and, when available, learned error prediction (/ its
    limit) are rated low, medium or high; any high -> slow down (x0.7), any medium -> hold, all low -> speed up
    (x1.25), blended smoothly.  Ringing, lift-off or a falling attractive share also slow it down.  The gain follows
    the rate (same gain per tip speed), never below what the tip speed needs and never above the ringing and
    attractive-force caps.  It replaces the rate ladder, whose fast test blocks are part of the image and can spike
    over 10 nN (the author, Dec 17)."""

    def __init__(self, ctx, a0, ratio, rate, gain, tr_limit, q_limit, r_min, r_max, ring_cap, log, free_v=None):
        self.ctx, self.a0, self.ratio, self.log = ctx, a0, ratio, log
        self.free_v, self.eased = free_v, 0
        self.changed_last = False
        self.rate, self.gain, self.gain0 = rate, gain, gain
        self.tr_limit, self.q_limit, self.ring_cap = tr_limit, q_limit, ring_cap
        self.r_min, self.r_max = r_min, r_max
        self.rates, self.forces = [], []

    def gain_for(self, rate):
        # the gain stays at the ladder's (the twin rings at about the same gain whatever the rate; scaling it with the
        # rate rang on case C, Dec 18: tr 0.03 -> 2.2 nm at gain 47), raised only to the tip-speed floor
        g = max(self.gain0, recipes.min_gain_for_rate(self.ctx, rate))
        caps = [c for c in (self.ring_cap, forcemodel.max_gain_attractive(
            self.ctx.probe, self.a0, self.ratio, rate, self.ctx.scan_size, ATTR_FORCE_MARGIN * config.FORCE_CAP))
            if c]
        return float(max(0.5, min([g] + caps))) if caps else float(g)

    def __call__(self, line, history):
        self.rates.append(self.rate)
        if len(history) <= 1:
            return None
        st = metrics.line_stats(line, self.a0)
        line.stats = st
        fm = forcemodel.block_force_measured([None, line], self.a0, self.ratio, self.ctx.k, self.ctx.Q, self.ctx.probe)
        if fm is not None:
            self.forces.append(fm)
        pe = None
        if self.q_limit is not None:
            pe = quality.predicted_error_nm(quality.quality_features(line, self.a0))
        inputs = [fm / config.FORCE_CAP if fm is not None else None, st["tr_rms"] / self.tr_limit,
                  pe / self.q_limit if pe is not None and self.q_limit else None]
        hard = [1.0 if st["ac1"] <= config.RING_AC1 else 0.0, 1.0 if st.get("liftoff_frac", 0) >= 0.05 else 0.0,
                float(np.clip((0.97 - st["attr_frac"]) / 0.05, 0.0, 1.0))]
        if self.changed_last:
            # the line right after a change carries the loop's transient (the ladder skips it too, skip_first=1):
            # it may only slow the scan down (force, ringing), never speed it up or hold it on a tracking spike
            factor = min(1.0, fuzzy.rate_factor([inputs[0]], hard=hard[:1]))
        else:
            factor = fuzzy.rate_factor(inputs, hard=hard)
        new = float(np.clip(self.rate * factor, self.r_min, self.r_max))
        # the gain the tip speed needs must stay under the caps: otherwise the rate is too fast for this probe and size
        while new > self.r_min and recipes.min_gain_for_rate(self.ctx, new) > (self.ring_cap or 1e9):
            new = max(self.r_min, new * 0.9)
        out = {}
        # at the slowest rate and the force still high: tap more lightly (higher setpoint ratio, up to RATIO_EASE_MAX)
        s_force = fuzzy.high(fm / config.FORCE_CAP) if fm is not None else 0.0
        if (RATIO_EASE_STEP > 0 and s_force > 0 and new <= self.r_min * 1.001 and self.free_v
                and self.ratio < RATIO_EASE_MAX):
            self.ratio = min(RATIO_EASE_MAX, self.ratio + RATIO_EASE_STEP * s_force)
            out["setpoint_ac"] = self.ratio * self.free_v
            self.eased += 1
        if abs(new - self.rate) >= 0.02 * self.rate:
            self.rate, self.gain = new, self.gain_for(new)
            out.update({"scan_rate": self.rate, "gain": self.gain})
        self.changed_last = bool(out)
        return out or None

    def scan_time(self, n_lines):
        r = self.rates + [self.rate] * max(0, n_lines - len(self.rates))
        return float(np.sum(1.0 / np.array(r[:n_lines])))


def attractive_candidates(ctx):
    """(a_eq_nm, ratio, force_estimate_nN, source) in the order to try them.  The learned attractive points carry
    their own force estimate (from attractive lines only); the default and the fallbacks must be under the 10 nN
    limit by the general force table (which also holds repulsive lines, so it is on the high side here)."""
    def table_ok(a, r):
        return recipes.predicted_force(ctx, recipes.amp_ladder(ctx, (a,))[0], r) <= config.FORCE_CAP

    pts = [(A0_NM, RATIO, None, "default")] if table_ok(A0_NM, RATIO) else []
    learned_pts = []
    for d in learned.get("attractive_points", ctx.probe, default=None) or []:
        a, r = float(d["a_eq_nm"]), float(d["ratio"])
        f = float(d["force75_nN"])
        # the point's own 75th-percentile force ignores the gain; the gain-aware 90 % quantile at the lowest gain the
        # slowest rate allows is the least this point can cost (an outside review, Dec 17).  The larger one counts.
        fg = forcemodel.predict_attractive_force(ctx.probe, recipes.amp_ladder(ctx, (a,))[0], r,
                                                 recipes.min_gain_for_rate(ctx, RATES[0]), RATES[0], ctx.scan_size)
        if fg is not None:
            f = max(f, fg * 1e9)
        learned_pts.append((a, r, f, "learned"))
    # points expected under the cap first (stable sort keeps the training order within each group)
    learned_pts.sort(key=lambda p: p[2] > ATTR_FORCE_MARGIN * config.FORCE_CAP * 1e9)
    pts += learned_pts
    pts += [(a, r, None, "fallback") for a, r in FALLBACK_POINTS if table_ok(a, r)]
    out, seen = [], set()
    for p in pts:
        key = (round(p[0]), round(p[1], 2))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def find_attractive_point(ctx, log, pts):
    """Scan the candidate points in one held image (a few lines each, slow and gentle) and keep the first one that is
    clearly attractive.  On the AC240 the default point (15 nm eq, 0.8) is attractive; on the AC160 small amplitudes
    are always repulsive and attractive imaging needs a larger free amplitude (training data); on the AC55 no
    attractive point under 10 nN was found in training (unverified whether one exists)."""
    cands_meta = attractive_candidates(ctx)
    g = recipes.explore_gain_floor(ctx)
    g = max(g, min(ctx.row["gain_start"], recipes.safe_gain(ctx)))
    cands = []
    for a, r, f, src in cands_meta:
        c = recipes.operating_point(ctx, recipes.amp_ladder(ctx, (a,))[0], r, gain=g)
        c["_meta"] = (a, r, f, src)
        cands.append(c)
    found = {}

    def on_block(cand, lines, plan):
        st = metrics.block_stats(lines, a_free_m=ctx.free_amp_m(cand["drive_amp"]), skip_first=1)
        ok = (st["attr_frac"] >= 0.95 and st["phase_mean"] >= ATTR_PHASE_DEG and st.get("liftoff_frac", 0) < 0.05
              and st["ac1"] > config.RING_AC1)
        log.note(f"  attractive test: drive {cand['drive_amp']:.3f} setpoint {cand['setpoint_ac']:.3f} V: "
                 f"attractive {st['attr_frac']:.0%}, phase {st['phase_mean']:.0f} deg -> {'yes' if ok else 'no'}")
        if ok and "first" not in found:
            found["first"] = cand
            del plan.cands[plan.i + 1:]
        return None

    res = recipes.explore(ctx, cands, log, per_block=4, points=pts, label="p3-attractive",
                          on_block=on_block) if cands else []
    if "first" in found:
        sent = found["first"]
        best = next(c for c in cands if recipes.send(c) == sent)
        return best["_meta"], True
    # nothing clearly attractive (the stiff AC55 is repulsive at every point tried in training): keep at least the
    # force limit.  The most attractive block among the points expected under 10 nN, else the gentlest point known.
    def expected(meta):
        a, r, f, _ = meta
        return f if f is not None else recipes.predicted_force(ctx, recipes.amp_ladder(ctx, (a,))[0], r) * 1e9

    safe = [(c, st) for c, st, _ in res if "_meta" in c and expected(c["_meta"]) <= config.FORCE_CAP * 1e9]
    if safe:
        c, st = max(safe, key=lambda t: (t[1]["attr_frac"], t[1]["phase_mean"]))
        return c["_meta"], False
    gentle = min(((a, r) for a in GENTLE_AMPS_NM for r in (0.85, 0.75)),
                 key=lambda p: recipes.predicted_force(ctx, recipes.amp_ladder(ctx, (p[0],))[0], p[1]))
    log.note("no attractive point under the force limit: using the gentlest known point (repulsive)")
    return (gentle[0], gentle[1], None, "gentlest"), False


def gentler_point(ctx, log, a0, ratio, best, pts, judge):
    """After every rate failed only on force: the same free amplitude and rate with a higher setpoint ratio (less
    squeeze) and/or a lower gain, kept only if it stays attractive, passes the tracking test and is under the limit
    by the measured-force check.  Returns (settings, ratio) or None.  Twin, Dec 17, case B (AC160 lamellar 2 um): the
    gentlest ladder block was 11.3 nN, and the gain-aware model says the gain alone barely moves the AC160's force."""
    rate, g = best["scan_rate"], best["gain"]
    g_low = max(0.6 * g, recipes.min_gain_for_rate(ctx, rate))
    tries = []
    for r2 in (ratio + 0.1, ratio + 0.2, ratio + 0.3):
        if r2 > 0.9:
            break
        for g2 in (g, g_low) if g_low < g - 1e-6 else (g,):
            tries.append(recipes.operating_point(ctx, a0, round(r2, 2), gain=g2, rate=rate))
    if not tries:
        return None
    hit = {}

    def on_block(sent, lines, plan):
        cand = tries[plan.i]                     # the plan holds the sent settings, without our '_' keys
        st = metrics.block_stats(lines, a_free_m=a0, skip_first=1)
        ok, _ = judge(cand, st, None)
        fm = forcemodel.block_force_measured(lines, a0, cand["_ratio"], ctx.k, ctx.Q, ctx.probe)
        safe = fm is None or fm <= config.FORCE_CAP
        log.note(f"  gentler: ratio {cand['_ratio']:.2f} gain {cand['gain']:.1f}: attractive {st['attr_frac']:.0%}, "
                 f"tr {st['tr_rms'] * 1e9:.2f} nm, measured-force estimate "
                 + (f"{fm * 1e9:.1f} nN" if fm is not None else "n/a") + f" -> {'ok' if ok and safe else 'no'}")
        if ok and safe and "first" not in hit:
            hit["first"] = cand
            del plan.cands[plan.i + 1:]
        return None

    recipes.explore(ctx, tries, log, per_block=4, points=pts, label="p3-gentler", on_block=on_block)
    if "first" in hit:
        c = hit["first"]
        log.note(f"gentler attractive point under the limit: ratio {c['_ratio']:.2f}, gain {c['gain']:.1f}")
        return c, c["_ratio"]
    log.note("no gentler attractive point under the limit: keeping the gentlest ladder block")
    return None


def solve(twin, log, opts):
    ctx = prepare(twin, log)
    ctx.delete_runs = getattr(opts, "delete_exploration", False)
    tr_factor = getattr(opts, "tr_factor", None) or TR_FACTOR
    # which sample?  A recognised sample other than TipCheck may scan faster (config.GAIN_PER_SPEED_RECOGNISED)
    recipes.identify_sample(ctx, log)
    pts = min(ctx.points, 256)  # calibrate at (up to) the final pixel count: tracking depends on it
    (a_eq, ratio, f_learned, src), attractive = find_attractive_point(ctx, log, pts)
    a0 = recipes.amp_ladder(ctx, (a_eq,))[0]
    f_pred = (f_learned * 1e-9) if f_learned is not None else recipes.predicted_force(ctx, a0, ratio)
    log.note(f"attractive operating point ({src}{'' if attractive else ', NOT clearly attractive'}): A0 "
             f"{a0 * 1e9:.1f} nm ({a_eq:.1f} nm AC240-equivalent), ratio {ratio}, "
             f"expected max force {f_pred * 1e9:.1f} nN")

    # 1. baseline at the slowest rate
    base = recipes.operating_point(ctx, a0, ratio, gain=ctx.row["gain_start"], rate=RATES[0])
    g1, tuner = recipes.tune_gain(ctx, base, log, n_lines=16, points=pts, rate=RATES[0], label="p3-gain@1Hz")
    ring1 = tuner.ring_gain


    # 2. rate ladder
    g_force1 = forcemodel.max_gain_attractive(ctx.probe, a0, ratio, RATES[0], ctx.scan_size,
                                              ATTR_FORCE_MARGIN * config.FORCE_CAP)
    point_can_be_safe = g_force1 is not None and g_force1 >= recipes.min_gain_for_rate(ctx, RATES[0])
    if g_force1 is not None:
        log.note(f"gain-aware force: at 1 Hz the gain may go up to {g_force1:.1f} for a predicted max force under "
                 f"{ATTR_FORCE_MARGIN * config.FORCE_CAP * 1e9:.0f} nN"
                 + ("" if point_can_be_safe else " - below what the tip speed needs, so no gain keeps this point safe"))
    cands = []
    for r in RATES:
        for gmul in (1.0, 0.6):
            g = g1 * (r / RATES[0]) * gmul
            # the loop rings at about the same gain whatever the scan rate (twin, Dec 17: rang at 50.6 at 1 Hz and at
            # 60 at 2.2 Hz), so the cap does not grow with the rate.  When the 1 Hz tuning never rang, the tuned gain
            # itself is the cap (twin, Dec 18, case C: without it the gain went 35 -> 53 -> 78 and rang from 1.5 Hz,
            # where with a cap of 40 the ladder passed 10 Hz)
            g = min(g, (0.8 * ring1 if ring1 else g1) * gmul)
            g = float(np.clip(g, 0.5, ctx.row["gain_max"]))
            # tip-speed rule (config.GAIN_PER_SPEED): too little gain for the speed crashes the tip into tall
            # features, and MaxForce cannot be seen at evaluation.  Raise the gain to the floor if the cap allows;
            # otherwise this rate is too fast for this probe and scan size.
            g_need = recipes.min_gain_for_rate(ctx, r)
            cap = 0.8 * ring1 if ring1 else ctx.row["gain_max"]
            if g_need > cap:
                continue
            g = max(g, g_need)
            # force: in the attractive regime more gain means more force (gain-aware model, train_model.py
            # fit_attractive_force).  Keep the gain under the force limit when the point can be under it at all;
            # a rate whose tip speed needs more gain than that is skipped.
            g_force = forcemodel.max_gain_attractive(ctx.probe, a0, ratio, r, ctx.scan_size,
                                                     ATTR_FORCE_MARGIN * config.FORCE_CAP)
            if g_force is not None and point_can_be_safe:
                if g_need > g_force:
                    continue
                g = min(g, g_force)
            cands.append(recipes.operating_point(ctx, a0, ratio, gain=g, rate=r))

    state = dict(base_tr=None, base_q=None, fails=0, passed=[], limit=None, q_limit=None, force_only=[])
    use_q = quality_model_ok()

    def judge(c, st, q):
        if state["base_tr"] is None:
            state["base_tr"] = st["tr_rms"]
            state["base_q"] = q
        limit = max(tr_factor * state["base_tr"], state["base_tr"] + TR_ADD_NM * 1e-9)
        state["limit"] = limit
        ok = (st["tr_rms"] <= limit and st["ac1"] > config.RING_AC1 and st.get("liftoff_frac", 0) < 0.05
              and st["attr_frac"] >= 0.95)
        if use_q and q is not None and state["base_q"] is not None:
            state["q_limit"] = Q_FACTOR * state["base_q"] + Q_ADD_NM
            ok = ok and q <= state["q_limit"]
        return ok, limit

    def on_block(cand, lines, plan):
        st = metrics.block_stats(lines, a_free_m=a0, skip_first=1)
        q = block_quality(lines, a0) if use_q else None
        ok, limit = judge(cand, st, q)
        # second force check from what the block measured (forcemodel.block_force_measured): a rate whose block
        # looks over the limit fails like a rate that tracks badly
        fm = forcemodel.block_force_measured(lines, a0, ratio, ctx.k, ctx.Q, ctx.probe)
        if fm is not None and fm > config.FORCE_CAP:
            log.note(f"  measured-force estimate {fm * 1e9:.1f} nN is over the limit")
            if ok:
                state["force_only"].append((cand, st, fm))     # good in every other way
            ok = False
        log.note(f"  {cand['scan_rate']:4.1f} Hz gain {cand['gain']:5.1f}: tr {st['tr_rms'] * 1e9:.2f} nm "
                 f"(limit {limit * 1e9:.2f}), attractive {st['attr_frac']:.0%}, ac1 {st['ac1']:.2f}"
                 + (f", predicted error {q:.2f} nm" if q is not None else "") + f" -> {'pass' if ok else 'fail'}")
        if ok:
            state["passed"].append((cand, st))
        # a rate fails only if both of its gains failed
        rate_done = cand is plan.cands[plan.i] and plan.i % 2 == 1
        if rate_done:
            this_rate = [p for p in state["passed"] if p[0]["scan_rate"] == cand["scan_rate"]]
            state["fails"] = 0 if this_rate else state["fails"] + 1
            if state["fails"] >= 2:
                del plan.cands[plan.i + 1:]
        return None

    if cands:
        recipes.explore(ctx, cands, log, per_block=4, points=pts, label="p3-ladder", on_block=on_block)
    if state["passed"]:
        fastest = max(p[0]["scan_rate"] for p in state["passed"])
        at = [p for p in state["passed"] if p[0]["scan_rate"] == fastest]
        # the lowest gain whose tracking is close to the best: in the attractive regime more gain means more force
        # (AC160 training lines at 1-2 um: 7-8 nN at a gain per tip speed of 8-14, 10-13 nN at 25-50; twin test,
        # case B: gain 39.7 gave 10.5 nN where 23.8 tracked almost as well)
        tr_best = min(p[1]["tr_rms"] for p in at)
        close = [p for p in at if p[1]["tr_rms"] <= 1.2 * tr_best + 0.05e-9]
        best, st = min(close, key=lambda p: p[0]["gain"])
    elif state["force_only"]:
        # every rate failed only on force (the AC160 is attractive only near 10 nN): the gentlest of those blocks,
        # not the 1 Hz baseline, whose tuned gain is higher (twin, Dec 17, case B: 10.7 nN at gain 25.9 vs 12.3 nN
        # at 43.2).  Then try gentler versions of it: a higher setpoint ratio (less squeeze) and a lower gain.
        best, st, fm = min(state["force_only"], key=lambda t: t[2])
        log.note(f"every rate is over the force limit by the measured check: the gentlest block is used "
                 f"({best['scan_rate']} Hz, gain {best['gain']:.1f}, {fm * 1e9:.1f} nN)")
        if GENTLER_FALLBACK:
            g2 = gentler_point(ctx, log, a0, ratio, best, pts, judge)
            if g2 is not None:
                best, ratio = g2
    else:
        best = dict(base, gain=g1)
    rate = best["scan_rate"]
    f_gain = forcemodel.predict_attractive_force(ctx.probe, a0, ratio, best["gain"], rate, ctx.scan_size)
    if f_gain is not None:
        f_pred = max(f_pred, f_gain)
        log.note(f"predicted max force at gain {best['gain']:.1f}, {rate} Hz: {f_gain * 1e9:.1f} nN (gain-aware, 90 %)")

    if not cands:
        log.note("no rate in the ladder is safe for this scan size: the 1 Hz baseline is used")
    # 3. final image: the fuzzy-rule rate controller from the ladder's rate (default), one fixed rate (--ladder), or
    # (--adaptive) the older two-rule controller
    ctl = None
    if FUZZY_RATE and not getattr(opts, "ladder", False) and state["limit"] is not None:
        cap = 0.8 * ring1 if ring1 else ctx.row["gain_max"]
        ctl = FuzzyRate(ctx, a0, ratio, rate, best["gain"], state["limit"], state["q_limit"], RATES[0],
                        min(RATES[-1], rate * FUZZY_MAX_UP), cap, log, free_v=best["setpoint_ac"] / ratio)
        run_id, m, _ = recipes.final_image(ctx, best, log, rate=rate, controller=ctl, label="p3-final-fuzzy")
        scan_time = ctl.scan_time(ctx.lines)
        fmax = max(ctl.forces) if ctl.forces else None
        log.note(f"fuzzy rate: {min(ctl.rates):.2f}-{max(ctl.rates):.2f} Hz, scan time {scan_time:.1f} s "
                 f"(fixed {rate} Hz: {ctx.lines / rate:.1f} s)"
                 + (f", largest line force estimate {fmax * 1e9:.1f} nN" if fmax is not None else "")
                 + (f", setpoint ratio eased {ctl.eased}x to {ctl.ratio:.2f}" if ctl.eased else ""))
        if fmax is not None:
            f_pred = max(f_pred, fmax)
    elif getattr(opts, "adaptive", False) and state["limit"] is not None:
        r_max = min(RATES[-1], rate * 1.5)
        cap = 0.8 * ring1 if ring1 else ctx.row["gain_max"]
        ctl = AdaptiveRate(a0, rate, best["gain"], best["gain"] / rate, cap, state["limit"], state["q_limit"],
                           r_min=RATES[0], r_max=r_max, log=log)
        run_id, m, _ = recipes.final_image(ctx, best, log, rate=rate, controller=ctl, label="p3-final-adaptive")
        scan_time = ctl.scan_time(ctx.lines)
        log.note(f"adaptive rate: {min(ctl.rates):.2f}-{max(ctl.rates):.2f} Hz, scan time {scan_time:.1f} s "
                 f"(fixed {rate} Hz: {ctx.lines / rate:.1f} s)")
    else:
        run_id, m, _ = recipes.final_image(ctx, best, log, rate=rate, label="p3-final")
        scan_time = ctx.lines / rate
    restore(twin, ctx)
    return dict(problem=3, final_run=run_id, scan_rate=rate, scan_time_s=scan_time, gain=best["gain"],
                controller="fuzzy" if isinstance(ctl, FuzzyRate) else ("adaptive" if ctl else "fixed"),
                rate_min=min(ctl.rates) if ctl and ctl.rates else rate,
                rate_max=max(ctl.rates) if ctl and ctl.rates else rate,
                final_setpoint_ratio=ctl.ratio if isinstance(ctl, FuzzyRate) else ratio,
                adaptive=bool(getattr(opts, "adaptive", False)), quality_guard=use_q,
                free_amp_nm=a0 * 1e9, setpoint_ratio=ratio, attractive_found=attractive,
                predicted_max_force_nN=f_pred * 1e9, force_limit_expected_met=bool(f_pred <= config.FORCE_CAP),
                twin_metrics=m, probe=ctx.probe)


def add_args(ap):
    ap.add_argument("--tr-factor", type=float, default=None,
                    help=f"accepted trace-retrace growth over the 1 Hz baseline (default {TR_FACTOR})")
    ap.add_argument("--ladder", action="store_true",
                    help="use the old rate ladder instead of the fuzzy-rule rate controller (FUZZY_RATE)")
    ap.add_argument("--adaptive", action="store_true",
                    help="final scan with the rate adapted line by line (Smartscan-style) instead of one fixed rate")


if __name__ == "__main__":
    run_main("p3_fast_attractive", solve, add_args, description=__doc__)
