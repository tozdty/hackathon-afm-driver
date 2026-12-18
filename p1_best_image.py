"""
Problem 1: the best image with MaxForce at or below 10 nN.

What it does (about 3-6 minutes of computing for a 128 x 128 final image on the AC240):
  1. Auto Tune, recognise the probe, measure the free amplitude and nm-per-volt (afmkit.instrument.prepare).
     Recognise the sample from a few gentle lines (afmkit.sampleid); its learned preset joins the list below.
  2. Make a short list of operating points (free amplitude x setpoint ratio) whose PREDICTED peak force stays under
     7 nN (afmkit.forcemodel, calibrated on the twin; MaxForce itself is not available at evaluation).
  3. Try every operating point for a few lines of ONE small held image, and score each with numbers a real AFM has:
     trace-retrace difference (lag), amplitude error, lift-off, phase flips (regime changes); when the learned
     Truth-free quality model (afmkit.quality) beat trace-retrace on held-out runs, its predicted error ranks first.
  4. Tune the integral gain at the winner (GainTuner: ramp until ringing, back off).
  5. Scan the final image at the judges' scan size, points and lines, slowly enough to track.

Run:   python p1_best_image.py            (AFM_KEY must be set; see README)
API key: paste it into API_KEY at the top of afmkit/config.py (one place for all five scripts), or set AFM_KEY.
"""
import numpy as np

from afmkit import config, forcemodel, fuzzy, learned, metrics, quality, recipes
from afmkit.instrument import prepare, restore
from afmkit.runner import run_main

# AC240-equivalent free amplitudes (nm) and setpoint ratios to try; scaled for other probes
AMPS_NM = (10, 15, 20, 25)   # kept below ~27 nm: at 34 nm the AC240 jumps to 20+ nN
RATIOS = (0.55, 0.7, 0.85)


def score(stats):
    """Lower is better.  No Truth needed: lag + loop error + losing the surface + regime changes."""
    s = 2.0 * stats["tr_rel"] + stats["err_rel"]
    s += 2.0 * stats.get("liftoff_frac", 0.0)
    s += 0.05 * stats["flips"]
    mixed = min(stats["attr_frac"], 1 - stats["attr_frac"])     # 0 = one clean regime, 0.5 = half and half
    s += 0.5 * mixed
    return float(s)


def use_quality_model():
    """Rank by the learned Truth-free error prediction only if it beat trace-retrace alone on held-out twin runs."""
    h = learned.get("quality", "holdout") or {}
    return h.get("spearman", 0) >= 0.5 and h.get("spearman", 0) > h.get("spearman_tr_only", 1)


def predicted_block_error(lines, a0):
    vals = []
    for l in lines[1:]:
        e = quality.predicted_error_nm(quality.quality_features(l, a0))
        if e is not None:
            vals.append(e)
    return float(np.mean(vals)) if vals else None


FINAL_FORCE_CHECK = True     # re-check the force at the tuned gain before the final image (recipes.final_gain_force_check)
# exploration points whose measured-force estimate is above this go last.  An 8 nN margin was tried after the
# judging-style run (Dec 18, case R3, stiff/soft 1 um AC160): it moved #1 from a point estimated at 9.6 nN (2 spike
# pixels, 137 nN) to one estimated at 5.9 nN (A0 2 nm) that spiked on 55 pixels up to 68,570 nN, so it is not used.
MEASURED_LIMIT = 10e-9
FUZZY_GUARD = True          # final image as a held scan with the fuzzy force guard (FinalGuard); False = plain scan
GUARD_BASE_LINES = 3        # lines whose trace-retrace sets the tracking reference
GUARD_TR_FACTOR = 1.6       # tracking "at the limit" = 1.6 x the reference
GUARD_MAX_RATIO = 0.9       # the guard never raises the setpoint ratio past this
GUARD_MAX_RISE = 0.1        # ... nor by more than this in total (a big change can flip the regime mid-image)
TINY_AMPS_NM = (1.5, 2.5, 4, 6, 8)   # AC240-equivalent, used only when no usual point is predicted safe


def candidates(ctx):
    out = []
    pre = recipes.preset(ctx, "p1")
    if pre:
        # the learned best point for this sample x probe goes first (checked against the force model again here)
        a0 = recipes.amp_ladder(ctx, (pre["a_eq_nm"],))[0]
        f = recipes.predicted_force(ctx, a0, pre["ratio"])
        if f <= config.FORCE_TARGET and pre["a_eq_nm"] * (1 - pre["ratio"]) <= config.SQUEEZE_MAX_NM:
            out.append(recipes.operating_point(ctx, a0, pre["ratio"], gain=pre["gain"], _force=f, _preset=True))
    for a_nm, a0 in zip(AMPS_NM, recipes.amp_ladder(ctx, AMPS_NM)):
        for r in RATIOS:
            if a_nm * (1 - r) > config.SQUEEZE_MAX_NM:   # wall spikes on tall features (config.SQUEEZE_MAX_NM)
                continue
            f = recipes.predicted_force(ctx, a0, r)
            if f <= config.FORCE_TARGET:
                out.append(recipes.operating_point(ctx, a0, r, gain=ctx.row["gain_start"] * 2, _force=f))
    if len(out) < 3:
        # (almost) nothing predicted under the 7 nN target (the stiff AC55 taps at 8-9 nN even at ~1 nm free
        # amplitude, the AC160 at 7-9 nN from ~5 nm; a learned preset alone is not enough to choose from):
        # add the gentlest points we know, smallest free amplitudes first, those under the 10 nN limit preferred
        gentle = []
        for a_nm in TINY_AMPS_NM:
            a0 = recipes.amp_ladder(ctx, (a_nm,))[0]
            for r in (0.85, 0.75):
                f = recipes.predicted_force(ctx, a0, r)
                gentle.append(recipes.operating_point(ctx, a0, r, gain=ctx.row["gain_start"] * 2, _force=f))
        gentle.sort(key=lambda c: c["_force"])
        under = [c for c in gentle if c["_force"] <= config.FORCE_CAP]
        have = {(round(c["_a0"] * 1e10), round(c["_ratio"], 2)) for c in out}
        out += [c for c in (under[:6] if under else gentle[:3])
                if (round(c["_a0"] * 1e10), round(c["_ratio"], 2)) not in have]
    return out


class FinalGuard:
    """Fuzzy final-scan guard (the author, Dec 17): after every line of the final image, the line's measured-force
    estimate (forcemodel, DMT physics + GP, / 10 nN) and its trace-retrace (/ 1.6 x the first lines' value) go through
    fuzzy.guard_action.  Force high -> lower the gain (never below what the tip speed needs) and, once the gain is at
    that floor, raise the setpoint ratio a little (gentler tapping); force medium -> hold; force low and tracking fine
    -> win back the eased gain, never above the tuned gain (which sits just under ringing)."""

    def __init__(self, ctx, settings, rate, log):
        self.ctx, self.log = ctx, log
        self.a0, self.ratio = settings["_a0"], settings["_ratio"]
        self.free_v = settings["setpoint_ac"] / settings["_ratio"]
        self.g_top = float(settings["gain"])
        self.g_min = min(self.g_top, recipes.min_gain_for_rate(ctx, rate))
        self.gain = self.g_top
        self.trs, self.forces, self.changes = [], [], 0
        self.missing = 0                            # lines without a measured-force estimate
        self.tr_limit = None
        self.ratio_max = max(self.ratio, min(GUARD_MAX_RATIO, self.ratio + GUARD_MAX_RISE))

    def __call__(self, line, history):
        if len(history) <= 1:                       # the first line carries the approach transient
            return None
        st = metrics.line_stats(line, self.a0)
        fm = forcemodel.block_force_measured([None, line], self.a0, self.ratio, self.ctx.k, self.ctx.Q,
                                             self.ctx.probe)
        if fm is not None:
            self.forces.append(fm)
        else:
            # no estimate for this line: nothing to steer by, so hold the settings (the result is then reported as
            # "estimated", not "verified")
            self.missing += 1
            return None
        if self.tr_limit is None:
            self.trs.append(st["tr_rms"])
            if len(self.trs) >= GUARD_BASE_LINES:
                self.tr_limit = max(GUARD_TR_FACTOR * float(np.median(self.trs)), 1e-10)
        e = st["tr_rms"] / self.tr_limit if self.tr_limit else None
        gf, dr = fuzzy.guard_action(fm / config.FORCE_CAP if fm is not None else None, e)
        # (a ringing rule was tried here: on the twin, case B, it eased the gain 17 times between 60 and 80 and the
        # image came out 2.98 nm from Truth against 2.83 nm without the guard, so the guard acts on force only)
        new_g = float(np.clip(self.gain * gf, self.g_min, self.g_top))
        out = {}
        if abs(new_g - self.gain) > 0.02 * self.gain:
            self.gain = new_g
            out["gain"] = new_g
        # the setpoint moves only once the gain cannot ease any further
        if dr > 0 and self.gain <= self.g_min * 1.001 and self.ratio < self.ratio_max:
            self.ratio = min(self.ratio_max, self.ratio + dr)
            out["setpoint_ac"] = self.ratio * self.free_v
        if out:
            self.changes += 1
        return out or None

    def summary(self):
        return dict(guard_changes=self.changes, guard_final_gain=self.gain, guard_final_ratio=self.ratio,
                    guard_max_force_estimate_nN=max(self.forces) * 1e9 if self.forces else None)


GENTLER_TRIES = ((0.0, 0.1), (0.7, 0.0), (0.7, 0.1), (0.5, 0.0))   # (free-amplitude factor or 0 = same, ratio rise)


def final_force_safety(ctx, best, log, rate):
    """The final settings and how sure we are that they stay under 10 nN (an outside review, Dec 18: "verified safe",
    "estimated safe" and "no safe point" must not be reported alike).  Returns (settings, gain, status):
      verified       the measured-force estimate of lines scanned at these settings is under the limit
      estimated      no measured-force estimate was possible; only the settings-only force table says it is safe
      no_safe_point  every gain, and every gentler setting tried (higher setpoint ratio, smaller free amplitude), was
                     over the limit by the measured-force check; the gentlest one is used and the result says so."""
    gain, fm = recipes.final_gain_force_check(ctx, best, log, rate, label="p1-force-check")
    best = dict(best, gain=gain)
    if fm is None:
        return best, gain, "estimated"
    best["_force_measured"] = fm
    if fm <= config.FORCE_CAP:
        return best, gain, "verified"
    gentlest = (fm, best, gain)
    for fa, dr in GENTLER_TRIES:
        a0 = best["_a0"] * (fa or 1.0)
        r = min(config.RATIO_MAX - 0.02, best["_ratio"] + dr)
        cand = recipes.operating_point(ctx, a0, r, gain=gain, rate=rate)
        log.note(f"no gain is under 10 nN: trying gentler settings, A0 {a0 * 1e9:.1f} nm, ratio {r:.2f}")
        g2, fm2 = recipes.final_gain_force_check(ctx, cand, log, rate, label="p1-force-gentler")
        cand = dict(cand, gain=g2)
        if fm2 is None:
            continue
        cand["_force_measured"] = fm2
        cand["_force"] = recipes.predicted_force(ctx, a0, r)
        if fm2 <= config.FORCE_CAP:
            log.note(f"gentler settings pass: {fm2 * 1e9:.1f} nN")
            return cand, g2, "verified"
        if fm2 < gentlest[0]:
            gentlest = (fm2, cand, g2)
    fm, best, gain = gentlest
    log.note(f"WARNING: no setting tried is under 10 nN by the measured-force check (lowest {fm * 1e9:.1f} nN)")
    return best, gain, "no_safe_point"


def solve(twin, log, opts):
    ctx = prepare(twin, log)
    ctx.delete_runs = getattr(opts, "delete_exploration", False)

    # 0. which sample is it?  (learned presets; None = general defaults)
    recipes.identify_sample(ctx, log)

    # 1. explore the operating points
    cands = candidates(ctx)
    log.note(f"{len(cands)} operating points under the predicted force limit")
    found = recipes.explore(ctx, cands, log, per_block=4, label="p1-explore")
    table = []
    by_quality = use_quality_model()
    for c, st, lines in found:
        pe = predicted_block_error(lines, c["_a0"]) if by_quality else None
        # second force check, from what the block MEASURED (DMT physics + GP on the leftover, forcemodel.py): on the
        # fresh test runs it caught the AC240 spikes the settings-only table missed.  Both must pass.
        fm = forcemodel.block_force_measured(lines, c["_a0"], c["_ratio"], ctx.k, ctx.Q, ctx.probe)
        c["_force_measured"] = fm
        table.append(dict(a0_nm=c["_a0"] * 1e9, ratio=c["_ratio"], force_pred_nN=c["_force"] * 1e9,
                          force_measured_nN=fm * 1e9 if fm is not None else None,
                          score=score(st), predicted_err_nm=pe, tr_rms_nm=st["tr_rms"] * 1e9, err_rel=st["err_rel"],
                          attr_frac=st["attr_frac"], liftoff=st.get("liftoff_frac", 0), preset=c.get("_preset", False)))
        log.note(f"  A0 {c['_a0'] * 1e9:5.1f} nm  r {c['_ratio']:.2f}  score {table[-1]['score']:.3f}  "
                 f"tr {st['tr_rms'] * 1e9:.2f} nm  attractive {st['attr_frac']:.0%}"
                 + (f"  predicted error {pe:.2f} nm" if pe is not None else "")
                 + (f"  measured-force estimate {fm * 1e9:.1f} nN" if fm is not None else ""))
    if by_quality and all(t["predicted_err_nm"] is not None for t in table):
        # learned error first; the instrument score breaks near-ties and still punishes lift-off and mixed regimes
        keys = [t["predicted_err_nm"] * (1 + 0.5 * t["score"]) for t in table]
        log.note("ranking by the learned Truth-free error prediction (quality model)")
    else:
        keys = [t["score"] for t in table]
    # blocks whose measured-force estimate is over the limit go last (if every block is, the lowest estimate wins)
    over = [t["force_measured_nN"] is not None and t["force_measured_nN"] > MEASURED_LIMIT * 1e9 for t in table]
    if any(over) and not all(over):
        log.note(f"{sum(over)} of {len(over)} points over {MEASURED_LIMIT * 1e9:.0f} nN by the measured-force check: "
                 "not used")
        keys = [k + (1e9 if o else 0.0) for k, o in zip(keys, over)]
    elif all(over) and over:
        log.note("every point is over the limit by the measured-force check: the lowest estimate is used")
        keys = [t["force_measured_nN"] for t in table]
    best_i = int(np.argmin(keys))
    best = found[best_i][0]
    log.set("p1_candidates", table)

    # 2. tune the gain at the final scan rate
    rate = recipes.final_rate(ctx)
    gain, tuner = recipes.tune_gain(ctx, best, log, n_lines=20, rate=rate, gain0=best.get("gain"), label="p1-gain")
    best = dict(best, gain=gain)
    # 2b. the force at the gain actually used: a few lines at the final rate, gain lowered if over the limit, then
    # gentler settings if no gain passes (force_safety: "verified" / "estimated" / "no_safe_point")
    status = "estimated"
    if FINAL_FORCE_CHECK:
        best, gain, status = final_force_safety(ctx, best, log, rate)

    # 3. final image
    guard = FinalGuard(ctx, best, rate, log) if FUZZY_GUARD else None
    run_id, m, _ = recipes.final_image(ctx, best, log, rate=rate, controller=guard, label="p1-final")
    extra = guard.summary() if guard else {}
    if guard:
        log.note(f"fuzzy guard: {guard.changes} changes, final gain {guard.gain:.1f}, ratio {guard.ratio:.2f}, "
                 "largest line force estimate "
                 + (f"{extra['guard_max_force_estimate_nN']:.1f} nN" if guard.forces else "n/a"))
    restore(twin, ctx)
    if guard and guard.forces:
        if max(guard.forces) > config.FORCE_CAP:
            status = "no_safe_point"
            log.note(f"WARNING: a final-image line's measured-force estimate reached {max(guard.forces) * 1e9:.1f} nN, "
                     "over the 10 nN limit")
        elif status == "estimated" and guard.missing == 0:
            status = "verified"                  # every final line had a measured-force estimate under the limit
    elif guard and status == "verified" and guard.missing:
        status = "estimated"
    if status == "no_safe_point":
        log.note("RESULT: no operating point was found under 10 nN by the measured-force check; this image is the "
                 "gentlest one found and is NOT expected to meet the force limit")
    return dict(problem=1, final_run=run_id, force_safety=status,
                force_limit_expected_met=status != "no_safe_point", free_amp_nm=best["_a0"] * 1e9, setpoint_ratio=best["_ratio"],
                setpoint_ac=best["setpoint_ac"], drive_amp=best["drive_amp"], gain=gain, scan_rate=rate,
                predicted_max_force_nN=max(best["_force"] * 1e9, (best.get("_force_measured") or 0.0) * 1e9,
                                           extra.get("guard_max_force_estimate_nN") or 0.0),
                twin_metrics=m, probe=ctx.probe,
                sample_guess=ctx.sample, used_preset=bool(best.get("_preset")), **extra)


def add_args(ap):
    pass


if __name__ == "__main__":
    run_main("p1_best_image", solve, add_args, description=__doc__)
