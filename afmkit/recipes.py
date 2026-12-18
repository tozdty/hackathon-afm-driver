"""
recipes.py - the building blocks the problem scripts are made of.

    operating_point(ctx, a0_m, ratio, gain, rate)   -> scan settings dict (drive_amp, setpoint_ac, ...)
    amp_ladder(ctx, nm_list)                        -> free amplitudes (m) for this probe
    explore(ctx, candidates, ...)                   -> [(candidate, block statistics)] from ONE held image
    tune_gain(ctx, settings, ...)                   -> a good integral gain for these settings (GainTuner)
    final_image(ctx, settings, ...)                 -> the final, ordinary image at the judges' points and lines
"""
import numpy as np

from . import config, forcemodel, metrics
from .controllers import BlockPlan, GainTuner
from .heldscan import HeldScan, plain_scan

EXPLORE_CHANNELS = ("Height", "Amplitude", "Phase")


def operating_point(ctx, a0_m, ratio, gain=None, rate=None, **extra):
    """Scan settings for free amplitude a0_m (metres) and setpoint ratio.  Remembers a0/ratio under '_a0'/'_ratio'
    (keys starting with _ are ours and are never sent to the twin)."""
    drive = ctx.drive_for_free_amp(a0_m)
    a_free_v = drive * ctx.volts_per_drive
    s = dict(drive_amp=drive, setpoint_ac=float(np.clip(ratio * a_free_v, 0.01, 5.0)), drive_freq=ctx.drive_freq)
    if gain is not None:
        s["gain"] = float(gain)
    if rate is not None:
        s["scan_rate"] = float(rate)
    s.update(extra)
    s["_a0"] = a0_m
    s["_ratio"] = ratio
    return s


def send(settings):
    """The settings without our private '_' keys."""
    return {k: v for k, v in settings.items() if not k.startswith("_")}


def amp_scale(ctx):
    """Probe scaling of free amplitudes relative to the AC240: equal (k/Q) * A0 means about equal tapping force."""
    return (forcemodel.K_REF / forcemodel.Q_REF) / (ctx.k / ctx.Q)


def amp_ladder(ctx, nm_list):
    """AC240 free amplitudes (nm) converted to this probe (metres)."""
    s = amp_scale(ctx)
    return [a * 1e-9 * s for a in nm_list]


def predicted_force(ctx, a0_m, ratio):
    return forcemodel.predict_max_force(a0_m, ratio, ctx.k, ctx.Q, ctx.probe)


def explore(ctx, candidates, log, per_block=4, warmup=2, points=None, rate=None, label="explore",
            early_stop=None, on_block=None, channels=EXPLORE_CHANNELS, n_lines=None):
    """Scan every candidate for a block of lines in ONE held image; return [(candidate, stats, lines)].
    The image uses few points (fast); its scan size is the judges' (never changed)."""
    # tip-speed rule: explore slowly enough for the probe, and with at least the gain the speed needs
    rate = min(rate or config.EXPLORE_RATE, explore_rate(ctx))
    for c in candidates:
        if "gain" in c and "scan_rate" not in c:
            c["gain"] = max(c["gain"], min(min_gain_for_rate(ctx, rate), 0.5 * ctx.row["gain_max"]))
    plan = BlockPlan([send(c) for c in candidates], per_block=per_block, warmup=warmup, early_stop=early_stop,
                     on_block=on_block)
    first = dict(plan.first_settings())
    n_lines = min(512, max(8, n_lines or (plan.total_lines() + 2 * per_block * 4)))  # room for added blocks
    scan = dict(points=points or config.EXPLORE_POINTS, lines=n_lines, scan_rate=rate)
    scan.update(first)
    hs = HeldScan(ctx.twin, scan, plan, channels=channels, log=log, invols=ctx.invols, label=label)
    hs.run()
    out = []
    for (cand_sent, lines) in plan.results:
        # find the original candidate (with its private keys) again
        orig = next((c for c in candidates if send(c) == cand_sent), cand_sent)
        a0 = orig.get("_a0") or ctx.free_amp_m(cand_sent.get("drive_amp", 0.1))
        stats = metrics.block_stats(lines, a_free_m=a0, skip_first=1)
        out.append((orig, stats, lines))
    if getattr(ctx, "delete_runs", False):
        hs.delete()
    else:
        ctx.exploration_runs.append(hs.run_id)
    return out


def tune_gain(ctx, settings, log, n_lines=20, points=None, rate=None, gain0=None, label="gain"):
    """Run the GainTuner on a short held image with these settings; return (gain, tuner).
    The gain never goes below what the tip speed needs (config.GAIN_PER_SPEED)."""
    rate = rate or config.EXPLORE_RATE
    g_floor = min(min_gain_for_rate(ctx, rate), 0.5 * ctx.row["gain_max"])
    g0 = max(gain0 or settings.get("gain") or ctx.row["gain_start"], g_floor)
    tuner = GainTuner(g0, gain_max=ctx.row["gain_max"], gain_min=max(0.5, g_floor), a_free_m=settings.get("_a0"),
                      log=log)
    scan = dict(points=points or config.EXPLORE_POINTS, lines=n_lines, scan_rate=rate)
    scan.update(send(settings))
    scan["gain"] = g0
    hs = HeldScan(ctx.twin, scan, tuner, channels=EXPLORE_CHANNELS, log=log, invols=ctx.invols, label=label)
    hs.run()
    if getattr(ctx, "delete_runs", False):
        hs.delete()
    else:
        ctx.exploration_runs.append(hs.run_id)
    # the best gain seen (lowest cost), kept below the ringing gain
    g = tuner.best[1] if tuner.best else tuner.gain
    if tuner.ring_gain:
        g = min(g, 0.8 * tuner.ring_gain)
    g = max(g, min_gain_for_rate(ctx, rate)) if not tuner.ring_gain else \
        min(max(g, min_gain_for_rate(ctx, rate)), 0.8 * tuner.ring_gain)
    log.note(f"{label}: gain {g:.1f} (ringing from {tuner.ring_gain})")
    return float(g), tuner


def safe_gain(ctx):
    """A gain that is safely below ringing for this probe: 25 % of the maximum, or 70 % of the gain at which the
    training lines started to ring (model_params.json presets._ringing_gain), whichever is lower."""
    from . import learned
    g = 0.25 * ctx.row["gain_max"]
    rg = learned.get("presets", ctx.probe, "_ringing_gain")
    if rg:
        g = min(g, 0.7 * float(rg))
    return float(g)


def explore_rate(ctx):
    """Exploration scan rate: config.EXPLORE_RATE, lowered for big scans by the tip-speed rule."""
    return float(min(config.EXPLORE_RATE, max(0.2, max_rate_for_gain(ctx, safe_gain(ctx)))))


def explore_gain_floor(ctx):
    return float(min(min_gain_for_rate(ctx, explore_rate(ctx)), 0.5 * ctx.row["gain_max"]))


def gain_per_speed(ctx):
    """Minimum integral gain per um/s of tip speed for this probe (config.GAIN_PER_SPEED; relaxed when the classifier
    gives TipCheck under 5 %, config.GAIN_PER_SPEED_RECOGNISED)."""
    from . import learned
    probs = getattr(ctx, "sample_probs", None) or {}
    if probs and probs.get("TipCheck", 1.0) < 0.05:
        return float(config.GAIN_PER_SPEED_RECOGNISED.get(ctx.probe, 8.0))
    return float(learned.get("gain_per_speed", ctx.probe, default=None)
                 or config.GAIN_PER_SPEED.get(ctx.probe, 8.0))


def tip_speed_um_s(ctx, rate):
    return 2.0 * ctx.scan_size * 1e6 * rate


def max_rate_for_gain(ctx, gain):
    """The fastest scan rate (Hz) at which this gain still keeps up with the tip speed (see config.GAIN_PER_SPEED)."""
    return float(gain / (gain_per_speed(ctx) * 2.0 * ctx.scan_size * 1e6))


def min_gain_for_rate(ctx, rate):
    return float(gain_per_speed(ctx) * tip_speed_um_s(ctx, rate))


def speed_safe(ctx, gain, rate, log=None, gain_cap=None):
    """(gain, rate) that keep gain >= GAIN_PER_SPEED x tip speed: raise the gain up to gain_cap first, then lower the
    rate.  Without this the tip crashes into tall features (TipCheck: 100+ nN)."""
    cap = float(gain_cap or ctx.row["gain_max"])
    need = min_gain_for_rate(ctx, rate)
    g, r = float(gain), float(rate)
    if g < need:
        g = min(need, cap)
    if g < need:
        r = max(0.1, max_rate_for_gain(ctx, g))
    if log and (g != gain or r != rate):
        log.note(f"tip speed rule: gain {gain:.1f} -> {g:.1f}, rate {rate:.2f} -> {r:.2f} Hz "
                 f"(needs gain >= {gain_per_speed(ctx):.0f} per um/s)")
    return g, r


def final_image(ctx, settings, log, rate=None, points=None, lines=None, controller=None, label="final",
                gain_cap=None):
    """The final image at the judges' points and lines (unless told otherwise).  Ordinary scan, or a held scan with a
    controller (Problems 2 and 4).  The tip-speed rule (speed_safe) is applied first.
    Returns (run_id, twin metrics, HeldScan or None)."""
    scan = dict(points=points or ctx.points, lines=lines or ctx.lines,
                scan_rate=rate or settings.get("scan_rate") or config.FINAL_RATE)
    scan.update({k: v for k, v in send(settings).items() if k != "scan_rate"})
    if rate:
        scan["scan_rate"] = rate
    if "gain" in scan:
        scan["gain"], scan["scan_rate"] = speed_safe(ctx, scan["gain"], scan["scan_rate"], log, gain_cap)
    if controller is None:
        run = plain_scan(ctx.twin, scan, log, label)
        try:
            m = run.metrics()
        except Exception:
            m = {}
        return run.id, m, None
    hs = HeldScan(ctx.twin, scan, controller, channels=EXPLORE_CHANNELS, log=log, invols=ctx.invols, label=label)
    hs.run()
    try:
        m = hs.run_obj.metrics()
    except Exception:
        m = {}
    return hs.run_id, m, hs


def final_rate(ctx):
    """A slow, safe scan rate for final images: 1 Hz up to 256 points, slower for more, and slow enough for the tip
    speed (a 2 um scan needs gain >= 32 at 1 Hz on the AC240): the gain needed stays at or below safe_gain()."""
    r = float(np.clip(config.FINAL_RATE * 256 / max(ctx.points, 256), 0.3, config.FINAL_RATE))
    return float(max(0.2, min(r, max_rate_for_gain(ctx, safe_gain(ctx)))))


# ---------------------------------------------------------------------------------------------------------------------
# Case switch: recognise the sample, then use the learned preset for this sample x probe
# ---------------------------------------------------------------------------------------------------------------------
ID_LINES = 6


def identify_sample(ctx, log, n_lines=ID_LINES, label="identify"):
    """Scan a few gentle lines (AC240-equivalent free amplitude 15 nm, ratio 0.8: predicted far under the force
    limit) and classify the sample (afmkit/sampleid.py).  Sets ctx.sample (None if unsure or no learned model) and
    returns it.  Costs n_lines + 2 lines at 64 points."""
    from . import sampleid, learned
    ctx.sample = None
    if not learned.get("sample_classifier"):
        log.note("no learned sample classifier (model_params.json): general defaults")
        return None
    a0 = amp_ladder(ctx, (15,))[0]
    op = operating_point(ctx, a0, 0.8, gain=learned.get("presets", ctx.probe, "stiff/soft", "p4", "gain",
                                                         default=ctx.row["gain_start"] * 2))
    scan = dict(points=config.EXPLORE_POINTS, lines=n_lines + 2, scan_rate=config.EXPLORE_RATE)
    scan.update(send(op))
    hs = HeldScan(ctx.twin, scan, None, channels=EXPLORE_CHANNELS, log=log, invols=ctx.invols, label=label)
    hs.run()
    name, conf, probs = sampleid.classify(hs.lines[2:], scan_size=ctx.scan_size)
    if getattr(ctx, "delete_runs", False):
        hs.delete()
    else:
        ctx.exploration_runs.append(hs.run_id)
    ctx.sample = name
    ctx.sample_probs = probs
    top = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
    log.note(f"sample: {name or 'not sure'} ({conf:.0%}); " + ", ".join(f"{k} {v:.0%}" for k, v in top))
    return name


def preset(ctx, problem, key=None, default=None):
    """The learned preset of this problem for the recognised sample and probe (model_params.json), or default."""
    from . import learned
    if not getattr(ctx, "sample", None):
        return default
    p = learned.get("presets", ctx.probe, ctx.sample, problem)
    if p is None:
        return default
    return p.get(key, default) if key else p


FINAL_GAIN_STEPS = (1.0, 0.75, 0.55)   # final-gain force check: the tuned gain, then lower ones


def final_gain_force_check(ctx, settings, log, rate, label="final-force-check"):
    """Scan a few lines at the final rate with the tuned gain and check the peak force from what they measure
    (forcemodel.block_force_measured, DMT physics + GP).  If it is over the 10 nN limit, try lower gains
    (FINAL_GAIN_STEPS, never below what the tip speed needs).  Returns (gain, force_estimate_N or None).
    An outside review (Dec 17) pointed out that the force was checked on exploration blocks before the gain was tuned,
    and the README records rare 100-500 nN spikes at high gain."""
    g0 = float(settings["gain"])
    g_min = min_gain_for_rate(ctx, rate)
    gains = []
    for f in FINAL_GAIN_STEPS:
        g = max(g0 * f, g_min)
        if not gains or g < gains[-1] - 1e-6:
            gains.append(g)
    cands = [dict(settings, gain=g, scan_rate=rate) for g in gains]
    seen = {}

    def on_block(cand, lines, plan):
        fm = forcemodel.block_force_measured(lines, settings["_a0"], settings["_ratio"], ctx.k, ctx.Q, ctx.probe)
        seen[round(cand["gain"], 3)] = fm
        log.note(f"  gain {cand['gain']:.1f}: measured-force estimate "
                 + (f"{fm * 1e9:.1f} nN" if fm is not None else "n/a"))
        if fm is None or fm <= config.FORCE_CAP:
            del plan.cands[plan.i + 1:]           # the highest gain that passes: stop here
        return None

    explore(ctx, cands, log, per_block=4, rate=rate, label=label, on_block=on_block)
    for g in gains:
        fm = seen.get(round(g, 3), "missing")
        if fm == "missing":
            continue
        if fm is None or fm <= config.FORCE_CAP:
            if g < g0:
                log.note(f"final gain lowered {g0:.1f} -> {g:.1f} by the measured-force check")
            return g, fm
    known = {g: seen[round(g, 3)] for g in gains if seen.get(round(g, 3)) is not None}
    if not known:
        return g0, None
    g = min(known, key=known.get)
    log.note(f"every gain is over the limit by the measured-force check: gain {g:.1f} has the lowest estimate "
             f"({known[g] * 1e9:.1f} nN)")
    return g, known[g]
