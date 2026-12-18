"""
Problem 4: self-tuning integral gain, line by line, on an unseen sample.

The whole image is ONE held scan.  After every line the tuner reads that line and sets the integral gain of the next.

Default: the staged tuner (afmkit/gptuner.py): warm start from the recognised sample's learned gain, then a Gaussian
process over the gain, guarded by a fuzzy rule table; it falls back to the plain GainTuner if anything fails.
--plain uses the plain GainTuner (afmkit/controllers.py) from the start:
  ramp     gain x1.5 per line while the line gets better and nothing rings
  back off when the loop starts to ring (the amplitude error alternates from pixel to pixel), go to 0.6 x that gain
  trim     10 % steps (then smaller) toward a lower cost; never closer than 0.85 x the ringing gain
  settled  the gain changed less than 5 % for 4 lines in a row: that line number is reported
The cost of a line needs no Truth: amplitude error / setpoint + 2 x trace-retrace difference / height range.
Lift-off (amplitude near the free amplitude: the tip lost the surface) raises the gain at once.

The operating point (free amplitude, setpoint) is a safe default from the force model, not searched, so every line
of the image counts toward the score.

Run:   python p4_gain_tuner.py [--gain0 5] [--rate 1]
API key: paste it into API_KEY at the top of afmkit/config.py (one place for all five scripts), or set AFM_KEY.
"""
from afmkit import config, recipes
from afmkit.controllers import GainTuner
from afmkit.gptuner import StagedTuner
from afmkit.instrument import prepare, restore
from afmkit.runner import run_main

A0_NM = 18        # AC240-equivalent free amplitude (scaled for other probes)
GENTLER_NM = (15, 12, 10, 8, 6, 4.5, 3, 1.5)   # tried in this order when A0_NM is predicted over the force target
RATIO = 0.75      # A0 - A = 4.5 nm: under config.SQUEEZE_MAX_NM (0.7 would be 5.4 nm)


def solve(twin, log, opts):
    ctx = prepare(twin, log)
    # a few gentle lines first: once TipCheck is ruled out the tip-speed rule relaxes (config.GAIN_PER_SPEED_RECOGNISED),
    # which lets the stiff AC55 scan at about 1 Hz instead of 0.2 Hz
    recipes.identify_sample(ctx, log)
    a_eq = A0_NM
    if recipes.predicted_force(ctx, recipes.amp_ladder(ctx, (a_eq,))[0], RATIO) > config.FORCE_TARGET:
        # a stiff probe (AC55) taps too hard at the default: the largest gentler amplitude under the force target
        ok = [a for a in GENTLER_NM
              if recipes.predicted_force(ctx, recipes.amp_ladder(ctx, (a,))[0], RATIO) <= config.FORCE_TARGET]
        a_eq = ok[0] if ok else GENTLER_NM[-1]
    a0 = recipes.amp_ladder(ctx, (a_eq,))[0]
    rate = getattr(opts, "rate", None) or recipes.final_rate(ctx)
    g_floor = min(recipes.min_gain_for_rate(ctx, rate), 0.5 * ctx.row["gain_max"])   # tip-speed rule (config.py)
    gain0 = max(getattr(opts, "gain0", None) or ctx.row["gain_start"], g_floor)
    op = recipes.operating_point(ctx, a0, RATIO, gain=gain0, rate=rate)
    log.note(f"operating point: A0 {a0 * 1e9:.1f} nm, ratio {RATIO}, start gain {gain0}, {rate} Hz, "
             f"predicted max force {recipes.predicted_force(ctx, a0, RATIO) * 1e9:.1f} nN")

    if getattr(opts, "plain", False):
        tuner = GainTuner(gain0, gain_max=ctx.row["gain_max"], gain_min=max(0.5, g_floor), a_free_m=a0, log=log,
                          warmup=1)
    else:
        tuner = StagedTuner(gain0, ctx.probe, gain_max=ctx.row["gain_max"], gain_min=max(0.5, g_floor), a_free_m=a0,
                            log=log,
                            scan_size=ctx.scan_size)
    run_id, m, hs = recipes.final_image(ctx, op, log, rate=rate, controller=tuner, label="p4-image")
    restore(twin, ctx)

    per_line = [dict(number=l.number, gain=l.settings.get("gain"),
                     err_rms_nm=l.stats.get("err_rms", float("nan")) * 1e9,
                     tr_rms_nm=l.stats.get("tr_rms", float("nan")) * 1e9,
                     ringing=l.stats.get("ac1")) for l in hs.lines]
    log.set("p4_lines", per_line)
    return dict(problem=4, final_run=run_id, settled_line=tuner.settled_at, final_gain=tuner.gain,
                tuner="plain" if isinstance(tuner, GainTuner) else f"staged ({tuner.stage})",
                sample_guess=getattr(tuner, "sample", None),
                ringing_gain=tuner.ring_gain, free_amp_nm=a0 * 1e9, setpoint_ratio=RATIO, scan_rate=rate,
                twin_metrics=m, probe=ctx.probe)


def add_args(ap):
    ap.add_argument("--gain0", type=float, default=None, help="starting gain (default: the probe table)")
    ap.add_argument("--plain", action="store_true", help="use the plain ramp-and-back-off GainTuner only")
    ap.add_argument("--rate", type=float, default=None, help="scan rate in Hz (default: 1 Hz, slower above 256 points)")


if __name__ == "__main__":
    run_main("p4_gain_tuner", solve, add_args, description=__doc__)
