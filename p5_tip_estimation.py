"""
Problem 5: blind tip estimation - radius, half-angle and shape (sphere or flat punch) from an image.

The organizers test this on randomly generated scans, so the script works with the pixels it is given:
  * with --run-id it analyses an image that was already scanned (Height, trace and retrace);
  * without it, it scans one gentle image with the present scan size, points and lines (never changed), using the
    Problem 1 low-force recipe so the tip images cleanly and is not worn by the scan.

Analysis (afmkit/tipshape.py):
  1. Level the image (line offsets, plane) and combine trace and retrace with a pixel-wise minimum, which removes most
     of the feedback lag that would otherwise widen every feature.
  2. Villarrubia's blind reconstruction (1997): the bluntest tip that could have made this image.  The true tip is at
     least this sharp, so the numbers are upper bounds; a noise threshold of 3 x the pixel noise keeps noise from
     making the tip look falsely sharp.
  3. Fit a sphere-on-cone and a flat-punch-on-cone (least squares); the smaller residual gives the shape.
  4. A second half-angle from the steepest walls in the image (theta = arctan(1 / slope)), used when the
     reconstruction cannot see the tip's sides.
A confidence note says when the pixels are too coarse for the radius (pixel larger than about half the radius).

Run:   python p5_tip_estimation.py [--run-id RUN]
API key: paste it into API_KEY at the top of afmkit/config.py (one place for all five scripts), or set AFM_KEY.
"""
import numpy as np

from afmkit import config, learned, recipes, tipsearch, tipshape
from afmkit.instrument import prepare, restore, snapshot
from afmkit.runner import run_main

MAX_WORK = 4e9   # limit of (tip points)^2 x (image points) for the reconstruction (a few minutes at most)


FORWARD_SHAPE = True  # pick sphere or punch by re-scanning the implied surface (tipshape.forward_residuals)
FORWARD_GEOMETRY = False  # True: report the forward-check shape's own radius and half-angle (tested Dec 17: radius worse, see README)
NOISE_FLOOR_NM = 0.0   # lower limit of the pixel-noise estimate (chosen on the known-tip scans, see train_model)
# candidate-tip search on complete fitted tips only (an outside review, Dec 18): True = search both fits and keep the
# tip that re-scans best; "reported" = search the reported shape with its own half-angle; False = as shipped (the
# reported shape with the half-angle of the fit the radius came from).  On the 21 known and fresh tips: True radius
# 24 -> 22 % but shape 15 -> 10 of 21 and half-angle 29 -> 35 %; "reported" radius 24 % (same), half-angle 29 -> 35 %.
CONSISTENT_SEARCH = False
TIP_SEARCH = True      # GP-guided candidate-tip search (afmkit/tipsearch.py); the radius is the geometric mean of its
                       # knee and the estimate above.  Tested Dec 17 offline, see README and harness/tip_search_eval.py
BUMP_RANGE = 1.5      # range x/÷ when the radius comes from tall peaks (their errors on the 8 TipCheck scans: 7-55 %)
RANGE_FACTOR = 2.2     # reported radius range = radius x/÷ this (68 % of the leave-one-out errors on the known tips)

def get_image(twin, log, opts):
    """Height trace and retrace (metres) and the pixel sizes, from a given run or from a new gentle scan."""
    scan, _, _ = snapshot(twin)
    probe = config.DEFAULT_PROBE          # recognised from the resonance below (the probe settings are not read)
    run_id = getattr(opts, "run_id", None)
    if not run_id:
        ctx = prepare(twin, log)
        probe = ctx.probe
        a0 = recipes.amp_ladder(ctx, (15,))[0]
        op = recipes.operating_point(ctx, a0, 0.75, gain=ctx.row["gain_start"] * 2)
        rate = recipes.final_rate(ctx)
        gain, _ = recipes.tune_gain(ctx, op, log, n_lines=16, rate=rate, label="p5-gain")
        op["gain"] = gain
        run_id, _, _ = recipes.final_image(ctx, op, log, rate=rate, label="p5-scan")
        restore(twin, ctx)
    run = twin.run(run_id)
    tr = run.image("Height", "Trace")
    rt = run.image("Height", "Retrace")
    # pixel sizes from the run itself (with --run-id the present settings may belong to another scan)
    try:
        st = run.state()
    except Exception:
        st = {}
    size = float(st.get("scan_size") or scan.get("scan_size", 1e-6))
    slow = st.get("slow_size")
    if slow:
        dy = float(slow) / tr.shape[0]
    else:
        aspect = float(str(scan.get("aspect", "1:1")).split(":")[0])
        dy = size / aspect / tr.shape[0]
    dx = size / tr.shape[1]
    return tr, rt, dx, dy, run_id, probe


def solve(twin, log, opts):
    tr, rt, dx, dy, run_id, probe = get_image(twin, log, opts)
    out = analyse(tr, rt, dx, dy, probe, log)
    out["run"] = run_id
    return out


def consistent_search(img, fit, shape, theta, geometry_from, theta_slope, dx, dy, hy, hx, notes, log):
    """The candidate-tip search on each complete fitted tip: the sphere fit's half-angle with sphere candidates, the
    punch fit's with punch ones, never one shape with the other's angle (an outside review, Dec 18).  The two knee tips
    are then re-scanned against the image (tipshape.forward_residuals) and the one that reproduces it better gives the
    shape and half-angle.  Returns (knee result, shape, half-angle)."""
    kss, cand = {}, {}
    for s in ((shape,) if CONSISTENT_SEARCH == "reported" else ("sphere", "punch")):
        th = theta if s == geometry_from else fit[s]["half_angle"]      # the learned correction applies to its own fit
        if (not np.isfinite(th) or th >= 44.0) and np.isfinite(theta_slope) and theta_slope < 44.0:
            th = theta_slope
        kss[s] = (tipsearch.knee_search(img, s, th, dx, dy, hy, hx, log=log), th)
        if kss[s][0] and kss[s][0]["radius"]:
            cand[s] = dict(radius=kss[s][0]["radius"], half_angle=th)
    if not cand:
        return kss.get(shape, (None, theta))[0], shape, theta
    fwd = tipshape.forward_residuals(img, cand, hy, hx, dx, dy)
    best = min(fwd, key=fwd.get) if fwd else next(iter(cand))
    if best != shape:
        notes.append(f"tip search: the {best} tip at its knee re-scans the image better than the {shape} one "
                     f"({fwd.get(best, float('nan')):.2f} vs {fwd.get(shape, float('nan')):.2f} nm): {best} reported")
    return kss[best][0], best, kss[best][1]


def analyse(tr, rt, dx, dy, probe, log, correct=True, search=None):
    """The tip from Height trace and retrace images (metres) with pixel sizes dx, dy.  correct=False skips the
    learned correction (used when training it); search=False skips the candidate-tip search (default: as correct)."""
    log.note(f"image {tr.shape[1]} x {tr.shape[0]} px, pixel {dx * 1e9:.1f} x {dy * 1e9:.1f} nm")
    a = tipshape.level(tr)
    b = tipshape.level(rt) if np.isfinite(rt).any() else a
    # align retrace to trace (same offset), then the pixel-wise minimum
    b = b - np.nanmedian(b - a)
    img = np.fmin(a, b)
    # trace-retrace difference (tracking error), an input of the learned correction
    d_tr = (a - b)[1:, 1:]
    sigma_tr = float(np.nanstd(d_tr)) if np.isfinite(d_tr).any() else 0.0
    ok_rows = np.isfinite(img).all(axis=1)
    img = img[ok_rows]
    img = img[1:] if img.shape[0] > 4 else img           # the first line of an image carries the start-up transient
    img[:, 0] = img[:, 1]                                # the first pixel of a line may carry an integration error

    noise_raw = tipshape.noise_rms(img)
    # a floor: on some twin images the 3x3-median noise estimate was 0.00 nm, and a zero threshold lets the
    # reconstruction trim the tip too far (TipCheck, 40 nm punch -> 1 nm)
    noise = max(noise_raw, NOISE_FLOOR_NM * 1e-9)
    depth = float(np.nanpercentile(img, 99.5) - np.nanpercentile(img, 0.5))
    # tip size: about 60 nm each way, as many pixels as the work limit allows
    hx = int(np.clip(np.ceil(60e-9 / dx), 2, 10))
    hy = int(np.clip(np.ceil(60e-9 / dy), 2, 10))
    while ((2 * hx + 1) * (2 * hy + 1)) ** 2 * img.size > MAX_WORK and max(hx, hy) > 2:
        hx, hy = max(2, hx - 1), max(2, hy - 1)
    log.note(f"noise {noise * 1e9:.2f} nm, feature depth {depth * 1e9:.1f} nm, tip box {2 * hx + 1} x {2 * hy + 1} px")

    P = tipshape.blind_tip(img, hy, hx, thresh=3 * noise, iterations=4, log=log)
    fit = tipshape.fit_tip(P, dx, dy, z_max=0.8 * depth)
    r_parab = tipshape.apex_radius_parabola(P, dx, dy)
    theta_slope, slope = tipshape.slope_half_angle(img, dx)
    log.set("p5_fit", fit)
    log.save_arrays("p5_tip", tip=P, image=img, dx=dx, dy=dy)

    shape = fit.get("best")
    notes = []
    shape = learned_shape(fit, shape, notes) if correct else shape
    fwd_shape = None
    if FORWARD_SHAPE and fit.get("best"):
        # physics check of the shape: which fitted tip reproduces the image when the surface it implies is scanned
        # again with it (tipshape.forward_residuals)
        fwd = tipshape.forward_residuals(img, fit, hy, hx, dx, dy)
        log.set("p5_forward_rms_nm", fwd)
        if len(fwd) == 2:
            fwd_shape = min(fwd, key=fwd.get)
            log.note(f"forward check: re-scan RMS sphere {fwd['sphere']:.2f} nm, punch {fwd['punch']:.2f} nm -> "
                     f"{fwd_shape}" + (f" (the fit said {shape})" if fwd_shape != shape else ""))
            if FORWARD_GEOMETRY:
                # the radius and half-angle belong to the shape model they were fitted with, so take that shape's
                # own fit (an outside review, Dec 17: a punch was reported with the sphere fit's radius)
                shape = fwd_shape
    if shape:
        other = "punch" if shape == "sphere" else "sphere"
        # a fit whose half-angle ran into its 45 deg bound did not find the tip's sides; if the other shape did, take
        # it (twin, Dec 17, blazed 200 nm, true punch 15 nm / 30 deg: sphere 24 nm / 45 deg had the smaller residual,
        # punch gave 13.9 nm / 30.9 deg).  Unverified beyond that one case.
        if (fit[shape]["half_angle"] >= 44.5 and isinstance(fit.get(other), dict)
                and fit[other]["half_angle"] < 44.5):
            notes.append(f"{shape} fit hit the half-angle bound: {other} taken")
            shape = other
        radius = fit[shape]["radius"]
        theta = fit[shape]["half_angle"]
    else:
        # the fit failed: fall back to the twin's default tip for this probe (config.TIP_DEFAULTS), and say so
        d = config.TIP_DEFAULTS.get(probe, config.TIP_DEFAULTS[config.DEFAULT_PROBE])
        radius, theta, shape = d["radius"], d["half_angle"], d["shape"]
        warn(notes, "fit failed: the twin's default tip for this probe is reported")
    # a radius at the fit's 1 nm floor means the apex was not resolved; the parabola through the apex is a better guess
    # (twin, Dec 17, TipCheck 1 um 128 px, true 8 nm: fit 1.0 nm, parabola 4.2 nm).  Unverified beyond that case.
    if radius <= 1.05e-9 and np.isfinite(r_parab) and r_parab > 1.05e-9:
        radius = r_parab
        warn(notes, "radius from the apex parabola (fit at its floor)")
    # the reconstruction is an outer bound; if it saw no sides (theta at its bound), trust the wall slope instead
    if (not np.isfinite(theta) or theta >= 44.0) and np.isfinite(theta_slope) and theta_slope < 44.0:
        theta = theta_slope
        notes.append("half-angle from the steepest walls")
    if dx > 0.5 * radius:
        warn(notes, f"pixel ({dx * 1e9:.0f} nm) is coarse for this radius: radius is an upper bound, low confidence")
    if depth < 3 * noise or depth < 2e-9:
        warn(notes, "image has little relief: low confidence")
    geometry_from = shape                                   # the fit the radius and half-angle come from
    if fwd_shape and not FORWARD_GEOMETRY:
        # label only: on 14 known and 7 fresh tips, taking the forward shape's own fit made the radius worse (42 % ->
        # 57 %, 62 % -> 69 %) though the half-angle better; the fits of both shapes are reported in "fits"
        shape = fwd_shape
        if geometry_from != shape:
            notes.append(f"shape {shape} by the forward check; radius and half-angle from the {geometry_from} fit, "
                         f"which measured better on known tips (both fits are in 'fits')")
    raw = dict(radius_nm=radius * 1e9, half_angle_deg=theta, shape=shape)
    if correct:
        radius, theta, shape = learned_correction(radius, theta, shape, r_parab, theta_slope, fit, dx, depth,
                                                  noise, notes, sigma_tr)
    do_search = TIP_SEARCH and (correct if search is None else search)
    search = None
    if do_search:
        # score candidate tips of this shape and half-angle by how well they re-create the image; the knee radius
        # is combined with the estimate above (geometric mean: their errors are partly independent)
        try:
            if CONSISTENT_SEARCH and all(isinstance(fit.get(k), dict) for k in ("sphere", "punch")):
                ks, shape, theta = consistent_search(img, fit, shape, theta, geometry_from, theta_slope, dx, dy,
                                                     hy, hx, notes, log)
            else:
                ks = tipsearch.knee_search(img, shape, theta, dx, dy, hy, hx, log=log)
        except Exception as e:                     # keep the estimate above if the search fails
            ks = None
            notes.append(f"tip search failed ({e!r})")
        if ks and ks["radius"]:
            r0 = radius
            radius = float(np.sqrt(ks["radius"] * r0))
            lo, hi = ks["range"]
            # range: the typical error of the combined radius (68 % of leave-one-out errors on the 14 known tips
            # were within x/÷ RANGE_FACTOR), widened if the knee itself is poorly defined (a flat score)
            f = max(RANGE_FACTOR, float(np.sqrt(hi / max(lo, 1e-12))))
            search = dict(knee_nm=ks["radius"] * 1e9, knee_range_nm=[lo * 1e9, hi * 1e9],
                          range_nm=[radius / f * 1e9, radius * f * 1e9],
                          estimate_before_nm=r0 * 1e9, candidates=[[a * 1e9, b] for a, b in ks["points"]])
            notes.append(f"tip search: knee {ks['radius'] * 1e9:.1f} nm, combined radius {radius * 1e9:.1f} nm "
                         f"(range {search['range_nm'][0]:.1f}-{search['range_nm'][1]:.1f} nm)")
            if hi / max(lo, 1e-12) > 8:
                warn(notes, "tip search: the score is flat over a wide range of radii, low confidence")
    bump = None
    if do_search:
        # sharp isolated peaks (TipCheck): their apex width gives the radius directly (the author's W^2 / 8h)
        rb, n_peaks = tipsearch.bump_radius(img, dx)
        if rb:
            bump = dict(radius_nm=rb * 1e9, peaks=n_peaks, before_nm=radius * 1e9)
            radius = tipsearch.BUMP_FACTOR * rb
            search = dict(search or {}, range_nm=[radius / BUMP_RANGE * 1e9, radius * BUMP_RANGE * 1e9])
            notes.append(f"radius from {n_peaks} tall isolated peaks (apex width): {radius * 1e9:.1f} nm")
        else:
            # equally curved crests and troughs (sinusoid): R = (crest radius - trough radius) / 2
            rs = tipsearch.crest_trough_radius(img, dx, depth)
            if rs:
                bump = dict(crest_trough_nm=rs * 1e9, before_nm=radius * 1e9)
                radius = rs
                search = dict(search or {}, range_nm=[radius / RANGE_FACTOR * 1e9, radius * RANGE_FACTOR * 1e9])
                notes.append(f"radius from crest and trough curvature: {radius * 1e9:.1f} nm")
    return dict(problem=5, radius_nm=radius * 1e9, raw=raw, search=search, bump=bump,
                radius_range_nm=search["range_nm"] if search else None, depth_nm=depth * 1e9, half_angle_deg=theta, shape=shape,
                radius_parabola_nm=r_parab * 1e9 if np.isfinite(r_parab) else None,
                half_angle_from_walls_deg=theta_slope,
                fits={k: v for k, v in fit.items() if isinstance(v, dict)}, pixel_nm=dx * 1e9,
                trace_retrace_nm=sigma_tr * 1e9, geometry_from_fit=geometry_from,
                confidence=confidence(notes), notes=[str(n) for n in notes])


class Warning_(str):
    """A note that lowers the confidence (fit failed, coarse pixels, little relief, ...).  Plain str notes only
    inform (for example what the learned correction changed) and leave the confidence alone."""


def warn(notes, text):
    notes.append(Warning_(text))


def confidence(notes):
    """'low' when any note is a real warning sign, else 'normal' (an outside review, Dec 17: the learned
    correction's informational note used to mark every corrected result low)."""
    return "low" if any(isinstance(n, Warning_) for n in notes) else "normal"


def shape_score(fit):
    """ln(sphere fit RMS / punch fit RMS): positive when the punch fits better.  None without both fits."""
    sp, pu = fit.get("sphere"), fit.get("punch")
    if not (isinstance(sp, dict) and isinstance(pu, dict)):
        return None
    return float(np.log(max(sp["rms_nm"], 1e-3) / max(pu["rms_nm"], 1e-3)))


def learned_shape(fit, shape, notes):
    """Sphere or punch by the threshold learned on known tips (model_params.json "tip_shape_rule"): the plain
    smaller-residual rule called most punch tips spheres (twin, 14 known tips).  Used only if it beat that rule in
    leave-one-out tests."""
    rule = learned.get("tip_shape_rule")
    q = shape_score(fit)
    if not rule or not rule.get("use", False) or q is None:
        return shape
    new = "punch" if q > rule["threshold"] else "sphere"
    if new != shape:
        notes.append(f"shape by the learned rule: {new} (fit residual ratio {q:+.2f}, threshold "
                     f"{rule['threshold']:+.2f})")
    return new


def learned_correction(radius, theta, shape, r_parab, theta_slope, fit, dx, depth, noise, notes, sigma_tr=0.0):
    """Apply the correction learned on twin scans of known tips (model_params.json "tip_correction"), if any and
    if it beat the uncorrected numbers on held-out scans.  Returns (radius, theta, shape)."""
    corr = learned.get("tip_correction")
    if not corr or not corr.get("use", False):
        return radius, theta, shape
    try:
        x = tipshape.correction_features(radius, theta, r_parab, theta_slope, dx, depth, sigma_tr)
        x = x[:len(corr["mean"])]          # a correction fitted before the tracking-error input was added
        r2, t2 = tipshape.apply_correction(x, corr)
    except (KeyError, ValueError, TypeError) as e:
        warn(notes, f"learned correction failed ({e!r}): uncorrected numbers")
        return radius, theta, shape
    notes.append(f"learned correction: radius {radius * 1e9:.1f} -> {r2 * 1e9:.1f} nm, "
                 f"half-angle {theta:.1f} -> {t2:.1f} deg")
    return r2, t2, shape


def add_args(ap):
    ap.add_argument("--run-id", default=None, help="analyse this finished run instead of scanning a new image")


if __name__ == "__main__":
    run_main("p5_tip_estimation", solve, add_args, description=__doc__)
