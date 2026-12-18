"""
metrics.py - turns scan lines and images into numbers.

Everything in the first part uses only channels a real instrument records (Height, Amplitude, Phase, Deflection), so
the scripts may use it at run time.  The last part (height_vs_truth, tip_widened_truth) needs Truth and is for the
harness only.

Conventions: a line is a LineData (see heldscan.py) with .data[channel]["Trace" | "Retrace"] as numpy arrays (metres
or degrees), .setpoint_m (the loop setpoint in metres), .settings (the scan settings it was scanned with).
The first pixel of every line is skipped (the organizers found it may carry an integration error).
"""
import numpy as np

from . import config

SKIP = 1  # pixels skipped at the start of every line


# ---------------------------------------------------------------------------------------------------------------------
# Basic maths
# ---------------------------------------------------------------------------------------------------------------------
def rms(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


def flatten_line(z):
    """Remove the best straight line a*x + b (for viewing and for comparing lines)."""
    z = np.asarray(z, float)
    x = np.arange(z.size)
    ok = np.isfinite(z)
    if ok.sum() < 2:
        return z - np.nanmean(z)
    a, b = np.polyfit(x[ok], z[ok], 1)
    return z - (a * x + b)


def plane_fit_residual(img):
    """Fit and subtract a plane a*x + b*y + c (NaNs ignored)."""
    img = np.asarray(img, float)
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    ok = np.isfinite(img)
    A = np.c_[xx[ok], yy[ok], np.ones(ok.sum())]
    coef, *_ = np.linalg.lstsq(A, img[ok], rcond=None)
    return img - (coef[0] * xx + coef[1] * yy + coef[2])


def flatten_image(img):
    """Line-by-line flattening of a whole image (rows = lines)."""
    return np.array([flatten_line(r) for r in np.asarray(img, float)])


def _get(line, channel, direction="Trace"):
    d = line.data.get(channel, {})
    a = d.get(direction)
    if a is None:
        return None
    return np.asarray(a, float)[SKIP:]


# ---------------------------------------------------------------------------------------------------------------------
# Per-line numbers (run time)
# ---------------------------------------------------------------------------------------------------------------------
def amplitude_error(line):
    """Amplitude minus the setpoint actually used, trace and retrace together (metres).
    (The twin's own error_rms uses the base setpoint, which is wrong when the setpoint changes inside an image.)"""
    sp = line.setpoint_m
    out = []
    for d in ("Trace", "Retrace"):
        a = _get(line, "Amplitude", d)
        if a is not None:
            out.append(a - sp)
    return np.concatenate(out) if out else np.zeros(0)


def trace_retrace(line):
    """Trace height minus retrace height with the mean removed (metres), or None."""
    t = _get(line, "Height", "Trace")
    r = _get(line, "Height", "Retrace")
    if t is None or r is None or t.size != r.size:
        return None
    d = t - r
    return d - np.nanmean(d)


def ringing_score(line):
    """Share of the amplitude-error power in the upper part of the spectrum (0..1).
    A ringing loop puts its oscillation in the high frequencies; a lagging or well-tuned loop does not."""
    a = _get(line, "Amplitude", "Trace")
    if a is None or a.size < 8:
        return 0.0
    e = a - np.nanmean(a)
    e = np.nan_to_num(e)
    p = np.abs(np.fft.rfft(e * np.hanning(e.size))) ** 2
    p = p[1:]  # drop the mean
    if p.sum() <= 0:
        return 0.0
    cut = int(config.RING_CUTOFF * p.size)
    return float(p[cut:].sum() / p.sum())


def error_autocorr(line):
    """Lag-1 autocorrelation of the amplitude error along the trace.  A ringing loop makes the amplitude alternate
    from pixel to pixel (seen on the twin at gain 50-100, AC240, 2 Hz), which gives a strongly NEGATIVE value;
    lag at edges gives a positive one."""
    a = _get(line, "Amplitude", "Trace")
    if a is None or a.size < 6:
        return 0.0
    e = np.nan_to_num(a - np.nanmean(a))
    d = float(np.sum(e * e))
    return float(np.sum(e[1:] * e[:-1]) / d) if d > 0 else 0.0


def phase_flips(phase, threshold=config.PHASE_REPULSIVE_DEG, hysteresis=3.0):
    """How many times the phase crosses the regime threshold along a line (with a little hysteresis)."""
    state = None
    flips = 0
    for v in np.asarray(phase, float):
        if not np.isfinite(v):
            continue
        if v > threshold + hysteresis:
            s = 1
        elif v < threshold - hysteresis:
            s = -1
        else:
            continue
        if state is not None and s != state:
            flips += 1
        state = s
    return flips


def spider_shift(trace, retrace, max_shift=None):
    """Sideways shift (pixels) of the retrace against the trace: argmax of their cross-correlation, refined with a
    parabola through the peak.  Positive = the retrace lags in its scan direction.  0 for flat lines."""
    t = flatten_line(trace)
    r = flatten_line(retrace)
    t = np.nan_to_num(t - np.nanmean(t))
    r = np.nan_to_num(r - np.nanmean(r))
    n = t.size
    if n < 8 or np.std(t) == 0 or np.std(r) == 0:
        return 0.0
    m = max_shift or max(2, n // 8)
    lags = np.arange(-m, m + 1)
    cc = np.array([np.sum(t[max(0, -k):n - max(0, k)] * r[max(0, k):n - max(0, -k)]) for k in lags])
    i = int(np.argmax(cc))
    if 0 < i < cc.size - 1:
        y0, y1, y2 = cc[i - 1], cc[i], cc[i + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    else:
        off = 0.0
    return float(lags[i] + off)


def line_stats(line, a_free_m=None):
    """The numbers every controller looks at, from one scan line."""
    e = amplitude_error(line)
    tr = trace_retrace(line)
    ph = [p for p in (_get(line, "Phase", "Trace"), _get(line, "Phase", "Retrace")) if p is not None]
    ph = np.concatenate(ph) if ph else np.zeros(0)
    amp = [a for a in (_get(line, "Amplitude", "Trace"), _get(line, "Amplitude", "Retrace")) if a is not None]
    amp = np.concatenate(amp) if amp else np.zeros(0)
    h = _get(line, "Height", "Trace")
    s = dict(
        err_rms=rms(e),
        err_p99=float(np.nanpercentile(np.abs(e), 99)) if e.size else float("nan"),
        tr_rms=rms(tr) if tr is not None else float("nan"),
        phase_mean=float(np.nanmean(ph)) if ph.size else float("nan"),
        attr_frac=float(np.mean(ph > config.PHASE_REPULSIVE_DEG)) if ph.size else float("nan"),
        flips=phase_flips(ph[: ph.size // 2]) if ph.size else 0,
        ring=ringing_score(line),
        ac1=error_autocorr(line),
        height_range=float(np.nanpercentile(h, 98) - np.nanpercentile(h, 2)) if h is not None and h.size else 0.0,
    )
    r = _get(line, "Height", "Retrace")
    s["shift_px"] = spider_shift(h, r) if h is not None and r is not None and r.size == h.size else 0.0
    if a_free_m:
        s["liftoff_frac"] = float(np.mean(amp > config.LIFTOFF_RATIO * a_free_m)) if amp.size else 0.0
        s["amp_ratio"] = float(np.nanmean(amp) / a_free_m) if amp.size else float("nan")
    else:
        s["liftoff_frac"] = 0.0
    # the setpoint error relative to the setpoint, so it can be compared across amplitudes
    s["err_rel"] = s["err_rms"] / line.setpoint_m if line.setpoint_m else float("nan")
    # trace-retrace relative to the height range: how much of the topography is lag
    s["tr_rel"] = s["tr_rms"] / max(s["height_range"], 1e-10) if np.isfinite(s["tr_rms"]) else float("nan")
    return s


def block_stats(lines, a_free_m=None, skip_first=1):
    """Average of line_stats over a block of lines (the first `skip_first` lines are settling and are dropped)."""
    use = lines[skip_first:] if len(lines) > skip_first else lines
    rows = [line_stats(l, a_free_m) for l in use]
    out = {}
    for k in rows[0]:
        vals = np.array([r[k] for r in rows], float)
        out[k] = float(np.nanmax(vals)) if k in ("attr_frac_max", "flips") else float(np.nanmean(vals))
    out["attr_frac_max"] = float(np.nanmax([r["attr_frac"] for r in rows]))
    out["flips"] = int(np.nansum([r["flips"] for r in rows]))
    out["n_lines"] = len(rows)
    return out


def slope_check(line):
    """Patent 7,513,142 tracking check: the steepest rises on the trace against the steepest falls on the retrace.
    1.0 = the loop follows the surface equally in both directions; well below 1 = it lags."""
    t = _get(line, "Height", "Trace")
    r = _get(line, "Height", "Retrace")
    if t is None or r is None:
        return float("nan")
    st = np.nanpercentile(np.diff(t), 99)
    sr = np.nanpercentile(-np.diff(r), 99)
    if st <= 0:
        return float("nan")
    return float(sr / st)


# ---------------------------------------------------------------------------------------------------------------------
# Force estimate (run time).  MaxForce is not available at evaluation, so the scripts predict the peak force of an
# operating point (free amplitude, setpoint ratio) instead of measuring it.  See forcemodel.py.
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Harness only: these need Truth
# ---------------------------------------------------------------------------------------------------------------------
def height_vs_truth(height, truth):
    """The organizers' Problem 3 fidelity: subtract a plane from Height - Truth, then the RMS over the whole image
    (metres).  Also returns the correlation of the flattened images, for our own use."""
    H = np.asarray(height, float)
    T = np.asarray(truth, float)
    D = plane_fit_residual(H - T)
    Hf = plane_fit_residual(H)
    Tf = plane_fit_residual(T)
    ok = np.isfinite(Hf) & np.isfinite(Tf)
    corr = float(np.corrcoef(Hf[ok], Tf[ok])[0, 1]) if ok.sum() > 2 else float("nan")
    return dict(rmse=rms(D), corr=corr)


def max_force_eval(maxforce):
    """MaxForce as the organizers evaluate it: the first point of each line is omitted."""
    m = np.asarray(maxforce, float)[:, SKIP:]
    return float(np.nanmax(m))
