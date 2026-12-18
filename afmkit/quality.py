"""
quality.py - how good is a scan line, without Truth?  (Problem 3's "still good enough?" check, and #1's ranking.)

Three Truth-free signals, all numpy:

  wavelet_profile(h)     Haar wavelet: the share of the line's detail energy at each scale.  One Haar level turns
                         a line into averages a = (x[2i] + x[2i+1]) / sqrt 2 and details d = (x[2i] - x[2i+1]) / sqrt 2,
                         then repeats on a.  Fine scales hold noise and ringing, middle scales hold the real features.
  wavelet_capacity(h)    an "information capacity" in the spirit of the wavelet image-quality paper (Sci. Rep. 2024):
                         sum over scales of 1/2 log2(1 + signal energy / noise energy), noise from the finest scale.
                         The paper's exact formula was not available to us (MATLAB only): this is our version
                         (unverified against the paper), calibrated below against the real error instead.
  metrics.spider_shift   how far the retrace is shifted sideways from the trace (pixels, sub-pixel by a parabola):
                         the SPIDER idea.  It grows when the feedback is too slow.

quality_features(line) collects these with the trace-retrace and amplitude-error numbers of metrics.line_stats, and
predicted_error_nm(features) turns them into a predicted Height-vs-Truth error (nm) with coefficients that
harness/train_model.py fitted on twin runs (model_params.json "quality").  Without the JSON it returns None and the
scripts use the plain trace-retrace rule.
"""
import numpy as np

from . import learned, metrics, physics


def haar_details(x, levels=None):
    """Detail coefficients of a Haar wavelet transform, finest scale first: [d1, d2, ...]."""
    a = np.nan_to_num(np.asarray(x, float))
    out = []
    n_max = int(np.floor(np.log2(max(a.size, 2))))
    levels = min(levels or n_max, n_max)
    for _ in range(levels):
        if a.size < 2:
            break
        if a.size % 2:
            a = a[:-1]
        d = (a[0::2] - a[1::2]) / np.sqrt(2)
        a = (a[0::2] + a[1::2]) / np.sqrt(2)
        out.append(d)
    return out


def wavelet_profile(h, levels=5):
    """Share of the detail energy at each of the first `levels` scales (finest first); sums to 1."""
    det = haar_details(metrics.flatten_line(h), levels)
    e = np.array([float(np.sum(d ** 2)) for d in det])
    e = np.pad(e, (0, max(0, levels - e.size)))[:levels]
    tot = e.sum()
    return e / tot if tot > 0 else e


def wavelet_capacity(h):
    """Bits per pixel: sum over scales of (n_j / N) * 1/2 log2(1 + var_j / var_noise); noise variance from the finest
    scale's median absolute deviation (robust: real edges are rare, noise is everywhere)."""
    det = haar_details(metrics.flatten_line(h))
    if not det:
        return 0.0
    mad = np.median(np.abs(det[0])) / 0.6745
    noise = max(mad ** 2, 1e-30)
    n = sum(d.size for d in det)
    return float(sum(d.size / n * 0.5 * np.log2(1 + np.mean(d ** 2) / noise) for d in det))


def quality_features(line, a_free_m=None):
    """Truth-free numbers of one line, for the calibrated error prediction.  Lengths in nm."""
    s = line.stats or metrics.line_stats(line, a_free_m)
    h = metrics._get(line, "Height", "Trace")
    r = metrics._get(line, "Height", "Retrace")
    prof = wavelet_profile(h) if h is not None else np.zeros(5)
    return dict(
        tr_nm=s["tr_rms"] * 1e9 if np.isfinite(s["tr_rms"]) else 0.0,
        err_nm=s["err_rms"] * 1e9 if np.isfinite(s["err_rms"]) else 0.0,
        range_nm=s["height_range"] * 1e9,
        ac1=s["ac1"],
        attr=s["attr_frac"] if np.isfinite(s["attr_frac"]) else 0.0,
        lift=s.get("liftoff_frac", 0.0),
        w1=float(prof[0]), w2=float(prof[1]),
        cap=wavelet_capacity(h) if h is not None else 0.0,
        shift=abs(s.get("shift_px", 0.0)),
        **physics_features(line, a_free_m),
    )


PHYS_KEYS = ("E", "V", "r", "speed", "df", "Esd", "Vsd", "dfsd")


def physics_features(line, a_free_m):
    """The probe-independent physics signals of physics.py for one line (first pixel of each direction skipped), and
    the log tip speed.  Zeros when the instrument is not known (then the model still runs on the other features)."""
    amp = [a[1:] for a in (metrics._get(line, "Amplitude", "Trace"), metrics._get(line, "Amplitude", "Retrace"))
           if a is not None]
    ph = [p[1:] for p in (metrics._get(line, "Phase", "Trace"), metrics._get(line, "Phase", "Retrace"))
          if p is not None]
    sig = None
    if amp and ph and len(amp) == len(ph):
        sig = physics.line_signals(np.concatenate(amp), np.concatenate(ph), a_free_m)
    out = {k: 0.0 for k in PHYS_KEYS}
    if sig:
        out.update(sig)
    rate = (getattr(line, "settings", None) or {}).get("scan_rate")
    if rate and physics.STATE:
        out["speed"] = float(np.log(physics.tip_speed_um_s(rate)))
    return {k: float(np.nan_to_num(v)) for k, v in out.items()}


FEATURES = ("tr_nm", "err_nm", "range_nm", "ac1", "attr", "lift", "w1", "w2", "cap", "shift") + PHYS_KEYS


def feature_vector(f):
    """The regression inputs: log(1 + x) of the length-like numbers, the rest as they are."""
    return np.array([np.log1p(max(f["tr_nm"], 0)), np.log1p(max(f["err_nm"], 0)), np.log1p(max(f["range_nm"], 0)),
                     f["ac1"], f["attr"], f["lift"], f["w1"], f["w2"], f["cap"], np.log1p(f["shift"])]
                    + [float(f.get(k, 0.0)) for k in PHYS_KEYS])


def predicted_error_nm(f, coef=None):
    """Predicted line Height-vs-Truth error (nm) from quality_features, or None without learned coefficients."""
    q = coef or learned.get("quality")
    if not q:
        return None
    try:
        n = len(q["coef"])           # a model fitted before the physics features were added uses the first 10
        x = (feature_vector(f)[:n] - np.array(q["mean"])) / np.array(q["scale"])
        y = float(np.dot(x, q["coef"]) + q["intercept"])
        return float(np.expm1(max(y, 0.0)))
    except (KeyError, ValueError, TypeError):
        return None
