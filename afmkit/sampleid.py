"""
sampleid.py - which sample is this?  (the "case switch")

A few gentle lines are scanned first; each line becomes a handful of simple numbers (features), and a small classifier
trained offline on twin runs (harness/train_model.py: quadratic discriminant analysis, exported as plain numbers
to model_params.json) says which of the six samples it looks like:
    flat, sinusoidal, blazed, lamellar, stiff/soft, TipCheck
The per-line probabilities are averaged over the lines.  If the best class is not clearly ahead (probability under
MIN_CONFIDENCE) the answer is None, and the scripts use their general defaults.  Problem 4 runs on an unseen sample,
so None is a normal answer, not an error.

Features (all from the Height and Phase lines a real AFM records):
    log_range   log10 of the height range (nm)              flat << sinusoidal/blazed < steps < TipCheck
    slope_skew  skewness of the slope dh/dx                 blazed (sawtooth) is lopsided, the others symmetric
    slope_kurt  kurtosis of the slope                       steps and spikes: a few very steep pixels
    bimodal     share of pixels near the top or bottom      square steps sit at two levels
    period      height of the first side peak of the line's autocorrelation   periodic samples
    phase_span  P95 - P5 of the phase (deg)                 two materials (stiff/soft, lamellar) show contrast
    rough_rel   roughness / height range                    how much of the line is fine texture
    log_size    log10 of the scan size (um)                 not a sample feature, but periodicity and texture look
                                                            different at 300 nm and at 2 um, so the classifier needs it
The classifier is quadratic discriminant analysis (one Gaussian with a full covariance per sample), so it can learn
how the features change with the scan size.
"""
import numpy as np

from . import learned, metrics

MIN_CONFIDENCE = 0.6
N_POINTS = 63         # lines are compared at the training resolution (64 points, first pixel dropped)
FEATURES = ("log_range", "slope_skew", "slope_kurt", "bimodal", "period", "phase_span", "rough_rel", "log_size")


def _autocorr_side_peak(z):
    z = np.nan_to_num(z - np.nanmean(z))
    n = z.size
    if n < 8 or not np.any(z):
        return 0.0
    f = np.fft.rfft(z, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / ac[0]
    # first minimum, then the highest value after it
    d = np.diff(ac)
    first_rise = np.argmax(d > 0) if np.any(d > 0) else n - 1
    tail = ac[first_rise:n * 3 // 4]
    return float(np.max(tail)) if tail.size else 0.0


def line_features(height, phase=None, scan_size=1e-6):
    """The feature dict of one line (height in metres, phase in degrees, scan size in metres)."""
    h = metrics.flatten_line(np.asarray(height, float)[1:])
    h = h[np.isfinite(h)]
    if h.size < 8:
        return None
    if h.size != N_POINTS:
        # the classifier was trained on 64-point lines: resample, so a 256-point image gives the same numbers
        h = np.interp(np.linspace(0, h.size - 1, N_POINTS), np.arange(h.size), h)
    rng = float(np.percentile(h, 98) - np.percentile(h, 2))
    s = np.diff(h)
    sd = np.std(s) or 1e-30
    sk = float(np.mean((s - s.mean()) ** 3) / sd ** 3)
    ku = float(np.mean((s - s.mean()) ** 4) / sd ** 4)
    lo, hi = np.percentile(h, 2), np.percentile(h, 98)
    band = 0.15 * max(hi - lo, 1e-30)
    bim = float(np.mean((h < lo + band) | (h > hi - band)))
    rough = float(np.std(h - np.convolve(h, np.ones(5) / 5, mode="same")[: h.size]))
    ph = np.asarray(phase, float)[1:] if phase is not None else np.zeros(1)
    ph = ph[np.isfinite(ph)]
    span = float(np.percentile(ph, 95) - np.percentile(ph, 5)) if ph.size else 0.0
    return dict(log_range=float(np.log10(max(rng * 1e9, 1e-3))), slope_skew=float(np.clip(sk, -10, 10)),
                slope_kurt=float(np.log10(max(ku, 1e-3))), bimodal=bim, period=_autocorr_side_peak(h),
                phase_span=float(np.log10(1 + span)), rough_rel=float(rough / max(rng, 1e-12)),
                log_size=float(np.log10(scan_size * 1e6)))


def vector(f):
    return np.array([f[k] for k in FEATURES], float)


def line_proba(f, model=None):
    """Class probabilities of one line's features under the learned per-class Gaussians (quadratic discriminant
    analysis), or None without a model."""
    m = model or learned.get("sample_classifier")
    if not m or f is None:
        return None
    try:
        x = vector(f)
        ll = []
        for mu, icov, logdet, pr in zip(m["means"], m["inv_cov"], m["logdet"], m["prior"]):
            d = x - np.array(mu)
            ll.append(-0.5 * (d @ np.array(icov) @ d + logdet) + np.log(pr))
        ll = np.array(ll)
        ll -= ll.max()
        p = np.exp(ll)
        return p / p.sum()
    except (KeyError, ValueError, TypeError):
        return None


def classify(lines, model=None, scan_size=1e-6):
    """(sample name or None, confidence, {name: probability}) from a list of LineData (trace Height and Phase).
    Per-line log-probabilities are averaged, which is the same as multiplying tempered probabilities."""
    m = model or learned.get("sample_classifier")
    if not m:
        return None, 0.0, {}
    logs = []
    for l in lines:
        h = l.data.get("Height", {}).get("Trace")
        ph = l.data.get("Phase", {}).get("Trace")
        if h is None:
            continue
        p = line_proba(line_features(h, ph, scan_size), m)
        if p is not None:
            logs.append(np.log(np.clip(p, 1e-6, 1)))
    if not logs:
        return None, 0.0, {}
    lp = np.mean(logs, axis=0)
    p = np.exp(lp - lp.max())
    p /= p.sum()
    names = m["classes"]
    i = int(np.argmax(p))
    probs = {n: float(v) for n, v in zip(names, p)}
    if p[i] < MIN_CONFIDENCE:
        return None, float(p[i]), probs
    return names[i], float(p[i]), probs
