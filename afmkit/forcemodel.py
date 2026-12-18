"""
forcemodel.py - predicts the largest tip-sample force (MaxForce) of an operating point, without measuring it.

Why a prediction: at evaluation the scripts cannot read MaxForce.  The recorded channels (Amplitude, Phase,
Deflection) turned out NOT to track the force pixel by pixel on the twin (Dec 17 calibration: pixels with 25-35 nN and
pixels with 1-3 nN showed the same phase and mean deflection).  What does set the force is the operating point:

    free amplitude A0   (how hard the lever swings)
    setpoint ratio r    (setpoint / free amplitude: how far the swing is squashed)

So we measured the line maximum of MaxForce (first pixel skipped) over a grid of (A0, r) on the twin, and interpolate
that table.  Other probes are mapped onto the AC240 table through the energy a tap delivers, which scales with k/Q:

    A0_equivalent = A0 * (k / Q) / (k_AC240 / Q_AC240)

That scaling is physically motivated but unverified for AC160 and AC55.  Order of use for a probe:
  1. afmkit/force_table.json (harness/calibrate_force.py, one dedicated sweep), if it has the probe;
  2. the learned table in model_params.json (harness/train_model.py: 90 % quantile over every training sample),
     except for the AC240 (HAND_TABLE_PROBES), whose measured table below is used;
  3. the hand-measured AC240 table below, scaled by k/Q and PROBE_FACTOR.
"""
import json
import os

import numpy as np

from . import learned

K_REF, Q_REF = 3.43, 120.0   # AC240 on the twin

# Line maximum of MaxForce in nN on the stiff/soft sample (10 nm steps, 1 um, 64 px, 2 Hz, gain 30), AC240,
# measured Dec 17 with single-image setpoint sweeps.  Rows: free amplitude (nm).  Columns: setpoint ratio.
RATIOS = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
AC240_TABLE = {
    #        r= 0.2   0.3   0.4   0.5   0.6   0.7   0.8   0.9
    0.0:  [0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    14.0: [4.0,  3.0,  2.5,  2.0,  2.0,  2.0,  2.0,  2.0],     # extrapolated (unverified)
    27.0: [7.0,  5.0,  3.0,  2.5,  2.5,  2.5,  3.0,  3.0],
    34.0: [25.0, 25.0, 36.0, 25.0, 20.0, 5.0,  5.0,  5.0],
    41.0: [50.0, 50.0, 55.0, 40.0, 20.0, 18.0, 12.0, 12.0],
    54.5: [77.0, 77.0, 77.0, 77.0, 40.0, 34.0, 30.0, 30.0],
}
TABLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_table.json")


def _load_measured():
    if os.path.exists(TABLE_FILE):
        with open(TABLE_FILE) as f:
            return json.load(f)
    return {}


def _interp_table(table, a0_nm, ratio):
    """Bilinear interpolation in a {A0_nm: [F at RATIOS]} table, conservative outside it."""
    amps = np.array(sorted(table), float)
    vals = np.array([table[a] for a in sorted(table)], float)
    r = float(np.clip(ratio, RATIOS[0], RATIOS[-1]))
    if a0_nm > amps[-1]:
        # beyond the table: grow with the amplitude
        f_last = np.interp(r, RATIOS, vals[-1])
        return float(f_last * (a0_nm / amps[-1]) ** 2)
    per_amp = np.array([np.interp(r, RATIOS, row) for row in vals])
    f = float(np.interp(a0_nm, amps, per_amp))
    if ratio < RATIOS[0]:
        f *= 1.5
    return f


def equivalent_amp_nm(a0_m, k, Q):
    return a0_m * 1e9 * (k / Q) / (K_REF / Q_REF)


# Extra factor per probe on top of the k/Q scaling.  AC160: one sweep (A0 15.7 nm, ratios 0.2-0.9, stiff/soft) gave
# line maxima of 10-12 nN where the scaled AC240 table predicts about 4 nN, so x3.  AC55: not measured yet, x4 as a
# cautious guess (unverified).  Replaced by a measured table when force_table.json has one.
PROBE_FACTOR = {"AC240": 1.0, "AC160": 3.0, "AC55": 4.0}


# The AC240 table above was measured in dedicated sweeps (gain 30, 2 Hz) and agrees with the training lines scanned
# the way the scripts scan (gain >= GAIN_PER_SPEED x speed, ratio >= 0.6, squeeze <= 5 nm: 0-2.6 nN up to 27 nm).
# The learned 90 % quantile over ALL training lines is far more pessimistic there (a few TipCheck lines spike), so for
# the AC240 the hand table stays; the learned tables are used for the other probes (AC160: about 5-7 nN even at the
# smallest amplitudes, which the old k/Q x 3 scaling under-predicted).
HAND_TABLE_PROBES = {"AC240"}


def learned_table(probe):
    """The force table learned from training runs (model_params.json, harness/train_model.py) for this probe, as
    {A0_equivalent_nm: [F_nN at RATIOS]}, or None (then the scaled AC240 table below is used)."""
    t = learned.get("force_tables", probe or "")
    try:
        if t and list(t["ratios"]) == [float(r) for r in RATIOS]:
            return {float(a): [float(v) for v in row] for a, row in zip(t["amps_eq_nm"], t["F_nN"])}
    except (KeyError, TypeError, ValueError):
        pass
    return None


def predict_max_force(a0_m, ratio, k, Q, probe=None):
    """Predicted line-maximum MaxForce (newtons) at free amplitude a0_m (metres) and setpoint ratio."""
    measured = _load_measured().get(probe or "", None)
    if measured:
        table = {float(a): row for a, row in measured["table"].items()}
        return _interp_table(table, a0_m * 1e9, ratio) * 1e-9
    a_eq = equivalent_amp_nm(a0_m, k, Q)
    lt = learned_table(probe) if probe not in HAND_TABLE_PROBES else None
    if lt:
        return _interp_table(lt, a_eq, ratio) * 1e-9
    factor = PROBE_FACTOR.get(probe or "", 2.0)
    return factor * _interp_table({float(a): v for a, v in AC240_TABLE.items()}, a_eq, ratio) * 1e-9


def max_safe_amp(ratio, k, Q, f_limit, probe=None, a_max_m=200e-9):
    """The largest free amplitude (metres) whose predicted force at this ratio stays under f_limit."""
    best = 0.0
    for a in np.linspace(1e-9, a_max_m, 400):
        if predict_max_force(a, ratio, k, Q, probe) <= f_limit:
            best = a
        else:
            break
    return best


def repulsive_force_proxy(a0_m, ratio, k, Q):
    """A smooth, monotone stand-in for the tapping force used to RANK repulsive operating points (Problem 2):
    the energy-balance amplitude-reduction force (k / 2Q) * sqrt(A0^2 - A^2), A = r * A0.  Newtons."""
    a = ratio * a0_m
    return float(k / (2 * Q) * np.sqrt(max(a0_m ** 2 - a ** 2, 0.0)))


def attractive_force_features(a0_nm, ratio, gain, rate, scan_size_m):
    """ln free amplitude (nm), setpoint ratio, ln gain per um/s of tip speed (2 x scan size x rate)."""
    speed = 2.0 * scan_size_m * 1e6 * rate
    return [float(np.log(max(a0_nm, 0.01))), float(ratio), float(np.log(max(gain / max(speed, 1e-6), 0.1)))]


def predict_attractive_force(probe, a0_m, ratio, gain, rate, scan_size_m):
    """90 % quantile of MaxForce (N) in the ATTRACTIVE regime at this free amplitude, setpoint ratio, gain and scan
    rate (model_params.json "attractive_force", harness/train_model.py).  None when no model was learned for the
    probe.  Twin training data: the force grows with the gain per tip speed (AC240 about as its 0.3 power)."""
    m = learned.get("attractive_force", probe, default=None)
    if not m:
        return None
    x = attractive_force_features(a0_m * 1e9, ratio, gain, rate, scan_size_m)
    return float(np.exp(m["icpt"] + float(np.dot(m["coef"], x)))) * 1e-9


def max_gain_attractive(probe, a0_m, ratio, rate, scan_size_m, cap_n):
    """The largest gain whose predicted attractive MaxForce (90 % quantile) stays at or below cap_n; None without a
    model, 0.0 when even a tiny gain is predicted over the cap."""
    m = learned.get("attractive_force", probe, default=None)
    if not m:
        return None
    c = m["coef"]
    rest = m["icpt"] + c[0] * np.log(max(a0_m * 1e9, 0.01)) + c[1] * ratio
    if c[2] <= 1e-6:
        return float("inf") if np.exp(rest) * 1e-9 <= cap_n else 0.0
    gps = np.exp((np.log(cap_n * 1e9) - rest) / c[2])
    if gps < 0.1:
        return 0.0
    return float(gps * 2.0 * scan_size_m * 1e6 * rate)


# ---------------------------------------------------------------------------------------------------------------------
# Peak force from what a scanned line MEASURES: DMT physics plus a Gaussian process on the leftover
# ---------------------------------------------------------------------------------------------------------------------
GP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_gp.json")
_gp_cache = {}


def dmt_log_force(a0_m, ratio, k, Q, v_norm):
    """ln of the DMT short-tap peak force without its constant: F = K^(1/4) (16 V / (3 sqrt2 sqrt A))^(3/4), with the
    virial V = v_norm x 1/2 k A0^2 / Q (physics.virial, normalised) and A = ratio x A0.  The K^(1/4) term is a
    constant per probe, fitted in harness/train_model.py."""
    a = max(ratio * a0_m, 1e-11)
    v = max(float(v_norm), 1e-4) * 0.5 * k * a0_m ** 2 / Q
    return 0.75 * float(np.log(16.0 * v / (3.0 * np.sqrt(2.0) * np.sqrt(a))))


def measured_force_features(a0_m, ratio, v_norm, e_norm):
    return [float(np.log(max(a0_m * 1e9, 0.01))), float(ratio), float(np.log(max(float(v_norm), 1e-4))),
            float(np.log(max(float(e_norm), 1e-4)))]


def _gp(probe):
    if "all" not in _gp_cache:
        try:
            with open(GP_PATH) as f:
                _gp_cache["all"] = json.load(f)
        except (OSError, ValueError):
            _gp_cache["all"] = {}
    m = _gp_cache["all"].get(probe)
    if m and "Lnp" not in m:
        n = len(m["L"])
        L = np.zeros((n, n))
        for i, row in enumerate(m["L"]):
            L[i, :len(row)] = row
        m["Lnp"], m["Xnp"], m["anp"] = L, np.array(m["X"]), np.array(m["alpha"])
    return m


def predict_force_measured(probe, a0_m, ratio, k, Q, v_norm, e_norm):
    """Cautious peak force (N) of a scanned line from its measured virial and energy loss (normalised, physics.py):
    DMT physics + GP mean + 1.28 sd + the training offset (harness/train_model.py fit_force_measured).  None when
    the model file or the probe's model is missing (the force table then stands alone)."""
    m = _gp(probe)
    if not m or not np.isfinite(v_norm) or not np.isfinite(e_norm):
        return None
    z = (np.array(measured_force_features(a0_m, ratio, v_norm, e_norm)) - m["mu"]) / np.array(m["sd"])
    d2 = (((m["Xnp"] - z) / np.array(m["length"])) ** 2).sum(1)
    ks = m["const"] * np.exp(-0.5 * d2)
    mean = float(ks @ m["anp"]) * m["y_std"] + m["y_mean"]
    v = _tri_solve(m["Lnp"], ks)
    var = max(m["const"] + m["noise"] - float(v @ v), 1e-12)
    sd = np.sqrt(var) * m["y_std"]
    ln_f = dmt_log_force(a0_m, ratio, k, Q, v_norm) + m["c"] + mean + 1.28 * sd + m["offset"]
    return float(np.exp(ln_f))


def _tri_solve(L, b):
    """Forward substitution for lower-triangular L (numpy only; scipy may be missing)."""
    try:
        from scipy.linalg import solve_triangular
        return solve_triangular(L, b, lower=True)
    except ImportError:
        x = np.zeros_like(b)
        for i in range(len(b)):
            x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, i]
        return x


def block_force_measured(lines, a0_m, ratio, k, Q, probe):
    """The largest predict_force_measured over a block's lines (first line skipped), or None."""
    from . import quality
    vals = []
    for l in lines[1:]:
        f = quality.physics_features(l, a0_m)
        if f.get("V", 0.0) <= 0 and f.get("E", 0.0) <= 0:
            continue
        p = predict_force_measured(probe, a0_m, ratio, k, Q, f.get("V", 0.0), f.get("E", 0.0))
        if p is not None:
            vals.append(p)
    return max(vals) if vals else None
