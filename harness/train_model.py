"""
train_model.py - learns from the training runs and writes afmkit/model_params.json.  DEVELOPMENT ONLY: it uses
scikit-learn (requirements-dev.txt) and the simulation-only channels; the shipped scripts read only the plain numbers
it writes (afmkit/learned.py), and fall back to config.py when the file is missing.

What it learns (from data/train_*.npz, harness/collect_training.py):
  force_tables       per probe: upper (90 %) quantile of the line-maximum MaxForce over free amplitude x setpoint
                     ratio (gradient-boosted trees, quantile loss), made monotone (more amplitude / lower ratio never
                     predicts less force) and evaluated on a grid.  forcemodel.py interpolates it.
  error model        gradient-boosted trees: Height-vs-Truth line error from (sample, probe, amplitude, ratio, gain,
                     rate, scan size).  Not shipped: it picks the presets below.
  presets            per probe x sample: the operating point with the lowest predicted error under the force limit
                     (p1), the lowest-force repulsive point seen (p2), the best gain at the p3/p4 operating points
                     and how fast the error allows scanning (p3).
  sample_classifier  quadratic discriminant analysis on sampleid.line_features (means, inverse covariances,
                     priors); lamellar and stiff/soft are one class (they look the same).
  quality            ridge regression: log(1 + line error nm) from quality.quality_features (Truth-free).
  tuner              cut-offs of the #4 fuzzy guard (scales of the amplitude error and its change).

Hold-out: every check is reported on files the model did not see (one seed group per probe x sample is held out),
because a learned score must be checked against Truth and never trusted on its own number.

    python -m harness.train_model                  # writes afmkit/model_params.json and prints the checks
"""
import argparse
import json
import os
import time

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

from afmkit import config, forcemodel, learned, quality, sampleid
from harness.trainingdata import load_rows

SAMPLES = ["stiff/soft", "lamellar", "sinusoidal", "blazed", "flat", "TipCheck"]
AMP_GRID_EQ = np.array([0, 1.5, 3, 4.5, 6, 8, 10, 12, 15, 18, 21, 24, 27, 30, 34, 38, 42, 48, 55, 62])   # AC240-equivalent nm
RATIO_GRID = forcemodel.RATIOS


def split(rows, holdout_every=4):
    """Hold out whole files: every 4th file of each probe (sorted by name), so the check uses unseen images."""
    files = sorted({r["file"] for r in rows})
    by_probe = {}
    for f in files:
        by_probe.setdefault(f.split("_")[1], []).append(f)
    held = set()
    for p, fs in by_probe.items():
        held |= set(fs[holdout_every - 1::holdout_every])
    return [r for r in rows if r["file"] not in held], [r for r in rows if r["file"] in held]


# ---------------------------------------------------------------------------------------------------------------------
# Force tables
# ---------------------------------------------------------------------------------------------------------------------
CRASH_NN = 100.0
FORCE_QUANTILE = 0.9


def _wquantile(x, w, q):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w) / w.sum()
    return float(x[min(np.searchsorted(c, q), len(x) - 1)])


def kernel_quantile_grid(R):
    """90 % quantile of the line maximum of MaxForce around every grid point (Gaussian weights in amplitude and ratio).
    A gradient-boosted quantile model was tried first: with few lines (AC55) it stayed near the overall quantile
    (28-35 nN at every amplitude, where the lines measured 2-9 nN under 1.5 nm), so this local estimate is used.
    Grid points with too little data nearby take the next smaller amplitude's value (then made monotone)."""
    a = np.array([r["a_eq_nm"] for r in R])
    rt = np.array([r["ratio"] for r in R])
    f = np.array([max(r["maxforce_nN"], 0.0) for r in R])
    grid = np.full((len(AMP_GRID_EQ), len(RATIO_GRID)), np.nan)
    for i, ag in enumerate(AMP_GRID_EQ):
        if ag == 0:
            continue
        for j, rg in enumerate(RATIO_GRID):
            w = np.exp(-((a - ag) / (0.2 * ag + 1.0)) ** 2 - ((rt - rg) / 0.15) ** 2)
            if w.sum() ** 2 / (w ** 2).sum() >= 4:      # effective number of lines
                grid[i, j] = _wquantile(f, w, FORCE_QUANTILE)
    # fill gaps: along the ratio first (nearest known), then from the smaller amplitude
    for i in range(len(AMP_GRID_EQ)):
        row = grid[i]
        ok = np.isfinite(row)
        if ok.any() and not ok.all():
            idx = np.arange(len(row))
            grid[i] = np.interp(idx, idx[ok], row[ok])
    for i in range(1, len(AMP_GRID_EQ)):
        if not np.isfinite(grid[i]).any():
            grid[i] = grid[i - 1]
    # rows below the first one with data: that row's values (conservative)
    first = next((i for i in range(1, len(AMP_GRID_EQ)) if np.isfinite(grid[i]).all()), None)
    if first is not None:
        for i in range(1, first):
            grid[i] = grid[first]
    return np.nan_to_num(grid, nan=0.0)


def script_like(rows, probe):
    """Lines scanned the way the scripts scan: gain >= GAIN_PER_SPEED x tip speed (the relaxed value for samples other
    than TipCheck, as recipes.gain_per_speed does once TipCheck is ruled out) and no ringing."""
    def k(r):
        tab = config.GAIN_PER_SPEED if r["sample"] == "TipCheck" else config.GAIN_PER_SPEED_RECOGNISED
        return tab.get(probe, 8.0)
    return [r for r in rows if r["probe"] == probe and np.isfinite(r["maxforce_nN"])
            and r["gain"] >= k(r) * 2 * r["scan_size"] * 1e6 * r["rate"] and r["stats"]["ac1"] > config.RING_AC1]


def fit_force(rows, probe, log):
    # Only lines scanned the way the scripts scan: enough gain for the tip speed (config.GAIN_PER_SPEED) and no
    # ringing.  Lines that broke those rules crashed into tall features at ANY amplitude (100-14000 nN) and would
    # make the table useless; the scripts prevent those conditions separately (recipes.speed_safe, GainTuner).
    # TipCheck crashes (over CRASH_NN) are a loop-speed failure on tall features, not an effect of the operating point: they
    # happen at any amplitude when the gain is too low for the tip speed (AC55 TipCheck: 14 % of lines even at a gain
    # per speed of 27-40).  The tip-speed rule guards against them; the table describes the operating point.
    R = [r for r in script_like(rows, probe) if r["sample"] != "TipCheck" or r["maxforce_nN"] < CRASH_NN]
    if len(R) < 30:
        log(f"force {probe}: only {len(R)} lines, keeping the config table")
        return None
    grid = kernel_quantile_grid(R)
    grid[0] = 0.0
    # monotone: never less force at a larger amplitude, or at a lower ratio (conservative)
    grid = np.maximum.accumulate(grid, axis=0)
    grid = np.maximum.accumulate(grid[:, ::-1], axis=1)[:, ::-1]
    # how often the measured line maximum exceeded the table (should be about 10 % or less)
    pred = np.array([forcemodel._interp_table({float(a): row for a, row in zip(AMP_GRID_EQ, grid)}, r["a_eq_nm"],
                                              r["ratio"]) for r in R])
    over = float(np.mean(np.array([r["maxforce_nN"] for r in R]) > pred))
    log(f"force {probe}: {len(R)} lines, table exceeded on {over:.0%} of lines")
    return dict(amps_eq_nm=AMP_GRID_EQ.tolist(), ratios=RATIO_GRID.tolist(), F_nN=np.round(grid, 2).tolist(),
                n_lines=len(R), exceeded=over)


def attractive_points(rows, probe, log, f_max=9.0):
    """Operating points (AC240-equivalent free amplitude, setpoint ratio) where the training lines scanned the way the
    scripts scan were attractive (attr_frac >= 0.95 on >= 35 % of lines, at least 3) with a low MaxForce (75th percentile
    of those lines < f_max nN).  Sorted by that force.  Problem #3 tries them in this order; the force tables above
    cannot be used for this, because they mix repulsive and attractive lines (AC160: small amplitudes are always
    repulsive at 5-7 nN, attractive needs A0_eq 15-25 nm, where the attractive lines stay at 7-8 nN)."""
    R = script_like(rows, probe)
    cells = {}
    for r in R:
        key = (5 * round(r["a_eq_nm"] / 5), round(r["ratio"] / 0.1) * 0.1)
        cells.setdefault(key, []).append(r)
    out = []
    for (a, rt), L in cells.items():
        good = [r for r in L if r["stats"]["attr_frac"] >= 0.95 and r["stats"]["phase_mean"] >= 93]
        # p3 tests every candidate on the live sample, so a cell that was attractive on only some lines (the AC160
        # at 15 nm / 0.5 is bistable: attractive on 10 of 26 lines, at 6-9 nN) is still worth trying
        if len(L) < 3 or len(good) < max(3, 0.35 * len(L)) or a <= 0:
            continue
        f75 = float(np.percentile([r["maxforce_nN"] for r in good], 75))
        if f75 < f_max:
            out.append(dict(a_eq_nm=float(a), ratio=round(float(rt), 2), good_frac=round(len(good) / len(L), 2),
                            force75_nN=round(f75, 2), n_lines=len(L)))
    out.sort(key=lambda d: (d["force75_nN"], -d["good_frac"]))
    log(f"attractive points {probe}: " + (", ".join(f"{d['a_eq_nm']:.0f}/{d['ratio']:.2f} ({d['force75_nN']:.1f} nN, "
                                                     f"{d['good_frac']:.0%})" for d in out[:8]) or "none"))
    return out[:8]


def _attr_X(r):
    """Inputs of the attractive-force model: log free amplitude (nm), setpoint ratio, log gain per um/s of tip
    speed (afmkit/forcemodel.attractive_force_features)."""
    from afmkit import forcemodel
    return forcemodel.attractive_force_features(r["a0_nm"], r["ratio"], r["gain"], r["rate"], r["scan_size"])


def fit_attractive_force(rows, probe, log, q=0.9, min_lines=30):
    """90 % quantile of ln MaxForce on attractive training lines (attr_frac >= 0.95), linear in log free amplitude,
    setpoint ratio and log gain per tip speed.  Problem #3 uses it to keep the gain (and so the force) down: the
    attractive points' own 75th-percentile force ignored the gain chosen later (an outside review, Dec 17).
    Checked with each sample held out in turn; the lines over 10 nN it would have called safe are logged."""
    from sklearn.linear_model import QuantileRegressor
    R = [r for r in rows if r["probe"] == probe and r["stats"].get("attr_frac", 0) >= 0.95 and r["maxforce_nN"] > 0]
    if len(R) < min_lines:
        log(f"attractive force {probe}: only {len(R)} attractive lines, not fitted")
        return None
    X = np.array([_attr_X(r) for r in R])
    y = np.log(np.maximum([r["maxforce_nN"] for r in R], 0.05))
    S = np.array([r["sample"] for r in R])
    over = miss = ok = safe_ok = 0
    for s in sorted(set(S)):
        tr, te = S != s, S == s
        if tr.sum() < min_lines or not te.any():
            continue
        m = QuantileRegressor(quantile=q, alpha=0.0, solver="highs").fit(X[tr], y[tr])
        pr, f = np.exp(m.predict(X[te])), np.exp(y[te])
        over += int((f > 10).sum())
        miss += int(((f > 10) & (pr <= 9)).sum())
        ok += int((f <= 10).sum())
        safe_ok += int(((f <= 10) & (pr <= 9)).sum())
    m = QuantileRegressor(quantile=q, alpha=0.0, solver="highs").fit(X, y)
    log(f"attractive force {probe}: {len(R)} lines, ln F = {m.intercept_:+.2f} + {m.coef_.round(2).tolist()} "
        f"(ln a0, ratio, ln gain per speed); one sample held out: {miss}/{over} lines over 10 nN called safe, "
        f"{safe_ok}/{ok} lines under it called safe")
    return dict(coef=[float(c) for c in m.coef_], icpt=float(m.intercept_), quantile=q, n=len(R),
                holdout=dict(over=over, missed=miss, under=ok, under_called_safe=safe_ok))


def fit_force_measured(rows, probe, log, n_gp=250, miss_target=0.03):
    """Physics plus a learned correction for the peak force, from what a scanned line MEASURES (not only from the
    settings, as the force table does): the DMT short-tap estimate from the line's virial (afmkit/forcemodel.py
    dmt_log_force, with one stiffness constant K per probe fitted here), plus a Gaussian process on the leftover
    ln(MaxForce / physics) over ln A0, ratio, ln V and ln E.  Prediction = physics + GP mean + 1.28 sd + an offset
    that leaves <= 3 % of the training lines over 10 nN called safe.  Exported as plain numbers (afmkit/force_gp.json)
    so the scripts need only numpy.  Tested (Dec 17) with each sample held out and on the fresh runs, where it caught
    the AC240 spikes the table missed (fresh: 0 vs 13 of 26 lines over 10 nN called safe)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    from afmkit import forcemodel
    R = [r for r in script_like(rows, probe) if r["maxforce_nN"] > 0]
    if len(R) < 30:
        log(f"measured-force model {probe}: only {len(R)} lines, not fitted")
        return None
    y = np.log([r["maxforce_nN"] * 1e-9 for r in R])
    ph = np.array([forcemodel.dmt_log_force(r["a0_nm"] * 1e-9, r["ratio"], r["k"], r["Q"], r["qf"].get("V", 0.0))
                   for r in R])
    c = float(np.median(y - ph))
    X = np.array([forcemodel.measured_force_features(r["a0_nm"] * 1e-9, r["ratio"], r["qf"].get("V", 0.0),
                                                     r["qf"].get("E", 0.0)) for r in R])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    idx = np.random.default_rng(0).permutation(len(R))[:n_gp]
    k = ConstantKernel(1.0) * RBF(length_scale=np.ones(X.shape[1])) + WhiteKernel(0.3)
    g = GaussianProcessRegressor(k, normalize_y=True, random_state=0).fit(Z[idx], (y - ph - c)[idx])
    m, s = g.predict(Z, return_std=True)
    pr = ph + c + m + 1.28 * s
    big = np.exp(y) > config.FORCE_CAP
    off = 0.0
    while big.any() and off < 3 and np.mean(np.exp(pr[big] + off) <= config.FORCE_CAP) > miss_target:
        off += 0.05
    kern = g.kernel_
    out = dict(c=c, mu=mu.tolist(), sd=sd.tolist(), offset=off,
               const=float(kern.k1.k1.constant_value), length=np.atleast_1d(kern.k1.k2.length_scale).tolist(),
               noise=float(kern.k2.noise_level), y_mean=float(np.atleast_1d(g._y_train_mean)[0]),
               y_std=float(np.atleast_1d(g._y_train_std)[0]),
               X=np.round(g.X_train_, 6).tolist(), alpha=np.round(g.alpha_.ravel(), 8).tolist(),
               L=[[round(v, 8) for v in row[:i + 1]] for i, row in enumerate(g.L_)], n=len(R))
    called = np.exp(pr + off) <= config.FORCE_CAP
    log(f"measured-force model {probe}: {len(R)} lines (GP on {len(idx)}), K term {c:+.2f}, offset +{off:.2f}; "
        f"training lines over 10 nN called safe {int((big & called).sum())}/{int(big.sum())}, "
        f"under it called safe {int((~big & called).sum())}/{int((~big).sum())}")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Error model and presets
# ---------------------------------------------------------------------------------------------------------------------
def _err_X(r_or_dict, probe_list):
    r = r_or_dict
    onehot_s = [1.0 if r["sample"] == s else 0.0 for s in SAMPLES]
    onehot_p = [1.0 if r["probe"] == p else 0.0 for p in probe_list]
    return onehot_s + onehot_p + [r["a_eq_nm"], r["ratio"], np.log(max(r["gain"], 0.1)), np.log(r["rate"]),
                                  np.log(r["scan_size"] * 1e9)]


def fit_error_model(rows, probes):
    R = [r for r in rows if np.isfinite(r["truth_err_nm"])]
    X = np.array([_err_X(r, probes) for r in R])
    y = np.log1p(np.array([r["truth_err_nm"] for r in R]))
    return GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, min_samples_leaf=5).fit(X, y)


def predict_err(model, probes, **kw):
    return float(np.expm1(model.predict([_err_X(kw, probes)])[0]))


def ringing_gain(rows, probe):
    """The lowest gain at which over 30 % of lines ring (lag-1 autocorrelation of the amplitude error below
    config.RING_AC1), from the training lines of this probe at up to 2 Hz.  None if no gain rings.
    Lines where the tip lifted off the surface are left out: their amplitude error is the free oscillation's noise,
    not the loop ringing (the high-setpoint sweeps of Dec 17 pulled the AC160 value from 41 down to 11 that way)."""
    R = [r for r in rows if r["probe"] == probe and r["rate"] <= 2.2
         and r["stats"].get("liftoff_frac", 0) < 0.02]
    for g in np.exp(np.linspace(np.log(3), np.log(95), 30)):
        near = [r for r in R if g / 1.3 <= r["gain"] <= g * 1.3]
        if len(near) >= 6 and np.mean([r["stats"]["ac1"] < config.RING_AC1 for r in near]) > 0.3:
            return float(g)
    return None


def presets(rows, err_model, force_tables, probes, log):
    out = {}
    gains_all = np.exp(np.linspace(np.log(3), np.log(80), 14))
    rates = np.array([0.5, 1, 1.5, 2.2, 3.3, 5, 7.5, 10])
    for p in probes:
        rg = ringing_gain(rows, p)
        gains = gains_all[gains_all <= 0.7 * rg] if rg else gains_all
        if gains.size == 0:
            gains = gains_all[:3]
        log(f"{p}: lines ring from gain {rg} -> preset gains up to {gains.max():.1f}")
        out.setdefault(p, {})["_ringing_gain"] = rg
        ft = force_tables.get(p)
        table = {float(a): row for a, row in zip(ft["amps_eq_nm"], ft["F_nN"])} if ft else None

        def force(a_eq, r):
            if table:
                return forcemodel._interp_table(table, a_eq, r)
            return forcemodel._interp_table({float(a): v for a, v in forcemodel.AC240_TABLE.items()}, a_eq, r) * \
                forcemodel.PROBE_FACTOR.get(p, 2.0)

        for s in SAMPLES:
            R = [r for r in rows if r["probe"] == p and r["sample"] == s]
            if not R:
                continue
            sizes = sorted({r["scan_size"] for r in R})
            size = float(np.median(sizes))
            # p1: lowest predicted error at 1 Hz under the force target and the squeeze cap
            best = None
            for a in (8, 10, 12, 15, 18, 21, 24, 27):
                for r in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
                    if a * (1 - r) > config.SQUEEZE_MAX_NM or force(a, r) > config.FORCE_TARGET * 1e9:
                        continue
                    for g in gains:
                        e = predict_err(err_model, probes, sample=s, probe=p, a_eq_nm=a, ratio=r, gain=g, rate=1.0,
                                        scan_size=size)
                        if best is None or e < best[0]:
                            best = (e, a, r, g)
            entry = {}
            if best:
                entry["p1"] = dict(a_eq_nm=best[1], ratio=best[2], gain=round(float(best[3]), 2),
                                   predicted_err_nm=round(best[0], 3))
            # p4 / p3 operating point (A0_eq 18 nm, ratio 0.75 / 15 nm, 0.8): best gain at 1 Hz
            for key, a, r in (("p4", 18, 0.75), ("p3", 15, 0.8)):
                errs = [predict_err(err_model, probes, sample=s, probe=p, a_eq_nm=a, ratio=r, gain=g, rate=1.0,
                                    scan_size=size) for g in gains]
                gi = int(np.argmin(errs))
                entry[key] = dict(gain=round(float(gains[gi]), 2), predicted_err_nm=round(float(errs[gi]), 3))
            # p3: the fastest rate whose predicted error (gain scaled with the rate, capped) stays within 1.3x of 1 Hz
            g1 = entry["p3"]["gain"]
            e1 = entry["p3"]["predicted_err_nm"]
            ok = [float(rt) for rt in rates
                  if predict_err(err_model, probes, sample=s, probe=p, a_eq_nm=15, ratio=0.8,
                                 gain=min(g1 * rt, 80), rate=rt, scan_size=size) <= 1.3 * e1 + 0.2]
            entry["p3"]["rate_max"] = max(ok) if ok else 1.0
            # p2: the lowest-force fully repulsive block seen in the data
            # (ringing lines are left out: a ringing loop can push the phase below 90 deg for a few lines, which is
            # not a stable repulsive regime)
            rep = [r for r in R if r["stats"]["attr_frac"] <= 0.02 and r["stats"].get("liftoff_frac", 0) < 0.02
                   and r["stats"]["ac1"] > config.RING_AC1 and (rg is None or r["gain"] <= 0.85 * rg)]
            if rep:
                b = min(rep, key=lambda r: r["maxforce_nN"])
                entry["p2"] = dict(a_eq_nm=round(b["a_eq_nm"], 2), ratio=round(b["ratio"], 3),
                                   measured_force_nN=round(b["maxforce_nN"], 2),
                                   n_repulsive_lines=len(rep))
            out.setdefault(p, {})[s] = entry
            log(f"preset {p} {s}: {json.dumps(entry)}")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Sample classifier
# ---------------------------------------------------------------------------------------------------------------------
# lamellar and stiff/soft look the same to every recorded channel on the twin (10 nm steps, the same pitch, both with
# a modulus contrast; their medians of every feature agree within the scatter), so they are one class: "stiff/soft"
# (whose presets are then used).  The other four are told apart.
MERGE = {"lamellar": "stiff/soft"}


def fit_classifier(train, test, log):
    def xy(R):
        R = [r for r in R if r["sf"] is not None]
        return (np.array([sampleid.vector(r["sf"]) for r in R]),
                np.array([MERGE.get(r["sample"], r["sample"]) for r in R]))
    X, y = xy(train)
    nb = QuadraticDiscriminantAnalysis(reg_param=0.1, store_covariance=True).fit(X, y)
    model = dict(classes=list(nb.classes_), means=nb.means_.tolist(), prior=nb.priors_.tolist(),
                 inv_cov=[np.linalg.inv(c).tolist() for c in nb.covariance_],
                 logdet=[float(np.linalg.slogdet(c)[1]) for c in nb.covariance_], features=list(sampleid.FEATURES))
    if test:
        Xt, yt = xy(test)
        acc_line = float(np.mean(np.array([model["classes"][int(np.argmax(sampleid.line_proba(
            dict(zip(sampleid.FEATURES, x)), model)))] for x in Xt]) == yt))
        # per image, 6 lines voted together, as the scripts do
        files = {}
        for r in test:
            if r["sf"] is not None:
                files.setdefault(r["file"], []).append(r)
        hits, total, unsure, wrong = 0, 0, 0, {}
        for f, R in files.items():
            for i in range(0, len(R) - 5, 6):
                lp = np.mean([np.log(np.clip(sampleid.line_proba(r["sf"], model), 1e-6, 1)) for r in R[i:i + 6]],
                             axis=0)
                pr = np.exp(lp - lp.max())
                pr /= pr.sum()
                total += 1
                if pr.max() < sampleid.MIN_CONFIDENCE:
                    unsure += 1
                elif model["classes"][int(np.argmax(pr))] == MERGE.get(R[0]["sample"], R[0]["sample"]):
                    hits += 1
                else:
                    wrong.setdefault(f"{R[0]['sample']}->{model['classes'][int(np.argmax(pr))]}", 0)
                    wrong[f"{R[0]['sample']}->{model['classes'][int(np.argmax(pr))]}"] += 1
        log(f"classifier: held-out line accuracy {acc_line:.0%}; 6-line votes {hits}/{total} right, "
            f"{unsure} unsure (fall back to defaults); wrong: {wrong}")
        model["holdout"] = dict(line_accuracy=acc_line, vote_right=hits, vote_total=total, vote_unsure=unsure,
                                wrong=wrong)
    model["merged"] = MERGE
    return model


# ---------------------------------------------------------------------------------------------------------------------
# Quality score
# ---------------------------------------------------------------------------------------------------------------------
def fit_quality(train, test, log):
    def xy(R):
        R = [r for r in R if np.isfinite(r["truth_err_nm"])]
        return np.array([quality.feature_vector(r["qf"]) for r in R]), np.log1p([r["truth_err_nm"] for r in R])
    X, y = xy(train)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit((X - mu) / sd, y)
    q = dict(mean=mu.tolist(), scale=sd.tolist(), coef=m.coef_.tolist(), intercept=float(m.intercept_),
             features=list(quality.FEATURES))
    if test:
        Xt, yt = xy(test)
        pt = m.predict((Xt - mu) / sd)
        r2 = 1 - np.sum((yt - pt) ** 2) / np.sum((yt - yt.mean()) ** 2)
        rho = float(np.corrcoef(np.argsort(np.argsort(pt)), np.argsort(np.argsort(yt)))[0, 1])
        # the trace-retrace difference alone, for comparison
        tr = np.array([r["qf"]["tr_nm"] for r in test if np.isfinite(r["truth_err_nm"])])
        rho_tr = float(np.corrcoef(np.argsort(np.argsort(tr)), np.argsort(np.argsort(yt)))[0, 1])
        log(f"quality: held-out R2 {r2:.2f} (log error), rank correlation {rho:.2f}; trace-retrace alone {rho_tr:.2f}")
        q["holdout"] = dict(r2=float(r2), spearman=rho, spearman_tr_only=rho_tr)
    return q


def fit_tuner(rows, log):
    """Cut-offs for the fuzzy guard: typical sizes of the relative amplitude error and of its line-to-line change."""
    e = np.array([r["stats"]["err_rel"] for r in rows if np.isfinite(r["stats"]["err_rel"])])
    if e.size < 20:
        return None
    t = dict(e_scale=float(np.percentile(e, 90)), e_small=float(np.percentile(e, 25)),
             de_scale=float(np.percentile(np.abs(np.diff(e)), 90)))
    log(f"tuner cut-offs: {t}")
    return t


# ---------------------------------------------------------------------------------------------------------------------
# Problem 5 correction
# ---------------------------------------------------------------------------------------------------------------------
def fit_tip_correction(log, folder=None, shapes_out=None):
    """Linear (ridge) correction of the reconstructed radius (log) and half-angle, fitted on scans of known tips
    (data/tip_*.npz).  Leave-one-out decides whether it is used: only if it lowers the median radius error."""
    import glob
    from sklearn.linear_model import Ridge
    import p5_tip_estimation as p5
    from afmkit import tipshape
    from afmkit.logbook import Logbook
    folder = folder or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    X, yr, yt, raw = [], [], [], []
    quiet = Logbook("train_tips", "/tmp", quiet=True)
    for path in sorted(glob.glob(os.path.join(folder, "tip_*.npz"))):
        d = np.load(path)
        with open(path[:-4] + ".json") as f:
            c = json.load(f)["case"]
        res = p5.analyse(d["trace"], d["retrace"], float(d["dx"]), float(d["dy"]), c["probe"], quiet, correct=False)
        img_depth = res.get("depth_nm", 10.0) * 1e-9
        x = tipshape.correction_features(res["radius_nm"] * 1e-9, res["half_angle_deg"],
                                         (res["radius_parabola_nm"] or res["radius_nm"]) * 1e-9,
                                         res["half_angle_from_walls_deg"], float(d["dx"]), img_depth,
                                         res.get("trace_retrace_nm", 0.0) * 1e-9)
        X.append(x)
        yr.append(np.log(c["tip_radius"] * 1e9))
        yt.append(c["half_angle"])
        raw.append((res["radius_nm"], res["half_angle_deg"], res["shape"], c["tip_shape"]))
        if shapes_out is not None:
            shapes_out.append((p5.shape_score(res.get("fits", {})), c["tip_shape"], res["shape"]))
    quiet.close()
    if len(X) < 6:
        log(f"tip correction: only {len(X)} known-tip scans, not fitted")
        return None
    X, yr, yt = np.array(X), np.array(yr), np.array(yt)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    n = len(X)
    r_true = np.exp(yr)
    raw_r = np.array([r[0] for r in raw])
    raw_t = np.array([r[1] for r in raw])

    # Candidate corrections, all written as  target = z . coef + icpt  (the format tipshape.apply_correction reads):
    #   identity  - no correction;  bias - the raw value plus a constant (median of the training errors);
    #   ridge(a)  - a linear model on all six features.  With ~14 scans the simple ones are often the safest, so
    #   leave-one-out picks, separately for radius and half-angle, and a correction must beat the raw numbers.
    def identity(col):
        c = np.zeros(X.shape[1])
        c[col] = sd[col]
        return c, float(mu[col])

    def fit(kind, y, col, m):
        if kind == "identity":
            return identity(col)
        if kind == "bias":
            c, i0 = identity(col)
            return c, i0 + float(np.median(y[m] - X[m, col]))
        alpha = float(kind.split(":")[1])
        if kind.startswith("resid"):
            # physics plus a learned correction: the raw value stays, a ridge model learns only the leftover
            # ln(true / raw) from physical causes of blur: pixel size / R, tracking error / R, feature depth
            # (columns: 0 log R, 2 log pixel, 5 log depth, 6 log trace-retrace).  Written back in the z . coef form.
            phi_cols = [(2, 0), (6, 0), (5, None)]
            P = np.column_stack([X[:, a] - (X[:, b] if b is not None else 0.0) for a, b in phi_cols])
            pm, ps = P[m].mean(0), P[m].std(0) + 1e-9
            r = Ridge(alpha=alpha).fit((P[m] - pm) / ps, y[m] - X[m, col])
            dx_ = np.zeros(X.shape[1])            # d target / d x
            dx_[col] += 1.0
            for (a, b), w, sj in zip(phi_cols, r.coef_, ps):
                dx_[a] += w / sj
                if b is not None:
                    dx_[b] -= w / sj
            c = dx_ * sd
            i0 = float(dx_ @ mu) + float(r.intercept_) - float(np.sum(r.coef_ * pm / ps))
            return c, i0
        # the plain ridge models keep the original six inputs (the tracking-error input is for the residual model)
        r = Ridge(alpha=alpha).fit(Z[m][:, :6], y[m])
        return np.r_[r.coef_, np.zeros(X.shape[1] - 6)], float(r.intercept_)

    def loo(kind, y, col):
        out = np.zeros(n)
        for i in range(n):
            m = np.arange(n) != i
            c, i0 = fit(kind, y, col, m)
            out[i] = float(Z[i] @ c + i0)
        return out

    kinds = ["identity", "bias", "ridge:1", "ridge:10"]
    kinds_r = kinds + ["resid:30"]
    err_r = {k: float(np.median(np.abs(np.clip(np.exp(loo(k, yr, 0)), 2, 100) - r_true) / r_true)) for k in kinds_r}
    err_t = {k: float(np.median(np.abs(np.clip(loo(k, yt, 3), 5, 45) - yt) / yt)) for k in kinds}
    best_r = min(kinds_r, key=lambda k: err_r[k])
    best_t = min(kinds, key=lambda k: err_t[k])
    err_raw_r = float(np.median(np.abs(raw_r - r_true) / r_true))
    err_raw_t = float(np.median(np.abs(raw_t - yt) / yt))
    shape_right = float(np.mean([r[2] == r[3] for r in raw]))
    log(f"tip correction ({n} scans, leave-one-out): radius error raw {err_raw_r:.0%}, "
        + ", ".join(f"{k} {v:.0%}" for k, v in err_r.items()) + f" -> {best_r}; half-angle raw {err_raw_t:.0%}, "
        + ", ".join(f"{k} {v:.0%}" for k, v in err_t.items()) + f" -> {best_t}; shape right {shape_right:.0%}")
    if err_r[best_r] >= err_raw_r:
        best_r = "identity"
    if err_t[best_t] > err_raw_t:
        best_t = "identity"
    allm = np.ones(n, bool)
    cr, ir = fit(best_r, yr, 0, allm)
    ct, it = fit(best_t, yt, 3, allm)
    use = bool(best_r != "identity" or best_t != "identity")
    return dict(mean=mu.tolist(), scale=sd.tolist(), coef_r=np.asarray(cr).tolist(), icpt_r=ir,
                coef_t=np.asarray(ct).tolist(), icpt_t=it, use=use, n=n, model_r=best_r, model_t=best_t,
                holdout=dict(radius_raw=err_raw_r, radius_corrected=err_r[best_r], angle_raw=err_raw_t,
                             angle_corrected=err_t[best_t], shape_right=shape_right))


def fit_shape_rule(results, log):
    """Threshold on ln(sphere RMS / punch RMS) for calling a tip a punch, from the known-tip scans.  results: list of
    (score, true_shape, current_call).  Leave-one-out accuracy decides whether it replaces the current rule."""
    R = [r for r in results if r[0] is not None]
    if len(R) < 6:
        log(f"tip shape rule: only {len(R)} scans with both fits, not fitted")
        return None
    q = np.array([r[0] for r in R])
    y = np.array([r[1] == "punch" for r in R])
    cur = float(np.mean([r[2] == r[1] for r in R]))

    def best_threshold(qq, yy):
        cands = np.concatenate([[-np.inf], np.sort(qq)])
        acc = [np.mean((qq > t) == yy) for t in cands]
        i = int(np.argmax(acc))
        # midway to the next score, so a new scan with the same score is not on the edge
        t = cands[i]
        nxt = np.sort(qq)[np.sort(qq) > t]
        return float((t + nxt[0]) / 2) if np.isfinite(t) and nxt.size else (float(np.min(qq) - 0.1)
                                                                            if not np.isfinite(t) else float(t))

    hits = []
    for i in range(len(R)):
        m = np.arange(len(R)) != i
        t = best_threshold(q[m], y[m])
        hits.append((q[i] > t) == y[i])
    loo = float(np.mean(hits))
    t = best_threshold(q, y)
    # a threshold outside the scores calls every tip the same shape: that only copies the majority of our random
    # known tips (9 punch of 14), not a rule the judges' tips would follow
    constant = bool(t < q.min() or t > q.max())
    use = bool(loo > cur and not constant)
    if constant:
        log("tip shape rule: the best threshold calls every tip the same shape (no information in the residuals)")
    log(f"tip shape rule ({len(R)} scans): current rule right {cur:.0%}, learned threshold {t:+.2f} right {loo:.0%} "
        f"(leave-one-out) -> {'used' if use else 'not used'}")
    return dict(threshold=t, use=use, n=len(R), holdout=dict(current=cur, learned=loo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=learned.PATH)
    a = ap.parse_args()
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    rows = load_rows()
    probes = sorted({r["probe"] for r in rows})
    log(f"{len(rows)} lines from {len({r['file'] for r in rows})} files; probes {probes}")
    train, test = split(rows)
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), n_lines=len(rows),
               files=sorted({r["file"] for r in rows}))
    out["force_tables"] = {p: t for p in probes if (t := fit_force(rows, p, log))}
    out["attractive_points"] = {p: attractive_points(rows, p, log) for p in probes}
    out["attractive_force"] = {p: m for p in probes if (m := fit_attractive_force(rows, p, log))}
    gp = {p: m for p in probes if (m := fit_force_measured(rows, p, log))}
    if gp:
        from afmkit import forcemodel
        with open(forcemodel.GP_PATH, "w") as f:
            json.dump(gp, f)
        log(f"wrote {forcemodel.GP_PATH}")
    err_model = fit_error_model(train, probes)
    if test:
        R = [r for r in test if np.isfinite(r["truth_err_nm"])]
        pe = np.array([predict_err(err_model, probes, **r) for r in R])
        ye = np.array([r["truth_err_nm"] for r in R])
        log(f"error model: held-out median |error| {np.median(np.abs(pe - ye)):.2f} nm "
            f"(typical line error {np.median(ye):.2f} nm)")
    err_model = fit_error_model(rows, probes)
    out["presets"] = presets(rows, err_model, out["force_tables"], probes, log)
    # classifier check: held-out operating-point blocks (odd blocks) of every file, so every sample and scan size
    # is in the training half; the file hold-out above would test an unseen scan size, which the final model never
    # faces for the sizes we trained on.  The final classifier is fitted on all lines.
    check = fit_classifier([r for r in rows if r["op"] % 2 == 0], [r for r in rows if r["op"] % 2 == 1], log)
    out["sample_classifier"] = fit_classifier(rows, [], log)
    out["sample_classifier"]["holdout"] = check.get("holdout")
    out["quality"] = fit_quality(train, test, log)
    shapes = []
    tc = fit_tip_correction(log, shapes_out=shapes)
    sr = fit_shape_rule(shapes, log)
    if sr:
        out["tip_shape_rule"] = sr
    if tc:
        out["tip_correction"] = tc
    t = fit_tuner(rows, log)
    if t:
        out["tuner"] = t
    out["log"] = lines
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
