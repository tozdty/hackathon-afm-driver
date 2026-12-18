"""
tipshape.py - works out the tip from an image (Problem 5).

Convention (Villarrubia 1997): the tip is a height map P(u) with its apex at P(0) = 0 and P(u) <= 0 elsewhere;
the image is the surface dilated by the tip,  I(x) = max_u [ S(x - u) + P(u) ].
The tip's side height above the apex at distance r is z(r) = -P.

    blind_tip(image, dx, dy, half_px)   Villarrubia's blind reconstruction: the bluntest tip the image allows
                                        (an OUTER bound: the true tip is at least this sharp)
    fit_tip(P, dx, dy)                  fits a sphere-on-cone and a flat-punch-on-cone, returns R, half-angle, shape
    slope_half_angle(image, dx)         half-angle from the steepest walls in the image: theta = arctan(1 / slope)
"""
import numpy as np
from scipy import ndimage, optimize


# ---------------------------------------------------------------------------------------------------------------------
# Tip models: height of the tip surface above the apex at radius r
# ---------------------------------------------------------------------------------------------------------------------
def z_sphere_cone(r, R, theta_deg):
    """A sphere of radius R on a cone of half-angle theta (from the axis); smooth where they meet (r = R cos theta)."""
    th = np.radians(theta_deg)
    r = np.abs(r)
    rc = R * np.cos(th)
    sphere = R - np.sqrt(np.maximum(R ** 2 - np.minimum(r, R) ** 2, 0.0))
    cone = R * (1 - np.sin(th)) + (r - rc) / np.tan(th)
    return np.where(r <= rc, sphere, cone)


def z_punch_cone(r, R, theta_deg):
    """A flat end of radius R on a cone of half-angle theta (the twin's exact punch geometry is unverified)."""
    th = np.radians(theta_deg)
    r = np.abs(r)
    return np.where(r <= R, 0.0, (r - R) / np.tan(th))


# ---------------------------------------------------------------------------------------------------------------------
# Image preparation
# ---------------------------------------------------------------------------------------------------------------------
def level(img):
    """Remove each line's offset (median) and then a plane: scan lines are offset from each other in z."""
    img = np.asarray(img, float)
    out = img - np.nanmedian(img, axis=1, keepdims=True) if img.ndim == 2 else img
    ny, nx = out.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    ok = np.isfinite(out)
    A = np.c_[xx[ok], yy[ok], np.ones(ok.sum())]
    c, *_ = np.linalg.lstsq(A, out[ok], rcond=None)
    return out - (c[0] * xx + c[1] * yy + c[2])


def noise_rms(img):
    """Pixel noise: RMS of the image minus its 3x3 median (edges excluded by a robust estimate)."""
    d = img - ndimage.median_filter(img, size=3)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(d - np.median(d))))


# ---------------------------------------------------------------------------------------------------------------------
# Blind reconstruction
# ---------------------------------------------------------------------------------------------------------------------
def _shift(img, sy, sx):
    """img shifted so that out[y, x] = img[y + sy, x + sx] (NaN outside)."""
    ny, nx = img.shape
    out = np.full_like(img, np.nan)
    ys = slice(max(0, -sy), min(ny, ny - sy))
    xs = slice(max(0, -sx), min(nx, nx - sx))
    yd = slice(max(0, sy), min(ny, ny + sy))
    xd = slice(max(0, sx), min(nx, nx + sx))
    out[ys, xs] = img[yd, xd]
    return out


def erosion(img, P):
    """Surface upper bound S_r(x) = min_u [ I(x + u) - P(u) ]  (u over the tip support)."""
    hy, hx = P.shape[0] // 2, P.shape[1] // 2
    out = np.full_like(img, np.inf)
    for iy in range(P.shape[0]):
        for ix in range(P.shape[1]):
            s = _shift(img, iy - hy, ix - hx) - P[iy, ix]
            out = np.fmin(out, s)
    return out


def dilation(surface, P):
    """Image of a surface scanned with tip P (apex 0, the rest below): I(x) = max_u [ S(x - u) + P(u) ]."""
    hy, hx = P.shape[0] // 2, P.shape[1] // 2
    out = np.full_like(surface, -np.inf)
    for iy in range(P.shape[0]):
        for ix in range(P.shape[1]):
            out = np.fmax(out, _shift(surface, -(iy - hy), -(ix - hx)) + P[iy, ix])
    return out


def tip_array(shape, R, theta_deg, half_y, half_x, dx, dy):
    """A model tip (sphere or punch on a cone) on the pixel grid, in the convention of erosion and dilation."""
    yy, xx = np.mgrid[-half_y:half_y + 1, -half_x:half_x + 1]
    r = np.hypot(xx * dx, yy * dy)
    f = z_sphere_cone if shape == "sphere" else z_punch_cone
    return -f(r, R, theta_deg)


def forward_residuals(img, fits, half_y, half_x, dx, dy):
    """Physics check of each fitted tip: scan the surface it implies (the erosion of the image) with the same tip again
    and compare with the image.  A tip that is wrong for this image cannot reproduce it, so its RMS (nm) is larger.
    On the 14 known-tip scans this picked the shape right 9 times out of 14 (4 of 5 spheres, 5 of 9 punches), where the
    smaller fit residual picked it right 5 times."""
    out = {}
    for shape in ("sphere", "punch"):
        f = fits.get(shape)
        if not isinstance(f, dict):
            continue
        P = tip_array(shape, f["radius"], f["half_angle"], half_y, half_x, dx, dy)
        d = (img - dilation(erosion(img, P), P))[half_y:-half_y, half_x:-half_x]
        d = d[np.isfinite(d)]
        if d.size:
            out[shape] = float(np.sqrt(np.mean(d ** 2)) * 1e9)
    return out


def blind_tip(img, half_y, half_x, thresh=0.0, iterations=3, points=None, log=None):
    """Villarrubia's blind tip estimate.  img: levelled height image (metres).  The tip is (2 half_y + 1) x
    (2 half_x + 1) pixels.  thresh: noise threshold (3-5 x pixel noise); a larger one gives a blunter, safer tip.

    For every image point x and every possible contact point d on the tip,
        P(u) <= I(x + u - d) + P(d) - I(x)          (the tip, put where its point u meets that same surface point,
                                                      may not stick out of the image)
    so P(u) <= max_d [ ... ] over the contact points d that are possible at x, i.e. I(x) - I(x - d) <= P(d)
    (Villarrubia 1997, eqs. 14-19).  We keep the smallest bound over all x, and repeat until nothing changes."""
    ny, nx = img.shape
    P = np.zeros((2 * half_y + 1, 2 * half_x + 1))
    offs = [(iy - half_y, ix - half_x) for iy in range(P.shape[0]) for ix in range(P.shape[1])]
    # image points used: local maxima first (they carry the information), as in Villarrubia's fast version
    if points is None:
        mx = ndimage.maximum_filter(img, size=3)
        sel = np.isfinite(img) & (img >= mx - 1e-15)
    else:
        sel = points
    shifted = {}

    def sh(dy, dx):
        key = (dy, dx)
        if key not in shifted:
            shifted[key] = _shift(img, dy, dx)
        return shifted[key]

    for it in range(iterations):
        changed = 0
        # possible contact points d at x: the apex put right above the contact point cannot be lower than the
        # contact, so  I(x) - I(x - d) <= P(d)  (+ noise threshold)
        adm = {}
        for (dy, dx) in offs:
            adm[(dy, dx)] = (img - sh(-dy, -dx) <= P[dy + half_y, dx + half_x] + thresh) & sel
        newP = P.copy()
        for (uy, ux) in offs:
            if uy == 0 and ux == 0:
                continue
            best = np.full(img.shape, -np.inf)
            for (dy, dx) in offs:
                v = sh(uy - dy, ux - dx) + P[dy + half_y, dx + half_x] - img
                v = np.where(adm[(dy, dx)] & np.isfinite(v), v, -np.inf)
                best = np.maximum(best, v)
            best = np.where(sel & np.isfinite(best) & (best > -np.inf), best, np.inf)
            bound = float(np.min(best)) + thresh
            if bound < newP[uy + half_y, ux + half_x]:
                newP[uy + half_y, ux + half_x] = bound
                changed += 1
        P = np.minimum(newP, 0.0)
        P[half_y, half_x] = 0.0
        if log:
            log.note(f"blind tip: iteration {it + 1}, {changed} tip points tightened")
        if changed == 0:
            break
    return P


# ---------------------------------------------------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------------------------------------------------
def fit_tip(P, dx, dy, z_max=None, r_bounds=(1e-9, 150e-9), theta_bounds=(3.0, 45.0)):
    """Fit both tip models to a reconstructed tip.  Only points between the apex and z_max (the depth the image can
    tell, about the height range of its features) are used.  Returns a dict with the best shape first."""
    hy, hx = P.shape[0] // 2, P.shape[1] // 2
    yy, xx = np.mgrid[-hy:hy + 1, -hx:hx + 1]
    r = np.hypot(xx * dx, yy * dy).ravel()
    z = (-P).ravel()
    if z_max is None:
        z_max = np.nanmax(z) if np.nanmax(z) > 0 else 1e-9
    use = (z <= z_max) & np.isfinite(z) & ((z > 0) | (r <= 1.5 * max(dx, dy)))
    r, z = r[use], z[use]
    out = {}
    if r.size < 3:
        return dict(best=None, note="too few tip points")
    for name, model in (("sphere", z_sphere_cone), ("punch", z_punch_cone)):
        def res(p):
            return (model(r, p[0], p[1]) - z) * 1e9
        best = None
        for R0 in (5e-9, 15e-9, 30e-9, 60e-9):
            for t0 in (10.0, 20.0, 30.0):
                try:
                    f = optimize.least_squares(res, x0=[R0, t0],
                                               bounds=([r_bounds[0], theta_bounds[0]], [r_bounds[1], theta_bounds[1]]))
                except ValueError:
                    continue
                if best is None or f.cost < best.cost:
                    best = f
        if best is not None:
            out[name] = dict(radius=float(best.x[0]), half_angle=float(best.x[1]),
                             rms_nm=float(np.sqrt(np.mean(best.fun ** 2))))
    if not out:
        return dict(best=None)
    shape = min(out, key=lambda k: out[k]["rms_nm"])
    out["best"] = shape
    out["n_points"] = int(r.size)
    return out


def apex_radius_parabola(P, dx, dy, n=2):
    """Apex radius of curvature from a parabola z = c r^2 through the apex region (R = 1 / 2c)."""
    hy, hx = P.shape[0] // 2, P.shape[1] // 2
    yy, xx = np.mgrid[-hy:hy + 1, -hx:hx + 1]
    r = np.hypot(xx * dx, yy * dy)
    m = (r > 0) & (r <= n * max(dx, dy))
    if m.sum() < 2:
        return float("nan")
    c = np.sum((-P[m]) * r[m] ** 2) / np.sum(r[m] ** 4)
    return float(1 / (2 * c)) if c > 0 else float("inf")


def slope_half_angle(img, dx, pct=99.5):
    """Half-angle from the steepest slopes along the fast axis: on a wall steeper than the tip, the image shows the
    tip's side, of slope cot(theta).  Only meaningful when the pixels are small compared to the wall height."""
    g = np.abs(np.diff(img, axis=1)) / dx
    g = g[np.isfinite(g)]
    if g.size == 0:
        return float("nan"), 0.0
    s = float(np.percentile(g, pct))
    return float(np.degrees(np.arctan(1 / s))) if s > 0 else 90.0, s


# ---------------------------------------------------------------------------------------------------------------------
# Learned correction (Problem 5): small tips are read wrongly when the pixels are coarse.  harness/train_model.py
# fits a linear correction on twin scans of known tips (data/tip_*.npz) and writes it to model_params.json
# "tip_correction"; this applies it.  Without that entry nothing changes.
# ---------------------------------------------------------------------------------------------------------------------
def correction_features(radius, theta, r_parab, theta_slope, dx, depth, sigma_tr=0.0):
    """Inputs of the correction: log radius (nm), log parabola radius, log pixel (nm), half-angles (deg, clipped to
    45), log feature depth (nm), log trace-retrace difference (nm; the tracking error that blurs the image)."""
    rp = r_parab if np.isfinite(r_parab) and 0 < r_parab < 1e-6 else radius
    ts = theta_slope if np.isfinite(theta_slope) else theta
    return np.array([np.log(max(radius * 1e9, 0.5)), np.log(max(rp * 1e9, 0.5)), np.log(dx * 1e9),
                     min(theta, 45.0), min(ts, 45.0), np.log(max(depth * 1e9, 0.1)),
                     np.log(max(sigma_tr * 1e9, 0.0) + 0.01)])


def apply_correction(x, corr):
    """(radius m, half-angle deg) from the learned linear models, clipped to the twin's tip limits."""
    x = np.asarray(x, float)
    mu, sd = np.array(corr["mean"]), np.array(corr["scale"])
    z = (x - mu) / sd
    log_r = float(np.dot(z, corr["coef_r"]) + corr["icpt_r"])
    th = float(np.dot(z, corr["coef_t"]) + corr["icpt_t"])
    return float(np.clip(np.exp(log_r), 2.0, 100.0)) * 1e-9, float(np.clip(th, 5.0, 45.0))
