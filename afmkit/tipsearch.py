"""
tipsearch.py - Problem 5: a scored search over candidate tip radii, guided by a Gaussian process.

Idea (the author, Dec 17): try candidate tips, score how well each one explains the scan, and pick the best, with a
confidence range from how sharp the best region is.

How a candidate tip is scored.  A tip can only have made this image if the image survives an "opening" with it:
erode the image with the tip (the tallest surface that fits under it) and scan that surface again with the same tip
(dilation).  A tip that is sharper than the real one gives back the image almost unchanged; a tip that is blunter
than the real one cannot reach into the places the real tip reached, so the re-scan differs from the image.  So the
re-scan RMS  r(R)  is flat for small radii and rises once R passes the true radius (a "knee").  We put the radius
where the rise reaches a fraction KNEE_FRAC of its full range, r(R) - r(R_min) = KNEE_FRAC x (r(R_max) - r(R_min)).
KNEE_FRAC was chosen by leave-one-out on the 14 known-tip scans (a 22-radius grid of r(R) per scan; the GP
search below then reproduces the knee with fewer candidates; check: harness/tip_search_eval.py).

Why a GP.  Each candidate costs one erosion and one dilation of the whole image (about a second at 256 x 256), so
instead of a fine grid we model the rise fraction against ln R with a small Gaussian process (gptuner.GP1D) and
pick the next candidate where the GP is least sure on which side of KNEE_FRAC it is (the "straddle" rule for
level-set search, Bryan et al., NIPS 2005).  12 candidates find the knee.

Score and peak width.  score(R) = -(ln(rise fraction / KNEE_FRAC))^2 peaks at the knee.  The peak width is every
radius whose GP rise fraction lies between KNEE_FRAC / 2 and 2 x KNEE_FRAC: a sharp knee gives a narrow range, a flat
curve (small tips on coarse pixels, smooth samples) a wide one.  The peak width alone was too narrow to hold the true
radius (14 % of known tips), so p5 reports a range calibrated on the known-tip errors and widens it by the peak width.

The shape and half-angle of the candidates are those of the existing estimate (blind reconstruction + forward
check), so the shape, radius and half-angle reported belong to one candidate tip.
"""
import math

import numpy as np

from . import tipshape
from .gptuner import GP1D

R_MIN, R_MAX = 1.5e-9, 100e-9    # candidate radius range (the twin's tips are 4-40 nm in our known-tip scans)
KNEE_FRAC = 0.12                 # rise fraction that marks the knee (leave-one-out on the 14 known tips)
N_EVAL = 12                      # candidates scored per image (2 ends + 10 chosen by the GP)


def reopen_rms(img, shape, R, theta, dx, dy, half_y, half_x):
    """RMS (m) of image minus the re-scan of its erosion with the candidate tip (the opening residual)."""
    P = tipshape.tip_array(shape, R, theta, half_y, half_x, dx, dy)
    d = (img - tipshape.dilation(tipshape.erosion(img, P), P))[half_y:-half_y, half_x:-half_x]
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d ** 2))) if d.size else float("nan")


def knee_search(img, shape, theta, dx, dy, half_y, half_x, frac=KNEE_FRAC, n_eval=N_EVAL, log=None):
    """GP-guided search for the knee radius.  Returns a dict: radius (m), range (lo, hi in m), evaluated points
    [(R m, rms nm)], and a flag 'flat' when the re-scan never departs from the image (nothing to go on)."""
    lo, hi = math.log(R_MIN), math.log(R_MAX)
    grid = np.linspace(lo, hi, 300)
    pts = {}

    def ev(x):
        pts[x] = reopen_rms(img, shape, math.exp(x), theta, dx, dy, half_y, half_x)

    ev(lo)
    ev(hi)
    full = pts[hi] - pts[lo]
    if not np.isfinite(full) or full <= 1e-12:
        return dict(radius=None, range=(R_MIN, R_MAX), points=[(math.exp(x), v * 1e9) for x, v in pts.items()],
                    flat=True)

    def fractions():
        xs = np.array(sorted(pts))
        r = np.maximum.accumulate(np.array([pts[x] for x in xs]))   # the residual can only grow with R
        return xs, (r - pts[lo]) / full

    gp = None
    for _ in range(max(0, n_eval - 2)):
        xs, ys = fractions()
        gp = GP1D(length=0.6, signal=0.5, noise=0.03)
        for x, y in zip(xs, ys):
            gp.add(x, y)
        mu, sd = gp.predict(grid)
        straddle = 1.96 * sd - np.abs(mu - frac)
        for x in pts:                                    # do not re-score a candidate already tried
            straddle[np.abs(grid - x) < 0.05] = -np.inf
        x_next = float(grid[int(np.argmax(straddle))])
        ev(x_next)
    xs, ys = fractions()
    gp = GP1D(length=0.6, signal=0.5, noise=0.03)
    for x, y in zip(xs, ys):
        gp.add(x, y)
    mu, _ = gp.predict(grid)
    mu = np.maximum.accumulate(mu)
    # knee: first point where the rise reaches frac (from the evaluated points, interpolated in ln R)
    fine = np.linspace(lo, hi, 600)
    yf = np.interp(fine, xs, ys)
    i = int(np.argmax(yf >= frac)) if (yf >= frac).any() else len(fine) - 1
    radius = math.exp(fine[i])
    band = grid[(mu >= frac / 2) & (mu <= 2 * frac)]
    rng = (math.exp(band.min()), math.exp(band.max())) if band.size else (radius, radius)
    rng = (min(rng[0], radius), max(rng[1], radius))
    if log:
        log.note(f"tip search ({shape}, {theta:.0f} deg): {len(pts)} candidates, knee {radius * 1e9:.1f} nm, "
                 f"range {rng[0] * 1e9:.1f}-{rng[1] * 1e9:.1f} nm")
    return dict(radius=radius, range=rng, points=[(math.exp(x), pts[x] * 1e9) for x in sorted(pts)], flat=False)


# ---------------------------------------------------------------------------------------------------------------------
# Feature size (the author, Dec 17): tip broadening of a sharp isolated bump.  A tip of radius R over a point-like bump
# images it as a parabola z = h - x^2 / (2 R) near the top, the relation behind W = 2 sqrt(2 R h) (W the apparent
# width at the base, h the height).  We measure the half-width a of each tall peak DROP below its top and take
# R = a^2 / (2 DROP); near the top only the apex of the tip touches, so the tip's cone does not enter.  The bump has
# its own width, so this reads somewhat large (x 1.1 on the known TipCheck tips; BUMP_FACTOR corrects it).
# Tall isolated peaks (prominence >= PEAK_MIN) appeared only on TipCheck in our 21 saved scans; on the other samples
# there are none and the estimate is not used.
# ---------------------------------------------------------------------------------------------------------------------
DROP = 4e-9          # depth below a peak's top at which its width is measured
PEAK_MIN = 20e-9     # prominence for a peak to count as a sharp isolated feature
MIN_PEAKS = 5        # fewer tall peaks than this: no estimate
BUMP_FACTOR = 0.89   # median true / bump radius on the 4 known TipCheck tips


def bump_radius(img, dx, drop=DROP, peak_min=PEAK_MIN):
    """Median apex radius (m) of the image's tall isolated peaks along the fast axis, and their number.
    (None, n) when there are fewer than MIN_PEAKS."""
    radii = _apex_radii(img, dx, drop, peak_min)
    if len(radii) < MIN_PEAKS:
        return None, len(radii)
    return float(np.median(radii)) * 1e-9, len(radii)


# ---------------------------------------------------------------------------------------------------------------------
# Peaks against troughs (the trench side of the feature-size idea).  Scanning with a sphere of radius R adds R to the
# radius of curvature at every crest and takes R from it at every trough (the image is the surface offset by the
# tip).  On a surface whose crests and troughs are equally curved (a sinusoid), the image's crest radius minus its
# trough radius is 2R, whatever the surface's own curvature:  R = (rho_crest - rho_trough) / 2.  A trough sharper
# than the tip shows as a cusp (rho_trough ~ 0), which turns this into the lower bound R >= rho_crest / 2.
# Used only when the image looks symmetric (many crests and troughs of similar curvature); on our scans that picked
# the sinusoidal 1 um scan (true 8 nm: 7.9 nm, was 22.9) and one blazed scan (true 8 nm: 3.2 nm, was 17.7).
# ---------------------------------------------------------------------------------------------------------------------
SYM_DROPS = (0.5e-9, 1e-9, 2e-9)
SYM_MIN = 20          # crests and troughs needed
SYM_RATIO = 0.6       # trough / crest radius at least this for "equally curved"


def crest_trough_radius(img, dx, depth):
    """R (m) from crest and trough curvature on a symmetric surface, or None."""
    est = []
    for dn in SYM_DROPS:
        p = _apex_radii(img, dx, dn, 0.4 * depth)
        v = _apex_radii(-np.asarray(img), dx, dn, 0.4 * depth)
        if len(p) < SYM_MIN or len(v) < SYM_MIN:
            return None
        rp, rv = float(np.median(p)), float(np.median(v))
        if rv < SYM_RATIO * rp or rp <= rv:
            return None
        est.append((rp - rv) / 2)
    return float(np.mean(est)) * 1e-9


def _apex_radii(img, dx, drop, peak_min):
    """Apex radius (nm) of every peak along the fast axis with prominence >= peak_min (m), from its half-width a at
    drop (m) below the top: R = a^2 / (2 drop)."""
    dn = drop * 1e9
    radii = []
    for line in np.asarray(img, float):
        z = line * 1e9
        n = z.size
        if not np.isfinite(z).all():
            continue
        for i in range(1, n - 1):
            if not (z[i] >= z[i - 1] and z[i] > z[i + 1]):
                continue
            left = i
            while left > 0 and z[left - 1] <= z[left]:
                left -= 1
            right = i
            while right < n - 1 and z[right + 1] <= z[right]:
                right += 1
            if z[i] - max(z[left], z[right]) < peak_min * 1e9:
                continue

            def edge(step):
                j = i
                while z[j + step] > z[i] - dn:
                    j += step
                k = j + step
                return j + step * (z[j] - (z[i] - dn)) / (z[j] - z[k])

            a = (edge(1) - edge(-1)) / 2 * dx * 1e9
            radii.append(a * a / (2 * dn))
    return radii
