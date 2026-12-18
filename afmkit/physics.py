"""
physics.py - probe-independent signals from the governing equations (v8 sections 4 and 8A), numpy only.

The lever is a driven, damped spring.  Auto Tune drives it a little below resonance (u = f_drive / f0 < 1), where the
free phase phi_f is about 72 deg on every probe.  From the amplitude A and phase phi of a pixel, with r = A / A0:

  energy lost per tap   v8 section 4:   Edis = (pi k A / Q) (A0 sin phi - A u)
  stiffness (virial)    v8 section 8A:  Vts  = (k A / 2) (A (1 - u^2) - (A0 / Q) cos phi)

Both assume the drive force is k A0 / Q, which holds only on resonance.  Measured from the free state the drive force
is k A0 u / (Q sin phi_f); substituting it makes both zero in free air (our correction, not in v8).  Dividing by
1/2 k A0^2 / Q (the energy the lever loses to its own damping per cycle) cancels k and the absolute scale (our choice):

  energy_loss  E = 2 pi u r (sin phi / sin phi_f - r)
  virial       V = r (Q (1 - u^2) r - u cos phi / sin phi_f)

freq_shift: the resonance f0' that gives the measured phase at the drive frequency, tan phi = (u'/Q) / (1 - u'^2)
with u' = f_drive / f0', returned as (f0'/f0 - 1) * Q (in units of the resonance's half-width; negative when the
sample pulls, positive when it pushes).

dmt_peak_force: the peak force of a short DMT tap from the cycle-averaged virial (our short-contact derivation, see
the function).
"""
import math

import numpy as np

# the instrument the signals refer to; set once per script by instrument.prepare (and per file by the training code)
STATE = {}


def set_instrument(u, Q, free_phase_deg, scan_size=None, k=None):
    STATE.update(u=float(u), Q=float(Q), phif=float(free_phase_deg), scan_size=scan_size, k=k)


def _sinf():
    return max(math.sin(math.radians(STATE["phif"])), 1e-3)


def energy_loss(r, phase_deg):
    u = STATE["u"]
    return 2 * np.pi * u * r * (np.sin(np.radians(phase_deg)) / _sinf() - r)


def virial(r, phase_deg):
    u, Q = STATE["u"], STATE["Q"]
    return r * (Q * (1 - u * u) * r - u * np.cos(np.radians(phase_deg)) / _sinf())


def freq_shift(phase_deg):
    u, Q = STATE["u"], STATE["Q"]
    c = 1.0 / np.tan(np.radians(np.clip(phase_deg, 1.0, 179.0)))
    up = (-c / Q + np.sqrt(c * c / (Q * Q) + 4)) / 2
    return (u / up - 1) * Q


def line_signals(amp_m, phase_deg, a_free_m):
    """Means and spreads of the signals over one line (both directions), or None if the instrument is not set."""
    if not STATE or not a_free_m:
        return None
    r = np.asarray(amp_m, float) / a_free_m
    ph = np.asarray(phase_deg, float)
    ok = np.isfinite(r) & np.isfinite(ph)
    if ok.sum() < 3:
        return None
    r, ph = r[ok], ph[ok]
    e, v, df = energy_loss(r, ph), virial(r, ph), freq_shift(ph)
    return dict(E=float(np.mean(e)), V=float(np.mean(v)), df=float(np.mean(df)), r=float(np.mean(r)),
                Esd=float(np.std(e)), Vsd=float(np.std(v)), dfsd=float(np.std(df)))


def tip_speed_um_s(scan_rate, scan_size=None):
    size = scan_size or STATE.get("scan_size") or 1e-6
    return 2 * size * 1e6 * scan_rate


def dmt_peak_force(v_norm, a0_m, amp_m, k, Q, K, f_adh=0.0):
    """Peak force (N) of a DMT tap.  Contact force F = K delta^1.5 - F_adh (K = 4/3 E* sqrt R).  For a short tap at
    amplitude A the contact lasts while A (1 - cos theta) < delta_max; with theta small, delta = delta_max - A theta^2/2,
    and the cycle-averaged virial <F A cos theta> = (1/2pi) int K delta^1.5 A dtheta = (3 sqrt2 / 16) K sqrt(A) dmax^2.
    So delta_max = sqrt(16 V / (3 sqrt2 K sqrt A)) and F_max = K delta_max^1.5 - F_adh.  V in newton-metres is
    v_norm x 1/2 k A0^2 / Q.  Our derivation (not v8's); adhesion is left to the learned correction."""
    V = np.maximum(np.asarray(v_norm, float), 0.0) * 0.5 * k * a0_m ** 2 / Q
    A = np.maximum(np.asarray(amp_m, float), 1e-12)
    dmax = np.sqrt(16 * V / (3 * math.sqrt(2) * K * np.sqrt(A)))
    return K * dmax ** 1.5 - f_adh
