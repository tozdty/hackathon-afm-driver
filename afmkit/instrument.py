"""
instrument.py - talking to the instrument outside of scans.

    ctx = prepare(twin, log)     # auto tune, recognise the probe, measure free amplitude/phase and the nm-per-volt

`ctx` (a Context) then carries everything the problem scripts need to know about the instrument.  Nothing here reads
or changes the sample, the tip or the scan size: the judges choose those.
"""
import time

import numpy as np
import requests

from afm_client import Twin, TwinError
from . import config, physics

RETRY_ERRORS = (requests.exceptions.RequestException, ConnectionError)


def connect(url=None, key=None):
    """A connection to the twin.  url/key default to the AFM_URL / AFM_KEY environment variables."""
    return Twin(url or config.get_url(), key=key or config.get_key(), timeout=90)


def retry(fn, *args, tries=5, wait=3.0, **kw):
    """Call fn, retrying a few times on network errors (the client itself never retries)."""
    for i in range(tries):
        try:
            return fn(*args, **kw)
        except RETRY_ERRORS:
            if i == tries - 1:
                raise
            time.sleep(wait * (i + 1))


class Context:
    """What we know about the instrument after prepare().  All SI units."""

    def __init__(self):
        self.twin = None
        self.probe = config.DEFAULT_PROBE     # name of the matching row in config.PROBES
        self.row = config.PROBES[self.probe]
        self.k = 3.43                         # spring constant (N/m)
        self.f0 = 60.5e3                      # resonance (Hz)
        self.Q = 120.0                        # quality factor
        self.drive_freq = None                # Hz, set by Auto Tune
        self.volts_per_drive = 10.0           # free amplitude (V) per volt of drive, from Auto Tune
        self.free_phase = 90.0                # phase (deg) of the free lever at the drive frequency
        self.invols = 54.5e-9                 # metres of amplitude per volt of setpoint (measured on the first line)
        self.scan0 = {}                       # the scan settings the judges left (scan size, points, lines, ...)
        self.free_amp_v = 1.0                 # present free amplitude (V)
        self.exploration_runs = []            # ids of our exploration runs (kept unless delete_runs)
        self.delete_runs = False              # delete exploration runs on the server when done with them
        self.sample = None                    # recognised sample (recipes.identify_sample), None = unknown
        self.sample_probs = {}                # the classifier's probability for every sample

    # ---- unit helpers --------------------------------------------------------------------------------------------
    def drive_for_free_amp(self, a_free_m):
        """Drive amplitude (V) that gives the free amplitude a_free_m (metres).  Linear, as for a driven oscillator."""
        volts = a_free_m / self.invols
        return float(np.clip(volts / self.volts_per_drive, 0.001, 2.0))

    def free_amp_m(self, drive_amp):
        return drive_amp * self.volts_per_drive * self.invols

    @property
    def scan_size(self):
        return float(self.scan0.get("scan_size", 1e-6))

    @property
    def points(self):
        return int(self.scan0.get("points", 64))

    @property
    def lines(self):
        return int(self.scan0.get("lines", 64))

    def describe(self):
        return dict(probe=self.probe, k=self.k, f0=self.f0, Q=self.Q, drive_freq=self.drive_freq,
                    volts_per_drive=self.volts_per_drive, free_phase=self.free_phase, invols=self.invols,
                    scan_size=self.scan_size, points=self.points, lines=self.lines)


def stop_leftovers(twin):
    """Stop any run of ours that is still going (one run per person at a time)."""
    try:
        for r in retry(twin.runs):
            if r.get("status") in ("queued", "running"):
                try:
                    twin.run(r["id"]).stop()
                except TwinError:
                    pass
    except TwinError:
        pass


def snapshot(twin):
    """The present scan settings (and, for the harness only, the Parameters; the scripts ignore them)."""
    s = retry(twin.settings)
    return dict(s.get("scan", {})), dict(s.get("params", {})), dict(s.get("tune", {}))


def _interp_at(x, xs, ys):
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    if xs.size == 0:
        return float("nan")
    order = np.argsort(xs)
    return float(np.interp(x, xs[order], ys[order]))


def measure_invols(twin, ctx, log=None):
    """Metres of amplitude per volt.  The scan lines report the loop setpoint in metres, so one held line at a known
    setpoint (in volts) gives the conversion.  Costs a fraction of a second of simulated time."""
    sp_v = 0.5
    run = twin.image(hold=True, points=16, lines=8, scan_rate=config.EXPLORE_RATE, setpoint_ac=sp_v,
                     drive_amp=ctx.drive_for_free_amp(0.6 * ctx.invols) if ctx.volts_per_drive else 0.06)
    try:
        for line in run.lines(channels=["Amplitude"]):
            if line.setpoint:
                ctx.invols = float(line.setpoint) / sp_v
            break
    finally:
        try:
            run.stop()
        except (TwinError, *RETRY_ERRORS):
            pass
        try:
            run.wait(poll=1.0)
            run.delete()
        except (TwinError, *RETRY_ERRORS):
            pass
    if log:
        log.note(f"amplitude sensitivity: {ctx.invols * 1e9:.2f} nm per V")
    return ctx.invols


def prepare(twin, log=None, measure_sensitivity=True):
    """Start of every script: stop leftovers, read the scan the judges set, Auto Tune, recognise the probe,
    measure free amplitude and free phase, and the nm-per-volt.  Returns a Context."""
    ctx = Context()
    ctx.twin = twin
    stop_leftovers(twin)
    scan, params, tune_settings = snapshot(twin)
    ctx.scan0 = scan
    if scan.get("mode") not in (None, "AC Mode"):
        retry(twin.set, scan={"mode": "AC Mode"})

    t = retry(twin.tune, auto=True)
    ctx.f0 = float(t["f0"])
    ctx.Q = float(t["q"])
    ctx.drive_freq = float(t["drive_frequency"])
    # The probe is recognised from the resonance Auto Tune found (blind: the lever settings are never read)
    ctx.probe = config.probe_from_f0(ctx.f0)
    ctx.row = config.PROBES[ctx.probe]
    ctx.k = float(ctx.row["k"])

    # Auto Tune set the drive for its target free amplitude; read both back to get volts of amplitude per volt of drive
    scan_after, _, tune_after = snapshot(twin)
    drive = float(scan_after.get("drive_amp", 0.1))
    target_v = float(tune_after.get("t_target", 1.0) or 1.0)
    a_at_drive = _interp_at(ctx.drive_freq, t["frequency"], t["amplitude"])
    if not np.isfinite(a_at_drive) or a_at_drive <= 0:
        a_at_drive = target_v
    # the tune sweep may use its own drive level, so trust Auto Tune's target for the scale
    ctx.volts_per_drive = target_v / drive if drive > 0 else 10.0
    ctx.free_amp_v = target_v
    ctx.free_phase = _interp_at(ctx.drive_freq, t["frequency"], t["phase"])

    if measure_sensitivity:
        measure_invols(twin, ctx, log)
    # the instrument the physics signals (physics.py) refer to
    physics.set_instrument(ctx.drive_freq / ctx.f0, ctx.Q, ctx.free_phase, ctx.scan_size, ctx.k)
    if log:
        log.note(f"probe {ctx.probe}: f0 {ctx.f0 / 1e3:.1f} kHz, Q {ctx.Q:.0f}, k {ctx.k:.2f} N/m, "
                 f"drive {ctx.drive_freq / 1e3:.2f} kHz, free phase {ctx.free_phase:.1f} deg")
        log.set("instrument", ctx.describe())
    return ctx


def restore(twin, ctx):
    """Put back the scan settings the judges chose (points, lines, scan rate), so the next test starts clean."""
    keep = {k: ctx.scan0[k] for k in ("points", "lines", "scan_rate", "aspect", "frame") if k in ctx.scan0}
    try:
        retry(twin.set, scan=keep)
    except TwinError:
        pass
