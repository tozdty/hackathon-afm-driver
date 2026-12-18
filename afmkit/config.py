"""
config.py - every constant of the toolkit in one place.

Change numbers here, not inside the problem scripts.  All values are SI units
(metres, newtons, hertz, volts, seconds) unless the name says otherwise
(for example FREE_AMP_NM is in nanometres).
"""
import os

# ---------------------------------------------------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------------------------------------------------
DEFAULT_URL = "https://smartafm.com"

# >>> JUDGES: paste the API key between the quotes (or set the AFM_KEY environment variable). <<<
# This is the ONE place for the key: all five scripts (p1 ... p5) read it from here.  Leave it empty in git.
API_KEY = ""


def get_url():
    """The twin's address: the AFM_URL environment variable, else the public server."""
    return os.environ.get("AFM_URL", DEFAULT_URL)


def get_key():
    """The API key, from (first found): API_KEY above, the AFM_KEY environment variable, or a line AFM_KEY=afm_...
    in a file called .env next to the scripts (git-ignored).  (A --key on the command line wins over all of these.)"""
    key = API_KEY.strip() or os.environ.get("AFM_KEY", "")
    if not key:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for folder in (os.getcwd(), here):
            path = os.path.join(folder, ".env")
            if os.path.exists(path):
                with open(path) as f:
                    for row in f:
                        if row.strip().startswith("AFM_KEY="):
                            key = row.split("=", 1)[1].strip().strip('"').strip("'")
                            break
            if key:
                break
    if not key:
        raise SystemExit("No API key: paste it into API_KEY in afmkit/config.py, or set the AFM_KEY environment "
                         "variable (or put AFM_KEY=afm_... in .env).")
    return key


# ---------------------------------------------------------------------------------------------------------------------
# Force limits
# ---------------------------------------------------------------------------------------------------------------------
FORCE_CAP = 10e-9          # the problems' hard limit on MaxForce
# Squeeze limit (measured on the twin, Dec 17, AC240, TipCheck 1 um, 64 x 64, 1 Hz): the steep walls of tall features
# give MaxForce spikes of 25-47 nN when the setpoint is far below the free amplitude, although the force model
# predicts ~2 nN.  A0 - A_setpoint = 6.75 nm (15 nm x 0.45) and 9 nm (20 x 0.45, 15 x 0.6): 78-82 pixels over 10 nN;
# 4.5 nm (10 x 0.45, 15 x 0.3) and 2.25 nm: none (max 1.6-2.7 nN).  Operating points keep A0 - A <= this
# (AC240-equivalent nanometres; the same scaling as the free amplitudes).
SQUEEZE_MAX_NM = 5.0
FORCE_TARGET = 7e-9        # what our scripts aim to stay under (a safety margin, because the force is only estimated)

# ---------------------------------------------------------------------------------------------------------------------
# Course rules of thumb (Nanosurf course, p7-8)
# ---------------------------------------------------------------------------------------------------------------------
RATIO_START = 0.80         # setpoint starts at 80 % of the free amplitude
RATIO_MIN = 0.25           # never below 25 %
RATIO_MAX = 0.92           # much above this the tip loses the surface
PHASE_REPULSIVE_DEG = 90.0  # phase below 90 deg = repulsive, above = attractive (the twin's own rule)
LIFTOFF_RATIO = 0.97       # amplitude above 97 % of the free amplitude = the tip has left the surface

# ---------------------------------------------------------------------------------------------------------------------
# Per-probe tables.  The script cannot choose the probe, but it recognises it from the resonance that Auto Tune finds.
#   f_lo, f_hi      : resonance range that identifies the probe (Hz)
#   k               : spring constant (N/m) of the twin's default lever for this probe.  The scripts do not read the
#                     lever settings at evaluation, so k comes from here once the probe is recognised from f0.
#   gain_start      : a safe first integral gain
#   gain_max        : never go above this
#   rate_max        : the fastest scan rate worth trying (Hz) at 64 points (scaled for other point counts)
#   free_amp_nm     : free amplitudes (nm) tried by the problem scripts, smallest first
#   force_c         : calibration factor of the force estimate (see metrics.estimate_peak_force); fitted against the
#                     twin's MaxForce channel during development with harness/calibrate_force.py
# Values marked "unverified" are first guesses that the harness should confirm.
# ---------------------------------------------------------------------------------------------------------------------
PROBES = {
    "AC240": dict(f_lo=20e3, f_hi=150e3, k=3.43, gain_start=10.0, gain_max=100.0, rate_max=6.0,
                  free_amp_nm=(8, 12, 18, 27, 36, 45), force_c=1.0,
                  # Problem 5: tip radius law R = a * Ac**b from the critical amplitude (unverified on the twin)
                  santos_a=6.07, santos_b=1.19),
    "AC160": dict(f_lo=150e3, f_hi=800e3, k=26.0, gain_start=10.0, gain_max=100.0, rate_max=6.0,
                  free_amp_nm=(4, 6, 9, 13, 18, 24), force_c=1.0,          # unverified
                  santos_a=6.07, santos_b=1.19),
    "AC55": dict(f_lo=800e3, f_hi=3e6, k=85.0, gain_start=10.0, gain_max=100.0, rate_max=6.0,
                 free_amp_nm=(2, 3, 4.5, 6.5, 9, 12), force_c=1.0,          # unverified
                 santos_a=6.07, santos_b=1.19),
}
DEFAULT_PROBE = "AC240"

# The twin's own default tip for each probe (read from the twin by loading each probe, Dec 17; development only).
# The datasheets differ from the twin (e.g. AC55 k 35 vs 85 N/m), so the twin's numbers are used.  These are only
# starting guesses / fallbacks: the judges may change the tip, and no script reads the tip settings at run time.
TIP_DEFAULTS = {
    "AC240": dict(radius=25e-9, half_angle=20.0, shape="sphere"),   # k 3.43 N/m, f0 60.5 kHz, Q 120
    "AC160": dict(radius=7e-9, half_angle=20.0, shape="sphere"),    # k 26 N/m, f0 300 kHz, Q 450
    "AC55": dict(radius=7e-9, half_angle=20.0, shape="sphere"),     # k 85 N/m, f0 1.6 MHz, Q 600
}


def probe_from_f0(f0):
    """Which probe row fits a measured resonance f0 (Hz).  Unknown -> the AC240 row."""
    for name, row in PROBES.items():
        if row["f_lo"] <= f0 < row["f_hi"]:
            return name
    return DEFAULT_PROBE


# Gain per tip speed (measured on the twin, Dec 17 training sweeps): the loop must be fast enough for how fast the tip
# moves over the sample.  Tip speed = 2 x scan size x scan rate (um/s).  With integral gain / speed below about 2
# the tip crashes into tall features: TipCheck lines reached 100-14000 nN (AC240 and AC160), at ANY free amplitude;
# 8-16 gave no line over 10 nN on AC240.  So every scan keeps  gain >= GAIN_PER_SPEED x speed,  and when the gain
# cannot go that high (ringing), the scan rate is lowered instead.  model_params.json "gain_per_speed" overrides.
# AC55 (small-amplitude sweep, 0.5 um TipCheck): lines crashed (500-20000 nN) up to a gain per speed of about 25 at
# free amplitudes under 1 nm; from 27 up every line stayed under 10 nN.  Its stiff/soft lines were fine from 7.
GAIN_PER_SPEED = {"AC240": 8.0, "AC160": 6.0, "AC55": 30.0}
# Only TipCheck's tall spikes crashed the AC240: on the other five samples no AC240 line passed 5 nN even at a gain per
# speed under 0.5 (squeeze <= 5 nm, amplitude <= 27 nm).  The AC160 crashed below 4 on every sample.  So when the
# sample classifier (sampleid.py) gives TipCheck a probability under 5 %, these values apply instead:
GAIN_PER_SPEED_RECOGNISED = {"AC240": 1.0, "AC160": 4.0, "AC55": 6.0}

# ---------------------------------------------------------------------------------------------------------------------
# Scanning defaults
# ---------------------------------------------------------------------------------------------------------------------
EXPLORE_POINTS = 64        # pixels per line while exploring (small = fast)
EXPLORE_RATE = 2.0         # Hz while exploring
FINAL_RATE = 1.0           # Hz for final images (slow enough to track; Problem 3 picks its own)
HOLD_REPLY_LIMIT_S = 240   # a held scan goes on by itself after 300 s; we always answer well before that

# Ringing detector (Problem 4): share of the amplitude-error power above this fraction of the line's Nyquist frequency
RING_CUTOFF = 0.5
RING_LIMIT = 0.6           # above this share the loop is ringing (unverified, tune with the harness)
RING_AC1 = -0.25           # lag-1 autocorrelation of the amplitude error below this = alternating = ringing

# Settle rule (Problem 4): gain changes less than SETTLE_TOL for SETTLE_LINES lines in a row
SETTLE_TOL = 0.05
SETTLE_LINES = 4
