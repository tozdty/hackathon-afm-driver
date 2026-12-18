# How it works

Details behind the [README](../README.md): what each script does step by step, the shared toolkit, the learned layer, the force checks and the test harness.

## The five scripts

| Script | Problem | What it does |
| --- | --- | --- |
| `p1_best_image.py` | #1 best image, MaxForce at or below 10 nN | Recognises the sample (8 gentle lines), tries the learned best point for that sample first, then ~10 operating points (free amplitude x setpoint) predicted to stay under 7 nN, a few lines each in one small held image; ranks them with the learned Truth-free quality score (or lag, loop error, lift-off and regime changes); tunes the gain; checks the force at the tuned gain on a few lines (lower gain, then gentler settings if needed) and reports `force_safety` ("verified", "estimated" or "no_safe_point"); scans the final image slowly with a fuzzy force guard. |
| `p2_repulsive_low_force.py` | #2 stable repulsive regime at the lowest force | Maps where the phase goes below 90 deg on every pixel (starting just below the amplitude that was repulsive in training for the recognised sample, setpoint lowered block by block; a block counts only if its mean phase is also below 84 deg), refines between the last attractive and the first repulsive amplitude, final held scan with a watchdog that presses harder if a line turns attractive (push size from fuzzy rules: more for a mostly attractive line, less as the measured force nears its growth limit). |
| `p3_fast_attractive.py` | #3 fastest attractive scan under 10 nN | Finds an operating point that is clearly attractive (default, then the learned low-force attractive points, then fallbacks); baseline at 1 Hz; rate ladder 1 to 10 Hz with the gain scaled to the rate (capped near ringing, or at the tuned gain) and kept above the tip-speed floor; fastest rate whose trace-retrace difference stays within 1.6x the 1 Hz value (`--tr-factor`) and, when the learned quality score is trustworthy, whose predicted error stays within 1.3x. The final image then runs under a fuzzy-rule rate controller (`afmkit/fuzzy.py`) that starts at the ladder's rate and speeds up, holds or slows down line by line from the line's measured-force estimate, trace-retrace and predicted error (`--ladder`: one fixed rate; `--adaptive`: the older two-rule controller). |
| `p4_gain_tuner.py` | #4 self-tuning integral gain | One held image; the StagedTuner starts from the learned gain for the recognised sample, then a small Gaussian-process search over log(gain) (cost = error + 2 x trace-retrace + drift), with a rule guard (hard thresholds on error size and trend) that backs off on ringing; it holds the gain once it settles. `--plain` uses the simpler GainTuner (ramp x1.5 until ringing, back off, trim), which is also the automatic fallback. |
| `p5_tip_estimation.py` | #5 blind tip estimation | Villarrubia blind reconstruction on the Height image (trace and retrace combined), then a sphere-on-cone and a punch-on-cone fit; half-angle also from the steepest walls; a learned correction of radius and angle when it beat the raw fit in leave-one-out tests on known tips; then a GP-guided candidate-tip search (`afmkit/tipsearch.py`) whose knee radius is averaged (geometric mean) with that estimate, with a radius range; where the image has tall isolated peaks (TipCheck) or equally curved crests and troughs, the radius comes from their curvature instead. `--run-id` analyses an existing scan. |

Rules every script follows: it runs unattended, it never changes the sample, tip, probe or scan size, it only reads
channels a real AFM has (Height, Amplitude, Phase, Deflection, ZSensor; never Truth, MaxForce, MinForce, NormMean),
and it chooses every other setting itself. The final image is at the judges' points and lines; exploration runs use
64 points.

## Toolkit (`afmkit/`)

| Module | What it does |
| --- | --- |
| `config.py` | Every constant: force cap and margin, course rules of thumb, per-probe tables, key handling |
| `instrument.py` | `prepare()`: Auto Tune, recognise the probe from f0, free amplitude/phase, nm-per-volt |
| `heldscan.py` | `HeldScan`: a held scan that hands every line to a controller; retries network errors |
| `controllers.py` | `GainTuner` (problem 4 and every final scan), `BlockPlan` (exploration in blocks of lines), `chain` |
| `metrics.py` | Per-line numbers: own amplitude error, trace-retrace, ringing (lag-1 autocorrelation), phase flips, lift-off; harness-only Height vs Truth |
| `forcemodel.py` | Predicts MaxForce from free amplitude and setpoint ratio (table measured on the twin; learned tables for AC160/AC55; see below) |
| `learned.py` | Reads `model_params.json` (plain numbers; missing or broken file = hand-written defaults) |
| `sampleid.py` | Recognises the sample type from a few lines (Gaussian classifier evaluated in numpy) |
| `quality.py` | Truth-free quality score: predicted Height-vs-Truth error from wavelet, trace-retrace and drift features, plus the physics signals of `physics.py` |
| `physics.py` | Probe-independent physics signals from the governing equations: energy lost per tap and stiffness (v8 sections 4 and 8A, corrected for the below-resonance drive and divided by 1/2 k A0^2 / Q), resonance shift, tip speed |
| `gptuner.py` | Problem 4's StagedTuner (warm start, 1-D Gaussian process, fuzzy guard) |
| `fuzzy.py` | Blended fuzzy rules (low / medium / high memberships, centroid): #3's line-by-line rate, #1's final-scan guard, #2's watchdog step |
| `recipes.py` | Building blocks: operating points, exploration, gain tuning, final image |
| `tipshape.py` | Blind tip reconstruction, tip model fits, and the forward check (re-scan the implied surface with each fitted tip) |
| `tipsearch.py` | Problem 5's candidate-tip search (GP over the radius, knee of the re-scan score) and the radius from tall peaks or crest and trough curvature |
| `runner.py` | Command-line options, the logbook and clean stopping shared by the five scripts |
| `blind.py` | `BlindTwin`: the twin as the judges' test suite shows it (hidden sample, tip and force channels) |
| `logbook.py` | The per-run log folder |

## The learned layer (trained offline, shipped as numbers)

The submitted scripts use only `requests`, `numpy` and `scipy`. Everything learned is fitted offline and saved as plain
numbers in `afmkit/model_params.json`; if that file is missing the scripts fall back to the hand-written values in
`afmkit/config.py`.

```bash
python -m harness.collect_training --probes AC240 AC160 --sizes 0.3 1.5   # random operating points, one held image
                                                                          # per probe x sample x size -> data/
python -m harness.collect_tips --n 14                                      # Problem 5 scans of known tips -> data/
pip install -r requirements-dev.txt                                        # scikit-learn, development only
python -m harness.train_model                                              # -> afmkit/model_params.json
```

What it holds: force tables per probe (90 % quantile of MaxForce over the lines scanned the way the scripts scan),
operating points that were reliably attractive at low force (Problem 3), per-sample presets (Problems 1-4), the
sample classifier, the quality score, the tuner's scales and the tip correction. Truth and the force channels are used
only here, for training; the scripts never read them.

Two rules found in the training data:

* Tip speed: with too little gain for the tip speed (2 x scan size x scan rate) the tip crashes into tall features
  (100-14000 nN on TipCheck). The scripts keep gain >= `config.GAIN_PER_SPEED` x speed, relaxed when the sample is
  recognised as something other than TipCheck.
* AC160: small free amplitudes are always repulsive (5-7 nN); attractive imaging needs a larger free amplitude
  (about 12-15 nm) and a lower setpoint, still at about 7-8 nN. AC55: 8-9 nN even at about 1 nm free amplitude, and
  practically never attractive.

## How the force is kept under 10 nN without MaxForce

At evaluation MaxForce cannot be read. On the twin the recorded channels do not track it pixel by pixel (pixels with
25-35 nN and with 1-3 nN showed the same phase and mean deflection), but the operating point sets it: the free
amplitude and how far the setpoint squashes it. `forcemodel.py` holds the line maximum of MaxForce measured on the
twin (AC240, stiff/soft sample) over a grid of free amplitudes and setpoint ratios, and the scripts only use points
predicted under 7 nN. Findings from the Dec 17 sweeps (AC240):

* Free amplitude up to about 27 nm: 2-7 nN at every setpoint ratio from 0.2 to 0.9.
* 34 nm: under 5 nN down to ratio 0.7, then 20-36 nN (the tip jumps to the repulsive branch).
* 41-55 nm: 12-77 nN, with spikes at the step edges.
* AC160 at 15.7 nm: 10-12 nN at the edges, about 3x what the k/Q scaling of the AC240 table predicts.

Other probes use the AC240 table scaled by k/Q (equal k A0 / Q taps about equally hard) times a probe factor.
`python -m harness.calibrate_force --probes AC160 AC55` measures a probe's own table and saves it to
`afmkit/force_table.json`, which then takes over (development only: it reads MaxForce).

Two more checks were added on Dec 17 night (see "Review fixes" in [experiments.md](experiments.md)):

* **Measured-force check (#1, #3).** The table predicts from the settings alone. Once a block of lines has been
  scanned at a point, `forcemodel.block_force_measured` also estimates the peak force from what the lines measured: the
  DMT short-tap force from each line's virial (one stiffness constant per probe) plus a Gaussian process on the
  leftover, taken cautiously (mean + 1.28 sd). The GP is exported as plain numbers in `afmkit/force_gp.json`, so the
  scripts still need only numpy. A point must pass both checks.
* **Gain-aware attractive force (#3).** In the attractive regime more gain means more force (AC240: about as the
  gain's 0.3 power at a given tip speed). `forcemodel.max_gain_attractive` caps the gain #3 may use.

## Test harness (`harness/`)

```bash
python -m harness.run_harness --fake --problems 1 2 3 4 5 --cases A B D   # offline plumbing test, no key, seconds
python -m harness.run_harness --problems 1 4 --cases A E                  # quick pass on the real twin
python -m harness.run_harness --full                                      # every problem and case (hours, AC55 slow)
```

The harness sets up each case (sample, scan size, probe, tip) with the full client, runs the script's `solve()` on a
`BlindTwin`, then grades the result with Truth and MaxForce (`harness/scorers.py`) and appends a row to
`results/harness.csv`. `harness/faketwin.py` is an offline cartoon of the twin for testing the code paths only; its
numbers say nothing about the real twin.

