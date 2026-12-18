# Results and limits

Test results on the live twin, graded with Truth and MaxForce by `harness/scorers.py` (development only). The step-by-step history of every change is in [experiments.md](experiments.md).

## Judging-style run, Dec 18

All five scripts, unattended and blind (`BlindTwin`), on three random cases that were never used for any choice:
sample, probe, scan size (one from each third of 200 nm - 2 um) and tip drawn at random (seed 1218), 64 x 64 images.
Graded with Truth and MaxForce by `harness/scorers.py`.

| | R1: flat, 235 nm, AC240, sphere 17.5 nm / 20.6 deg | R2: lamellar, 536 nm, AC160, sphere 17 nm / 23.9 deg | R3: stiff/soft, 1.05 um, AC160, punch 28.5 nm / 15.1 deg |
|---|---|---|---|
| #1 | 0.51 nm from Truth, MaxForce ~0 nN | 3.06 nm, 4.7 nN | **fail: 137 nN** on 2 of 4032 pixels (99.9th percentile 2.3 nN), lines 1 and 3 at the high starting gain; reported "verified" |
| #2 | 100 % repulsive, 42.9 nN | 100 % repulsive, 1.8 nN | 100 % repulsive, 99th percentile 1.0 nN, spikes to 241 nN |
| #3 | 6.4 s (10 Hz), 0.53 nm, 100 % attractive, 0.2 nN | **fail: 15.5 nN** (predicted 9.9 nN), 99 % attractive; the fuzzy controller slowed it from 3.3 to 1 Hz (61 s) | **fail:** no attractive point found, reported as such (`force_limit_expected_met: false`); spikes to 853 nN |
| #4 | settled on line 20, error 0.11 nm, trace-retrace 0.16 nm | line 13, 0.29 nm, 1.38 nm | line 9, 0.20 nm, 1.72 nm |
| #5 | sphere right, radius 12.1 nm (-31 %), angle 24.3 deg (+18 %) | sphere right, 17.3 nm (+2 %), 24.5 deg (+3 %) | **shape wrong** (sphere), 38.8 nm (+36 %), 25.5 deg (+69 %) |

What it shows:

* The AC160 remains the weak probe for #3: one miss above 10 nN that the measured-force model called safe, and one
  sample with no attractive point. On the AC240 #3 ran at 10 Hz with almost no force.
* On stiff/soft with the AC160 a few isolated pixels spike to hundreds of nN in every problem while 99.9 % of the
  image stays near 1-2 nN. #1's spikes came at the very start of the final image at the tuned gain (86); its fuzzy
  guard then eased the gain line by line, but too late for those two lines.
* A margin for #1 was tried after this run: exploration points whose measured-force estimate is above 8 nN go last
  (the R3 point was estimated at 9.6 nN while others were at 2.7-5.7 nN). Re-run on R3, it chose A0 2 nm (estimated
  5.9 nN), which spiked on 55 of 4032 pixels up to 68,570 nN and was further from Truth (6.47 vs 5.18 nm). So the
  margin is not used (`MEASURED_LIMIT` stays at 10 nN): on stiff/soft with the AC160 the measured-force estimate does
  not see these spikes, and a smaller free amplitude made them worse, not better. This is an open weak spot.

## First round and current weak spots

The table below is the first round of real-twin runs; later results for the changed parts are in the dated sections
of [experiments.md](experiments.md), and the current weak spots are summarised right after the table.

Real-twin test runs from Python, Dec 17, 64 x 64 (graded with Truth/MaxForce by `harness/scorers.py`). Cases:
A stiff/soft 1 um AC240, B lamellar 2 um AC160, D blazed 200 nm AC160, E TipCheck 1 um AC240, F flat 1 um AC55.

| Problem | Case | Result |
| --- | --- | --- |
| 1 | A | MaxForce 1.8 nN, Height vs Truth 2.97 nm RMS (tip limit 1.67 nm) |
| 1 | E | 1.7 nN, 4.5 nm RMS (sample recognised as TipCheck, 95 %) |
| 1 | B | 8.0 nN, 2.55 nm RMS; after the Dec 17 afternoon retraining 2.2 nN, 2.86 nm RMS |
| 1 | F | 4.6 nN, 0.55 nm RMS (flat sample, sub-nm free amplitude) |
| 2 | A | 100 % repulsive, 83 nN at A0 72 nm (before the map refinement) |
| 2 | E | 99.5 % repulsive (16 lines with a few attractive pixels), 152 nN (was 245 nN) |
| 2 | B | 100 % repulsive, 2.1 nN at A0 1.0 nm (was 51 % and 9.5 nN before the stricter repulsive test) |
| 2 | D | 100 % repulsive, 2.0 nN at A0 1.5 nm |
| 2 | F | 100 % repulsive, 1.9 nN at A0 0.4 nm |
| 3 | A | 3.3 Hz (19 s), 3.0 nm RMS, 2.3 nN, 100 % attractive |
| 3 | E | 1 Hz (64 s), 5.4 nm RMS, 2.6 nN, 87 % attractive |
| 3 | B | 99 % attractive at 1.5 Hz (43 s), 10.5 nN (first 0 % attractive, then 15.8 nN; learned AC160 attractive points brought it down) |
| 3 | D | 99 % attractive at 10 Hz, 14.4 nN |
| 3 | F | no attractive point under 10 nN exists for the AC55 in our data: gentlest repulsive scan, 1.3 nN |
| 4 | A | settled on line 10, error 0.06 nm, trace-retrace 0.10 nm |
| 4 | E | settled on line 13, error 0.22 nm, trace-retrace 0.68 nm |
| 4 | B | settled on line 11, error 0.06 nm, trace-retrace 0.29 nm |
| 4 | F | settled on line 13, error 0.05 nm, trace-retrace 0.38 nm |
| 5 | E TipCheck, sphere 8 nm 20 deg (128 x 128) | sphere, 4.2 nm, 36 deg (pixel 7.8 nm: radius not resolvable) |
| 5 | D blazed 200 nm, punch 15 nm 30 deg (128 x 128) | punch, 13.9 nm, 30.9 deg |

Fixes from these runs: the setpoint squeeze cap (`config.SQUEEZE_MAX_NM`), the tip-speed rule (`config.GAIN_PER_SPEED`),
p2's smallest-amplitude map with a mean-phase test and a stronger watchdog, p3's attractive-point search and gain
cap, p1/p3 fallbacks for the stiff AC55, and p5's choice rules (half-angle bound, radius floor).

Known weak spots (current main, Dec 18):

* Problem 3 on the AC160 stays attractive only above about 10 nN (case B: 11.3-11.5 nN after every fix tried: gentler
  points, lower gain, the fuzzy controller); the AC55 has no attractive point under 10 nN in our data. #3 reports
  `force_limit_expected_met: false` when it expects to miss.
* Problem 2 needs a large free amplitude on stiff/soft (83 nN) and TipCheck (152 nN) before every pixel is repulsive.
* Problem 1 can end with `force_safety: "no_safe_point"` when nothing tried passes the measured-force check; it then
  says so instead of reporting a pass.
* On stiff/soft with the AC160 a few pixels spike to hundreds of nN (or far more) in every problem, which the
  measured-force estimate does not see: #1 reported "verified" there and still exceeded 10 nN on 2 pixels (see
  "Judging-style run, Dec 18").
* Problem 5's radius: median error 21 % over 21 known and fresh tips (was 42-62 %); the crest/trough rule was chosen
  on only two scans.
* Still unverified: the Problem 3 fidelity threshold (not published; on stiff/soft even a slow image is ~3 nm from
  Truth) and every rule beyond the cases tested here.

Ideas tested on Dec 17 that did not help (kept here so nobody repeats them):

* Very high setpoints (ratio 0.9-0.98) at small free amplitudes, the usual recipe for gentle attractive imaging.
  AC160: 6 images (lamellar, stiff/soft, blazed; 200 nm and 2 um), 0 of 162 lines attractive (mean phase 72-83 deg);
  at ratio 0.95 and above the tip often lifts off the surface. Force about 2 nN at 1 nm free amplitude, about 10 nN
  at 7-9 nm. AC55: 3 images at 500 nm (stiff/soft, sinusoidal, blazed), 0 of 126 lines attractive (mean phase 68-80 deg, not one
  pixel above 90 deg), 6.5-7 nN at about 1 nm free amplitude and up to 22-35 nN at larger ones. In the twin these stiff levers
  stay in intermittent repulsive contact or lose the surface; they do not settle on the attractive branch.
* A lower limit (0.2, 0.5, 1 nm) on Problem 5's pixel-noise estimate, in case a zero estimate made the blind
  reconstruction too sharp: no better on the 14 known tips (radius error 59-92 % against 61 % without it). It stays at
  0 (`NOISE_FLOOR_NM` in `p5_tip_estimation.py`).
* A learned sphere/punch rule from how much better one fit matches than the other (`fit_shape_rule` in
  `harness/train_model.py`): the best threshold just calls every tip a punch (the majority in our 14 known tips), so
  the fit residuals carry no shape information. The training script guards against this and leaves the rule off.

