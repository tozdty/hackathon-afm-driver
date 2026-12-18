# AFM digital twin: Microscopy Hackathon 3, Challenge 3.1

[![Built with Claude](https://img.shields.io/badge/Built%20with-Claude-D97757)](https://claude.ai)

Optimizing AC mode (tapping) imaging with the Oxford Instruments Asylum Research AFM digital twin, for [Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) (Dec 15–17, 2026).

Five scripts, one per problem, each work like an "auto" button on a real AFM: start it, it tunes the probe, recognises
the sample, tries settings line by line on a held scan, runs the final image and reports. They work blind: they read
only channels a real AFM records (Height, Amplitude, Phase, Deflection, ZSensor; never Truth or the force channels),
never change the sample, tip, probe or scan size, and choose every other setting themselves. Force is kept under
10 nN without reading MaxForce: a force table measured on the twin checks settings before they are used, and a
physics + Gaussian-process estimate checks the lines as they are scanned. Everything learned was trained offline and
ships as plain numbers, so the scripts need only `requests`, `numpy` and `scipy`.

## Quick start

**Packages:** besides the organizers' `requests` and `numpy`, the scripts also need **`scipy`** (used for the tip
reconstruction and fits): `pip install requests numpy scipy`, or `pip install -r requirements.txt`, or `pip install .`.

```bash
pip install -r requirements.txt   # requests, numpy, scipy (or: pip install .)
export AFM_KEY=afm_...            # your key from the twin's web page (API > Make a new key); never commit it
python p1_best_image.py           # or p2_..., p3_..., p4_..., p5_...
python run.py                     # or: a menu to pick a problem (1-5)
python run.py 3 --sample lamellar --probe AC160 --scan-size 2e-6   # set up a test case first, then run #3
```

`run.py` is only a convenience launcher for demos: it can set up a test case (sample, probe, scan size, points, tip)
the way the judges would, then starts the chosen script, passing on any other options. The five scripts stay the
deliverable and run on their own.

**Judges:** the key has one place: `API_KEY = ""` at the top of `afmkit/config.py`. Paste the key there (or set the
`AFM_KEY` environment variable) and every script uses it.

On Colab, open `notebooks/run_on_colab.ipynb`: it clones the repo, installs the packages and asks for the key
with a hidden prompt.

Every script prints its result as JSON and writes a logbook to `results/<script>_<time>/`
(`log.txt`, `lines.csv` with every scanned line, `summary.json`).

## The five problems

| Script | Approach | Judging-style result (3 random blind cases, Dec 18) |
| --- | --- | --- |
| `p1_best_image.py` (#1 best image, MaxForce <= 10 nN) | Tries ~10 operating points that pass the force checks, ranks them with a learned Truth-free quality score, tunes the gain, re-checks the force and reports `force_safety`; slow final scan under a fuzzy force guard | 0.51 nm and 3.06 nm from Truth; on stiff/soft with the AC160, 2 of 4032 pixels hit 137 nN |
| `p2_repulsive_low_force.py` (#2 repulsive, lowest force) | Maps where every pixel's phase drops below 90 deg, starting from the smallest free amplitude; final scan with a fuzzy watchdog that presses harder only if a line turns attractive | 100 % repulsive in all three; 42.9 nN (AC240 flat), 1.8 nN and ~1 nN (AC160) |
| `p3_fast_attractive.py` (#3 fastest attractive scan) | A rate ladder (1 to 10 Hz) picks the start rate; fuzzy rules then speed up, hold or slow down line by line from the force estimate and tracking | 6.4 s at 10 Hz on the AC240; the AC160 missed 10 nN on one case and had no attractive point on another (reported) |
| `p4_gain_tuner.py` (#4 self-tuning gain) | Learned start gain, then a small Gaussian-process search over log(gain) with a rule guard against ringing; holds once settled | Settled on lines 20, 13 and 9 |
| `p5_tip_estimation.py` (#5 blind tip) | Blind tip reconstruction, sphere and punch fits with a re-scan check for the shape, learned correction, GP search over candidate tips | Radius -31 %, +2 %, +36 %; shape right 2 of 3 (median radius error 21 % over 21 test tips) |

Step-by-step details: [docs/how-it-works.md](docs/how-it-works.md).

## What it can and can't do

**It can:**

* Run unattended on any of the twin's samples, probes and scan sizes, choosing every setting except the scan size and
  reading only the channels a real AFM records.
* Aim to keep the force under 10 nN without reading MaxForce, by checking settings against a measured force table
  before use and estimating force line by line while scanning, and report when it expects to miss: #3 gives
  `force_limit_expected_met: false` instead of hiding it.
* Set its own fidelity target for #3. The organizers never published a threshold, so #3 accepts the fastest rate whose
  trace-retrace difference stays within 1.6x the slow (1 Hz) scan's, plus a learned Height-vs-Truth error guard.
  `--tr-factor` changes the 1.6 (smaller = safer image, slower scan).

**It can't:**

* Image in the attractive regime under 10 nN with stiff probes. The AC160 needs about 11 nN or more for #3, and the
  AC55 has no attractive point under 10 nN in our data. #3 still scans and flags the miss.
* Catch single-pixel force spikes. On stiff/soft with the AC160, a few isolated pixels reach hundreds of nN that the
  line-by-line force estimate does not see.
* Reach low force for #2 on stiff/soft and TipCheck with the AC240. Making every pixel repulsive there needs a large
  free amplitude, which means 83-152 nN.

Full results, the first-round tables and what is still unverified: [docs/results.md](docs/results.md). Everything
tried, kept or dropped, with numbers: [docs/experiments.md](docs/experiments.md).

## Repository map

| Path | What it is |
| --- | --- |
| `p1_best_image.py` ... `p5_tip_estimation.py` | The five problem scripts (the deliverable; one per problem) |
| `run.py` | Optional launcher: menu or `python run.py <1-5> [--sample --probe --scan-size ...]` |
| `afm_client.py` | The organizers' Python client for the twin (unchanged) |
| `afmkit/` | The shared toolkit the scripts import (table below), with the learned numbers `model_params.json` and `force_gp.json` |
| `harness/` | Development only: test harness that plays the judge, data collection, training (`train_model.py`), evaluations |
| `tests/` | Unit tests (`python -m pytest -q tests`, no twin needed) |
| `data/`, `data_fresh/` | Training scans, and a fresh judging-style test set never used for training |
| `docs/` | [How it works](docs/how-it-works.md), [results and limits](docs/results.md), [experiments log](docs/experiments.md), [acknowledgements and references](docs/references.md) |
| `notebooks/run_on_colab.ipynb` | Runs the scripts on Google Colab |
| `requirements.txt`, `requirements-dev.txt` | Run-time packages (requests, numpy, scipy); development extras (scikit-learn, pytest) |
| `pyproject.toml` | The same dependencies in the standard Python format (`pip install .`, or `pip install .[dev]` for the extras) |

## Acknowledgements

The AFM digital twin and `afm_client.py` are by Oxford Instruments Asylum Research. No external datasets or
pretrained models are used: everything learned was fitted on our own twin runs. Papers, methods and package
licenses: [docs/references.md](docs/references.md).

License: [MIT](LICENSE), except `afm_client.py`, which belongs to the organizers.

## Contributors

* **[tozdty](https://github.com/tozdty)**: author. Set the goals, made the design decisions, and reviewed and
  merged every change.
* **Claude** (AI assistant by Anthropic): helped with the design, code, analysis and documentation during development.
  Claude is not used at run time: the scripts run on their own, with no AI assistant or cloud service, as the
  hackathon rules require.
