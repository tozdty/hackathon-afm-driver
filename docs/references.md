# Acknowledgements and references

What this project uses from others, and what is our own. Where a citation was written from memory and not checked
against the paper, it says so.

## Provided by the organizers

* **The AFM digital twin and `afm_client.py`**: by Oxford Instruments Asylum Research, for Challenge 3.1 of
  [Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/). `afm_client.py` is included unchanged
  so the scripts run as handed in. The twin's guide and API documents were the main source for its settings and
  behaviour. These belong to the organizers and are **not** covered by this repository's MIT license.

## Data and models

* **No external datasets and no pretrained models.** Every number the scripts load (`afmkit/model_params.json`,
  `afmkit/force_gp.json`, the force tables in `afmkit/config.py`) was fitted by us on runs we made on the twin
  (`data/`, `data_fresh/`, `results/`, collected with `harness/`). The simulation-only channels (Truth, MaxForce)
  were used only for this offline training, never at run time.
* [SPIDER](https://github.com/psichen/SPIDER) and [afMLevel](https://github.com/mayatek1/afMlevel) were looked at but
  are not used or installed (both need PyTorch; afMLevel downloads pretrained models). Only one idea was taken from
  SPIDER: measuring how far the retrace is shifted sideways from the trace. `metrics.spider_shift` is our own code
  (a direct cross-correlation with a parabola peak), not copied from SPIDER. SPIDER: S. Pan and S. Scheuring,
  "Self-supervised denoising and restoration method for atomic force microscopy", *Nature Communications* (2026);
  code under the Apache License 2.0.

## Methods from the literature

| Used for | Source |
| --- | --- |
| #5 blind tip reconstruction (`tipshape.py`) | J. S. Villarrubia, "Algorithms for scanned probe microscope image simulation, surface reconstruction, and tip estimation", *J. Res. Natl. Inst. Stand. Technol.* **102**, 425 (1997). Read via the [Gwyddion user guide](https://gwyddion.net/documentation/user-guide-en/tip-convolution-artefacts.html). |
| #5 knee search: next candidate by the "straddle" rule (`tipsearch.py`) | B. Bryan et al., "Active learning for identifying function threshold boundaries", NIPS 2005. |
| #4 fuzzy rule guard and #3 fuzzy rate rules (`gptuner.py`, `fuzzy.py`) | Ji, Gui, Chen, Zhang and Chen, fuzzy PI tuner for AFM, *Ultramicroscopy* **281** (2026), [doi:10.1016/j.ultramic.2025.114281](https://doi.org/10.1016/j.ultramic.2025.114281). Our rule table is a simplified version for a single integral gain changed once per line. |
| #4 tuner and force check: Gaussian processes (`gptuner.py`, `forcemodel.py`) | Standard GP regression, e.g. C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press (2006). Written in numpy. |
| Truth-free quality score (`quality.py`) | Wavelet information-capacity image-quality metric, [*Sci. Rep.* (2024)](https://www.nature.com/articles/s41598-024-53846-y). The paper's code is MATLAB only, so ours is our own Haar version, *unverified against the paper*. |
| Peak-force estimate (`physics.py`) | DMT contact: B. V. Derjaguin, V. M. Muller and Yu. P. Toporov, *J. Colloid Interface Sci.* **53**, 314 (1975); Hertz contact (1882). The short-tap derivation from the virial is our own. |
| Energy lost per tap and virial (`physics.py`) | Standard tapping-mode results, e.g. J. P. Cleveland et al., *Appl. Phys. Lett.* **72**, 2613 (1998) and A. San Paulo and R. García, *Phys. Rev. B* **66**, 041406 (2002) *(citations from memory, unverified)*. The correction for driving below resonance is ours. |
| Gain boost when the tip lifts off (`controllers.py`) | The "parachuting" problem described by N. Kodera, M. Sakashita and T. Ando, *Rev. Sci. Instrum.* **77**, 083704 (2006). |
| Tip radius from the regime-flip amplitude (constants in `config.py`, **tested and not used**) | S. Santos et al., "A method to provide rapid in situ determination of tip radius in dynamic atomic force microscopy", *Rev. Sci. Instrum.* **83**, 043707 (2012) *(volume/page from memory, unverified)*. |
| Caution on learned image-quality scores (why fidelity is always checked against Truth offline) | Gelman et al., [*Beilstein J. Nanotechnol.* **16**, 83 (2025)](https://www.beilstein-journals.org/bjnano/articles/16/83). |

## Software

| Package | Where | License |
| --- | --- | --- |
| [requests](https://requests.readthedocs.io) | run time (`afm_client.py`) | Apache 2.0 |
| [NumPy](https://numpy.org) | run time | BSD 3-Clause |
| [SciPy](https://scipy.org) | run time (tip reconstruction, fits) | BSD 3-Clause |
| [scikit-learn](https://scikit-learn.org) | offline training only (`harness/train_model.py`) | BSD 3-Clause |
| [pytest](https://pytest.org) | tests only | MIT |

## License

Our code is under the [MIT License](../LICENSE), copyright 2026 tozdty. `afm_client.py` (organizers' code) is
excluded.

## AI assistance

Claude (Anthropic) helped with the design, code, analysis and documentation during development, as stated in the
README. No AI model is called at run time.
