"""Unit tests for the fixes from the Dec 17 outside code review (run: python -m pytest tests).

No twin, no network: the twin-facing parts are replaced by small fakes."""
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import p2_repulsive_low_force as p2  # noqa: E402
import p5_tip_estimation as p5  # noqa: E402
from afmkit import forcemodel, learned, tipshape  # noqa: E402

ATTR_MODEL = {"AC240": dict(coef=[2.5, -2.2, 0.32], icpt=-4.3, quantile=0.9, n=100)}


@pytest.fixture
def attr_model(monkeypatch):
    real = learned.get

    def fake(*keys, default=None):
        if keys and keys[0] == "attractive_force":
            return ATTR_MODEL.get(keys[1], default) if len(keys) > 1 else ATTR_MODEL
        return real(*keys, default=default)

    monkeypatch.setattr(learned, "get", fake)


# --- #5: confidence -------------------------------------------------------------------------------------------------
def test_info_notes_keep_normal_confidence():
    assert p5.confidence(["learned correction: radius 5.0 -> 7.0 nm"]) == "normal"
    assert p5.confidence([]) == "normal"


def test_warning_notes_lower_confidence():
    notes = ["learned correction: radius 5.0 -> 7.0 nm"]
    p5.warn(notes, "image has little relief: low confidence")
    assert p5.confidence(notes) == "low"


# --- #5: geometry follows the forward-check shape -------------------------------------------------------------------
def _fake_fits(monkeypatch, best, fwd):
    fit = dict(best=best,
               sphere=dict(radius=20e-9, half_angle=30.0, rms_nm=1.0),
               punch=dict(radius=6e-9, half_angle=18.0, rms_nm=1.1))
    monkeypatch.setattr(tipshape, "blind_tip", lambda *a, **k: np.zeros((5, 5)))
    monkeypatch.setattr(tipshape, "fit_tip", lambda *a, **k: fit)
    monkeypatch.setattr(tipshape, "apex_radius_parabola", lambda *a, **k: 10e-9)
    monkeypatch.setattr(tipshape, "slope_half_angle", lambda *a, **k: (25.0, 0.5))
    monkeypatch.setattr(tipshape, "forward_residuals", lambda *a, **k: fwd)


def _image():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:32, :32]
    return 20e-9 * np.sin(xx / 3.0) * np.cos(yy / 4.0) + 1e-10 * rng.standard_normal((32, 32))


class _Log:
    def note(self, *a, **k):
        pass

    def set(self, *a, **k):
        pass

    def save_arrays(self, *a, **k):
        pass


@pytest.mark.parametrize("flag,radius_nm,theta", [(True, 6.0, 18.0), (False, 20.0, 30.0)])
def test_forward_shape_takes_its_own_geometry(monkeypatch, flag, radius_nm, theta):
    _fake_fits(monkeypatch, best="sphere", fwd={"sphere": 2.0, "punch": 1.0})
    monkeypatch.setattr(p5, "FORWARD_SHAPE", True)
    monkeypatch.setattr(p5, "FORWARD_GEOMETRY", flag)
    img = _image()
    out = p5.analyse(img, img, 5e-9, 5e-9, "AC240", _Log(), correct=False)
    assert out["shape"] == "punch"
    assert out["radius_nm"] == pytest.approx(radius_nm)
    assert out["half_angle_deg"] == pytest.approx(theta)
    assert out["geometry_from_fit"] == ("punch" if flag else "sphere")


# --- #3: gain-aware attractive force --------------------------------------------------------------------------------
def test_attractive_force_grows_with_gain(attr_model):
    lo = forcemodel.predict_attractive_force("AC240", 15e-9, 0.8, 5.0, 1.0, 1e-6)
    hi = forcemodel.predict_attractive_force("AC240", 15e-9, 0.8, 50.0, 1.0, 1e-6)
    assert 0 < lo < hi


def test_max_gain_hits_the_cap(attr_model):
    g = forcemodel.max_gain_attractive("AC240", 15e-9, 0.8, 2.0, 1e-6, 9e-9)
    assert g > 0
    f = forcemodel.predict_attractive_force("AC240", 15e-9, 0.8, g, 2.0, 1e-6)
    assert f == pytest.approx(9e-9, rel=1e-6)


def test_no_model_means_no_gain_limit(attr_model):
    assert forcemodel.max_gain_attractive("AC160", 15e-9, 0.8, 2.0, 1e-6, 9e-9) is None
    assert forcemodel.predict_attractive_force("AC160", 15e-9, 0.8, 10.0, 2.0, 1e-6) is None


# --- #2: watchdog floor -----------------------------------------------------------------------------------------------
def _dog(monkeypatch, ratio=0.6, force=lambda a0, r: 10e-9 * (1.0 - r) + 1e-9):
    monkeypatch.setattr(forcemodel, "predict_max_force", lambda a0, r, k, Q, probe: force(a0, r))
    monkeypatch.setattr(p2.recipes, "operating_point", lambda ctx, a0, r, **kw: {"setpoint_ac": r})
    ctx = types.SimpleNamespace(k=3.4, Q=120.0, probe="AC240")
    return p2.Watchdog(ctx, 40e-9, ratio, _Log())


def _attractive_line(n, frac=0.8):
    return types.SimpleNamespace(number=n, stats={"attr_frac": frac})


def test_watchdog_never_drops_more_than_the_cap(monkeypatch):
    dog = _dog(monkeypatch, force=lambda a0, r: 1e-9)       # flat force: only the total drop limits it
    for n in range(30):
        dog(_attractive_line(n), [])
    assert dog.ratio >= 0.6 - p2.WATCHDOG_MAX_DROP - 1e-9
    assert dog.at_limit


def test_watchdog_stops_at_force_growth(monkeypatch):
    dog = _dog(monkeypatch, ratio=0.9, force=lambda a0, r: 1e-9 / max(r, 0.05) ** 4)
    for n in range(30):
        dog(_attractive_line(n), [])
    assert dog.force(dog.ratio) <= p2.WATCHDOG_FORCE_GROWTH * dog.f_start * (1 + 1e-9)
    assert dog.at_limit


def test_watchdog_idle_on_repulsive_lines(monkeypatch):
    dog = _dog(monkeypatch)
    assert dog(_attractive_line(1, frac=0.0), []) is None
    assert dog.ratio == 0.6 and dog.changes == 0


# --- measured-force model: trains, exports and predicts with numpy alone ---------------------------------------------
def test_measured_force_trains_and_predicts(monkeypatch):
    pytest.importorskip("sklearn")
    from harness import train_model as tm
    rng = np.random.default_rng(1)
    rows = []
    for i in range(80):
        a0, r, v, e = rng.uniform(5, 40), rng.uniform(0.3, 0.9), rng.uniform(0.01, 0.5), rng.uniform(0.1, 2.0)
        f = 2.0 * (a0 / 10) ** 1.5 * (1.1 - r) * np.exp(0.2 * rng.standard_normal())
        rows.append(dict(probe="AC240", sample="flat", maxforce_nN=f, a0_nm=a0, ratio=r, k=3.4, Q=120.0,
                         qf=dict(V=v, E=e), gain=100.0, scan_size=1e-7, rate=1.0, stats=dict(ac1=0.9)))
    m = tm.fit_force_measured(rows, "AC240", lambda s: None, n_gp=60)
    assert m is not None
    monkeypatch.setitem(forcemodel._gp_cache, "all", {"AC240": m})
    f1 = forcemodel.predict_force_measured("AC240", 20e-9, 0.6, 3.4, 120.0, 0.2, 1.0)
    f2 = forcemodel.predict_force_measured("AC240", 20e-9, 0.6, 3.4, 120.0, 0.2, 1.0)
    assert f1 is not None and np.isfinite(f1) and f1 > 0 and f1 == f2
    assert forcemodel.predict_force_measured("AC160", 20e-9, 0.6, 26.0, 450.0, 0.2, 1.0) is None


def test_watchdog_stops_when_measured_force_grows(monkeypatch):
    dog = _dog(monkeypatch, force=lambda a0, r: 1e-9)       # the table would allow every push
    fms = iter([2e-9, 2e-9, 2e-9] + [3e-9] * 30)            # first lines set the start, then 1.5x
    monkeypatch.setattr(dog, "measured", lambda line: next(fms))
    for n in range(3):
        dog(_attractive_line(n, frac=0.0), [])
    dog(_attractive_line(3), [])
    assert dog.changes == 0 and dog.at_limit


def test_watchdog_measured_failure_is_ignored(monkeypatch):
    dog = _dog(monkeypatch, force=lambda a0, r: 1e-9)
    assert dog.measured(_attractive_line(1)) is None         # a fake line without channels: no estimate, no crash
    dog(_attractive_line(1), [])
    assert dog.changes == 1
