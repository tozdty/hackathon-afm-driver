"""Fuzzy-rule controllers (afmkit/fuzzy.py): the rule tables behave as their docstrings say."""
from afmkit import fuzzy


def test_memberships_cover_the_range():
    assert fuzzy.low(0.3) == 1.0 and fuzzy.high(0.3) == 0.0
    assert fuzzy.medium(0.85) == 1.0
    assert fuzzy.high(1.2) == 1.0 and fuzzy.low(1.2) == 0.0


def test_rate_factor_rules():
    assert fuzzy.rate_factor([0.3, 0.2]) > 1.2            # all low: speed up
    assert fuzzy.rate_factor([0.3, 1.1]) < 0.75           # one high: slow down
    assert abs(fuzzy.rate_factor([0.85, 0.3]) - 1.0) < 1e-9   # medium: hold
    assert fuzzy.rate_factor([0.3, 0.3], hard=[1.0]) < 1.0    # ringing / lift-off slows down too
    assert fuzzy.rate_factor([None, None]) == 1.0


def test_guard_action_rules():
    g, dr = fuzzy.guard_action(1.2, 0.3)                  # force over the limit: ease off
    assert g < 0.85 and dr > 0
    g, dr = fuzzy.guard_action(0.3, 0.3)                  # all well inside: win back gain
    assert g > 1.0 and dr == 0
    g, dr = fuzzy.guard_action(0.3, 1.3)                  # tracking poor, force low: hold (no gain past tuned)
    assert g == 1.0 and dr == 0


def test_setpoint_step_rules():
    assert fuzzy.setpoint_step(0.0, 0.3) == 0.0           # no attractive pixels: no step
    big = fuzzy.setpoint_step(0.6, 0.3)
    small = fuzzy.setpoint_step(0.6, 0.9)
    assert big > small >= 0.0
    assert fuzzy.setpoint_step(0.6, 1.2) < 0.01           # force at its growth limit: (almost) no step


def test_gptuner_small_and_rising_rule_can_fire():
    from afmkit.gptuner import fuzzy_allow
    cut = dict(e_scale=0.24, e_small=0.011, de_scale=0.15)
    # error below the 25th percentile but rising fast: the gain may not go up (anti-ringing rule)
    assert fuzzy_allow(0.005, 0.1, cut) == (True, False, False)
    assert fuzzy_allow(0.2, 0.1, cut) == (False, True, True)


def test_p1_force_safety_statuses(monkeypatch):
    """#1 reports 'verified', 'estimated' or 'no_safe_point' and never passes off the last as safe."""
    import types
    import p1_best_image as p1
    from afmkit import recipes

    class Log:
        def note(self, *a):
            pass

    ctx = types.SimpleNamespace()
    best = dict(_a0=20e-9, _ratio=0.7, gain=50.0, _force=5e-9)
    monkeypatch.setattr(recipes, "operating_point", lambda ctx, a0, r, gain=None, rate=None: dict(_a0=a0, _ratio=r, gain=gain))
    monkeypatch.setattr(recipes, "predicted_force", lambda ctx, a0, r: 5e-9)
    for fms, want in (([4e-9], "verified"), ([None], "estimated"), ([12e-9] * 5, "no_safe_point"),
                      ([12e-9, 11e-9, 9e-9], "verified")):
        seq = iter(fms)
        monkeypatch.setattr(recipes, "final_gain_force_check", lambda ctx, s, log, rate, label="": (s["gain"], next(seq)))
        _, _, status = p1.final_force_safety(ctx, best, Log(), 1.0)
        assert status == want, (fms, status)
