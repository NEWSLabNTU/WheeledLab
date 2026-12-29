"""094 P1 option A: the startup friction pin and the focus indices of eval_drift.py.
Plain pytest on system python, no Isaac: python3 -m pytest bench/p1/test_drift_pins.py"""
from types import SimpleNamespace

import pytest

import drift_pins


def _cfg(static=(0.3, 0.5), dynamic=(0.3, 0.5)):
    term = SimpleNamespace(params={"static_friction_range": static,
                                   "dynamic_friction_range": dynamic,
                                   "restitution_range": (0.0, 0.0), "num_buckets": 20,
                                   "make_consistent": True})
    return SimpleNamespace(events=SimpleNamespace(change_wheel_friction=term))


def test_a_pin_makes_both_wheel_friction_ranges_one_value():
    cfg = _cfg()
    rec = drift_pins.pin_friction(cfg, 0.4)
    p = cfg.events.change_wheel_friction.params
    assert p["static_friction_range"] == (0.4, 0.4)
    assert p["dynamic_friction_range"] == (0.4, 0.4)
    # the term still runs, with its buckets: the draws that follow it are unchanged
    assert p["num_buckets"] == 20 and p["restitution_range"] == (0.0, 0.0)
    assert rec == {"term": "change_wheel_friction", "mu": 0.4,
                   "was": {"static_friction_range": [0.3, 0.5],
                           "dynamic_friction_range": [0.3, 0.5]}}


def test_no_pin_leaves_the_configuration_alone():
    cfg = _cfg()
    assert drift_pins.pin_friction(cfg, None) is None
    assert cfg.events.change_wheel_friction.params["static_friction_range"] == (0.3, 0.5)


@pytest.mark.parametrize("mu", [0.0, -0.1, float("nan"), float("inf")])
def test_a_pin_must_be_a_positive_friction(mu):
    with pytest.raises(ValueError, match="pin-friction"):
        drift_pins.pin_friction(_cfg(), mu)


def test_a_configuration_without_the_term_is_refused():
    cfg = SimpleNamespace(events=SimpleNamespace())
    with pytest.raises(ValueError, match="change_wheel_friction"):
        drift_pins.pin_friction(cfg, 0.4)


def test_focus_indices_parse_and_check_the_env_count():
    assert drift_pins.parse_focus("4,10,16,24,31", 32) == [4, 10, 16, 24, 31]
    assert drift_pins.parse_focus(" 31, 4 ,4", 32) == [4, 31]
    assert drift_pins.parse_focus("", 32) == []
    assert drift_pins.parse_focus(None, 32) == []
    for bad in ("32", "-1", "a", "4,,5"):
        with pytest.raises(ValueError, match="focus"):
            drift_pins.parse_focus(bad, 32)


def test_the_focus_summary_reads_the_per_env_results():
    laps = [3.5] * 6
    laps[2] = 2.0
    per_env = {"laps": laps, "off": [False, False, False, True, False, False],
               "spun": [False, True, False, False, False, False],
               "slip_deg": [50.0, 60.0, 30.0, 40.0, 45.0, 70.0],
               "speed": [1.7, 1.6, 1.5, 1.4, 1.8, 1.9]}
    s = drift_pins.focus_summary(per_env, [1, 2, 4], laps_bar=3.0)
    assert s["indices"] == [1, 2, 4]
    assert s["clean"] == [False, False, True]
    assert s["unclean"] == [1, 2]
    assert s["share_clean"] == pytest.approx(1 / 3)
    assert s["slip_deg"] == [60.0, 30.0, 45.0]
    assert drift_pins.focus_summary(per_env, [], laps_bar=3.0) is None


def test_eval_drift_wires_the_pin_before_the_env_is_built():
    """eval_drift.py needs Isaac to import, so its wiring is read from its source: both flags,
    the pin applied to the configuration before gym.make, and the pin and focus in the output."""
    import ast
    import os
    src = open(os.path.join(os.path.dirname(__file__), "eval_drift.py")).read()
    tree = ast.parse(src)
    flags = {a.value for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", "") == "add_argument" for a in n.args[:1]
             if isinstance(a, ast.Constant)}
    assert {"--pin-friction", "--focus"} <= flags
    assert src.index("drift_pins.pin_friction(env_cfg") < src.index("gym.make(task, cfg=env_cfg)")
    assert 'res["pins"] = {"friction": friction_pin}' in src
    assert 'res["focus"] = drift_pins.focus_summary(res["per_env"], focus' in src


def test_the_pinned_term_is_the_drift_tasks_wheel_friction():
    """The term pin_friction changes is the task's own: its name and its U(0.3, 0.5) ranges."""
    import os
    root = os.path.join(os.path.dirname(__file__), "..", "..")
    src = open(os.path.join(root, "source/wheeledlab_tasks/wheeledlab_tasks/drifting/mushr_drift_env_cfg.py")).read()
    block = src[src.index(f"{drift_pins.TERM} = EventTerm("):]
    block = block[:block.index("    )\n")]
    assert "randomize_rigid_body_material" in block and 'mode="startup"' in block
    for k in drift_pins.RANGES:
        assert f'"{k}": (0.3, 0.5)' in block
