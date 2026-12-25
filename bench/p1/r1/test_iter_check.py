"""Tests for iter_check.py (094 P1 R1): the training's final progress bar and an eval record.

CPU only, no Isaac: python3 -m pytest bench/p1/r1/test_iter_check.py
"""
import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iter_check  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# smoke 8's last two lines on 118 (2026-12-24), verbatim: tqdm.rich prints its bar once, when it
# closes, in a log that is not a terminal
SMOKE8_TAIL = (
    "Setting seed: 1\n"
    " 100% \u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501"
    "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501"
    "\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501 1/1  [ 0:00:01 < 0:00:00 , ? it/s ]\n"
)
FULL = " 100% \u2501\u2501\u2501\u2501 5000/5000  [ 9:58:41 < 0:00:00 , 0 it/s ]\n"
CUT = "  86% \u2501\u2501\u2501\u2501 4321/5000  [ 8:37:02 < 1:21:39 , 0 it/s ]\n"


def bar(text, n):
    return iter_check.check_bar(text, n)


def test_smoke8_passes_for_one_iteration():
    ok, msg = bar("warnings before\n" + SMOKE8_TAIL + "[Warning] PhysX convex hull fallback\n", 1)
    assert ok, msg
    assert msg == "1/1"


def test_a_full_seed_passes():
    ok, msg = bar("Setting seed: 3\n" + FULL, 5000)
    assert ok, msg


def test_a_run_cut_short_fails():
    ok, msg = bar(CUT, 5000)
    assert not ok
    assert "4321/5000" in msg


def test_no_bar_fails():
    ok, msg = bar("Setting seed: 1\nTraceback (most recent call last):\n", 5000)
    assert not ok
    assert "no progress bar" in msg


def test_a_bar_for_another_count_fails():
    ok, msg = bar(SMOKE8_TAIL, 5000)
    assert not ok
    assert "1/1" in msg


def test_only_the_last_bar_counts():
    assert bar(FULL + CUT, 5000)[0] is False
    assert bar(CUT + FULL, 5000)[0] is True


def test_carriage_returns_and_colour_codes():
    coloured = "\x1b[35m 100%\x1b[0m \x1b[38;5;197m\u2501\u2501\x1b[0m \x1b[32m5000/5000\x1b[0m  [ 9:58:41 < 0:00:00 ]"
    assert bar("  1% x 50/5000  [ 0:05 ]\r" + coloured + "\r\n", 5000)[0] is True
    assert bar(coloured.replace("5000/5000", "4999/5000") + "\r\n", 5000)[0] is False


def test_a_count_in_other_text_is_not_a_bar():
    # a fraction without the bar's "[ time" after it is not the bar
    assert bar("loaded 5000/5000 assets\n", 5000)[0] is False


# seed1-fail1's line 205 on 118 (2026-12-24), verbatim: tqdm.rich writes counts past 999 with a
# thousands separator, which the first BAR missed, failing two trainings that had completed
SEED1_FAIL1_BAR = (
    " 100% " + "\u2501" * 30 + " 5,000/5,000  [ 2:05:13 < 0:00:00 , 1 it/s ]\n"
)


def test_seed1_fail1s_real_bar_passes():
    ok, msg = bar("Setting seed: 1\n" + SEED1_FAIL1_BAR + "[Warning] PhysX convex hull fallback\n", 5000)
    assert ok, msg
    assert msg == "5000/5000"


def test_thousands_separators_and_plain_counts_both_parse():
    assert bar(" 100% \u2501\u2501 5,000/5,000  [ 2:05:13 < 0:00:00 , 1 it/s ]\n", 5000)[0] is True
    assert bar(SMOKE8_TAIL, 1) == (True, "1/1")


def test_a_separated_run_cut_short_fails():
    ok, msg = bar("  86% \u2501\u2501 4,321/5,000  [ 1:48:02 < 0:17:11 , 1 it/s ]\n", 5000)
    assert not ok
    assert "4321/5000" in msg


def test_a_separated_count_in_other_text_is_not_a_bar():
    assert bar("loaded 5,000/5,000 assets\n", 5000)[0] is False


FIXTURE = os.path.join(HERE, "fixtures", "evalsmoke1.eval.json")


def real():
    """evalsmoke attempt 1's record (118, 2026-12-24, smoke 8's model_0.pt), as eval_drift.py
    wrote it; only run_path, a host path, is replaced. per_env.start is a dict: the per-env draws
    are lists inside it, beside name lists that are not per env."""
    with open(FIXTURE, encoding="utf-8") as f:
        return json.load(f)


def record(envs=32, n=None):
    """The real record, cut to n values per env where envs says how many there should be."""
    n = envs if n is None else n
    r = real()
    r["envs"] = envs

    def cut(v):
        return v[:n] + [v[0]] * max(0, n - len(v))
    for k in iter_check.PER_ENV:
        r["per_env"][k] = cut(r["per_env"][k])
    st = r["per_env"]["start"]
    for path in iter_check.start_per_env_paths(st):
        d = st
        for p in path[:-1]:
            d = d[p]
        d[path[-1]] = cut(d[path[-1]])
    return r


def test_the_real_record_passes():
    ok, msg = iter_check.check_eval(real(), 32)
    assert ok, msg
    assert "32 envs" in msg


def test_the_real_records_start_draws_are_found():
    paths = {".".join(p) for p in iter_check.start_per_env_paths(real()["per_env"]["start"])}
    assert paths == {"material.static", "material.dynamic", "material.restitution", "body_mass",
                     "joint_damping", "actuator_damping.steering_joints", "actuator_damping.suspension",
                     "actuator_damping.throttle_joints", "actuator_damping.passive_joints",
                     "spawn_xy", "spawn_yaw"}


def test_an_eval_record_with_every_env_passes():
    ok, msg = iter_check.check_eval(record(), 32)
    assert ok, msg


def test_an_eval_record_missing_envs_fails():
    ok, msg = iter_check.check_eval(record(n=31), 32)
    assert not ok
    assert "laps" in msg


@pytest.mark.parametrize("key", ["laps", "off", "spun", "slip_deg", "speed"])
def test_each_measured_item_short_by_one_fails(key):
    r = real()
    r["per_env"][key] = r["per_env"][key][:31]
    ok, msg = iter_check.check_eval(r, 32)
    assert not ok and key in msg


@pytest.mark.parametrize("path", [("material", "dynamic"), ("body_mass",), ("spawn_yaw",),
                                  ("actuator_damping", "suspension")])
def test_a_start_draw_short_by_one_fails(path):
    r = real()
    d = r["per_env"]["start"]
    for p in path[:-1]:
        d = d[p]
    d[path[-1]] = d[path[-1]][:31]
    ok, msg = iter_check.check_eval(r, 32)
    assert not ok and path[-1] in msg


@pytest.mark.parametrize("key", ["share_clean", "slip_deg_median", "speed_mean", "passed"])
def test_a_record_without_a_bar_value_fails(key):
    r = real()
    del r[key]
    ok, msg = iter_check.check_eval(r, 32)
    assert not ok and key in msg


def test_a_start_that_is_not_a_dict_fails():
    r = real()
    r["per_env"]["start"] = [{}] * 32
    assert iter_check.check_eval(r, 32)[0] is False


def test_an_eval_record_without_per_env_fails():
    r = real()
    del r["per_env"]
    assert iter_check.check_eval(r, 32)[0] is False


def test_the_command_line(tmp_path):
    log = tmp_path / "seed1.train.log"
    log.write_text("x\n" + FULL, encoding="utf-8")
    run = lambda *a: subprocess.run([sys.executable, os.path.join(HERE, "iter_check.py"), *a],
                                    capture_output=True, text=True)
    p = run("bar", str(log), "5000")
    assert p.returncode == 0 and p.stdout.startswith("ITER ok 5000/5000"), p.stdout + p.stderr
    p = run("bar", str(log), "4999")
    assert p.returncode == 1 and p.stdout.startswith("ITER FAIL"), p.stdout
    p = run("bar", str(tmp_path / "missing.log"), "5000")
    assert p.returncode == 1 and "ITER FAIL" in p.stdout
    js = tmp_path / "smoke.eval.json"
    p = run("eval", FIXTURE, "32")
    assert p.returncode == 0 and p.stdout.startswith("EVALREC ok"), p.stdout + p.stderr
    js.write_text("{not json")
    p = run("eval", str(js), "32")
    assert p.returncode == 1 and p.stdout.startswith("EVALREC FAIL"), p.stdout


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
