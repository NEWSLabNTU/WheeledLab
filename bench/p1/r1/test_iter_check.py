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


def record(envs=32, n=None):
    n = envs if n is None else n
    per = dict(laps=[3.1] * n, off=[False] * n, spun=[False] * n, slip_deg=[45.0] * n,
               speed=[1.5] * n, start=[{}] * n)
    return dict(envs=envs, checkpoint=0, share_clean=1.0, per_env=per)


def test_an_eval_record_with_every_env_passes():
    ok, msg = iter_check.check_eval(record(), 32)
    assert ok, msg


def test_an_eval_record_missing_envs_fails():
    ok, msg = iter_check.check_eval(record(n=31), 32)
    assert not ok
    assert "laps" in msg


def test_an_eval_record_without_per_env_fails():
    r = record()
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
    js.write_text(json.dumps(record()))
    p = run("eval", str(js), "32")
    assert p.returncode == 0 and p.stdout.startswith("EVALREC ok"), p.stdout + p.stderr
    js.write_text("{not json")
    p = run("eval", str(js), "32")
    assert p.returncode == 1 and p.stdout.startswith("EVALREC FAIL"), p.stdout


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
