"""Tests for run_r1.sh's seed attempts (094 P1 R1): void and failed runs set aside and rerun,
eval only when the training passed, and the stage stopped on a second failure.

CPU only, no GPU, no Isaac: run_r1.sh is sourced with RUN_R1_LIB=1 (its functions, no stage),
and wait_free and watched are replaced by stubs that play a scripted outcome per attempt.

    python3 -m pytest bench/p1/r1/test_run_r1.py
"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "run_r1.sh")
FULL = " 100% \u2501\u2501 5000/5000  [ 9:58:41 < 0:00:00 , 0 it/s ]"
CUT = "  40% \u2501\u2501 2000/5000  [ 3:58:41 < 6:00:00 , 0 it/s ]"

# The stubs. Each training or eval attempt pops the next outcome from $PLAN (a file, one a
# line): ok, void, crash (exit 1), cut (exit 0, a checkpoint but no final bar), nockpt (exit 0,
# the final bar but no checkpoint), noeval (exit 0, no eval.json).
STUBS = r'''
wait_free() { echo "wait_free" >> "$TRACE"; }
next_outcome() { local o; o=$(head -1 "$PLAN"); sed -i 1d "$PLAN"; echo "$o"; }
watched() {   # <name> <log> <cmd...>
    local name=$1 lg=$2 o rd; shift 2
    o=$(next_outcome); echo "$name $o" >> "$TRACE"
    case $name in
    *-eval)
        case $o in
        void) return 90 ;;
        crash) echo "Traceback (most recent call last):" > "$lg"; return 1 ;;
        noeval) echo "no record" > "$lg"; return 0 ;;
        ok) echo "EVAL {}" > "$lg"; echo '{}' > "$out/$stage/${name%-eval}.eval.json"; return 0 ;;
        esac ;;
    *-train)
        rd=$(run_dir "${name%-train}")
        case $o in
        void) mkdir -p "$rd/models"; echo "$CUT" > "$lg"; return 90 ;;
        crash) mkdir -p "$rd/models"; echo "Traceback (most recent call last):" > "$lg"; return 1 ;;
        cut) mkdir -p "$rd/models"; echo x > "$rd/models/model_4950.pt"; echo "$CUT" > "$lg"; return 0 ;;
        nockpt) mkdir -p "$rd/models"; echo "$FULL" > "$lg"; return 0 ;;
        ok) mkdir -p "$rd/models"; echo x > "$rd/models/model_4950.pt"; echo "$FULL" > "$lg"; return 0 ;;
        esac ;;
    esac
    echo "stub: no outcome for $name ($o)" >&2; return 99
}
'''


def run(tmp_path, plan, body, seed_dirs=()):
    out = tmp_path / "runs"
    logs = tmp_path / "logs"
    out.mkdir()
    logs.mkdir()
    (tmp_path / "plan").write_text("".join(o + "\n" for o in plan))
    for d in seed_dirs:   # a run directory left by an earlier attempt of the stage
        (logs / d).mkdir(parents=True)
    env = dict(os.environ, RUN_R1_LIB="1", RUNS_ROOT=str(logs), PY=sys.executable,
               PLAN=str(tmp_path / "plan"), TRACE=str(tmp_path / "trace"),
               FULL=FULL, CUT=CUT, EXPECT_GPUS="2")
    prog = f'source "{SCRIPT}" seeds "{out}"\nset +eu\n{STUBS}\n' + body
    p = subprocess.run(["bash", "-c", prog], capture_output=True, text=True, env=env, cwd=tmp_path,
                       timeout=60)
    trace = (tmp_path / "trace").read_text().split("\n") if (tmp_path / "trace").exists() else []
    left = (tmp_path / "plan").read_text().split()
    return p, [t for t in trace if t and t != "wait_free"], left, out / "seeds", logs


def seed1(tmp_path, plan, seed_dirs=()):
    return run(tmp_path, plan, 'one seed1 1 1024 5000; echo "rc=$?"', seed_dirs)


def rc(p):
    return int(p.stdout.strip().split("rc=")[-1].split()[0])


def test_ok_trains_then_evaluates(tmp_path):
    p, trace, left, st, logs = seed1(tmp_path, ["ok", "ok"])
    assert rc(p) == 0, p.stdout + p.stderr
    assert trace == ["seed1-train ok", "seed1-eval ok"]
    assert (st / "seed1.eval.json").exists()


def test_a_void_training_is_set_aside_and_rerun_from_zero(tmp_path):
    p, trace, left, st, logs = seed1(tmp_path, ["void", "ok", "ok"])
    assert rc(p) == 0, p.stdout + p.stderr
    assert trace == ["seed1-train void", "seed1-train ok", "seed1-eval ok"]
    assert (logs / "p1r1-runs-seeds-seed1-void1").is_dir()      # the run kept, moved aside
    assert (st / "seed1-void1" / "seed1.train.log").exists()     # and its out files
    assert (st / "seed1-void1" / "seed1.VOID").exists()
    assert "VOID" in (st / "run.log").read_text()


def test_two_voids_keep_two_numbered_copies(tmp_path):
    p, trace, left, st, logs = seed1(tmp_path, ["void", "void", "ok", "ok"])
    assert rc(p) == 0, p.stdout + p.stderr
    assert (logs / "p1r1-runs-seeds-seed1-void1").is_dir()
    assert (logs / "p1r1-runs-seeds-seed1-void2").is_dir()


def test_one_crash_is_kept_and_rerun_once(tmp_path):
    p, trace, left, st, logs = seed1(tmp_path, ["crash", "ok", "ok"])
    assert rc(p) == 0, p.stdout + p.stderr
    assert trace == ["seed1-train crash", "seed1-train ok", "seed1-eval ok"]
    assert (logs / "p1r1-runs-seeds-seed1-fail1").is_dir()
    assert (st / "seed1-fail1" / "seed1.train.log").exists()


def test_a_second_failure_stops_the_stage(tmp_path):
    p, trace, left, st, logs = seed1(tmp_path, ["crash", "cut", "ok", "ok"])
    assert rc(p) != 0
    assert trace == ["seed1-train crash", "seed1-train cut"]
    assert left == ["ok", "ok"]                     # nothing ran after the second failure
    assert (logs / "p1r1-runs-seeds-seed1-fail2").is_dir()
    assert "second failure" in (st / "run.log").read_text()


def test_a_run_without_the_final_bar_is_a_failure(tmp_path):
    p, trace, left, st, logs = seed1(tmp_path, ["cut", "ok", "ok"])
    assert rc(p) == 0, p.stdout + p.stderr
    assert trace[0] == "seed1-train cut"
    assert "ITER FAIL" in (st / "run.log").read_text()
    assert (logs / "p1r1-runs-seeds-seed1-fail1").is_dir()


def test_a_run_without_its_checkpoint_is_a_failure(tmp_path):
    p, trace, left, st, logs = seed1(tmp_path, ["nockpt", "ok", "ok"])
    assert rc(p) == 0, p.stdout + p.stderr
    assert (logs / "p1r1-runs-seeds-seed1-fail1").is_dir()


def test_a_failed_eval_reruns_the_eval_only(tmp_path):
    p, trace, left, st, logs = seed1(tmp_path, ["ok", "noeval", "ok"])
    assert rc(p) == 0, p.stdout + p.stderr
    assert trace == ["seed1-train ok", "seed1-eval noeval", "seed1-eval ok"]
    assert (st / "seed1-eval-fail1" / "seed1.eval.log").exists()
    assert (logs / "p1r1-runs-seeds-seed1" / "models" / "model_4950.pt").exists()   # not moved


def test_a_second_eval_failure_stops_the_stage(tmp_path):
    p, trace, left, st, logs = seed1(tmp_path, ["ok", "crash", "noeval", "ok"])
    assert rc(p) != 0
    assert trace == ["seed1-train ok", "seed1-eval crash", "seed1-eval noeval"]
    assert left == ["ok"]


def test_a_void_eval_is_rerun(tmp_path):
    p, trace, left, st, logs = seed1(tmp_path, ["ok", "void", "ok"])
    assert rc(p) == 0, p.stdout + p.stderr
    assert trace == ["seed1-train ok", "seed1-eval void", "seed1-eval ok"]
    assert (st / "seed1-eval-void1").is_dir()


def test_a_restart_after_a_passed_training_evaluates_only(tmp_path):
    (tmp_path / "runs" / "seeds").mkdir(parents=True)
    (tmp_path / "logs" / "p1r1-runs-seeds-seed1" / "models").mkdir(parents=True)
    (tmp_path / "logs" / "p1r1-runs-seeds-seed1" / "models" / "model_4950.pt").write_text("x")
    (tmp_path / "runs" / "seeds" / "seed1.train.log").write_text(FULL + "\n")
    p, trace, left, st, logs = run_again(tmp_path, ["ok"])
    assert rc(p) == 0, p.stdout + p.stderr
    assert trace == ["seed1-eval ok"]


def run_again(tmp_path, plan):
    """The stage started again in the same directories (the script was stopped by hand)."""
    (tmp_path / "plan").write_text("".join(o + "\n" for o in plan))
    if (tmp_path / "trace").exists():
        (tmp_path / "trace").unlink()
    out, logs = tmp_path / "runs", tmp_path / "logs"
    env = dict(os.environ, RUN_R1_LIB="1", RUNS_ROOT=str(logs), PY=sys.executable,
               PLAN=str(tmp_path / "plan"), TRACE=str(tmp_path / "trace"), FULL=FULL, CUT=CUT)
    prog = f'source "{SCRIPT}" seeds "{out}"\nset +eu\n{STUBS}\none seed1 1 1024 5000; echo "rc=$?"'
    p = subprocess.run(["bash", "-c", prog], capture_output=True, text=True, env=env, cwd=tmp_path,
                       timeout=60)
    trace = (tmp_path / "trace").read_text().split("\n") if (tmp_path / "trace").exists() else []
    left = (tmp_path / "plan").read_text().split()
    return p, [t for t in trace if t and t != "wait_free"], left, out / "seeds", logs


def test_a_restart_after_an_unfinished_training_counts_it_as_a_failure(tmp_path):
    (tmp_path / "runs" / "seeds").mkdir(parents=True)
    (tmp_path / "logs" / "p1r1-runs-seeds-seed1" / "models").mkdir(parents=True)
    (tmp_path / "runs" / "seeds" / "seed1.train.log").write_text(CUT + "\n")
    p, trace, left, st, logs = run_again(tmp_path, ["ok", "ok"])
    assert rc(p) == 0, p.stdout + p.stderr
    assert trace == ["seed1-train ok", "seed1-eval ok"]
    assert (logs / "p1r1-runs-seeds-seed1-fail1").is_dir()


def test_an_earlier_failure_counts_across_a_restart(tmp_path):
    (tmp_path / "runs" / "seeds").mkdir(parents=True)
    (tmp_path / "logs" / "p1r1-runs-seeds-seed1-fail1").mkdir(parents=True)
    (tmp_path / "runs" / "seeds" / "seed1-fail1").mkdir(parents=True)
    p, trace, left, st, logs = run_again(tmp_path, ["crash", "ok", "ok"])
    assert rc(p) != 0
    assert trace == ["seed1-train crash"]


def test_a_done_seed_is_skipped(tmp_path):
    (tmp_path / "runs" / "seeds").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    (tmp_path / "runs" / "seeds" / "seed1.eval.json").write_text("{}")
    p, trace, left, st, logs = run_again(tmp_path, ["ok"])
    assert rc(p) == 0
    assert trace == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
