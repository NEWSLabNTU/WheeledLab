"""094 P1 R1: did a training run finish its iterations, and is an eval record complete?

    python bench/p1/r1/iter_check.py bar <train.log> <iterations>   -> "ITER ok n/N" or "ITER FAIL ..."
    python bench/p1/r1/iter_check.py eval <eval.json> <envs>        -> "EVALREC ok ..." or "EVALREC FAIL ..."

Exit 0 on ok, 1 on FAIL.

bar: upstream's runner prints no "Learning iteration" line, and it saves a checkpoint every 50
iterations but not at the end, so model_4950.pt alone does not show that iterations 4951-4999 ran.
The only end-of-loop marker is tqdm.rich's bar. In a log that is not a terminal it is printed
once, when the bar closes, e.g. smoke 8 (118, 2026-12-24):
    100% ━━━━ 1/1  [ 0:00:01 < 0:00:00 , ? it/s ]
The last such line must read N/N, where N is the iteration count asked. A run that dies in the
loop leaves a shorter count or no bar.

eval: the record eval_drift.py writes must hold the bar's values (share_clean, slip_deg_median,
speed_mean, passed) and every env's value of every measured item (per_env laps, off, spun,
slip_deg, speed). per_env.start is a dict (094 P1 R0's start draws): its per-env draws (material,
body_mass, joint_damping, actuator_damping's groups, spawn_xy, spawn_yaw) must have a value per
env too; its name lists (shape_names, body_names, joint_names) are not per env and are not counted.
evalsmoke attempt 1 (118, 2026-12-24) failed on this check alone, which had wanted start as a list.
"""
import json
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# "n/N  [ 0:00:01": the count, then the elapsed time; tqdm.rich writes 5000 as "5,000"
BAR = re.compile(r"(\d[\d,]*)/(\d[\d,]*)\s+\[\s*\d")
PER_ENV = ("laps", "off", "spun", "slip_deg", "speed")      # the measured items, per env
BAR_KEYS = ("share_clean", "slip_deg_median", "speed_mean", "passed")
START_PER_ENV = (("material", "static"), ("material", "dynamic"), ("material", "restitution"),
                 ("body_mass",), ("joint_damping",), ("spawn_xy",), ("spawn_yaw",))
START_GROUPS = ("actuator_damping",)   # a dict of per-env lists, one per actuator group


def check_bar(text, iterations):
    last = None
    for line in ANSI.sub("", text).replace("\r", "\n").split("\n"):
        m = None
        for m in BAR.finditer(line):
            pass
        if m:
            last = (int(m.group(1).replace(",", "")), int(m.group(2).replace(",", "")))
    if last is None:
        return False, "no progress bar in the log"
    n, total = last
    if n == total == iterations:
        return True, f"{n}/{total}"
    return False, f"last bar {n}/{total}, expected {iterations}/{iterations}"


def start_per_env_paths(start):
    """The per-env draws in per_env.start, as key paths: the fixed ones, and every actuator group."""
    paths = list(START_PER_ENV)
    for g in START_GROUPS:
        if isinstance(start.get(g), dict):
            paths += [(g, k) for k in sorted(start[g])]
        else:
            paths.append((g,))
    return paths


def check_eval(rec, envs):
    if not isinstance(rec, dict) or not isinstance(rec.get("per_env"), dict):
        return False, "no per_env"
    if rec.get("envs") != envs:
        return False, f"envs {rec.get('envs')}, expected {envs}"
    for k in BAR_KEYS:
        if k not in rec:
            return False, f"no {k}"
    for k in PER_ENV:
        v = rec["per_env"].get(k)
        if not isinstance(v, list) or len(v) != envs:
            return False, f"per_env.{k} has {len(v) if isinstance(v, list) else 'no'} values, expected {envs}"
    start = rec["per_env"].get("start")
    if not isinstance(start, dict):
        return False, "per_env.start is not a dict"
    for path in start_per_env_paths(start):
        v = start
        for p in path:
            v = v.get(p) if isinstance(v, dict) else None
        if not isinstance(v, list) or len(v) != envs:
            n = len(v) if isinstance(v, list) else "no"
            return False, f"per_env.start.{'.'.join(path)} has {n} values, expected {envs}"
    return True, f"{envs} envs, checkpoint {rec.get('checkpoint')}, share_clean {rec.get('share_clean')}"


def main(argv):
    if len(argv) != 4 or argv[1] not in ("bar", "eval"):
        print(__doc__, file=sys.stderr)
        return 2
    kind, path, n = argv[1], argv[2], int(argv[3])
    tag = "ITER" if kind == "bar" else "EVALREC"
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            ok, msg = check_bar(f.read(), n) if kind == "bar" else check_eval(json.load(f), n)
    except (OSError, ValueError) as e:
        ok, msg = False, f"{path}: {e}"
    print(f"{tag} {'ok' if ok else 'FAIL'} {msg}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
