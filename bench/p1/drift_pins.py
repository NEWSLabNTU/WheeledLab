"""094 P1 option A: pin the drift task's startup wheel friction, and pick env indices to report.

The task draws each wheel shape's friction at startup (DriftEventsRandomCfg's
change_wheel_friction: static and dynamic U(0.3, 0.5), 20 buckets, made consistent).
`pin_friction` makes both ranges a single value, mu. The term still runs, and samples its
buckets and their assignment as before, so the random draws that follow it (actuator damping,
base mass, the spawn) are the same as an unpinned eval's with the same env seed. Only the
friction values change.

`parse_focus` and `focus_summary` pick env indices (for example 11-28's hardest, 4, 10, 16,
24, 31) and summarise the per-env results for them. Every env still runs, so the indices keep
their draws. No Isaac import, so this is testable on system python."""
import math

TERM = "change_wheel_friction"
RANGES = ("static_friction_range", "dynamic_friction_range")


def pin_friction(env_cfg, mu):
    """Pin the wheel friction to ``mu`` (None: leave it). Returns the record for the eval's output:
    the term, mu, and the ranges it replaced."""
    if mu is None:
        return None
    if not (isinstance(mu, (int, float)) and math.isfinite(mu) and mu > 0):
        raise ValueError(f"--pin-friction {mu}: a friction coefficient above 0")
    term = getattr(getattr(env_cfg, "events", None), TERM, None)
    if term is None:
        raise ValueError(f"--pin-friction: the task's events have no {TERM} term")
    was = {k: list(term.params[k]) for k in RANGES}
    for k in RANGES:
        term.params[k] = (float(mu), float(mu))
    return {"term": TERM, "mu": float(mu), "was": was}


def parse_focus(text, n_envs):
    """``"4,10,16"`` as sorted unique indices below ``n_envs``; empty or None: none."""
    if not text or not text.strip():
        return []
    out = set()
    for part in text.split(","):
        part = part.strip()
        if not part.isdigit() or int(part) >= n_envs:
            raise ValueError(f"--focus {text!r}: env indices 0 to {n_envs - 1}, comma-separated")
        out.add(int(part))
    return sorted(out)


def focus_summary(per_env, indices, laps_bar):
    """The per-env results at ``indices``: clean (laps >= laps_bar, not off, not spun), which
    were unclean, their clean share, and each one's laps, slip and speed. None without indices."""
    if not indices:
        return None
    clean = [per_env["laps"][i] >= laps_bar and not per_env["off"][i] and not per_env["spun"][i]
             for i in indices]
    return {
        "indices": list(indices),
        "clean": clean,
        "unclean": [i for i, c in zip(indices, clean) if not c],
        "share_clean": sum(clean) / len(indices),
        "laps": [per_env["laps"][i] for i in indices],
        "off": [per_env["off"][i] for i in indices],
        "spun": [per_env["spun"][i] for i in indices],
        "slip_deg": [per_env["slip_deg"][i] for i in indices],
        "speed": [per_env["speed"][i] for i in indices],
    }
