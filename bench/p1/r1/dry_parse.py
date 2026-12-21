"""094 P1 R1: read a train or eval command line through the script's own argparse, with no
Kit and no GPU, and resolve it as AppLauncher would (headless, the experience file).

wheeledlab_rl.startup.startup is replaced by a stand-in. The stand-in adds AppLauncher's
arguments and startup's own (add_startup_args) to the script's parser, as startup does,
parses, applies startup's camera rule (resolve_cameras), prints the result and exits before
any app starts. So the script's real parser reads the exact argv. R1 runs with --no_cameras
(smoke 6 died in the rendering experience's viewport on 118's driver), so the parse fails
unless the result is headless, enable_cameras false and isaaclab.python.headless.kit.

    python dry_parse.py train|eval <script> <args...>
    python dry_parse.py deps     the third-party modules `import isaaclab_rl` needs (its
                                 __init__ imports rl_games, sb3, skrl and rsl_rl), found or not
"""
import copy
import importlib.util
import json
import os
import runpy
import sys

if sys.argv[1] == "deps":
    # isaaclab_rl/__init__.py imports every wrapper; each wrapper's third-party imports
    need = ["gym", "gymnasium", "rl_games", "stable_baselines3", "skrl", "rsl_rl"]
    missing = [m for m in need if importlib.util.find_spec(m) is None]
    print("DEPS", "ok" if not missing else "FAIL", json.dumps({"need": need, "missing": missing}))
    sys.exit(1 if missing else 0)

import wheeledlab_rl.startup as startup_mod
from isaaclab.app import AppLauncher

kind, script, args = sys.argv[1], sys.argv[2], sys.argv[3:]


def stand_in(parser=None, prelaunch_callback=None, register_cfgs=True):
    AppLauncher.add_app_launcher_args(parser)
    add_startup_args(parser)
    ns, rest = parser.parse_known_args()
    bad = [r for r in rest if kind == "eval" or "=" not in r or r.startswith("-")]
    resolve_cameras(ns)        # what startup() does next, before AppLauncher(args)
    seen = {k: v for k, v in vars(ns).items() if v not in (None, False, "", 0) or k == "kit_args"}
    # AppLauncher's own resolution of these arguments, without _create_app (no Kit)
    launcher = AppLauncher.__new__(AppLauncher)
    launcher._config_resolution(copy.deepcopy(vars(ns)))
    resolved = {"headless": launcher._headless, "enable_cameras": launcher._enable_cameras,
                "experience": launcher._sim_experience_file}
    if resolved["headless"] is not True:
        bad.append("headless is not True")
    if resolved["enable_cameras"] is not False:
        bad.append("enable_cameras is not False")
    if os.path.basename(str(resolved["experience"])) != "isaaclab.python.headless.kit":
        bad.append("experience is not isaaclab.python.headless.kit")
    print("PARSE", kind, "ok" if not bad else "FAIL", json.dumps(
        {"script": script, "args": seen, "resolved": resolved,
         "hydra_overrides": rest if kind == "train" else None, "unparsed": bad}))
    sys.exit(0 if not bad else 1)


add_startup_args, resolve_cameras = startup_mod.add_startup_args, startup_mod.resolve_cameras
startup_mod.startup = stand_in
sys.argv = [script, *args]
runpy.run_path(script, run_name="__main__")
