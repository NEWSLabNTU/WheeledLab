"""094 P1 R1: read a train or eval command line through the script's own argparse, with no
Kit and no GPU.

wheeledlab_rl.startup.startup is replaced by a stand-in. The stand-in adds AppLauncher's
arguments to the script's parser, as startup does, parses, prints the result and exits
before any app starts. So the script's real parser reads the exact argv.

    python dry_parse.py train|eval <script> <args...>
"""
import json
import runpy
import sys

import wheeledlab_rl.startup as startup_mod
from isaaclab.app import AppLauncher

kind, script, args = sys.argv[1], sys.argv[2], sys.argv[3:]


def stand_in(parser=None, prelaunch_callback=None, register_cfgs=True):
    AppLauncher.add_app_launcher_args(parser)
    ns, rest = parser.parse_known_args()
    bad = [r for r in rest if kind == "eval" or "=" not in r or r.startswith("-")]
    seen = {k: v for k, v in vars(ns).items() if v not in (None, False, "", 0) or k == "kit_args"}
    print("PARSE", kind, "ok" if not bad else "FAIL", json.dumps(
        {"script": script, "args": seen, "hydra_overrides": rest if kind == "train" else None,
         "unparsed": bad}))
    sys.exit(0 if not bad else 1)


startup_mod.startup = stand_in
sys.argv = [script, *args]
runpy.run_path(script, run_name="__main__")
