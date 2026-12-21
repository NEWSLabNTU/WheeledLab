"""094 P1 R1: import, on CPU and outside Kit, every module the train and eval runs load.

Smoke 7 and the pin check after it found one missing piece each (pkg_resources, then
sentry_sdk.Hub) at the cost of a free-GPU window. This sweep finds them all at once.

The modules are every import statement (at any depth) in train_rl.py, eval_drift.py and every
file of the wheeledlab, wheeledlab_assets, wheeledlab_rl and wheeledlab_tasks packages, plus each of those packages' own
modules imported one by one, so a module behind an Isaac import is still reached on its own.
Each is imported in a fresh interpreter with CUDA hidden (CUDA_VISIBLE_DEVICES="").

    ok        imported
    needs-kit the missing module is one Kit provides once started (omni, carb, pxr, usdrt),
              or the error was raised inside Isaac Sim, Isaac Lab or Omniverse code (the
              innermost frame is in an isaacsim, isaaclab*, omni, carb or pxr path)
              The innermost frame decides, so a third-party package failing under an Isaac
              Lab wrapper (isaaclab_rl importing rsl_rl, say) is still a FAIL.
    FAIL      anything else: a missing or broken third-party package, or our own code

    python import_sweep.py <WheeledLab checkout>

Prints one line a module and a summary line; exits 1 on any FAIL.
"""
import ast
import json
import os
import subprocess
import sys

root = os.path.abspath(sys.argv[1])
SCRIPTS = ["source/wheeledlab_rl/scripts/train_rl.py", "bench/p1/eval_drift.py"]
PACKAGES = {p: "source/%s/%s" % (p, p) for p in
            ("wheeledlab", "wheeledlab_assets", "wheeledlab_rl", "wheeledlab_tasks")}
# where Isaac code lives: an error raised in such a path is Kit's to resolve
KIT_ROOTS = ("isaacsim", "isaaclab", "isaaclab_rl", "isaaclab_tasks", "isaaclab_assets",
             "omni", "carb", "pxr", "usdrt")
# modules that exist only once Kit has started (its extensions' paths): missing, they are
# needs-kit; any other missing module, the pip-installed isaacsim and isaaclab* included, FAILs
KIT_ONLY = ("omni", "carb", "pxr", "usdrt")


def py_files(d):
    for base, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if x not in ("logs", "__pycache__")]
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(base, f)


def module_of(path, pkg, pkgdir):
    rel = os.path.relpath(path, os.path.dirname(pkgdir))[:-3].split(os.sep)
    if rel[-1] == "__init__":
        rel = rel[:-1]
    return ".".join(rel)


mods, files = set(), [os.path.join(root, s) for s in SCRIPTS]
for pkg, d in PACKAGES.items():
    for f in py_files(os.path.join(root, d)):
        files.append(f)
        mods.add(module_of(f, pkg, os.path.join(root, d)))
for f in files:
    for node in ast.walk(ast.parse(open(f).read(), f)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.add(node.module)
mods.discard("__future__")

PROBE = r"""
import importlib, json, sys, traceback
kit, kit_only = %r, %r
try:
    importlib.import_module(sys.argv[1])
    print(json.dumps({"r": "ok"}))
except BaseException as e:
    tb = traceback.extract_tb(e.__traceback__)
    def kitpath(p):
        return any(("/%%s%%s" %% (k, c)) in p for k in kit for c in "/-.")
    missing = getattr(e, "name", None) or ""
    r = "needs-kit" if (missing.split(".")[0] in kit_only or (len(tb) > 1 and kitpath(tb[-1].filename))) else "FAIL"
    print(json.dumps({"r": r, "err": "%%s: %%s" %% (type(e).__name__, str(e).splitlines()[0][:160] if str(e) else ""),
                      "at": "%%s:%%d" %% (tb[-1].filename, tb[-1].lineno) if tb else ""}))
""" % (KIT_ROOTS, KIT_ONLY)

env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1")
count = {"ok": 0, "needs-kit": 0, "FAIL": 0}
for m in sorted(mods):
    try:
        p = subprocess.run([sys.executable, "-c", PROBE, m], capture_output=True, text=True,
                           timeout=120, env=env, cwd=root)
        out = [line for line in p.stdout.splitlines() if line.startswith("{")]
        res = json.loads(out[-1]) if out else {"r": "FAIL", "err": "no result, exit %d: %s" % (
            p.returncode, (p.stderr.strip().splitlines() or [""])[-1][:160])}
    except subprocess.TimeoutExpired:
        res = {"r": "FAIL", "err": "timeout 120 s"}
    count[res["r"]] += 1
    print("IMPORT", res["r"], m, res.get("err", ""), res.get("at", ""))
print("IMPORTS", "FAIL" if count["FAIL"] else "ok", json.dumps(count))
sys.exit(1 if count["FAIL"] else 0)
