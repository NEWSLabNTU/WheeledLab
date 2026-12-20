#!/usr/bin/env bash
# 094 P1 R1: Isaac Sim 4.5.0 (pip) + Isaac Lab v2.0.2 + WheeledLab upstream a5017ce with this
# branch's bench/p1 (p1-r1-lab202), into new directories, on the host's own terms:
#   SIM  /var/tmp/aeon/isaac-sim-4.5   the Python 3.10 venv holding Isaac Sim and torch
#   LAB  /var/tmp/aeon/isaaclab-2.0.2  Isaac Lab v2.0.2, installed editable into SIM's venv
#   WL   /var/tmp/aeon/WheeledLab-r1   NEWSLabNTU/WheeledLab, branch p1-r1-lab202 at $WL_SHA
# Budget: at most $BUDGET_GB in total (the three directories plus what Kit adds under
# ~/.cache/ov and ~/.local/share/ov), and / keeps at least $FLOOR_GB free. Checked before
# each step; a step that would cross either stops the install. Nothing else is touched: no sudo,
# no apt, no system Python, no existing directory.
#
#   WL_SHA=<commit> bash install_r1.sh <log-dir>
set -euo pipefail
log=${1:?usage: WL_SHA=<commit> install_r1.sh <log-dir>}
WL_SHA=${WL_SHA:?the p1-r1-lab202 commit to install}
SIM=/var/tmp/aeon/isaac-sim-4.5 LAB=/var/tmp/aeon/isaaclab-2.0.2 WL=/var/tmp/aeon/WheeledLab-r1
BUDGET_GB=60 FLOOR_GB=30
LAB_TAG=v2.0.2 LAB_SHA=b5fa0eb031a2413c182eeb54fa3a9295e8fd867c
WL_REPO=https://github.com/NEWSLabNTU/WheeledLab.git
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$log"
say() { echo "$(date -Is) $*" | tee -a "$log/install.log"; }
trap 'rc=$?; say "STOP: line $LINENO exited $rc (see the lines above in this log)"' ERR
kib() { { du -sxk "$@" 2>/dev/null || true; } | awk '{s+=$1} END {print s+0}'; }   # a missing path counts 0
kit0=$(kib ~/.cache/ov ~/.local/share/ov)
used_gb() { echo $(( ($(kib "$SIM" "$LAB" "$WL") + $(kib ~/.cache/ov ~/.local/share/ov) - kit0) / 1048576 )); }
free_gb() { df -Pk / | awk 'NR==2 {print int($4/1048576)}'; }
guard() {   # $1: the step, $2: GB the step may still add
    local u f; u=$(used_gb); f=$(free_gb)
    say "guard before $1: used ${u} GB of $BUDGET_GB, / free ${f} GB (floor $FLOOR_GB), step adds up to $2 GB"
    (( u + $2 <= BUDGET_GB )) || { say "STOP: $1 would pass the ${BUDGET_GB} GB budget"; exit 4; }
    (( f - $2 >= FLOOR_GB )) || { say "STOP: $1 would take / below ${FLOOR_GB} GB free"; exit 4; }
}

# -- preflight: new directories only, the platform 4.5 needs, the GPU named in the terms
for d in "$SIM" "$LAB" "$WL"; do [ ! -e "$d" ] || { say "STOP: $d exists (new directories only)"; exit 3; }; done
glibc=$(ldd --version | awk 'NR==1 {print $NF}')
say "host $(hostname) $(. /etc/os-release && echo "$PRETTY_NAME") glibc $glibc kernel $(uname -r)"
[ "$(printf '%s\n2.34\n' "$glibc" | sort -V | head -1)" = 2.34 ] || { say "STOP: glibc $glibc < 2.34 (isaacsim 4.5 wheels)"; exit 3; }
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total --format=csv,noheader | tee -a "$log/install.log"
command -v uv >/dev/null || { say "STOP: uv not found (it provides Python 3.10 without the system's)"; exit 3; }
guard preflight 0

# -- Python 3.10 venv (uv's own CPython, kept inside SIM), no pip cache anywhere
export UV_CACHE_DIR=$SIM/cache/uv UV_PYTHON_INSTALL_DIR=$SIM/python PIP_NO_CACHE_DIR=1 \
       PIP_CONSTRAINT=$here/constraints.txt OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1
mkdir -p "$SIM"
uv venv --seed --python 3.10 "$SIM/venv" >> "$log/install.log" 2>&1
PY=$SIM/venv/bin/python
"$PY" -m pip install -q --upgrade pip >> "$log/install.log" 2>&1
guard torch 8
"$PY" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 >> "$log/install.log" 2>&1
guard isaacsim 25
"$PY" -m pip install 'isaacsim[all,extscache]==4.5.0' --extra-index-url https://pypi.nvidia.com >> "$log/install.log" 2>&1

# -- Isaac Lab v2.0.2, its extensions, and isaaclab_rl with every framework: isaaclab_rl's
#    __init__ imports all its wrappers (rl_games, sb3, skrl, rsl_rl), so `from isaaclab_rl.rsl_rl
#    import ...` needs them all, as upstream's README's `./isaaclab.sh -i` installs them (R1 smoke 3;
#    isaaclab_mimic's robomimic extra is left out: nothing here uses it)
guard isaaclab 4
git clone -q --depth 1 --branch "$LAB_TAG" https://github.com/isaac-sim/IsaacLab.git "$LAB"
[ "$(git -C "$LAB" rev-parse HEAD)" = "$LAB_SHA" ] || { say "STOP: $LAB_TAG is not $LAB_SHA"; exit 3; }
( export PATH=$SIM/venv/bin:$PATH VIRTUAL_ENV=$SIM/venv; cd "$LAB" && ./isaaclab.sh -i rsl_rl ) >> "$log/install.log" 2>&1
"$PY" -m pip install -e "$LAB/source/isaaclab_rl[all]" >> "$log/install.log" 2>&1

# -- WheeledLab: upstream a5017ce plus bench/p1 (this branch); the four packages as upstream's README
guard wheeledlab 2
git clone -q --branch p1-r1-lab202 "$WL_REPO" "$WL"
git -C "$WL" checkout -q "$WL_SHA"
for p in wheeledlab wheeledlab_tasks wheeledlab_assets wheeledlab_rl; do
    "$PY" -m pip install -e "$WL/source/$p" >> "$log/install.log" 2>&1
done

# -- record
"$PY" -m pip freeze > "$log/pip-freeze.txt"
"$PY" - <<'PY' | tee -a "$log/install.log"
import importlib.metadata as m
print("releases", {p: m.version(p) for p in ("isaacsim", "isaaclab", "isaaclab_rl", "rsl-rl-lib",
      "torch", "gymnasium", "wheeledlab", "wheeledlab_rl", "wheeledlab_tasks")})
PY
for v in 'rsl-rl-lib==2\.3\.3' 'gymnasium==1\.0\.0' 'torch==2\.5\.1(\+cu121)?' 'isaacsim==4\.5\.0(\.0)?'; do   # torch's wheel adds +cu121
    grep -qiE "^$v\$" "$log/pip-freeze.txt" || { say "STOP: $v not what pip installed"; exit 5; }
done
say "WheeledLab $(git -C "$WL" log -1 --format='%H %s'); Isaac Lab $(git -C "$LAB" rev-parse HEAD)"
say "DONE sizes: SIM $(( $(kib "$SIM") / 1048576 )) GB, LAB $(( $(kib "$LAB") / 1048576 )) GB, WL $(( $(kib "$WL") / 1048576 )) GB, Kit caches +$(( ($(kib ~/.cache/ov ~/.local/share/ov) - kit0) / 1048576 )) GB; total $(used_gb) GB; / free $(free_gb) GB"
