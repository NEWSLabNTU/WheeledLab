#!/usr/bin/env bash
# 094 P1 R1: complete an install made by install_r1.sh at 23603b3 (which installed isaaclab_rl
# with rsl_rl only): add isaaclab_rl's other frameworks, as install_r1.sh now does and upstream's
# `./isaaclab.sh -i` did. `from isaaclab_rl.rsl_rl import ...` runs isaaclab_rl/__init__.py,
# which imports every wrapper (rl_games needs gym and rl-games 1.6.1, sb3 stable-baselines3),
# so without them train_rl.py cannot start (R1 smoke 3, 118).
# Same terms as install_r1.sh: the existing venv only, the pins (constraints.txt) held, the 60 GB
# budget and the 30 GB floor checked first, no pip cache.
#
#   bash install_r1_extras.sh <log-dir>
set -euo pipefail
log=${1:?usage: install_r1_extras.sh <log-dir>}
SIM=/var/tmp/aeon/isaac-sim-4.5 LAB=/var/tmp/aeon/isaaclab-2.0.2 WL=/var/tmp/aeon/WheeledLab-r1
PY=$SIM/venv/bin/python
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$log"
say() { echo "$(date -Is) $*" | tee -a "$log/extras.log"; }
trap 'rc=$?; say "STOP: line $LINENO exited $rc"' ERR
kib() { { du -sxk "$@" 2>/dev/null || true; } | awk '{s+=$1} END {print s+0}'; }
used=$(( $(kib "$SIM" "$LAB" "$WL" /var/tmp/aeon/r1-install) / 1048576 ))
free=$(df -Pk / | awk 'NR==2 {print int($4/1048576)}')
say "before: used ${used} GB of 60, / free ${free} GB (floor 30)"
(( used + 3 <= 60 && free - 3 >= 30 )) || { say "STOP: budget or floor"; exit 4; }
"$PY" -m pip freeze > "$log/freeze-before.txt"
PIP_NO_CACHE_DIR=1 PIP_CONSTRAINT=$here/constraints.txt PYTHONNOUSERSITE=1 \
    "$PY" -m pip install -e "$LAB/source/isaaclab_rl[all]" >> "$log/extras.log" 2>&1
"$PY" -m pip freeze > "$log/freeze-after.txt"
diff "$log/freeze-before.txt" "$log/freeze-after.txt" > "$log/freeze.diff" || true
for v in 'rsl-rl-lib==2\.3\.3' 'gymnasium==1\.0\.0' 'torch==2\.5\.1(\+cu121)?' 'isaacsim==4\.5\.0(\.0)?'; do
    grep -qiE "^$v\$" "$log/freeze-after.txt" || { say "STOP: $v moved"; exit 5; }
done
"$PY" -c 'import importlib.util as u; m=[x for x in ("gym","gymnasium","rl_games","stable_baselines3","skrl","rsl_rl") if u.find_spec(x) is None]; print("missing", m); raise SystemExit(1 if m else 0)' | tee -a "$log/extras.log"
say "DONE: $(grep -c '^>' "$log/freeze.diff") package line(s) added or changed (freeze.diff); SIM $(( $(kib "$SIM") / 1048576 )) GB; / free $(df -Pk / | awk 'NR==2 {print int($4/1048576)}') GB"
