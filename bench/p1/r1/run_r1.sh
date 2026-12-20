#!/usr/bin/env bash
# 094 P1 R1 (counted): upstream WheeledLab a5017ce on Isaac Sim 4.5.0 / Isaac Lab 2.0.2, as
# 11-28's seeds stage: seeds 1-5, 1024 envs, 5000 iterations, RSS_DRIFT_CONFIG, no wandb, no
# video; then bench/p1/eval_drift.py (32 envs, 30 s, env seed 42) on each seed's last checkpoint.
# Upstream's runner saves every 50 iterations and not at the end, so the last is model_4950.pt
# (11-28's rsl-rl 5 runner saved model_4999.pt); upstream writes no training curves with wandb off.
#
#   GPU_UUID=<uuid> bash bench/p1/r1/run_r1.sh check|smoke|seeds <out-dir>
#
# The GPU terms (the host's user's): only GPU_UUID; a run starts after 10 continuous minutes
# with no other user's process on it, rechecked at launch; if another user's process appears
# during a run, the run's process group is stopped and that run is void (seeds stage: the seed
# is marked VOID and the stage stops). Root's and gdm's Xorg are not users. A failed query
# counts as busy. A process of ours on any other GPU stops the run too (the terms exclude them).
set -euo pipefail
stage=${1:?usage: run_r1.sh check|smoke|seeds <out-dir>}
out=${2:?usage: run_r1.sh <stage> <out-dir>}
GPU_UUID=${GPU_UUID:?the one GPU the terms allow, by UUID}
PY=${PY:-/var/tmp/aeon/isaac-sim-4.5/venv/bin/python}
FREE_S=${FREE_S:-600}
here=$(cd "$(dirname "$0")/../../.." && pwd)        # the WheeledLab checkout
cd "$here"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPU_UUID
export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}
mkdir -p "$out/$stage"
LOG=$out/$stage/run.log
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
tag=$(basename "$(cd "$out" && pwd)")
KIT=(--kit_args "--/renderer/multiGpu/enabled=false")

pids_on() {   # every process on GPU $1 (compute and graphics), one "pid:user:comm" a line
    local q p; q=$(nvidia-smi -i "$1" -q -d PIDS 2>/dev/null) || return 1
    for p in $(awk '/Process ID/ {print $NF}' <<<"$q"); do
        echo "$p:$(ps -o user= -p "$p" 2>/dev/null | tr -d ' '):$(ps -o comm= -p "$p" 2>/dev/null)"
    done
}
XORG='^[0-9]+:(root|gdm):Xorg$'
busy() {      # anything but Xorg on our GPU (before a launch); "query-failed" when the query fails
    local l; l=$(pids_on "$GPU_UUID") || { echo query-failed; return; }
    grep -v -E "^$|$XORG" <<<"$l" | tr '\n' ' ' || true
}
others() {    # other users' processes on our GPU (during a run)
    local l; l=$(pids_on "$GPU_UUID") || { echo query-failed; return; }
    grep -v -E "^$|^[0-9]+:$(id -un):|$XORG" <<<"$l" | tr '\n' ' ' || true
}
ours_elsewhere() {   # our processes on any GPU but ours
    local u l
    for u in $(nvidia-smi --query-gpu=uuid --format=csv,noheader); do
        [ "$u" = "$GPU_UUID" ] && continue
        l=$(pids_on "$u") || continue
        grep -E "^[0-9]+:$(id -un):" <<<"$l" | tr '\n' ' ' || true
    done
}
wait_free() {   # FREE_S continuous seconds with nothing but Xorg on the GPU, rechecked at launch
    local since="" now b
    while :; do
        now=$(date +%s); b=$(busy)
        if [ -n "$b" ]; then
            since=""; echo "$(date -Is) busy: $b" >> "$out/$stage/gpuwait.log"
        else
            [ -n "$since" ] || since=$now
            if (( now - since >= FREE_S )); then
                b=$(busy)
                [ -z "$b" ] && { say "gpu free since $(date -d @"$since" -Is), recheck clean"; return 0; }
                since=""; continue
            fi
        fi
        sleep 15
    done
}
# one command in its own process group, watched every 15 s; returns its exit, or 90 when void
watched() {   # <name> <log> <cmd...>
    local name=$1 lg=$2; shift 2
    setsid "$@" > "$lg" 2>&1 < /dev/null &
    local pid=$! o e
    echo "$pid" > "$lg.pgid"
    say "$name: start pgid $pid"
    while kill -0 "$pid" 2>/dev/null; do
        sleep 15
        o=$(others); e=$(ours_elsewhere)
        if [ -n "$o" ] || [ -n "$e" ]; then
            kill -TERM -- "-$pid" 2>/dev/null || true; sleep 20; kill -KILL -- "-$pid" 2>/dev/null || true
            say "$name: VOID other user [$o] ours elsewhere [$e]; pgid $pid stopped"
            return 90
        fi
    done
    e=0; wait "$pid" || e=$?
    say "$name: end exit $e"
    return "$e"
}
run_dir() { echo "source/wheeledlab_rl/logs/p1r1-$tag-$stage-$1"; }
evaluate() {   # <name>
    local rd; rd=$(run_dir "$1")
    [ -d "$rd/models" ] || { say "$1: no checkpoints in $rd"; return 1; }
    watched "$1-eval" "$out/$stage/$1.eval.log" env -u DISPLAY "$PY" bench/p1/eval_drift.py "${KIT[@]}" \
        --run-path "$rd" --out "$out/$stage/$1.eval.json" || return $?
    grep EVAL "$out/$stage/$1.eval.log" | cut -c1-400 | tee -a "$LOG"
}
one() {   # <name> <seed> <envs> <iterations>: wait, train, wait, eval
    local name=$1 rc
    if [ -f "$out/$stage/$name.eval.json" ]; then say "$name: done already"; return 0; fi
    [ ! -e "$(run_dir "$name")" ] || { say "$name: $(run_dir "$name") exists from an earlier attempt; not reused"; return 3; }
    wait_free
    watched "$name-train" "$out/$stage/$name.train.log" env -u DISPLAY "$PY" \
        source/wheeledlab_rl/scripts/train_rl.py "${KIT[@]}" -r RSS_DRIFT_CONFIG train.log.no_wandb=True \
        train.log.video=False agent.seed="$2" env_setup.num_envs="$3" train.num_iterations="$4" \
        train.log.run_name="p1r1-$tag-$stage-$name" \
        || { rc=$?; [ $rc = 90 ] && echo VOID > "$out/$stage/$name.VOID"; return $rc; }
    wait_free
    evaluate "$name" || { rc=$?; [ $rc = 90 ] && echo VOID > "$out/$stage/$name.eval.VOID"; return $rc; }
}

case $stage in
check)
    { nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total --format=csv,noheader
      "$PY" - <<'PY'
import importlib.metadata as m, subprocess, torch
print("releases", {p: m.version(p) for p in ("isaacsim", "isaaclab", "isaaclab_rl", "rsl-rl-lib",
      "torch", "gymnasium", "wheeledlab", "wheeledlab_rl", "wheeledlab_tasks")})
print("torch", torch.__version__, "cuda", torch.version.cuda, "visible", torch.cuda.device_count(),
      torch.cuda.get_device_name(0))
print("fork", subprocess.run(["git", "log", "-1", "--format=%H %s"], capture_output=True, text=True).stdout.strip())
PY
    } 2>&1 | tee "$out/check/check.txt"
    ;;
smoke)   # not counted: 3 iterations at 64 envs, then the eval on its model_0.pt
    one smoke 1 64 3
    ;;
seeds)
    say "seeds stage: fork $(git log -1 --format=%H), PREDICTION-R1 sha256 ${PRED_SHA:-unset}"
    for s in 1 2 3 4 5; do one "seed$s" "$s" 1024 5000 || { say "seed$s: stage stops (exit $?)"; exit 1; }; done
    ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
