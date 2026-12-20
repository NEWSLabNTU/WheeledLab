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
# is marked VOID and the stage stops). The display processes (root's Xorg, gdm's Xorg and gnome-shell, by owner and
# command name) are not users; each launch logs which ones it saw. A failed query
# counts as busy. A process of the run's own group on any other GPU stops the run too (the terms
# exclude them); another job of the same Unix user is told apart by its process group.
set -euo pipefail
stage=${1:?usage: run_r1.sh check|parse|smoke|seeds <out-dir>}
out=${2:?usage: run_r1.sh <stage> <out-dir>}
GPU_UUID=${GPU_UUID:?the one GPU the terms allow, by UUID}
PY=${PY:-/var/tmp/aeon/isaac-sim-4.5/venv/bin/python}
FREE_S=${FREE_S:-600}
here=$(cd "$(dirname "$0")/../../.." && pwd)        # the WheeledLab checkout
cd "$here"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1
# CUDA sees the GPU by its index in PCI bus order, resolved from GPU_UUID at each launch
# (set_gpu). The UUID form made Kit's gpu.foundation skip every card as "CUDA being in bad
# state" (smoke 4, 118). nvidia-smi numbers GPUs in PCI bus order, so its index is CUDA's under
# CUDA_DEVICE_ORDER=PCI_BUS_ID.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}
mkdir -p "$out/$stage"
LOG=$out/$stage/run.log
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
tag=$(basename "$(cd "$out" && pwd)")
# one token: argparse takes a separate value starting with "-" for an option (smoke 2, 118)
KIT=(--kit_args=--/renderer/multiGpu/enabled=false)
# Isaac Lab 2.0.2's AppLauncher goes headless only on --headless or HEADLESS=1, not on a missing
# DISPLAY (smoke 3 started Kit's window and died in _wait_for_viewport, 118)
HEAD=(--headless)

pids_on() {   # every process on GPU $1 (compute and graphics), one "pid:user:comm" a line
    local q p; q=$(nvidia-smi -i "$1" -q -d PIDS 2>/dev/null) || return 1
    for p in $(awk '/Process ID/ {print $NF}' <<<"$q"); do
        echo "$p:$(ps -o user= -p "$p" 2>/dev/null | tr -d ' '):$(ps -o comm= -p "$p" 2>/dev/null)"
    done
}
XORG='^[0-9]+:(root:Xorg|gdm:Xorg|gdm:gnome-shell)$'   # display processes, exact owner:comm
busy() {      # anything but Xorg on our GPU (before a launch); "query-failed" when the query fails
    local l; l=$(pids_on "$GPU_UUID") || { echo query-failed; return; }
    grep -v -E "^$|$XORG" <<<"$l" | tr '\n' ' ' || true
}
in_group() {  # the "pid:user:comm" lines (stdin) whose pid is in process group $1
    local x; while IFS= read -r x; do
        [ -n "$x" ] && [ "$(ps -o pgid= -p "${x%%:*}" 2>/dev/null | tr -d ' ')" = "$1" ] && echo "$x"
    done; return 0
}
exempt() {    # the display processes on our GPU now (logged at each launch)
    local l; l=$(pids_on "$GPU_UUID") || return 0
    grep -E "$XORG" <<<"$l" | tr '\n' ' ' || true
}
others() {    # during a run in group $1: anything on our GPU outside that group but Xorg
    # (another job of the same Unix user counts too: the terms are about who shares the GPU)
    local l; l=$(pids_on "$GPU_UUID") || { echo query-failed; return; }
    grep -v -E "^$|$XORG" <<<"$l" | grep -v -F -x -f <(in_group "$1" <<<"$l") | tr '\n' ' ' || true
}
ours_elsewhere() {   # processes of run group $1 on any GPU but ours
    local u l
    for u in $(nvidia-smi --query-gpu=uuid --format=csv,noheader); do
        [ "$u" = "$GPU_UUID" ] && continue
        l=$(pids_on "$u") || continue
        in_group "$1" <<<"$l" | tr '\n' ' '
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
                [ -z "$b" ] && { say "gpu free since $(date -d @"$since" -Is), recheck clean; display processes exempt: [$(exempt)]"; return 0; }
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
        o=$(others "$pid"); e=$(ours_elsewhere "$pid")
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
# the exact command lines; the parse stage reads them through argparse alone
train_argv() {   # <name> <seed> <envs> <iterations>
    ARGV=("$PY" source/wheeledlab_rl/scripts/train_rl.py "${HEAD[@]}" "${KIT[@]}" -r RSS_DRIFT_CONFIG
          train.log.no_wandb=True train.log.video=False agent.seed="$2" env_setup.num_envs="$3"
          train.num_iterations="$4" train.log.run_name="p1r1-$tag-$stage-$1")
}
eval_argv() {    # <name>
    ARGV=("$PY" bench/p1/eval_drift.py "${HEAD[@]}" "${KIT[@]}" --run-path "$(run_dir "$1")"
          --out "$out/$stage/$1.eval.json")
}
evaluate() {   # <name>
    local rd; rd=$(run_dir "$1")
    [ -d "$rd/models" ] || { say "$1: no checkpoints in $rd"; return 1; }
    eval_argv "$1"
    watched "$1-eval" "$out/$stage/$1.eval.log" env -u DISPLAY "${ARGV[@]}" || return $?
    grep EVAL "$out/$stage/$1.eval.log" | cut -c1-400 | tee -a "$LOG"
}
gpu_index() {   # GPU_UUID's nvidia-smi index (PCI bus order), or nothing
    nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null \
        | awk -F', ' -v u="$GPU_UUID" '$2 == u {print $1}'
}
set_gpu() {     # CUDA_VISIBLE_DEVICES = GPU_UUID's index, resolved now
    local i; i=$(gpu_index)
    [ -n "$i" ] || { say "STOP: $GPU_UUID is not among this host's GPUs"; return 3; }
    export CUDA_VISIBLE_DEVICES=$i
    say "gpu $GPU_UUID is index $i (CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=$i)"
}
cuda_check() {  # inside the slot, before Kit: CUDA sees exactly one device, and it is GPU_UUID
    local line rc=0
    line=$(GPU_UUID=$GPU_UUID timeout 60 "$PY" - 2>&1 <<'PY'
import os, sys, torch
n = torch.cuda.device_count()
p = torch.cuda.get_device_properties(0) if n else None
uuid = f"GPU-{p.uuid}" if p else ""
print(f"CUDA devices={n} name={p.name if p else ''} uuid={uuid}")
sys.exit(0 if n == 1 and uuid == os.environ["GPU_UUID"] else 1)
PY
) || rc=$?
    say "cuda check: $(tail -1 <<<"$line") (exit $rc)"
    [ "$rc" = 0 ] || { say "STOP: CUDA does not see $GPU_UUID alone"; return 3; }
}
one() {   # <name> <seed> <envs> <iterations>: wait, train, wait, eval
    local name=$1 rc
    if [ -f "$out/$stage/$name.eval.json" ]; then say "$name: done already"; return 0; fi
    [ ! -e "$(run_dir "$name")" ] || { say "$name: $(run_dir "$name") exists from an earlier attempt; not reused"; return 3; }
    wait_free
    set_gpu && cuda_check || return $?
    train_argv "$@"
    watched "$name-train" "$out/$stage/$name.train.log" env -u DISPLAY "${ARGV[@]}" \
        || { rc=$?; [ $rc = 90 ] && echo VOID > "$out/$stage/$name.VOID"; return $rc; }
    wait_free
    set_gpu && cuda_check || return $?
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
parse)   # no GPU, no Kit: the smoke's and seed 1's exact command lines through argparse alone
    "$PY" bench/p1/r1/dry_parse.py deps | tee -a "$LOG"
    i=$(gpu_index); say "GPUINDEX $GPU_UUID -> ${i:-none} (CUDA_DEVICE_ORDER=PCI_BUS_ID; no CUDA started)"
    [ -n "$i" ] || exit 3
    for spec in "smoke 1 64 3" "seed1 1 1024 5000"; do
        set -- $spec
        train_argv "$@"; "$PY" bench/p1/r1/dry_parse.py train "${ARGV[@]:1}" | tee -a "$LOG"
        eval_argv "$1";  "$PY" bench/p1/r1/dry_parse.py eval "${ARGV[@]:1}" | tee -a "$LOG"
    done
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
