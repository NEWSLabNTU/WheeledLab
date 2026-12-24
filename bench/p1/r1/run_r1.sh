#!/usr/bin/env bash
# 094 P1 R1 (counted): upstream WheeledLab a5017ce on Isaac Sim 4.5.0 / Isaac Lab 2.0.2, as
# 11-28's seeds stage: seeds 1-5, 1024 envs, 5000 iterations, RSS_DRIFT_CONFIG, no wandb, no
# video; then bench/p1/eval_drift.py (32 envs, 30 s, env seed 42) on each seed's last checkpoint.
# Upstream's runner saves every 50 iterations and not at the end, so the last is model_4950.pt
# (11-28's rsl-rl 5 runner saved model_4999.pt); upstream writes no training curves with wandb off.
#
#   bash bench/p1/r1/run_r1.sh check|parse|smoke|evalsmoke|seeds <out-dir>
#
# The GPU terms (the host's user's, option A): CUDA_VISIBLE_DEVICES is left unset, so Kit may
# use every GPU, and the terms cover all of them (EXPECT_GPUS, default 2: GPU0 and GPU1). A run
# starts after 10 continuous minutes with no other user's process on any of them, rechecked at
# launch; if another user's process appears on any of them during a run, the run's process
# group is stopped (by its leader's pid, which is the pgid) and that run is void (seeds stage:
# the seed is marked VOID and the stage stops). The display processes (root's Xorg, gdm's Xorg
# and gnome-shell, by owner and command name) are not users; each launch logs which ones it
# saw. A failed query, or a GPU list that is empty or not EXPECT_GPUS long, counts as busy.
# Another job of the same Unix user is told apart by its process group. The smoke stage is one
# training iteration at 64 envs and no eval: it stops once Kit is up and one step has run.
# A stage passes only on output, not on an exit status alone: Kit exits 0 after a Python
# exception in the script (smoke 7 died importing wandb and reported "end exit 0"). Training
# must leave its last checkpoint (models/model_<n>.pt, n the last multiple of SAVE_EVERY below
# the iteration count: model_0.pt for the smoke, model_4950.pt for a seed), evaluation its
# <name>.eval.json. Environment pin: setuptools==80.10.2 (constraints.txt), because upstream's
# wandb 0.12 imports pkg_resources, which setuptools removed in 82.0.0; and sentry-sdk==2.78.0,
# because wandb 0.12 uses sentry_sdk.Hub, which sentry-sdk removed in 3.0.0. The check stage
# (CPU only) imports every module train and eval load (import_sweep.py) and runs pip check.
# Training passes only with its last checkpoint and the final progress bar at N/N
# (iter_check.py bar): upstream prints no "Learning iteration" line and saves at 4950, not at
# the end, so the checkpoint alone does not show that iterations 4951-4999 ran.
# The seeds stage's attempts (the R1 seeds plan, approved 2026-12-24): a VOID run (training or
# eval) is moved aside as <name>-voidN (eval: <name>-eval-voidN), never deleted, and rerun from
# iteration 0 under the same seed; it does not count. A training that fails otherwise (a crash,
# no checkpoint, no final bar, or one found unfinished at a restart) is moved aside as
# <name>-failN and rerun once from 0; a second failure of the seed stops the stage. A training
# that passed is never rerun: a failed eval is moved aside as <name>-eval-failN and only the eval
# reruns, once. evalsmoke (not counted) evaluates the smoke's model_0.pt, with the smoke's
# out-dir, and checks the record holds all 32 envs (iter_check.py eval).
# RUN_R1_LIB=1 defines the functions and runs no stage (the tests, test_run_r1.py).
set -euo pipefail
stage=${1:?usage: run_r1.sh check|parse|smoke|evalsmoke|seeds <out-dir>}
out=${2:?usage: run_r1.sh <stage> <out-dir>}
EXPECT_GPUS=${EXPECT_GPUS:-2}
PY=${PY:-/var/tmp/aeon/isaac-sim-4.5/venv/bin/python}
FREE_S=${FREE_S:-600}
SAVE_EVERY=50   # upstream's save_interval (drifting/config/agents/mushr/rsl_rl_ppo_cfg.py)
RUNS_ROOT=${RUNS_ROOT:-source/wheeledlab_rl/logs}   # where the trainer writes its runs (tests move it)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)        # the WheeledLab checkout
cd "$here"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1
# Isaac Sim 4.5's Kit rejected every GPU with CUDA_VISIBLE_DEVICES set, in UUID and index form
# alike (118's smokes; IsaacLab #2756), so it is unset and the terms cover both GPUs.
unset CUDA_VISIBLE_DEVICES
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
# Our fork's startup() forces cameras on unless --no_cameras (the one deviation from upstream
# a5017ce's startup): cameras bring in the rendering experience, replicator and the viewport,
# whose RTX init segfaulted on 118's driver 615 (smoke 6). The drift task has no camera and
# video is off, so this changes the Kit experience only, not the task, physics or training.
CAM=(--no_cameras)

pids_on() {   # every process on GPU $1 (compute and graphics), one "pid:user:comm" a line
    local q p; q=$(nvidia-smi -i "$1" -q -d PIDS 2>/dev/null) || return 1
    for p in $(awk '/Process ID/ {print $NF}' <<<"$q"); do
        echo "$p:$(ps -o user= -p "$p" 2>/dev/null | tr -d ' '):$(ps -o comm= -p "$p" 2>/dev/null)"
    done
}
gpus() {      # every GPU's UUID; fails when the query fails or the list is not EXPECT_GPUS long
    local l; l=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null) || return 1
    [ "$(grep -c . <<<"$l")" = "$EXPECT_GPUS" ] || return 1
    echo "$l"
}
pids_all() {  # every process on every GPU, "pid:user:comm" a line; fails as gpus/pids_on fail
    local u g; g=$(gpus) || return 1
    for u in $g; do pids_on "$u" || return 1; done
}
XORG='^[0-9]+:(root:Xorg|gdm:Xorg|gdm:gnome-shell)$'   # display processes, exact owner:comm
busy() {      # anything but Xorg on any GPU (before a launch); "query-failed" when a query fails
    local l; l=$(pids_all) || { echo query-failed; return; }
    grep -v -E "^$|$XORG" <<<"$l" | sort -u | tr '\n' ' ' || true
}
in_group() {  # the "pid:user:comm" lines (stdin) whose pid is in process group $1
    local x; while IFS= read -r x; do
        [ -n "$x" ] && [ "$(ps -o pgid= -p "${x%%:*}" 2>/dev/null | tr -d ' ')" = "$1" ] && echo "$x"
    done; return 0
}
exempt() {    # the display processes on the GPUs now (logged at each launch)
    local l; l=$(pids_all) || return 0
    grep -E "$XORG" <<<"$l" | sort -u | tr '\n' ' ' || true
}
others() {    # during a run in group $1: anything on any GPU outside that group but Xorg
    # (another job of the same Unix user counts too: the terms are about who shares the GPUs)
    local l; l=$(pids_all) || { echo query-failed; return; }
    grep -v -E "^$|$XORG" <<<"$l" | grep -v -F -x -f <(in_group "$1" <<<"$l") | sort -u | tr '\n' ' ' || true
}
wait_free() {   # FREE_S continuous seconds with nothing but Xorg on any GPU, rechecked at launch
    local since="" now b
    while :; do
        now=$(date +%s); b=$(busy)
        if [ -n "$b" ]; then
            since=""; echo "$(date -Is) busy: $b" >> "$out/$stage/gpuwait.log"
        else
            [ -n "$since" ] || since=$now
            if (( now - since >= FREE_S )); then
                b=$(busy)
                [ -z "$b" ] && { say "gpus [$(gpus | tr '\n' ' ')] free since $(date -d @"$since" -Is), recheck clean; display processes exempt: [$(exempt)]"; return 0; }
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
        o=$(others "$pid")
        if [ -n "$o" ]; then
            kill -TERM -- "-$pid" 2>/dev/null || true; sleep 20; kill -KILL -- "-$pid" 2>/dev/null || true
            say "$name: VOID other user [$o]; pgid $pid stopped"
            return 90
        fi
    done
    e=0; wait "$pid" || e=$?
    say "$name: end exit $e"
    return "$e"
}
run_dir() { echo "$RUNS_ROOT/p1r1-$tag-${RUN_STAGE:-$stage}-$1"; }
# the exact command lines; the parse stage reads them through argparse alone
train_argv() {   # <name> <seed> <envs> <iterations>
    ARGV=("$PY" source/wheeledlab_rl/scripts/train_rl.py "${HEAD[@]}" "${KIT[@]}" "${CAM[@]}" -r RSS_DRIFT_CONFIG
          train.log.no_wandb=True train.log.video=False agent.seed="$2" env_setup.num_envs="$3"
          train.num_iterations="$4" train.log.run_name="p1r1-$tag-$stage-$1")
}
eval_argv() {    # <name>
    ARGV=("$PY" bench/p1/eval_drift.py "${HEAD[@]}" "${KIT[@]}" "${CAM[@]}" --run-path "$(run_dir "$1")"
          --out "$out/$stage/$1.eval.json")
}
evaluate() {   # <name>
    local rd; rd=$(run_dir "$1")
    [ -d "$rd/models" ] || { say "$1: no checkpoints in $rd"; return 1; }
    eval_argv "$1"
    watched "$1-eval" "$out/$stage/$1.eval.log" env -u DISPLAY "${ARGV[@]}" || return $?
    grep EVAL "$out/$stage/$1.eval.log" | cut -c1-400 | tee -a "$LOG"
    [ -s "$out/$stage/$1.eval.json" ] || { say "$1-eval: FAIL exit 0 but no $1.eval.json; $(why "$out/$stage/$1.eval.log")"; return 4; }
}
why() {      # <log>: the first error line a script left, or that there was none
    local l; l=$(grep -m1 -E '^[A-Za-z_.]*(Error|Exception)\b' "$1" 2>/dev/null | cut -c1-200 || true)
    [ -n "$l" ] || l=$(grep -m1 '^Traceback' "$1" 2>/dev/null | cut -c1-200 || true)
    echo "first error: ${l:-none found}"
}
trained() {  # <name> <iterations>: the trainer's last checkpoint exists and its final bar reads N/N
    local ck; ck="$(run_dir "$1")/models/model_$(( ($2 - 1) / SAVE_EVERY * SAVE_EVERY )).pt"
    [ -s "$ck" ] || { say "$1-train: FAIL no $ck; $(why "$out/$stage/$1.train.log")"; return 4; }
    local it; it=$("$PY" bench/p1/r1/iter_check.py bar "$out/$stage/$1.train.log" "$2") \
        || { say "$1-train: FAIL $it; $(why "$out/$stage/$1.train.log")"; return 4; }
    say "$1-train: ok, $ck; $it"
}
aside() {    # <name> <void|fail|eval-void|eval-fail>: move this attempt to <name>-<kind>N, never delete
    local name=$1 kind=$2 n=1 rd f dst
    rd=$(run_dir "$name")
    while [ -e "$out/$stage/$name-$kind$n" ] || [ -e "$rd-$kind$n" ]; do n=$((n + 1)); done
    dst=$out/$stage/$name-$kind$n
    mkdir -p "$dst"
    if [[ $kind != eval-* ]]; then
        [ ! -e "$rd" ] || mv "$rd" "$rd-$kind$n"
        for f in "$out/$stage/$name".train.log* "$out/$stage/$name".VOID; do [ ! -e "$f" ] || mv "$f" "$dst/"; done
    fi
    for f in "$out/$stage/$name".eval.*; do [ ! -e "$f" ] || mv "$f" "$dst/"; done
    say "$name: $([[ $kind == *void ]] && echo VOID || echo failed), set aside as $name-$kind$n (kept, not counted)"
}
count() {    # <name> <kind>: how many <name>-<kind>N are kept
    local d c=0; for d in "$out/$stage/$1-$2"[0-9]*; do [ -e "$d" ] && c=$((c + 1)); done; echo "$c"
}
one() {   # <name> <seed> <envs> <iterations> [noeval]: train (unless it passed), then eval
    local name=$1 rc
    if [ -f "$out/$stage/$name.eval.json" ]; then say "$name: done already"; return 0; fi
    while :; do
        if [ -e "$(run_dir "$name")" ]; then
            if trained "$name" "$4"; then break; fi
            say "$name: a training left by an earlier attempt did not pass"
        else
            wait_free
            train_argv "$1" "$2" "$3" "$4"
            rc=0; watched "$name-train" "$out/$stage/$name.train.log" env -u DISPLAY "${ARGV[@]}" || rc=$?
            if [ "$rc" = 90 ]; then echo VOID > "$out/$stage/$name.VOID"; aside "$name" void; continue; fi
            if trained "$name" "$4"; then break; fi
        fi
        aside "$name" fail
        if [ "$(count "$name" fail)" -ge 2 ]; then say "$name: second failure; the stage stops"; return 5; fi
        say "$name: rerun from iteration 0 (one rerun after a failure)"
    done
    [ "${5:-}" != noeval ] || return 0
    while :; do
        wait_free
        rc=0; evaluate "$name" || rc=$?
        [ "$rc" != 0 ] || return 0
        if [ "$rc" = 90 ]; then echo VOID > "$out/$stage/$name.eval.VOID"; aside "$name" eval-void; continue; fi
        aside "$name" eval-fail
        if [ "$(count "$name" eval-fail)" -ge 2 ]; then say "$name: second eval failure; the stage stops"; return 5; fi
        say "$name: the eval reruns (the training passed and is kept)"
    done
}

[ "${RUN_R1_LIB:-}" != 1 ] || return 0

case $stage in
check)   # CPU only (CUDA hidden, no Kit): versions, the import sweep, pip check; exits 1 on a FAIL
    rc=0
    { nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total --format=csv,noheader
      CUDA_VISIBLE_DEVICES="" "$PY" - <<'PY'
import importlib.metadata as m, subprocess, torch
print("releases", {p: m.version(p) for p in ("isaacsim", "isaaclab", "isaaclab_rl", "rsl-rl-lib",
      "torch", "gymnasium", "wheeledlab", "wheeledlab_rl", "wheeledlab_tasks", "setuptools", "wandb",
      "sentry-sdk")})
import pkg_resources, sentry_sdk, wandb   # wandb 0.12: pkg_resources and sentry_sdk.Hub
print("imports pkg_resources sentry_sdk wandb ok; sentry_sdk.Hub", hasattr(sentry_sdk, "Hub"))
print("torch", torch.__version__, "built for cuda", torch.version.cuda, "(no CUDA started)")
print("fork", subprocess.run(["git", "log", "-1", "--format=%H %s"], capture_output=True, text=True).stdout.strip())
PY
    } 2>&1 | tee "$out/check/check.txt" || rc=1
    "$PY" bench/p1/r1/import_sweep.py "$here" 2>&1 | tee -a "$out/check/check.txt" || rc=1
    "$PY" -m pip check 2>&1 | sed 's/^/PIPCHECK /' | tee -a "$out/check/check.txt" || rc=1
    say "check: $([ $rc = 0 ] && echo ok || echo FAIL) (check.txt)"
    exit $rc
    ;;
parse)   # no GPU, no Kit: the smoke's and seed 1's exact command lines through argparse alone
    "$PY" bench/p1/r1/dry_parse.py deps | tee -a "$LOG"
    g=$(gpus) || { say "GPUS query failed or not $EXPECT_GPUS GPUs"; exit 3; }
    say "GPUS [$(tr '\n' ' ' <<<"$g")] (CUDA_VISIBLE_DEVICES unset; no CUDA started)"
    for spec in "smoke 1 64 1" "seed1 1 1024 5000"; do
        set -- $spec
        train_argv "$@"; "$PY" bench/p1/r1/dry_parse.py train "${ARGV[@]:1}" | tee -a "$LOG"
        eval_argv "$1";  "$PY" bench/p1/r1/dry_parse.py eval "${ARGV[@]:1}" | tee -a "$LOG"
    done
    ;;
smoke)   # not counted: Kit up and one training iteration at 64 envs, then it stops; no eval
    one smoke 1 64 1 noeval && say "smoke: ok"
    ;;
evalsmoke)   # not counted: eval_drift.py on the smoke's model_0.pt; run it with the smoke's out-dir
    RUN_STAGE=smoke
    rd=$(run_dir smoke)
    [ -s "$rd/models/model_0.pt" ] || { say "evalsmoke: no $rd/models/model_0.pt (run with the smoke's out-dir)"; exit 3; }
    wait_free
    rc=0; evaluate smoke || rc=$?
    if [ "$rc" != 0 ]; then
        [ "$rc" != 90 ] || echo VOID > "$out/$stage/smoke.eval.VOID"
        say "evalsmoke: FAIL (exit $rc)"; exit 1
    fi
    "$PY" bench/p1/r1/iter_check.py eval "$out/$stage/smoke.eval.json" 32 | tee -a "$LOG" || { say "evalsmoke: FAIL"; exit 1; }
    say "evalsmoke: ok"
    ;;
seeds)
    say "seeds stage: fork $(git log -1 --format=%H), PREDICTION-R1 sha256 ${PRED_SHA:-unset}"
    for s in 1 2 3 4 5; do one "seed$s" "$s" 1024 5000 || { say "seed$s: stage stops (exit $?)"; exit 1; }; done
    ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
