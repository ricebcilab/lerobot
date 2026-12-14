#!/usr/bin/env bash

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Fig. 2c, the demonstration-time curve: every method on the goal-free grid's 16 obstacle cells against the time spent
# demonstrating each task (configs/grid_demo_time.yaml: 1, 2, 4, 8, 15 and 30 minutes, the full scope, the
# user's word of 2026-12-13; docs/superpowers/specs/2026-12-08-cursor-goal-free-redo-design.md, 6). One call trains one
# seed's checkpoints and plays its sweep:
#
#   fig2c_demo_time.sh SEED     0: every arm's settings tuned; 1-2: tested at seed 0's settings (run seed 0 first)
#
# The recipes are fig2b_grid.sh's, a time budget (--demo-seconds) where the grid trains on 300 demonstrations. In
# order: (1) the grid's four user modules, kept when that seed of the grid made them; (2) per task its six budgets in
# turn, each the task's module and then its fine-tune (train_policy.py --copies_from the module). The curve's two
# cuts (2026-12-11): a demonstration's rigid copies are drawn from its own stream (--copies-per-demo), so a budget's
# copies begin with every smaller budget's and the task's store (checkpoints/scene/goal_free/time_<kind>) already
# holds them, and the module's losses run under bf16. A fine-tune holds the store's tokens on the GPU when they fit
# there beside its training (the trainer's call); the larger budgets' and every module's are gathered from the disk.
# After a task's last
# fine-tune its store is removed: nothing else reads it, and a seed's four are about 290 GB (KEEP_STORES=1 keeps
# them; the users' and the sweep's stores, the grid's, always stay); (3) the 96 refits, the user modules' recipe on
# each fine-tune; (4) the sweep, one task's four cells at a time into demo_time_s<SEED>_parts/<task>, on the grid's
# scene and draw caches (the same cells and trials), then merged into demo_time_s<SEED>
# (results/cursor_goal_free/cursor_sim/sweeps/).
#
# Steps (1)-(3) run one job per GPU slot at once, never two writers on one store. A task's part of the sweep is played
# wide as the grid's: its layouts drawn and its scenes encoded once (run_sweep.py --precompute-scene), then, at seed
# 0, its cells' tuning settings by TUNE processes at once (--stage tune --shard i/TUNE), the test runs at the tuned
# settings by TEST processes (--stage test), and the shards assembled (--stage assemble), the precompute again before
# every stage.
#
# A job whose output exists (its train_log.json, a part's ranking.csv, a shard's last cell in its log) is kept and not
# run again; a job that fails stops the driver once the jobs beside it end. No job starts below 100 GB free. One
# driver of either figure at a time (they share the users' and the sweep's stores, and the grid's lock). Every job
# runs with small thread pools that sleep when idle (the machine is shared).
#
# Environment, as fig2b_grid.sh: GPUS, one GPU per training that may run at once (default "1"; "1 0" adds one on GPU
# 0; list a GPU once: a fine-tune may hold up to about 20 GB of tokens on a 48 GB card), or the file
# <results>/demo_time/gpus, re-read at every job start; TUNE (default 24) and TEST (default 12), a part's shards;
# DRAW_WORKERS (default 32) and JOB_DRAW_WORKERS (default 16), the processes a sweep part's and a training's layouts
# are drawn over. DRY=1 prints every job's command, [run] or [kept], and every store it would remove, [clear], and
# runs nothing. SMOKE=1 runs every step at toy sizes (the budgets 60 and 120 at a twentieth of their seconds, 2 copies
# of each demonstration, 2 steps, 4 trials, 2 shards: checkpoints under goal_free/smoke/, stores under
# checkpoints/scene/goal_free/smoke/, results under results/cursor_goal_free/smoke/). Logs: <results>/demo_time/logs/
# <job>.log, the driver's own lines on its stdout.
set -uf -o pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}/.."   # the cursor example: train/, tools/ and run_sweep.py
MARS="$(cd .. && pwd)"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
GPUS="${GPUS:-1}"
unset JOBS  # a stage's own JOBS=1 runs it one job at a time; otherwise the GPU slots decide
DRY="${DRY:-0}"
SMOKE="${SMOKE:-0}"
TUNE="${TUNE:-24}"
TEST="${TEST:-12}"
DRAW_WORKERS="${DRAW_WORKERS:-32}"
JOB_DRAW_WORKERS="${JOB_DRAW_WORKERS:-16}"
KEEP_STORES="${KEEP_STORES:-0}"
MIN_FREE_GB=100
NOISE=0.8  # the grid's noise at every read (configs/grid.yaml): the modules learn from commands at it
BASE=goal_free/base_v2
CKPT="${MARS}/checkpoints"
RESULTS="${MARS}/results/cursor_goal_free"
SWEEP=grid_demo_time
BUDGETS=(60 120 240 480 900 1800)  # seconds of demonstrating a task: 1, 2, 4, 8, 15 and 30 minutes
DIV=1  # SMOKE: the seconds a budget stands for, divided
SEED="${1:-}"
if [[ $# -ne 1 || ! "${SEED}" =~ ^[0-2]$ ]]; then
    echo "usage: fig2c_demo_time.sh SEED   (0: tuned; 1-2: at seed 0's settings; got: $*; nothing was launched)" >&2
    exit 2
fi

# the users and obstacle tasks of configs/grid.yaml, as fig2b_grid.sh has them
declare -A USER_NAME=([U1]=gain025y [U2]=gain025x [U3]=rot60 [U4]=curl5_tau02)
declare -A CORRUPTION=([U1]="{scale: [1.0, 0.25]}" [U2]="{scale: [0.25, 1.0]}" [U3]="{rotation_deg: 60}"
                       [U4]="{curl: 5, tau: 0.2}")
declare -A TASK=([disc]=T2 [clutter]=T3 [ring_target]=T4 [ring_start]=T5)
declare -A LOOP=([disc]=U1 [clutter]=U2 [ring_target]=U3 [ring_start]=U4)  # the grid's user in each module's loop
declare -A OBSTACLE=([disc]="{kind: disc, radius: 0.04, along: 0.5, offset: [0.008, 0.015]}"
                     [clutter]="{kind: clutter, count: 12, radius: 0.035, within: 0.45, start_clearance: 0.12}"
                     [ring_target]="{kind: ring, around: target, ring_radius: 0.12, radius: 0.015, gap: 0.2, gap_away_from_start: [90, 120]}"
                     [ring_start]="{kind: ring, around: start, ring_radius: 0.14, radius: 0.02, arc: 180, gap_away_from_targets: [150, 180]}")
declare -A LIMIT=([disc]=4.0 [clutter]=4.0 [ring_target]=6.0 [ring_start]=6.0)  # the user's limits, 2026-12-10
declare -A APART=([disc]=0.25 [clutter]=0.25 [ring_target]=0.35 [ring_start]=0.25)  # targets this far apart: T4's rings need room
KINDS=(ring_target disc clutter ring_start)  # the longest first: T4's layouts are the slowest to draw
USERS=(U1 U2 U3 U4)
# goal-free layouts as configs/condition_goal_free.yaml draws them (a task's own spacing: APART)
OPEN_LAYOUTS=(--goal-free --palette 6 --min-target-sep 0.25 --targets 4 4 --reach 0.3 0.55)  # user modules, refits

PFX=goal_free
USER_SIZES=(--n-demos 100 --val-demos 2000 --steps 500 --log-every 50)
TASK_SIZES=(--val-demos 2000 --steps 20000 --log-every 1000)  # after --demo-seconds <the budget>
TUNE_SIZES=(--val_demos 2000 --steps 40000 --eval_steps 1000 2500 5000 10000 20000 --eval_trials 200
            --log_every 1000)
RIGID=32  # rigid copies of every training demonstration
SWEEP_SIZES=()
if ((SMOKE)); then
    PFX=goal_free/smoke
    RESULTS="${RESULTS}/smoke"
    USER_SIZES=(--n-demos 4 --val-demos 4 --steps 2 --log-every 1)
    TASK_SIZES=(--val-demos 4 --steps 2 --log-every 1)
    TUNE_SIZES=(--val_demos 4 --steps 2 --eval_steps 1 2 --eval_trials 4 --log_every 1)
    RIGID=2
    BUDGETS=(60 120)
    DIV=20
    SWEEP_SIZES=(--tune-trials 4 --test-trials 4)
    TUNE=2
    TEST=2
    SWEEP="${RESULTS}/grid_demo_time_smoke.yaml"  # the curve's config: the smoke budgets and checkpoints
fi
STORES="${CKPT}/scene/${PFX}"
LOCK="${RESULTS}/grid/.driver.lock"  # the grid's: one driver of either figure at a time
CURVE="${RESULTS}/demo_time"
LOGS="${CURVE}/logs"
SWEEPS="${RESULTS}/cursor_sim/sweeps"
PARTS="demo_time_s${SEED}_parts"  # under SWEEPS
SLOTS="${LOGS}/.slots"
GPUS_FILE="${GPUS_FILE:-${CURVE}/gpus}"
MODULE_SEED=()  # the sweep's flags at a seed other than 0: that seed's checkpoints, at seed 0's settings
FIXED=()
if ((SEED)); then
    MODULE_SEED=(--module-seed "${SEED}")
    FIXED=(--fixed-settings "${SWEEPS}/demo_time_s0/settings.yaml")
fi

# GPU slots. The list, the file GPUS_FILE when it exists and GPUS otherwise, names one GPU per job that may run at
# once: "1 1 0" runs two jobs on GPU 1 and one on GPU 0. A job takes the first listed GPU that holds fewer of the
# driver's jobs than the list gives it (a marker SLOTS/<gpu>.<job>, chosen under a lock) and frees it when it ends.
gpu_list() { if [[ -s "${GPUS_FILE}" ]]; then cat "${GPUS_FILE}"; else echo "${GPUS}"; fi; }

slot_count() {
    local gpus
    read -ra gpus <<< "$(gpu_list)"
    echo "${#gpus[@]}"
}

take_gpu() { # job: echoes the GPU the job runs on, waiting while every listed GPU is full
    local job=$1 gpu want have gpus
    while :; do
        read -ra gpus <<< "$(gpu_list)"
        {
            flock 9
            for gpu in "${gpus[@]}"; do
                want=$(printf '%s\n' "${gpus[@]}" | grep -cxF -- "${gpu}")
                have=$(find "${SLOTS}" -maxdepth 1 -name "${gpu}.*" | wc -l)
                if ((have < want)); then
                    : > "${SLOTS}/${gpu}.${job}"
                    echo "${gpu}"
                    return 0
                fi
            done
        } 9> "${SLOTS}/.lock"
        sleep 10
    done
}

free_gpu() { rm -f "${SLOTS}/$1.$2"; } # gpu job

read -ra FIRST <<< "$(gpu_list)"
# job() puts the GPU it takes here; a training or a check draws its layouts over JOB_DRAW_WORKERS processes
PY=(env "CUDA_VISIBLE_DEVICES=${FIRST[0]}" "MARS_DRAW_WORKERS=${JOB_DRAW_WORKERS}" uv run python)

say() { echo "$( ((DRY)) || date '+%m-%d %H:%M ')$*"; }

free_gb() { df -BG --output=avail "${CKPT}" | tail -n 1 | tr -dc 0-9; }

job() { # name output command...: the command (its log LOGS/<name>.log) unless output exists
    local name=$1 output=$2
    shift 2
    if [[ -e "${output}" ]]; then
        echo "[kept] $(printf '%q ' "$@")"
        return 0
    fi
    if ((DRY)); then
        echo "[run] $(printf '%q ' "$@")"
        return 0
    fi
    if (($(free_gb) < MIN_FREE_GB)); then
        echo "$(date '+%m-%d %H:%M') ${name}: below ${MIN_FREE_GB} GB free, not started" >&2
        return 1
    fi
    local gpu status=0
    gpu=$(take_gpu "${name}")
    say "start ${name} on GPU ${gpu}"
    "${@/#CUDA_VISIBLE_DEVICES=*/CUDA_VISIBLE_DEVICES=${gpu}}" > "${LOGS}/${name}.log" 2>&1 || status=$?
    free_gpu "${gpu}" "${name}"
    if ((status)); then
        echo "$(date '+%m-%d %H:%M') FAILED ${name} (${LOGS}/${name}.log)" >&2
        return 1
    fi
    say "done ${name}"
}

pool() { # call...: the calls, JOBS or one per GPU slot at once (DRY: one after another, in order); fails when one fails
    local call failed=0 i n=0 marks
    if ((DRY)); then
        for call in "$@"; do eval "${call}" || failed=1; done
        return "${failed}"
    fi
    marks=$(mktemp -d "${LOGS}/.pool.XXXXXX")  # <i>.done when call i ended, failed when one failed
    for call in "$@"; do
        while (($(jobs -rp | wc -l) >= ${JOBS:-$(slot_count)})); do sleep 10; done
        [[ -e "${marks}/failed" ]] && break  # start nothing more once a job failed
        (eval "${call}" || touch "${marks}/failed"; touch "${marks}/${n}.done") &
        n=$((n + 1))
    done
    wait
    [[ -e "${marks}/failed" ]] && failed=1
    for ((i = 0; i < n; i++)); do [[ -e "${marks}/${i}.done" ]] || failed=1; done  # a call killed before it ended
    rm -rf "${marks}"
    return "${failed}"
}

stage() { # what call...: a step of the driver, stopping it when one of its jobs failed
    local what=$1
    shift
    say "== ${what} (${JOBS:-$(slot_count)} at once)"
    pool "$@" || { echo "$(date '+%m-%d %H:%M') stopped: ${what} failed" >&2; exit 1; }
}

user_module() { # user [kind budget]: the user's module on base_v2, or its refit on a task's fine-tune of a budget
    local user=$1 kind=${2:-} budget=${3:-} name model
    name="${PFX}/user_${USER_NAME[${user}]}_n100_s${SEED}" model="${BASE}"
    if [[ -n "${kind}" ]]; then
        name="${name}_on_ft_${kind}_t${budget}" model="${PFX}/ft_${kind}_t${budget}_s${SEED}"
    fi
    job "${name//\//_}" "${CKPT}/adapters/${name}/train_log.json" "${PY[@]}" train/train_adapter.py --kind user \
        --name "${name}" --model "${model}" --corruption "${CORRUPTION[${user}]}" "${USER_SIZES[@]}" --batch 512 \
        --lr 1e-3 --sigma-min "${NOISE}" --sigma-max "${NOISE}" --frozen-noise --policy-scene-store "${STORES}/users" \
        "${OPEN_LAYOUTS[@]}" --seed "${SEED}"
}

module_name() { echo "${PFX}/task_$1_t$2_s${SEED}_with_${USER_NAME[${LOOP[$1]}]}"; } # kind budget

task_module() { # kind budget: the task's module on that much demonstrating, as the grid's, writing the task's store
    local kind=$1 budget=$2 user=${LOOP[$1]} name
    name=$(module_name "${kind}" "${budget}")
    job "${name//\//_}" "${CKPT}/adapters/${name}/train_log.json" "${PY[@]}" train/train_adapter.py --kind task \
        --name "${name}" --model "${BASE}" --obstacle "${OBSTACLE[${kind}]}" --corruption "${CORRUPTION[${user}]}" \
        --user-module "${PFX}/user_${USER_NAME[${user}]}_n100_s${SEED}" --demo-seconds "$((budget / DIV))" \
        "${TASK_SIZES[@]}" --batch 512 --lr 1e-3 \
        --sigma-min "${NOISE}" --sigma-max "${NOISE}" --frozen-noise --rigid-motions "${RIGID}" --p-free 0.25 \
        --goal-dropout 0.25 \
        --lambda-field 0.03 --token-source vlm_prefix --token-geometry relative \
        --scene-store "${STORES}/time_${kind}" \
        --goal-free --palette 6 --min-target-sep "${APART[${kind}]}" --targets 4 4 --reach 0.3 0.55 --seed "${SEED}" \
        --copies-per-demo --bf16
}

fine_tune() { # kind budget: base_v2 fine-tuned on that module's demonstrations, copies and store
    local kind=$1 budget=$2 name="${PFX}/ft_$1_t$2_s${SEED}"
    job "${name//\//_}" "${CKPT}/policies/${name}/train_log.json" "${PY[@]}" train/train_policy.py --name "${name}" \
        --init "${BASE}" --copies_from "$(module_name "${kind}" "${budget}")" --obstacle "${OBSTACLE[${kind}]}" \
        --demo_seconds "$((budget / DIV))" "${TUNE_SIZES[@]}" \
        --batch 1024 --lr 3e-4 --warmup 1000 --ema 0.999 --bf16 --goal_dropout 0.25 --p_free 0.25 --rigid_motions "${RIGID}" \
        --eval_seed 900 --eval_obstacle "${OBSTACLE[${kind}]}" --eval_time_limit "${LIMIT[${kind}]}" --scene_on_device \
        --goal_free --palette 6 --min_target_sep "${APART[${kind}]}" --targets 4 4 --reach 0.3 0.55 --seed "${SEED}"
}

clear_store() { # kind: the task's scene store goes once every budget's module and fine-tune are trained
    local kind=$1 store="${STORES}/time_$1" budget
    ((KEEP_STORES)) && return 0
    if ((DRY)); then
        echo "[clear] ${store}"
        return 0
    fi
    for budget in "${BUDGETS[@]}"; do
        [[ -e "${CKPT}/adapters/$(module_name "${kind}" "${budget}")/train_log.json" ]] || return 0
        [[ -e "${CKPT}/policies/${PFX}/ft_${kind}_t${budget}_s${SEED}/train_log.json" ]] || return 0
    done
    [[ -d "${store}" ]] || return 0
    rm -rf "${store}" && say "cleared ${store}"
}

task_chain() { # kind: its budgets in turn, the module and then the fine-tune that reads its store; then the store removed
    local budget
    for budget in "${BUDGETS[@]}"; do
        task_module "$1" "${budget}" && fine_tune "$1" "${budget}" || return 1
    done
    clear_store "$1"
}

play() { # gpu draw_workers log args...: run_sweep.py on the curve at this seed, the grid's scene and draw caches, logged
    local gpu=$1 workers=$2 log=$3
    shift 3
    local cmd=(env "CUDA_VISIBLE_DEVICES=${gpu}" "MARS_DRAW_WORKERS=${workers}" uv run --no-sync python run_sweep.py
               --sweep "${SWEEP}" --results "${RESULTS}" --scene-cache "${STORES}/sweep"
               --draw-cache "${STORES}/sweep_draws" "${MODULE_SEED[@]}" "${SWEEP_SIZES[@]}" "$@")
    if ((DRY)); then
        echo "${MARK} $(printf '%q ' "${cmd[@]}")"
        return 0
    fi
    "${cmd[@]}" > "${log}" 2>&1
}

precompute() { # task: the task's layouts drawn and scenes encoded into the caches, or found there
    play "${SWEEP_GPUS[0]}" "${DRAW_WORKERS}" "${LOGS}/sweep_$1_precompute.log" "${FIXED[@]}" --cells "${CELLS[@]}" \
        --precompute-scene || {
        echo "$(date '+%m-%d %H:%M') FAILED sweep $1: the precompute (${LOGS}/sweep_$1_precompute.log)" >&2
        return 1
    }
}

shards() { # task stage count: the stage's shards not yet done, all at once, round the sweep's GPUs; fails when one fails
    local task=$1 stage=$2 count=$3 i pid failed=0 n=${#CELLS[@]} out="${SWEEPS}/${PARTS}/$1"
    local pids=()
    if ((DRY)); then  # the stage's shards as one line: I from 0 to count - 1
        play "${SWEEP_GPUS[0]}" 1 - "${FIXED[@]}" --cells "${CELLS[@]}" --out "${PARTS}/${task}" --stage "${stage}" \
            --shard "I/${count}"
        return 0
    fi
    for ((i = 0; i < count; i++)); do
        # done in an earlier launch: its log names the last cell saved (the shard's file is rewritten after every cell)
        grep -q "^${n}/${n} .*: ${stage} shard ${i}/${count} saved" "${out}/shards/${stage}_${i}of${count}.log" \
            2> /dev/null && continue
        play "${SWEEP_GPUS[i % ${#SWEEP_GPUS[@]}]}" 1 "${LOGS}/sweep_${task}_${stage}_${i}.log" "${FIXED[@]}" \
            --cells "${CELLS[@]}" --out "${PARTS}/${task}" --stage "${stage}" --shard "${i}/${count}" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "${pid}" || failed=1
    done
    if ((failed)); then
        echo "$(date '+%m-%d %H:%M') FAILED sweep ${task}: a ${stage} shard (${LOGS}/sweep_${task}_${stage}_*.log)" >&2
        return 1
    fi
}

sweep_part() { # task: its four cells, played wide into PARTS/<task>
    local task=$1
    CELLS=("${USERS[@]/%/x${task}}")
    read -ra SWEEP_GPUS <<< "$(gpu_list | tr ' ' '\n' | awk 'NF && !seen[$0]++' | tr '\n' ' ')"  # each listed GPU once
    MARK="[run]"
    if [[ -e "${SWEEPS}/${PARTS}/${task}/ranking.csv" ]]; then
        if ((!DRY)); then
            echo "[kept] sweep ${PARTS}/${task}"
            return 0
        fi
        MARK="[kept]"  # DRY: the part's commands all the same
    fi
    if ((!DRY)); then
        if (($(free_gb) < MIN_FREE_GB)); then
            echo "$(date '+%m-%d %H:%M') sweep ${task}: below ${MIN_FREE_GB} GB free, not started" >&2
            return 1
        fi
        say "start sweep ${task} on GPUs ${SWEEP_GPUS[*]}"
    fi
    precompute "${task}" || return 1
    if ((!SEED)); then  # seed 0 tunes; the other seeds play seed 0's settings
        shards "${task}" tune "${TUNE}" && precompute "${task}" || return 1
    fi
    shards "${task}" test "${TEST}" && precompute "${task}" || return 1
    play "${SWEEP_GPUS[0]}" 1 "${LOGS}/sweep_${task}_assemble.log" "${FIXED[@]}" --cells "${CELLS[@]}" \
        --out "${PARTS}/${task}" --stage assemble || {
        echo "$(date '+%m-%d %H:%M') FAILED sweep ${task}: the assembly (${LOGS}/sweep_${task}_assemble.log)" >&2
        return 1
    }
    ((DRY)) || say "done sweep ${task}"
}

sweep_merge() {
    job sweep_merge "${SWEEPS}/demo_time_s${SEED}/ranking.csv" "${PY[@]}" run_sweep.py --sweep "${SWEEP}" \
        --results "${RESULTS}" --merge "${PARTS}"/T{2..5} --out "demo_time_s${SEED}" "${MODULE_SEED[@]}" "${SWEEP_SIZES[@]}"
}

if ((!DRY)); then
    mkdir -p "${LOGS}" "$(dirname "${LOCK}")"
    exec 8> "${LOCK}"
    flock -n 8 || { echo "another driver (fig2b_grid.sh or this one) runs on ${RESULTS}: one at a time (nothing was launched)" >&2; exit 1; }
    rm -rf "${SLOTS}" && mkdir -p "${SLOTS}"  # no job of an earlier driver runs: their markers go
    if ((SMOKE)); then  # the curve's config with the smoke budgets only, its checkpoints renamed to the smoke ones
        uv run --no-sync python - configs/grid_demo_time.yaml "${SWEEP}" "${PFX}" "${BUDGETS[@]}" << 'EOF' || exit 1
import sys

import yaml

source, out, prefix, *budgets = sys.argv[1:]
data = yaml.safe_load(open(source).read().replace("goal_free/", f"{prefix}/"))
data["methods"] = {m: v for m, v in data["methods"].items() if m == "teleop" or m.rsplit("_t", 1)[1] in budgets}
data["focus"] = f"mars_t{budgets[-1]}"
yaml.safe_dump(data, open(out, "w"), sort_keys=False)
EOF
    fi
    say "seed ${SEED} of the goal-free curve on GPUs $(gpu_list) (one job each), $(free_gb) GB free"
fi
stage "the first user module (it fills the users' store)" "user_module U1"
stage "the other user modules" "user_module U2" "user_module U3" "user_module U4"
stage "the task modules and their fine-tunes, a task's budgets in turn" "${KINDS[@]/#/task_chain }"
calls=()
for kind in "${KINDS[@]}"; do
    for budget in "${BUDGETS[@]}"; do
        for user in "${USERS[@]}"; do calls+=("user_module ${user} ${kind} ${budget}"); done
    done
done
stage "the refits" "${calls[@]}"
if ((SEED && !DRY)) && [[ ! -e "${SWEEPS}/demo_time_s0/settings.yaml" ]]; then
    echo "$(date '+%m-%d %H:%M') stopped before the sweep: seed 0's settings (${SWEEPS}/demo_time_s0/settings.yaml) are" \
        "not there yet; run this again once seed 0 is done" >&2
    exit 1
fi
JOBS=1 stage "the sweep, one task's part at a time" "sweep_part T2" "sweep_part T3" "sweep_part T4" "sweep_part T5"
JOBS=1 stage "the merge" sweep_merge
((DRY)) || say "seed ${SEED} done: ${SWEEPS}/demo_time_s${SEED}"
