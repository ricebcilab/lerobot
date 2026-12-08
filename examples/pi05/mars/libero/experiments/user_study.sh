#!/usr/bin/env bash

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# The LIBERO user study (README, "User study"): MARS against FC and FRS under three simulated users, unattended,
# one launch for everything. This is the launcher the paper's LIBERO figure was made with (2026-11-24/25).
#
# The cell (configs/study_users.yaml): LIBERO-Goal tasks 1, 4, 5, 6, 7, 8, released lerobot/pi05_libero_finetuned
# under "do something", the told policy's plan as the operator at every chunk and always pushing, seed 0, task
# order sequential; translation noise 0.063 at every read. Tuning on each task's first 5 start states of the
# schedule (30 trials), the test on its 11th to 20th (60 trials). FC at gain 1.5 (Kao et al.'s LIBERO value).
# The users (configs/users/<user>.yaml, taken by configs/study_users_<user>.yaml):
#   rotation  one fixed 3-D rotation of 60 degrees          lowdof  the vertical component dropped
#   lag       a lag-and-turn field (curl 2, tau 0.5)
# Per user:
#   modules  one calibration (20 watched rollouts on tasks 0, 2, 3, 9, the user's readout, noise 0.063 drawn once per
#            state), a module for depth 1 on it and one for depth 2 on the same states (train/train_user_module.py:
#            3000 steps, batch 8, a fifth held out) with one validation, at the end, at depths 1 and 2
#   tuning   FC over tau 5, 10, 20, 30, 40, 50; FRS at the full reversal over the pinned prefix 5, 10, 25, 50; MARS
#            with the depth's module over depth 1, 2 x prefix 5, 10, 25, 50
#   test     MARS at its tuned depth and prefix, FRS without a module at that depth and prefix (the ablation), FC,
#            FRS at the full reversal
# Picks (user_study_pick.py), stated before any run: a baseline's knob takes the larger value on a tie, MARS the
# shallower depth and then the shorter prefix. A module is used whatever its open-loop check says (nobody is there
# to gate it); its open-loop check goes into the report (user_study_report.py) beside the result.
# Bar per user, stated before any run: MARS ahead of both tuned baselines by 15 points or more pooled, each with a
# paired p below 0.05.
#
#   user_study.sh [--dry-run]
# Environment: USERS (default "rotation lowdof lag"), GPUS (default "0 1"), WORKERS (runs at once on a GPU,
# default 4; three of them take the trainers first, a trainer holds about 12 GB), BASE_PORT (default 9100), ROOT
# (the results, default examples/pi05/mars/results/libero_sim/replication/users) and MODULES (the user modules,
# default examples/pi05/mars/checkpoints/adapters/libero_sim). Output: ROOT/<user>/{tune/<run>, test/<arm>},
# MODULES/<user>/d<depth>, ROOT/logs/{times.txt, <user>_<job>.log, code_state.txt}.
set -uf -o pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}/../../../../.."
export ROOT="${ROOT:-examples/pi05/mars/results/libero_sim/replication/users}"
export MODULES="${MODULES:-examples/pi05/mars/checkpoints/adapters/libero_sim}" # <user>/d<depth>/
USERS="${USERS:-rotation lowdof lag}"
BASE_PORT="${BASE_PORT:-9100}"
DRY=0
case "${1:-}" in
    "") ;;
    --dry-run) DRY=1 ;;
    *)
        echo "usage: user_study.sh [--dry-run]   (got: $*; nothing was launched)" >&2
        exit 2
        ;;
esac
SLOT_GPUS=() TRAINER_SLOTS=" "
for gpu in ${GPUS:-0 1}; do
    for ((worker = 0; worker < ${WORKERS:-4}; worker++)); do
        ((worker < 3)) && TRAINER_SLOTS+="${#SLOT_GPUS[@]} "
        SLOT_GPUS+=("${gpu}")
    done
done
NOISE="--set control.translation_noise=0.063"
FC="--set control.mode=shared_flow_control --set control.zeroed_dims=[rotation] --set control.ic_gain=1.5"
TUNE="--n-trials 30"
TEST="--n-trials 60 --set experiment.first_occurrence=10"
TUNE_RUNS="fc_tau5 fc_tau10 fc_tau20 fc_tau30 fc_tau40 fc_tau50 frs_p5 frs_p10 frs_p25 frs_p50"
for depth in 1 2; do for prefix in 5 10 25 50; do TUNE_RUNS+=" mars_d${depth}_p${prefix}"; done; done

study() { # user: its study file (the cell through the user's readout)
    local file="examples/pi05/mars/libero/configs/study_users_$1.yaml"
    [[ -f "${file}" ]] || { echo "unknown user $1 (no ${file})" >&2; exit 2; }
    echo "${file}"
}

# Jobs are "<kind> <user> <name>"; the trainers' queue and the runs' queue, the longer runs first within a kind.
TRAIN_JOBS=() RUN_JOBS=()
for user in ${USERS}; do study "${user}" >/dev/null || exit 2; TRAIN_JOBS+=("train ${user} d1"); done
for user in ${USERS}; do TRAIN_JOBS+=("train ${user} d2"); done
for run in ${TUNE_RUNS}; do
    [[ "${run}" == mars_* ]] && continue
    for user in ${USERS}; do RUN_JOBS+=("tune ${user} ${run}"); done
done
for run in ${TUNE_RUNS}; do
    [[ "${run}" == mars_* ]] || continue
    for user in ${USERS}; do RUN_JOBS+=("tune ${user} ${run}"); done
done
for arm in fc frs mars frs_shallow; do
    for user in ${USERS}; do RUN_JOBS+=("test ${user} ${arm}"); done
done

if ((DRY)); then
    LOGS="$(mktemp -d)"
else
    LOGS="${ROOT}/logs"
    mkdir -p "${LOGS}"
    { git rev-parse HEAD; git status --short; } >"${LOGS}/code_state.txt"
fi
QUEUE="$(mktemp -d)"
echo 0 >"${QUEUE}/train"
echo 0 >"${QUEUE}/run"
note() { echo "$(date +%H:%M) $*" >>"${LOGS}/times.txt"; }

next_job() { # queue name, its length: the index of the next job not yet taken, one worker at a time
    (
        flock 9
        local i
        i=$(<"${QUEUE}/$1")
        if ((i < $2)); then
            echo "${i}"
            echo $((i + 1)) >"${QUEUE}/$1"
        fi
    ) 9>"${QUEUE}/lock"
}

await() { # file, the marker that says it will never come: 0 once the file is there and no longer growing
    local size=-1 now
    while :; do
        [[ -e "$2" ]] && return 1
        if [[ -e "$1" ]]; then
            now=$(stat -c %s "$1")
            [[ "${now}" == "${size}" ]] && return 0
            size=${now}
        fi
        sleep 30
    done
}

experiment() { # slot user out-dir log flags...: one run of run.sh experiment in the user's cell
    local slot=$1 user=$2 out=$3 log=$4 gpu=${SLOT_GPUS[$1]} extra=()
    shift 4
    ((DRY)) && extra=(--dry-run)
    CUDA_VISIBLE_DEVICES=${gpu} MUJOCO_EGL_DEVICE_ID=${gpu} examples/pi05/mars/libero/run.sh experiment \
        --config "$(study "${user}")" "$@" --output-dir "${out}" --port $((BASE_PORT + slot)) "${extra[@]}" >"${log}" 2>&1
}

train() { # slot user d<depth>: the depth 1 trainer collects the user's states, the depth 2 trainer reuses them
    local slot=$1 user=$2 name=$3 gpu=${SLOT_GPUS[$1]} dir="${MODULES}/$2/$3" states=()
    if ((DRY)); then
        note "dry: train ${user} ${name}"
        return 0
    fi
    mkdir -p "${dir}"
    if [[ "${name}" != d1 ]]; then
        await "${MODULES}/${user}/d1/states.pt" "${MODULES}/${user}/d1/failed" || { touch "${dir}/failed"; return 1; }
        states=(--states "${MODULES}/${user}/d1/states.pt")
    fi
    { date -Iseconds; git rev-parse HEAD; } >"${dir}/launch.txt"
    CUDA_VISIBLE_DEVICES=${gpu} MUJOCO_EGL_DEVICE_ID=${gpu} examples/pi05/mars/libero/run.sh python \
        examples/pi05/mars/libero/train/train_user_module.py --config "$(study "${user}")" \
        --set 'scene.task_ids=[0,2,3,9]' --set "server.port=$((BASE_PORT + slot))" --out "${dir}" --episodes 0 \
        --open-episodes 20 --sigma 0.063 0.063 --frozen-noise --steps 3000 --val-frac 0.2 --log-every 3000 \
        --val-depths 1 2 --seed 0 --depth "${name#d}" "${states[@]}" >"${dir}/train.log" 2>&1 ||
        { touch "${dir}/failed"; return 1; }
}

tune() { # slot user run: one tuning run; a MARS run waits for its depth's module
    local slot=$1 user=$2 run=$3 out="${ROOT}/$2/tune/$3" value depth module
    value=${run##*_}
    case "${run}" in
        fc_tau*) set -- ${FC} --set control.tau="${value#tau}" ;;
        frs_p*) set -- --set control.pinned_steps="${value#p}" ;;
        mars_d*)
            depth=${run#mars_d}
            depth=${depth%%_*}
            module="${MODULES}/${user}/d${depth}/user.pt"
            if ((!DRY)); then
                await "${module}" "${MODULES}/${user}/d${depth}/failed" || return 1
            fi
            set -- --set control.reversal_adapter.learned="${module}" --set control.n_reversal_steps="${depth}" --set control.pinned_steps="${value#p}"
            ;;
    esac
    # shellcheck disable=SC2086  # the flags are words; no flag holds a space, and globbing is off
    experiment "${slot}" "${user}" "${out}" "${LOGS}/${user}_${run}.log" ${TUNE} ${NOISE} "$@"
}

test_arm() { # slot user arm: one test run at the user's tuned settings, once all of its tuning runs have ended
    local slot=$1 user=$2 arm=$3 picks run
    if ((DRY)); then
        picks="FC_TAU=50 FRS_PREFIX=25 MARS_DEPTH=1 MARS_PREFIX=25"
    else
        for run in ${TUNE_RUNS}; do
            until [[ -e "${ROOT}/${user}/tune/${run}.ended" ]]; do sleep 30; done
        done
        picks=$(examples/pi05/mars/libero/run.sh python "${HERE}/user_study_pick.py" "${user}" 2>>"${LOGS}/picks.err" | tail -n 1)
    fi
    local FC_TAU="" FRS_PREFIX="" MARS_DEPTH="" MARS_PREFIX=""
    eval "${picks}" # KEY=number words, written by user_study_pick.py
    case "${arm}" in
        fc) [[ -n "${FC_TAU}" ]] || return 1; set -- ${FC} --set control.tau="${FC_TAU}" ;;
        frs) [[ -n "${FRS_PREFIX}" ]] || return 1; set -- --set control.pinned_steps="${FRS_PREFIX}" ;;
        mars) [[ -n "${MARS_DEPTH}" ]] || return 1; set -- --set control.reversal_adapter.learned="${MODULES}/${user}/d${MARS_DEPTH}/user.pt" --set control.n_reversal_steps="${MARS_DEPTH}" --set control.pinned_steps="${MARS_PREFIX}" ;;
        frs_shallow) [[ -n "${MARS_DEPTH}" ]] || return 1; set -- --set control.n_reversal_steps="${MARS_DEPTH}" --set control.pinned_steps="${MARS_PREFIX}" ;;
    esac
    # shellcheck disable=SC2086
    experiment "${slot}" "${user}" "${ROOT}/${user}/test/${arm}" "${LOGS}/${user}_test_${arm}.log" ${TEST} ${NOISE} "$@"
}

run_job() { # slot "<kind> <user> <name>"
    local slot=$1 kind user name status
    read -r kind user name <<<"$2"
    note "launch ${kind} ${user} ${name} on gpu${SLOT_GPUS[$slot]}"
    case "${kind}" in
        train) train "${slot}" "${user}" "${name}" ;;
        tune) tune "${slot}" "${user}" "${name}" ;;
        test) test_arm "${slot}" "${user}" "${name}" ;;
    esac
    status=$?
    [[ "${kind}" == tune ]] && ((!DRY)) && { mkdir -p "${ROOT}/${user}/tune"; touch "${ROOT}/${user}/tune/${name}.ended"; }
    note "${kind} ${user} ${name} ended (exit ${status})"
}

worker() { # slot: a trainer slot empties the trainers' queue first; then every slot takes runs until none is left
    local slot=$1 i
    if [[ "${TRAINER_SLOTS}" == *" ${slot} "* ]]; then
        while i=$(next_job train ${#TRAIN_JOBS[@]}) && [[ -n "${i}" ]]; do run_job "${slot}" "${TRAIN_JOBS[$i]}"; done
    fi
    while i=$(next_job run ${#RUN_JOBS[@]}) && [[ -n "${i}" ]]; do run_job "${slot}" "${RUN_JOBS[$i]}"; done
}

echo "users ${USERS}: ${#TRAIN_JOBS[@]} trainers, ${#RUN_JOBS[@]} runs, ${#SLOT_GPUS[@]} workers, into ${ROOT}; logs in ${LOGS}"
if ((DRY)); then
    SLOT_GPUS=(0)
    TRAINER_SLOTS=" 0 "
    worker 0
else
    for slot in "${!SLOT_GPUS[@]}"; do worker "${slot}" & done
    wait
fi
note "all done"
grep -c "exit 0" "${LOGS}/times.txt"
grep -v "exit 0\|launch\|dry:" "${LOGS}/times.txt" | tail -n 20
