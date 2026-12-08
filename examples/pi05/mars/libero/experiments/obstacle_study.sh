#!/usr/bin/env bash

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# The obstacle study (README, "Obstacles: a task module"): one stage's steps, one after the other on one GPU.
# The scene, the trials and the readouts are the study files' (configs/study_obstacles*.yaml); an arm is a study
# file plus the settings in `arm_sets` below, run by experiment.py. A run is one draw of BUDGET demonstrations,
# named n<budget>_s<draw>; its two models are trained on the same demonstrations and the same examples.
#
#   obstacle_study.sh demos       record demonstrations: N trials (default 40) of the frozen policy under FRS,
#                                 steered by the operator, on the scene's first initial states; a trial that
#                                 places the bowl without a touch is kept (one already kept is not kept twice).
#                                 The evaluation's states start at the 31st, so N is at most 60 (30 scenes, both
#                                 destinations each): the study file's held_out refuses more. Another
#                                 demonstrator: extra --set flags
#   obstacle_study.sh train       per run: the task module (train/train_task_module.py) and the fine-tuned action
#                                 expert (train/finetune_expert.py), UPDATES updates each (default 62.5 per
#                                 demonstration: 500 at 8, 2000 at 32, 3000 at 48); a model already there is kept
#   obstacle_study.sh evaluate    per run: ARMS (default "mars_t ft_frs ft_fc") on the 64 trials, the operator's
#                                 command read without corruption at noise 0
#   obstacle_study.sh modules     one user module per user of USERS (default "rotation lowdof lag"), calibrated
#                                 as the user study's are (LIBERO-Goal tasks 0, 2, 3, 9 without obstacles, 20
#                                 episodes of the policy under "do something" with the operator watching, 3000
#                                 steps) at this study's noise (0.2) and pinned prefix (10)
#   obstacle_study.sh users       per run and user: ARMS (default "mars_t ft_frs ft_fc mars_u mars") on the 64
#                                 trials through that user's readout at noise 0.2
#   obstacle_study.sh report      per run and readout: each arm's counts and the paired comparisons
#                                 (notebooks/analyze.py report), and each budget's draws pooled
#
#   BUDGETS="32" DRAWS="0 1 2 3" obstacle_study.sh train      four draws of 32 demonstrations
#   GPU=1 BUDGETS="48" obstacle_study.sh evaluate             on the second GPU
#   BUDGETS="8" ARMS=frs obstacle_study.sh evaluate --dry-run  print the trials and the settings, run nothing
#
# Environment: BUDGETS (default "8 16 32 48"), DRAWS (default "0"), UPDATES, ARMS, USERS, N, GPU (default 0),
# TRIALS (default 64: an arm with that many records is not run again; one stopped short is set aside under
# incomplete/ and starts over, unless the launch is a --dry-run or the arm is still running, which its
# .<arm>.running file says). Extra flags reach every step of the stage. Every launch keeps its own record
# under examples/pi05/mars/results/libero_sim/obstacles/logs/<launch time>/: each step's log and code_state.txt
# (HEAD, the working tree's status and its diff). A failed step is named and the others continue.

set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN="${HERE}/../run.sh"
REPO_ROOT="$(cd -- "${HERE}/../../../../.." && pwd)"
CONFIGS="${HERE}/../configs"

STAGE="${1:?usage: obstacle_study.sh demos|train|evaluate|modules|users|report [flags...]}"
shift
case "${STAGE}" in
    demos | train | evaluate | modules | users | report) ;;
    *)
        echo "Stage ${STAGE} is not one of demos, train, evaluate, modules, users, report." >&2
        exit 2
        ;;
esac
OUT="examples/pi05/mars/results/libero_sim/obstacles"
DEMOS="${OUT}/demos"
MODULES="examples/pi05/mars/checkpoints/adapters/libero_obstacles"
EXPERTS="examples/pi05/mars/checkpoints/policies/libero_obstacles"
BUDGETS="${BUDGETS:-8 16 32 48}"
DRAWS="${DRAWS:-0}"
USERS="${USERS:-rotation lowdof lag}"
TRIALS="${TRIALS:-64}"
DIRECT="no_corruption" # the readout of `evaluate`: no corruption, noise 0 (study_obstacles.yaml)
COMPARISONS="mars_t:ft_frs mars_t:ft_fc mars_t:frs mars:mars_u mars:mars_t"
export CUDA_VISIBLE_DEVICES="${GPU:-0}" MUJOCO_EGL_DEVICE_ID="${GPU:-0}"

LOGS="${REPO_ROOT}/${OUT}/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOGS}"
{
    echo "stage ${STAGE}, $(date -Iseconds), HEAD $(git -C "${REPO_ROOT}" rev-parse HEAD)"
    echo "BUDGETS=${BUDGETS} DRAWS=${DRAWS} UPDATES=${UPDATES:-} ARMS=${ARMS:-} USERS=${USERS} GPU=${GPU:-0} flags: $*"
    git -C "${REPO_ROOT}" status --short -- src/lerobot examples/pi05/mars/libero
    git -C "${REPO_ROOT}" diff HEAD -- src/lerobot examples/pi05/mars/libero
} >"${LOGS}/code_state.txt"

status=0
step() { # name run.sh-arguments...: one step, its output in the launch's log; names a failure without stopping
    local name=$1
    shift
    echo "[${STAGE}] ${name}"
    if ! "${RUN}" "$@" >"${LOGS}/${name}.log" 2>&1; then
        echo "FAILED ${name} (see ${LOGS}/${name}.log)"
        status=1
    fi
}

arm_sets() { # arm run user: the arm's settings over the user's study file, one --set item per line
    local task="${MODULES}/$2/task.pt" expert="${EXPERTS}/$2/expert.pt" user="${MODULES}/users/$3/user.pt"
    local told='prompt="{task}, avoiding any obstacles"' # nobody steers: the policy is told the destination
    case "$1" in
        frs) ;;                                                           # the frozen policy under FRS
        mars_t) echo "control.reversal_adapter={task: '${task}'}" ;;      # FRS with the run's task module
        ft_frs) echo "policy.action_expert=${expert}" ;;                  # the fine-tuned action expert, FRS
        ft_fc)                                                            # the same under flow control (Kao et al.)
            printf '%s\n' "policy.action_expert=${expert}" control.mode=shared_flow_control \
                control.ic_gain=1.5 control.tau=10 "control.zeroed_dims=[rotation]"
            ;;
        mars_u) echo "control.reversal_adapter={user: '${user}'}" ;;      # FRS with the user's module
        mars) echo "control.reversal_adapter={user: '${user}', task: '${task}'}" ;;
        mars_t_told) printf '%s\n' "control.reversal_adapter={task: '${task}'}" control.mode=policy "${told}" ;;
        ft_told) printf '%s\n' "policy.action_expert=${expert}" control.mode=policy "${told}" ;;
        *)
            echo "Arm $1 is not one of frs, mars_t, ft_frs, ft_fc, mars_u, mars, mars_t_told, ft_told." >&2
            return 2
            ;;
    esac
}

run_arm() { # arm run user flags...: the arm's 64 trials through the user's readout, unless they are there
    local arm=$1 run=$2 user=$3 config=study_obstacles.yaml sets=() line lines folder model
    shift 3
    [[ "${user}" == "${DIRECT}" ]] || config="study_obstacles_${user}.yaml"
    local dir="${OUT}/${run}/${user}" marker dry=0
    marker="${REPO_ROOT}/${dir}/.${arm}.running" # holds the launch's process id while the arm runs
    [[ " $* " == *" --dry-run "* ]] && dry=1
    if [[ -f "${marker}" ]] && kill -0 "$(<"${marker}")" 2>/dev/null; then
        echo "SKIPPED ${arm} ${run} ${user}: it is running (process $(<"${marker}"))"
        return 0
    fi
    for folder in "${REPO_ROOT}/${dir}"/[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]_"${arm}"; do
        [[ -f "${folder}/trials.jsonl" ]] || continue
        (($(wc -l <"${folder}/trials.jsonl") >= TRIALS)) && return 0
        ((dry)) || { mkdir -p "${REPO_ROOT}/${dir}/incomplete" && mv "${folder}" "${REPO_ROOT}/${dir}/incomplete/"; }
    done
    lines="$(arm_sets "${arm}" "${run}" "${user}")" || { status=1; return 0; }
    while IFS= read -r line; do
        [[ -n "${line}" ]] && sets+=(--set "${line}")
    done <<<"${lines}"
    for model in $(grep -o "[^ ='{]*\.pt" <<<"${lines}"); do
        if [[ ! -f "${REPO_ROOT}/${model}" ]]; then
            echo "SKIPPED ${arm} ${run} ${user}: ${model} not found (train it first; see the README)"
            status=1
            return 0
        fi
    done
    ((dry)) || { mkdir -p "${REPO_ROOT}/${dir}" && echo $$ >"${marker}"; }
    step "${arm}_${run}_${user}" experiment --config "${config}" --name "${arm}" --output-dir "${dir}" "${sets[@]}" "$@"
    ((dry)) || rm -f "${marker}"
}

case "${STAGE}" in
    demos)
        step "demos" experiment --config study_obstacles.yaml --name demos --set experiment.trials=null \
            --n-trials "${N:-40}" --output-dir "${OUT}/demo_runs" --record-demos "${DEMOS}" "$@"
        ;;
    train)
        for budget in ${BUDGETS}; do
            for draw in ${DRAWS}; do
                run="n${budget}_s${draw}"
                flags=(--config study_obstacles.yaml --demos "${DEMOS}" --budget "${budget}" --draw "${draw}" --steps "${UPDATES:-$((budget * 125 / 2))}")
                [[ -f "${REPO_ROOT}/${MODULES}/${run}/task.pt" ]] ||
                    step "task_${run}" python "${HERE}/../train/train_task_module.py" "${flags[@]}" --out "${MODULES}/${run}" "$@"
                [[ -f "${REPO_ROOT}/${EXPERTS}/${run}/expert.pt" ]] ||
                    step "expert_${run}" python "${HERE}/../train/finetune_expert.py" "${flags[@]}" --out "${EXPERTS}/${run}" "$@"
            done
        done
        ;;
    evaluate)
        for budget in ${BUDGETS}; do
            for draw in ${DRAWS}; do
                for arm in ${ARMS:-mars_t ft_frs ft_fc}; do
                    run_arm "${arm}" "n${budget}_s${draw}" "${DIRECT}" "$@"
                done
            done
        done
        ;;
    modules)
        for user in ${USERS}; do
            [[ -f "${REPO_ROOT}/${MODULES}/users/${user}/user.pt" ]] && continue
            # the user study's calibration: other tasks, each on its own scene, no obstacles, told nothing
            step "module_${user}" python "${HERE}/../train/train_user_module.py" \
                --config "${CONFIGS}/study_obstacles_${user}.yaml" --set "scene.task_ids=[0,2,3,9]" \
                --set scene.environment=null --set scene.obstacles=null --set scene.shapes=null \
                --set scene.contact=null --set experiment.trials=null --set "prompt=do something" \
                --out "${MODULES}/users/${user}" --episodes 0 --open-episodes 20 --sigma 0.2 0.2 --frozen-noise \
                --steps 3000 --val-frac 0.2 --val-depths 4 --log-every 300 --seed 0 "$@"
        done
        ;;
    users)
        for budget in ${BUDGETS}; do
            for draw in ${DRAWS}; do
                for user in ${USERS}; do
                    for arm in ${ARMS:-mars_t ft_frs ft_fc mars_u mars}; do
                        run_arm "${arm}" "n${budget}_s${draw}" "${user}" "$@"
                    done
                done
            done
        done
        ;;
    report)
        # shellcheck disable=SC2086  # the comparisons are words
        for user in "${DIRECT}" ${USERS}; do
            for budget in ${BUDGETS}; do
                folders=()
                for draw in ${DRAWS}; do
                    dir="${OUT}/n${budget}_s${draw}/${user}"
                    [[ -d "${REPO_ROOT}/${dir}" ]] || continue
                    folders+=("${dir}")
                    step "report_n${budget}_s${draw}_${user}" python "${HERE}/../notebooks/analyze.py" report "${dir}" \
                        --compare ${COMPARISONS} --out "${dir}/summary" "$@"
                done
                ((${#folders[@]} > 1)) && step "report_pooled_n${budget}_${user}" python \
                    "${HERE}/../notebooks/analyze.py" report "${folders[@]}" --compare ${COMPARISONS} \
                    --out "${OUT}/pooled_n${budget}_${user}" "$@"
            done
        done
        ;;
esac
echo "stage ${STAGE} complete; logs in ${LOGS}$([[ ${status} -eq 0 ]] || echo ' (with failed or skipped steps)')"
exit "${status}"
