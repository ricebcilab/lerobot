#!/usr/bin/env bash

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# The obstacle study (README, "Obstacles: a task module"): one stage's steps, one after the other on one GPU.
# A run is one draw of BUDGET demonstrations, named n<budget>_s<draw>; its two models are trained on the same
# demonstrations and the same examples.
#
#   obstacle_study.sh train       per run: the task module (train_task_module.py) and the fine-tuned action
#                                 expert (finetune_expert.py), UPDATES updates each (default 62.5 per
#                                 demonstration: 500 at 8, 2000 at 32, 3000 at 48); a model already there is kept
#   obstacle_study.sh evaluate    per run: ARMS (default "mars_t ft_frs ft_fc", the paper's) on the 64 trials,
#                                 the operator's command read without corruption or noise
#   obstacle_study.sh modules     one user module per user of USERS (default "rotation lowdof lag"), calibrated
#                                 as the user study's are (user_study.sh modules: LIBERO-Goal tasks 0, 2, 3, 9, 20
#                                 episodes of the policy under "do something" with the operator watching, 3000
#                                 steps) at this study's noise (0.2) and pinned prefix (10)
#   obstacle_study.sh users       per run and user: ARMS (default "mars_t ft_frs ft_fc mars_u mars") on the 64
#                                 trials through that user's readout at noise 0.2
#   obstacle_study.sh report      each run's summary, and each budget's draws pooled (pooled_n<budget>)
#
#   BUDGETS="32" DRAWS="0 1 2 3" obstacle_study.sh train      four draws of 32 demonstrations
#   GPU=1 BUDGETS="48" obstacle_study.sh evaluate             on the second GPU
#
# Environment: BUDGETS (default "8 16 32 48"), DRAWS (default "0"), UPDATES, ARMS, USERS, GPU (default 0). Extra
# flags reach every step of the stage. Every launch keeps its own record under
# examples/pi05/mars/results/libero_sim/obstacles/logs/<launch time>/: each step's log and code_state.txt (HEAD,
# the working tree's status and its diff). A failed step is named and the others continue.

set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN="${HERE}/../run.sh"
REPO_ROOT="$(cd -- "${HERE}/../../../../.." && pwd)"
CONFIGS="${HERE}/../configs"

STAGE="${1:?usage: obstacle_study.sh train|evaluate|modules|users|report [flags...]}"
shift
case "${STAGE}" in
    train | evaluate | modules | users | report) ;;
    *)
        echo "Stage ${STAGE} is not one of train, evaluate, modules, users, report." >&2
        exit 2
        ;;
esac
OUT="examples/pi05/mars/results/libero_sim/obstacles"
MODULES="examples/pi05/mars/checkpoints/adapters/libero_obstacles"
EXPERTS="examples/pi05/mars/checkpoints/policies/libero_obstacles"
BUDGETS="${BUDGETS:-8 16 32 48}"
DRAWS="${DRAWS:-0}"
USERS="${USERS:-rotation lowdof lag}"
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
step() { # name command...: one step, its output in the launch's log; names a failure without stopping
    local name=$1
    shift
    echo "[${STAGE}] ${name}"
    if ! "${RUN}" python "$@" >"${LOGS}/${name}.log" 2>&1; then
        echo "FAILED ${name} (see ${LOGS}/${name}.log)"
        status=1
    fi
}

study="${HERE}/../obstacle_study.py"
case "${STAGE}" in
    train)
        for budget in ${BUDGETS}; do
            for draw in ${DRAWS}; do
                run="n${budget}_s${draw}"
                flags=(--config study_obstacles.yaml --budget "${budget}" --draw "${draw}" --steps "${UPDATES:-$((budget * 125 / 2))}")
                [[ -f "${REPO_ROOT}/${MODULES}/${run}/task.pt" ]] ||
                    step "task_${run}" "${HERE}/../train_task_module.py" "${flags[@]}" --out "${MODULES}/${run}" "$@"
                [[ -f "${REPO_ROOT}/${EXPERTS}/${run}/expert.pt" ]] ||
                    step "expert_${run}" "${HERE}/../finetune_expert.py" "${flags[@]}" --out "${EXPERTS}/${run}" "$@"
            done
        done
        ;;
    evaluate)
        read -r -a arms <<<"${ARMS:-mars_t ft_frs ft_fc}"
        for budget in ${BUDGETS}; do
            for draw in ${DRAWS}; do
                step "evaluate_n${budget}_s${draw}" "${study}" evaluate --run "n${budget}_s${draw}" --arms "${arms[@]}" "$@"
            done
        done
        ;;
    modules)
        for user in ${USERS}; do
            [[ -f "${REPO_ROOT}/${MODULES}/users/${user}/user.pt" ]] && continue
            step "module_${user}" "${HERE}/../train_user_module.py" --config "${CONFIGS}/study_obstacles_${user}.yaml" \
                --set "scene.task_ids=[0,2,3,9]" --set "prompt=do something" --out "${MODULES}/users/${user}" \
                --episodes 0 --open-episodes 20 --sigma 0.2 0.2 --frozen-noise --steps 3000 --val-frac 0.2 \
                --val-depths 4 --log-every 300 --seed 0 "$@"
        done
        ;;
    users)
        read -r -a arms <<<"${ARMS:-mars_t ft_frs ft_fc mars_u mars}"
        for budget in ${BUDGETS}; do
            for draw in ${DRAWS}; do
                for user in ${USERS}; do
                    step "users_n${budget}_s${draw}_${user}" "${study}" evaluate --run "n${budget}_s${draw}" \
                        --user "${user}" --arms "${arms[@]}" "$@"
                done
            done
        done
        ;;
    report)
        for budget in ${BUDGETS}; do
            runs=()
            for draw in ${DRAWS}; do
                runs+=("n${budget}_s${draw}")
                step "report_n${budget}_s${draw}" "${study}" report --runs "n${budget}_s${draw}" "$@"
            done
            ((${#runs[@]} > 1)) && step "report_pooled_n${budget}" "${study}" report --runs "${runs[@]}" --out "pooled_n${budget}" "$@"
        done
        ;;
esac
echo "stage ${STAGE} complete; logs in ${LOGS}$([[ ${status} -eq 0 ]] || echo ' (with failed steps)')"
exit "${status}"
