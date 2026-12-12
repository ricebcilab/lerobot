#!/usr/bin/env bash

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# The composition study (README, "Composition: the user module and the task module together"; the design is
# docs/superpowers/specs/2026-12-10-libero-composition-study-design.md): MARS's user module and task module together
# on the two-obstacle bowl scene, under three simulated users at translation noise 0.063. One stage per gate; each
# ends in its report (composition_report.py, also written to ROOT/report/<stage>.md) and waits for the author.
#
# The cell (configs/study_composition.yaml): the obstacle study's scene with layouts that avoid fixtures, the policy
# told "do something", the user study's operator (always pushing, around the obstacle along the demonstrator's
# route while it carries the bowl); a user's file (study_composition_<user>.yaml) adds its readout. The trial lists (configs/trials/composition_{demos,tune,test}.json, composition_trials.py) share
# no initial state.
#
#   composition_study.sh gate1 [--dry-run]
#       the user half on this scene, no task module. Trains each user's module for depths 4 and 10 (the user
#       study's calibration, its states reused; depths 1 and 2 are the user study's own modules), then on the
#       tuning list (40 trials) FRS on the readout with no corruption at noise 0.063 over depth 1, 2, 4, 10 x
#       prefix 10, 25, 50, and MARS-U per user over the same grid. Report: each run's placed, touched and joint;
#       the depths where two users place the bowl in 60% of the trials (DEPTHS=...), or STOP.
#   composition_study.sh demos-pilot [--dry-run]
#       the demonstrator (study_composition_demos.yaml) on the first 16 trials of the demonstrations' list, nothing
#       recorded. Report: the trials kept per destination (the target is three quarters).
#   composition_study.sh demos [--dry-run]
#       the demonstrator on the 96 trials, kept trials recorded into ROOT/demos. Report: kept per destination
#       against the floor of 24.
#   DEPTHS="..." composition_study.sh gate2 [--dry-run]
#       the task half, at the depths gate 1 kept; stops first if a destination has fewer than 24 kept
#       demonstrations. Trains the user modules of the readout with no corruption, the task modules of draw 0 on 32
#       demonstrations (beta 0.03 and 1 with rotation's module of each depth; beta 0, today's recipe) and the
#       fine-tuned expert of draw 0, then on the tuning list MARS at both betas and MARS with the beta 0 module
#       (mars_ref), with rotation and with no corruption. Report: the cells, the 70% bar, BETA=<beta> or STOP.
#   DEPTHS="..." BETA=<beta> composition_study.sh gate3 [--dry-run]
#       the cross. Trains draws 1 and 2 (task modules at BETA, the beta 0 module, the expert), tunes every arm per
#       user on the tuning list (FC's tau, FRS's prefix, the MARS family's depth x prefix; runs gates 1 and 2
#       completed are kept), then runs each user's picks on the 64 test trials: mars, mars_t, mars_ref, ft_fc,
#       ft_frs and ft_mars_u once per draw (<arm>_s<k>), mars_u, fc and frs once. Report: per user the arms, the
#       paired differences (draws averaged per trial) and the bars.
#
# Environment: USERS (default "rotation lowdof lag"), GPUS (default "1"), WORKERS (runs at once on a GPU, default
# 4), TRAINERS (of those, the slots that take the trainings first, default 3; a trainer holds about 12 GB),
# BASE_PORT (default 9200), ROOT (the results, default examples/pi05/mars/results/libero_sim/composition), MODULES
# (default examples/pi05/mars/checkpoints/adapters/libero_composition), USER_STUDY_MODULES (the user study's modules,
# read only, default examples/pi05/mars/checkpoints/adapters/libero_sim), EXPERTS (default
# examples/pi05/mars/checkpoints/policies/libero_composition), DEPTHS and BETA (gates 2 and 3, from the reports
# before them). Output: ROOT/<readout>/{tune,test}/<time>_<run>/, ROOT/{demos_pilot,demo_runs,demos}/,
# MODULES/users/<readout>/d<depth>/, MODULES/task/{d<depth>_b<beta>,b0}_s<draw>/, EXPERTS/s<draw>/,
# ROOT/report/<stage>.md, ROOT/logs/<stage>/{times.txt, <job>.log, code_state.txt}. A run folder with all of its
# trials, launched with the settings this launch would give it (its launch_sets.txt), is kept and not run again; one
# with other settings (other picks, another BETA) is moved to superseded/ and run again; one stopped short is moved
# to incomplete/ and run again; a run another launch is running is skipped. The demonstration runs are made again on
# every launch, the previous ones (and, for demos, ROOT/demos) moved to superseded/. A module or expert on disk is
# kept; a training that fails leaves `failed` in its folder. A launch whose runs or trainings need a model that is
# neither on disk nor made by one of its trainings is refused before it starts. --dry-run prints every job's command
# and the report's, and runs and creates nothing.
set -uf -o pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}/../../../../.."
export ROOT="${ROOT:-examples/pi05/mars/results/libero_sim/composition}"
MODULES="${MODULES:-examples/pi05/mars/checkpoints/adapters/libero_composition}"
USER_STUDY_MODULES="${USER_STUDY_MODULES:-examples/pi05/mars/checkpoints/adapters/libero_sim}"
EXPERTS="${EXPERTS:-examples/pi05/mars/checkpoints/policies/libero_composition}"
USERS="${USERS:-rotation lowdof lag}"
BASE_PORT="${BASE_PORT:-9200}"
KEPT_DEPTHS="${DEPTHS:-}"
BETA="${BETA:-}"
# the machine is shared: small thread pools that sleep when idle
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
CONFIGS=examples/pi05/mars/libero/configs
REPORTER=examples/pi05/mars/libero/experiments/composition_report.py
REVISION=7152f13e34c6c115d808aea0e5d08aca74eac14b
TUNE_TRIALS=40
TEST_TRIALS=64
GRID_DEPTHS="1 2 4 10"
PREFIXES="10 25 50"
TAUS="5 10 20 30 40 50"
FRS_PREFIXES="5 10 25 50"
DRAWS="0 1 2"
# the task trainings: 32 demonstrations (16 per destination), 2000 updates
TASK_FLAGS=(--config study_composition.yaml --demos "${ROOT}/demos" --budget 32 --steps 2000)

STAGE="${1:-}"
DRY=0
case "${2:-}" in
    "") ;;
    --dry-run) DRY=1 ;;
    *) STAGE="" ;;
esac
case "${STAGE}" in
    gate1 | demos-pilot | demos) ;;
    gate2 | gate3)
        if [[ -z "${KEPT_DEPTHS}" ]]; then
            echo "${STAGE} needs DEPTHS=... from gate 1's report (${ROOT}/report/gate1.md); nothing was launched" >&2
            exit 2
        fi
        for depth in ${KEPT_DEPTHS}; do
            [[ " ${GRID_DEPTHS} " == *" ${depth} "* ]] || { echo "DEPTHS: ${depth} is not one of ${GRID_DEPTHS}" >&2; exit 2; }
        done
        if [[ "${STAGE}" == gate3 && "${BETA}" != 0.03 && "${BETA}" != 1 ]]; then
            echo "gate3 needs BETA=0.03 or BETA=1 from gate 2's report (${ROOT}/report/gate2.md); nothing was launched" >&2
            exit 2
        fi
        ;;
    *)
        echo "usage: composition_study.sh gate1|demos-pilot|demos|gate2|gate3 [--dry-run]   (got: $*; nothing was launched)" >&2
        exit 2
        ;;
esac

SLOT_GPUS=() TRAINER_SLOTS=" "
for gpu in ${GPUS:-1}; do
    for ((worker = 0; worker < ${WORKERS:-4}; worker++)); do
        ((worker < ${TRAINERS:-3})) && TRAINER_SLOTS+="${#SLOT_GPUS[@]} "
        SLOT_GPUS+=("${gpu}")
    done
done

study() { # readout: its study file
    local file="${CONFIGS}/study_composition.yaml"
    [[ "$1" == uncorrupted ]] || file="${CONFIGS}/study_composition_$1.yaml"
    [[ -f "${file}" ]] || { echo "unknown readout $1 (no ${file})" >&2; exit 2; }
    echo "${file}"
}

user_module() { # readout depth: the module that repairs the readout's commands at that depth
    if [[ "$1" != uncorrupted && ($2 == 1 || $2 == 2) ]]; then
        echo "${USER_STUDY_MODULES}/$1/d$2/user.pt"
    else
        echo "${MODULES}/users/$1/d$2/user.pt"
    fi
}

task_module() { echo "${MODULES}/task/$1/task.pt"; } # name: d<depth>_b<beta>_s<draw> or b0_s<draw>

depth_sets() { # depth prefix: the reversal's depth (10 is the full reversal) and the pinned prefix
    local depth=$1
    ((depth == 10)) && depth=null
    echo "control.n_reversal_steps=${depth}"
    echo "control.pinned_steps=$2"
}

adapter_set() { # user-module task-module (either may be empty): the reversal adapter
    if [[ -n "$1" && -n "$2" ]]; then
        echo "control.reversal_adapter={user: '$1', task: '$2'}"
    elif [[ -n "$1" ]]; then
        echo "control.reversal_adapter={user: '$1'}"
    else
        echo "control.reversal_adapter={task: '$2'}"
    fi
}

fc_sets() { # tau: flow control as its paper runs it (gain 1.5, rotation zeroed)
    printf '%s\n' control.mode=shared_flow_control "control.zeroed_dims=[rotation]" control.ic_gain=1.5 "control.tau=$1"
}

expert_set() { echo "policy.action_expert=${EXPERTS}/$1/expert.pt"; } # s<draw>

need() { # key name: fails, naming the key, when the user's picks have no value for it
    [[ -n "$1" ]] || { echo "no pick for $2: none of its tuning runs finished" >&2; return 1; }
}

arm_sets() { # readout run part: the run's settings, one --set item per line
    local readout=$1 run=$2 R=()
    if [[ "$3" == test ]]; then
        test_sets "${readout}" "${run}"
        return
    fi
    if [[ "${run}" =~ ^frs_d([0-9]+)_p([0-9]+)$ ]]; then
        depth_sets "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
    elif [[ "${run}" =~ ^(ft_)?mars_u_d([0-9]+)_p([0-9]+)$ ]]; then
        R=("${BASH_REMATCH[@]}")
        [[ -n "${R[1]}" ]] && expert_set s0
        adapter_set "$(user_module "${readout}" "${R[2]}")" ""
        depth_sets "${R[2]}" "${R[3]}"
    elif [[ "${run}" =~ ^mars_d([0-9]+)_p([0-9]+)_b([0-9.]+)$ ]]; then
        R=("${BASH_REMATCH[@]}")
        adapter_set "$(user_module "${readout}" "${R[1]}")" "$(task_module "d${R[1]}_b${R[3]}_s0")"
        depth_sets "${R[1]}" "${R[2]}"
    elif [[ "${run}" =~ ^mars_ref_d([0-9]+)_p([0-9]+)$ ]]; then
        R=("${BASH_REMATCH[@]}")
        adapter_set "$(user_module "${readout}" "${R[1]}")" "$(task_module b0_s0)"
        depth_sets "${R[1]}" "${R[2]}"
    elif [[ "${run}" =~ ^(ft_)?fc_tau([0-9]+)$ ]]; then
        [[ -n "${BASH_REMATCH[1]}" ]] && expert_set s0
        fc_sets "${BASH_REMATCH[2]}"
    elif [[ "${run}" =~ ^(ft_)?frs_p([0-9]+)$ ]]; then
        [[ -n "${BASH_REMATCH[1]}" ]] && expert_set s0
        depth_sets 10 "${BASH_REMATCH[2]}"
    else
        echo "run ${run} is not one this stage knows" >&2
        return 2
    fi
}

test_sets() { # user arm: the test arm's settings at the user's picks (test_arm's FC_TAU, MARS_DEPTH, ...)
    local user=$1 arm=$2 draw=""
    [[ "${arm}" =~ _s([0-9]+)$ ]] && draw=${BASH_REMATCH[1]}
    echo "experiment.trials=trials/composition_test.json"
    case "${arm%_s"${draw}"}" in
        mars)
            need "${MARS_DEPTH}" MARS_DEPTH || return 1
            adapter_set "$(user_module "${user}" "${MARS_DEPTH}")" "$(task_module "d${MARS_DEPTH}_b${BETA}_s${draw}")"
            depth_sets "${MARS_DEPTH}" "${MARS_PREFIX}"
            ;;
        mars_t) # the task module alone, at mars's depth and prefix
            need "${MARS_DEPTH}" MARS_DEPTH || return 1
            adapter_set "" "$(task_module "d${MARS_DEPTH}_b${BETA}_s${draw}")"
            depth_sets "${MARS_DEPTH}" "${MARS_PREFIX}"
            ;;
        mars_ref)
            need "${MARS_REF_DEPTH}" MARS_REF_DEPTH || return 1
            adapter_set "$(user_module "${user}" "${MARS_REF_DEPTH}")" "$(task_module "b0_s${draw}")"
            depth_sets "${MARS_REF_DEPTH}" "${MARS_REF_PREFIX}"
            ;;
        ft_fc) need "${FT_FC_TAU}" FT_FC_TAU && expert_set "s${draw}" && fc_sets "${FT_FC_TAU}" ;;
        ft_frs) need "${FT_FRS_PREFIX}" FT_FRS_PREFIX && expert_set "s${draw}" && depth_sets 10 "${FT_FRS_PREFIX}" ;;
        ft_mars_u)
            need "${FT_MARS_U_DEPTH}" FT_MARS_U_DEPTH || return 1
            expert_set "s${draw}"
            adapter_set "$(user_module "${user}" "${FT_MARS_U_DEPTH}")" ""
            depth_sets "${FT_MARS_U_DEPTH}" "${FT_MARS_U_PREFIX}"
            ;;
        mars_u)
            need "${MARS_U_DEPTH}" MARS_U_DEPTH || return 1
            adapter_set "$(user_module "${user}" "${MARS_U_DEPTH}")" ""
            depth_sets "${MARS_U_DEPTH}" "${MARS_U_PREFIX}"
            ;;
        fc) need "${FC_TAU}" FC_TAU && fc_sets "${FC_TAU}" ;;
        frs) need "${FRS_PREFIX}" FRS_PREFIX && depth_sets 10 "${FRS_PREFIX}" ;;
        *)
            echo "test arm ${arm} is not one this stage knows" >&2
            return 2
            ;;
    esac
}

# Jobs are "<kind> <a> <b>": train-user <readout> d<depth>, train-task <name>, train-expert s<draw>, demos
# pilot|all, tune <readout> <run>, test <user> <arm>. The trainers' queue and the runs' queue.
TRAIN_JOBS=() RUN_JOBS=() REPORT=()
declare -A TUNE_OF=() # user: the tuning runs of this launch its test waits for
for user in ${USERS}; do study "${user}" >/dev/null || exit 2; done
tune() { # readout run
    RUN_JOBS+=("tune $1 $2")
    TUNE_OF[$1]+="$2 "
}
case "${STAGE}" in
    gate1)
        for depth in 4 10; do for user in ${USERS}; do TRAIN_JOBS+=("train-user ${user} d${depth}"); done; done
        for depth in ${GRID_DEPTHS}; do for prefix in ${PREFIXES}; do
            tune uncorrupted "frs_d${depth}_p${prefix}"
        done; done
        for depth in ${GRID_DEPTHS}; do for prefix in ${PREFIXES}; do for user in ${USERS}; do
            tune "${user}" "mars_u_d${depth}_p${prefix}"
        done; done; done
        REPORT=(gate1)
        ;;
    demos-pilot)
        RUN_JOBS+=("demos pilot")
        REPORT=(demos "${ROOT}/demos_pilot" --floor 0)
        ;;
    demos)
        RUN_JOBS+=("demos all")
        REPORT=(demos "${ROOT}/demo_runs")
        ;;
    gate2)
        DEMO_CHECK=(uv run python "${REPORTER}" demos "${ROOT}/demo_runs")
        if ((DRY)); then
            echo "dry: report demos :: ${DEMO_CHECK[*]}"
        elif ! "${DEMO_CHECK[@]}"; then
            echo "gate2: too few demonstrations kept (above); revise the demonstrator before any training. Nothing was launched." >&2
            exit 1
        fi
        for depth in ${KEPT_DEPTHS}; do TRAIN_JOBS+=("train-user uncorrupted d${depth}"); done
        for depth in ${KEPT_DEPTHS}; do TRAIN_JOBS+=("train-task d${depth}_b0.03_s0" "train-task d${depth}_b1_s0"); done
        TRAIN_JOBS+=("train-task b0_s0" "train-expert s0")
        for readout in rotation uncorrupted; do for depth in ${KEPT_DEPTHS}; do for prefix in ${PREFIXES}; do
            for run in "mars_d${depth}_p${prefix}_b0.03" "mars_d${depth}_p${prefix}_b1" "mars_ref_d${depth}_p${prefix}"; do
                tune "${readout}" "${run}"
            done
        done; done; done
        REPORT=(gate2 --depths ${KEPT_DEPTHS})
        ;;
    gate3)
        for draw in 1 2; do
            for depth in ${KEPT_DEPTHS}; do TRAIN_JOBS+=("train-task d${depth}_b${BETA}_s${draw}"); done
            TRAIN_JOBS+=("train-task b0_s${draw}" "train-expert s${draw}")
        done
        for user in ${USERS}; do
            for depth in ${KEPT_DEPTHS}; do for prefix in ${PREFIXES}; do
                for run in "mars_d${depth}_p${prefix}_b${BETA}" "mars_ref_d${depth}_p${prefix}" \
                    "mars_u_d${depth}_p${prefix}" "ft_mars_u_d${depth}_p${prefix}"; do
                    tune "${user}" "${run}"
                done
            done; done
            for tau in ${TAUS}; do tune "${user}" "fc_tau${tau}"; done
            for prefix in ${FRS_PREFIXES}; do tune "${user}" "frs_p${prefix}"; done
            for tau in ${TAUS}; do tune "${user}" "ft_fc_tau${tau}"; done
            for prefix in ${FRS_PREFIXES}; do tune "${user}" "ft_frs_p${prefix}"; done
        done
        for user in ${USERS}; do
            for draw in ${DRAWS}; do
                for arm in mars mars_t mars_ref ft_fc ft_frs ft_mars_u; do RUN_JOBS+=("test ${user} ${arm}_s${draw}"); done
            done
            for arm in mars_u fc frs; do RUN_JOBS+=("test ${user} ${arm}"); done
        done
        REPORT=(gate3 --depths ${KEPT_DEPTHS} --beta "${BETA}")
        ;;
esac

declare -A MADE=() MISSING=() # the models this launch's trainings make; those its jobs need that nothing makes
for job in "${TRAIN_JOBS[@]}"; do
    read -r kind a b <<<"${job}"
    case "${kind}" in
        train-user) MADE["$(user_module "${a}" "${b#d}")"]=1 ;;
        train-task) MADE["$(task_module "${a}")"]=1 ;;
        train-expert) MADE["${EXPERTS}/${a}/expert.pt"]=1 ;;
    esac
done
needs() { # job: the models it reads, one per line (a test's for every pick it could get)
    local kind a b depth draw=""
    read -r kind a b <<<"$1"
    case "${kind}" in
        train-task) [[ "${a}" =~ ^d([0-9]+)_ ]] && user_module rotation "${BASH_REMATCH[1]}" ;;
        tune) arm_sets "${a}" "${b}" tune | grep -o "[^ ='{]*\.pt" ;;
        test)
            [[ "${b}" =~ _s([0-9]+)$ ]] && draw=${BASH_REMATCH[1]}
            for depth in ${KEPT_DEPTHS}; do
                user_module "${a}" "${depth}"
                [[ -n "${draw}" ]] && task_module "d${depth}_b${BETA}_s${draw}"
            done
            [[ -n "${draw}" ]] && { task_module "b0_s${draw}"; echo "${EXPERTS}/s${draw}/expert.pt"; }
            ;;
    esac
    return 0
}
for job in "${TRAIN_JOBS[@]}" "${RUN_JOBS[@]}"; do
    while IFS= read -r model; do
        [[ -z "${model}" || -f "${model}" || -n "${MADE[${model}]:-}" ]] || MISSING["${model}"]="${job}"
    done < <(needs "${job}")
done
if ((${#MISSING[@]})); then
    {
        echo "${STAGE}: these models are neither on disk nor made by a training of this launch:"
        for model in "${!MISSING[@]}"; do echo "  ${model}   (needed by: ${MISSING[${model}]})"; done
    } >&2
    ((DRY)) || { echo "nothing was launched" >&2; exit 2; }
fi

if ((DRY)); then
    LOGS="$(mktemp -d)"
else
    LOGS="${ROOT}/logs/${STAGE}"
    mkdir -p "${LOGS}"
    { date -Iseconds; git rev-parse HEAD; git status --short; git diff HEAD -- src/lerobot examples/pi05/mars/libero; } >"${LOGS}/code_state.txt"
    for job in "${RUN_JOBS[@]}"; do
        read -r kind readout name <<<"${job}"
        [[ "${kind}" == tune ]] && rm -f "${ROOT}/${readout}/tune/${name}.ended"
    done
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
            now=$(stat -L -c %s "$1")
            [[ "${now}" == "${size}" ]] && return 0
            size=${now}
        fi
        sleep 30
    done
}

launch() { # slot log command...: on the slot's GPU, or printed under --dry-run
    local slot=$1 log=$2 gpu=${SLOT_GPUS[$1]}
    shift 2
    if ((DRY)); then
        echo "${DRY_TAG} :: $*"
        return 0
    fi
    CUDA_VISIBLE_DEVICES=${gpu} MUJOCO_EGL_DEVICE_ID=${gpu} "$@" >"${log}" 2>&1
}

kept() { # file: 0 (and a line under --dry-run) when it is on disk
    [[ -f "$1" ]] || return 1
    ((DRY)) && echo "${DRY_TAG} :: (kept: $1)"
    return 0
}

train_user() { # slot readout d<depth>: the user study's calibration for this depth, on the readout's own states
    local slot=$1 readout=$2 depth=${3#d} dir="${MODULES}/users/$2/$3" config states_user=$2 depth_flag=()
    config="${CONFIGS}/study_users_${readout}.yaml"
    if [[ "${readout}" == uncorrupted ]]; then
        config="${CONFIGS}/study_users.yaml" states_user=rotation # the states do not depend on the readout
    fi
    ((depth < 10)) && depth_flag=(--depth "${depth}")
    kept "${dir}/user.pt" && return 0
    if ((!DRY)); then
        mkdir -p "${dir}"
        rm -f "${dir}/failed"
        # the user study's states, linked: the trainer then writes no copy of them (train_user_module.py --states)
        ln -sfn "$(realpath "${USER_STUDY_MODULES}/${states_user}/d1/states.pt")" "${dir}/states.pt"
        { date -Iseconds; git rev-parse HEAD; } >"${dir}/launch.txt"
    fi
    launch "${slot}" "${dir}/train.log" examples/pi05/mars/libero/run.sh python \
        examples/pi05/mars/libero/train/train_user_module.py --config "${config}" \
        --set 'scene.task_ids=[0,2,3,9]' --set "server.port=$((BASE_PORT + slot))" --set "policy.revision=${REVISION}" \
        --out "${dir}" --states "${dir}/states.pt" --episodes 0 --open-episodes 20 --sigma 0.063 0.063 \
        --frozen-noise --steps 3000 --val-frac 0.2 --log-every 3000 --val-depths "${depth}" --seed 0 \
        "${depth_flag[@]}" || { touch "${dir}/failed"; return 1; }
}

train_task() { # slot name: d<depth>_b<beta>_s<draw> (the reversal term, with rotation's module of that depth) or b0_s<draw>
    local slot=$1 name=$2 dir="${MODULES}/task/$2" draw=${2##*_s} module="" extra=()
    if [[ "${name}" =~ ^d([0-9]+)_b([0-9.]+)_s[0-9]+$ ]]; then
        module="$(user_module rotation "${BASH_REMATCH[1]}")"
        extra=(--reversal-weight "${BASH_REMATCH[2]}" --user-module "${module}" --user-readout study_composition_rotation.yaml)
    elif [[ ! "${name}" =~ ^b0_s[0-9]+$ ]]; then
        echo "task module ${name} is not one this study trains" >&2
        return 2
    fi
    kept "${dir}/task.pt" && return 0
    if ((!DRY)); then
        mkdir -p "${dir}"
        rm -f "${dir}/failed"
        { date -Iseconds; git rev-parse HEAD; } >"${dir}/launch.txt"
        if [[ -n "${module}" ]] && ! await "${module}" "$(dirname "${module}")/failed"; then
            echo "no ${module}: its training failed" >"${dir}/failed"
            return 1
        fi
    fi
    launch "${slot}" "${dir}/train.log" examples/pi05/mars/libero/run.sh python \
        examples/pi05/mars/libero/train/train_task_module.py "${TASK_FLAGS[@]}" --draw "${draw}" --seed "${draw}" \
        --set "server.port=$((BASE_PORT + slot))" --out "${dir}" "${extra[@]}" || { touch "${dir}/failed"; return 1; }
}

train_expert() { # slot s<draw>: the action expert fine-tuned on the draw's demonstrations
    local slot=$1 dir="${EXPERTS}/$2" draw=${2#s}
    kept "${dir}/expert.pt" && return 0
    if ((!DRY)); then
        mkdir -p "${dir}"
        rm -f "${dir}/failed"
        { date -Iseconds; git rev-parse HEAD; } >"${dir}/launch.txt"
    fi
    launch "${slot}" "${dir}/train.log" examples/pi05/mars/libero/run.sh python \
        examples/pi05/mars/libero/train/finetune_expert.py "${TASK_FLAGS[@]}" --draw "${draw}" --seed "${draw}" \
        --set "server.port=$((BASE_PORT + slot))" --out "${dir}" || { touch "${dir}/failed"; return 1; }
}

run_folders() { # dir run: the run's folders in dir, oldest first (globbing is off in this script: on for this one)
    set +f
    shopt -s nullglob
    local folders=("$1"/[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]_"$2")
    shopt -u nullglob
    set -f
    ((${#folders[@]})) && printf '%s\n' "${folders[@]}"
    return 0
}

set_aside() { # path why: moved into <its parent>/superseded/, or said so under --dry-run
    local target
    target="$(dirname "$1")/superseded/$(basename "$1")"
    if ((DRY)); then
        echo "${DRY_TAG} :: (sets aside $1: $2)"
        return 0
    fi
    [[ -e "${target}" ]] && target+=".$(date +%s)"
    mkdir -p "$(dirname "${target}")" && mv "$1" "${target}"
    echo "set aside $1 ($2): now ${target}" >&2
}

run_into() { # slot dir config run trials log lines [flags...]: one run of experiment.py into dir, unless it is there
    local slot=$1 dir=$2 config=$3 run=$4 trials=$5 log=$6 lines=$7 marker folder line sets=() model settings
    shift 7
    marker="${dir}/.${run}.running" # holds the worker's process id while the run runs
    if [[ -f "${marker}" ]] && kill -0 "$(<"${marker}")" 2>/dev/null; then
        echo "SKIPPED ${dir} ${run}: it is running (process $(<"${marker}"))" >&2
        return 0
    fi
    settings="${lines}${*:+$'\n'flags: $*}" # what the run's launch_sets.txt holds
    for folder in $(run_folders "${dir}" "${run}"); do
        [[ -f "${folder}/trials.jsonl" ]] || continue
        if (($(wc -l <"${folder}/trials.jsonl") < trials)); then
            ((DRY)) || { mkdir -p "${dir}/incomplete" && mv "${folder}" "${dir}/incomplete/"; }
        elif [[ "$(cat "${folder}/launch_sets.txt" 2>/dev/null)" != "${settings}" ]]; then
            set_aside "${folder}" "its settings differ from this launch's"
        else
            ((DRY)) && echo "${DRY_TAG} :: (kept: ${folder})"
            ((DRY)) || echo "KEPT ${folder}: complete, at this launch's settings" >&2
            return 0
        fi
    done
    while IFS= read -r line; do
        [[ -n "${line}" ]] && sets+=(--set "${line}")
    done <<<"${lines}"
    if ((!DRY)); then
        for model in $(grep -o "[^ ='{]*\.pt" <<<"${lines}"); do
            await "${model}" "$(dirname "${model}")/failed" || { echo "no ${model}: its training failed" >&2; return 1; }
        done
        mkdir -p "${dir}"
        echo "${BASHPID}" >"${marker}"
    fi
    launch "${slot}" "${log}" examples/pi05/mars/libero/run.sh experiment \
        --config "${config}" --name "${run}" --output-dir "${dir}" --port $((BASE_PORT + slot)) "${sets[@]}" "$@"
    local status=$?
    if ((!DRY)); then
        rm -f "${marker}"
        folder=$(run_folders "${dir}" "${run}" | tail -n 1)
        [[ -n "${folder}" ]] && echo "${settings}" >"${folder}/launch_sets.txt"
    fi
    return "${status}"
}

run_arm() { # slot readout run trials part: one run into ROOT/<readout>/<part> (tune or test)
    local lines
    lines="$(arm_sets "$2" "$3" "$5")" || return
    run_into "$1" "${ROOT}/$2/$5" "$(study "$2")" "$3" "$4" "${LOGS}/$2_$5_$3.log" "${lines}"
}

demos_run() { # slot pilot|all: the demonstrator's runs (all: the 96 trials, kept ones recorded into ROOT/demos)
    local config="${CONFIGS}/study_composition_demos.yaml" folder why="a new demonstration run replaces it"
    # made again on every launch (the carry's numbers may have changed), from an empty folder of demonstrations
    if [[ "$2" == pilot ]]; then
        for folder in $(run_folders "${ROOT}/demos_pilot" demos_pilot); do set_aside "${folder}" "${why}"; done
        run_into "$1" "${ROOT}/demos_pilot" "${config}" demos_pilot 16 "${LOGS}/demos_pilot.log" "" --n-trials 16
    else
        for folder in $(run_folders "${ROOT}/demo_runs" demos); do set_aside "${folder}" "${why}"; done
        [[ -e "${ROOT}/demos" ]] && set_aside "${ROOT}/demos" "${why}"
        run_into "$1" "${ROOT}/demo_runs" "${config}" demos 96 "${LOGS}/demos.log" "" --record-demos "${ROOT}/demos"
    fi
}

test_arm() { # slot user arm: one test run at the user's picks, once every tuning run of the user has ended
    local slot=$1 user=$2 arm=$3 picks run
    local FC_TAU="" FRS_PREFIX="" FT_FC_TAU="" FT_FRS_PREFIX="" MARS_DEPTH="" MARS_PREFIX="" MARS_U_DEPTH="" \
        MARS_U_PREFIX="" MARS_REF_DEPTH="" MARS_REF_PREFIX="" FT_MARS_U_DEPTH="" FT_MARS_U_PREFIX=""
    if ((DRY)); then
        picks="FC_TAU=10 FRS_PREFIX=25 FT_FC_TAU=10 FT_FRS_PREFIX=25 MARS_DEPTH=1 MARS_PREFIX=25 MARS_U_DEPTH=1"
        picks+=" MARS_U_PREFIX=25 MARS_REF_DEPTH=1 MARS_REF_PREFIX=25 FT_MARS_U_DEPTH=1 FT_MARS_U_PREFIX=25"
    else
        for run in ${TUNE_OF[${user}]:-}; do
            until [[ -e "${ROOT}/${user}/tune/${run}.ended" ]]; do sleep 30; done
        done
        # shellcheck disable=SC2086  # the depths are words
        picks=$(uv run python "${REPORTER}" picks "${user}" --depths ${KEPT_DEPTHS} --beta "${BETA}" 2>>"${LOGS}/picks.err" | tail -n 1)
    fi
    if [[ ! "${picks}" =~ ^([A-Z_]+=[0-9]+ ?)*$ ]]; then
        echo "picks for ${user} are not KEY=number words: ${picks}" >&2
        return 1
    fi
    eval "${picks}"
    run_arm "${slot}" "${user}" "${arm}" "${TEST_TRIALS}" test
}

run_job() { # slot "<kind> <a> <b>"
    local slot=$1 kind a b status
    read -r kind a b <<<"$2"
    DRY_TAG="dry: $2 "
    ((DRY)) || note "launch $2 on gpu${SLOT_GPUS[$slot]}"
    case "${kind}" in
        train-user) train_user "${slot}" "${a}" "${b}" ;;
        train-task) train_task "${slot}" "${a}" ;;
        train-expert) train_expert "${slot}" "${a}" ;;
        demos) demos_run "${slot}" "${a}" ;;
        tune) run_arm "${slot}" "${a}" "${b}" "${TUNE_TRIALS}" tune ;;
        test) test_arm "${slot}" "${a}" "${b}" ;;
    esac
    status=$?
    if ((!DRY)); then
        [[ "${kind}" == tune ]] && { mkdir -p "${ROOT}/${a}/tune"; touch "${ROOT}/${a}/tune/${b}.ended"; }
        note "$2 ended (exit ${status})"
    fi
}

worker() { # slot: a trainer slot empties the trainers' queue first; then every slot takes runs until none is left
    local slot=$1 i
    if [[ "${TRAINER_SLOTS}" == *" ${slot} "* ]]; then
        while i=$(next_job train ${#TRAIN_JOBS[@]}) && [[ -n "${i}" ]]; do run_job "${slot}" "${TRAIN_JOBS[$i]}"; done
    fi
    while i=$(next_job run ${#RUN_JOBS[@]}) && [[ -n "${i}" ]]; do run_job "${slot}" "${RUN_JOBS[$i]}"; done
}

REPORT_CMD=(uv run python "${REPORTER}" "${REPORT[@]}")
if ((DRY)); then
    echo "stage ${STAGE}: ${#TRAIN_JOBS[@]} trainings, ${#RUN_JOBS[@]} runs, ${#SLOT_GPUS[@]} workers, into ${ROOT}"
    SLOT_GPUS=("${SLOT_GPUS[0]}")
    TRAINER_SLOTS=" 0 "
    worker 0
    echo "dry: report :: ${REPORT_CMD[*]} | tee ${ROOT}/report/${STAGE}.md"
    rm -rf "${QUEUE}" "${LOGS}"
    exit 0
fi
echo "stage ${STAGE}: ${#TRAIN_JOBS[@]} trainings, ${#RUN_JOBS[@]} runs, ${#SLOT_GPUS[@]} workers, into ${ROOT}; logs in ${LOGS}"
for slot in "${!SLOT_GPUS[@]}"; do worker "${slot}" & done
wait
note "all jobs ended"
mkdir -p "${ROOT}/report"
"${REPORT_CMD[@]}" | tee "${ROOT}/report/${STAGE}.md"
grep -v "exit 0\|launch" "${LOGS}/times.txt" | tail -n 20
