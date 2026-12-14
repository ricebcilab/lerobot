"""YAML configs: arms and protocols.

An **arm** is one control condition (configs/<arm>.yaml): the policy, the control
mode and its depth, the readout (corruption, noise) and the task. An arm
file says `extends: base.yaml` (or another arm) and overrides only what it
changes. A **protocol** (configs/study.yaml) names what a participant plays, a
cell of a sweep's grid (the study's are the grid's, configs/grid.yaml), and how:
trials and practice per block, block order, trial timing. Unknown or
missing keys are errors, so a typo cannot silently do nothing. Spec values
(corruption, reversal_adapter) are replaced whole, never merged.
"""

from pathlib import Path

import yaml

from lerobot.teleoperators.readout import corruption_spec
from lerobot.envs.cursor import TARGET_COLORS, obstacle_spec
from lerobot.policies.cursor_flow import CursorFlowConfig
from lerobot.policies.steering import FlowControlSteering, FlowReversalSteering, SteeringConfig
from .paths import CONFIGS as CONFIG_DIR
from .steering import MODES, method_name

ARM_KEYS = {  # dotted YAML key -> parameter name
    "policy.model": "model",
    "policy.flow_steps": "flow_steps",
    "policy.execute": "execute",
    "control.mode": "mode",
    "control.tau": "tau",
    "control.lambda": "lambda",  # `lam` only where it is a keyword argument (lambda is a Python keyword)
    "control.ic_gain": "ic_gain",
    "control.n_reverse_steps": "n_reverse_steps",
    "control.pinned_steps": "pinned_steps",
    "control.input_noise": "input_noise",
    "control.corruption": "corruption",
    "control.reversal_adapter": "reversal_adapter",
    "task.targets": "targets",
    "task.target_radius": "target_radius",
    "task.min_target_sep": "min_target_sep",
    "task.reach": "reach",
    "task.dwell_s": "dwell_s",
    "task.time_limit_s": "time_limit_s",
    "task.obstacle": "obstacle",
    "task.velocity_tau": "velocity_tau",
    "task.curl": "curl",
    "task.goal_free": "goal_free",
    "task.palette": "palette",
}
LAYOUT_KEYS = ("targets", "target_radius", "min_target_sep", "reach", "obstacle", "goal_free", "palette")  # the task parameters the layouts depend on
MODE_ALIASES = {"shared_flow_control": "flow_control", "shared_flow_reversal_steering": "frs"}  # LeRobot's names
CHUNK_STEPS = CursorFlowConfig.horizon  # the cursor policy's chunk length: flow_control's tau counts chunk steps
PROTOCOL_DEFAULTS = {
    "blocks": {"trials": 40, "practice": 5, "order": "latin_square"},
    "trial": {"ready_s": 0.3, "feedback_s": 0.6},
    "expert": {"lag": 0, "slow_radius": 0.15, "clearance": 0.05, "margin": 0.03},
    "display": {"blind": True, "cues": True},  # cues: the served command, the planned path and the STEERING label
    # --calibrate: the reaches the cursor plays by itself before the visit (straight, each step over `slow` frames, so
    # 50 reaches record about as many commands as the shared modules' 100 simulated ones), and the steps the
    # participant's own user module is trained on them (the shared modules' 500)
    "calibration": {"reaches": 50, "practice": 5, "steps": 500, "slow": 2},
}
CELLS_KEYS = ("methods", "grid", "settings")  # a protocol's cells must give, beside the rest of a sweep


def resolve(path):
    """A config path, or a bare file name looked up in configs/."""
    path = Path(path)
    if not path.exists() and (CONFIG_DIR / path).exists():
        path = CONFIG_DIR / path
    if not path.exists():
        raise FileNotFoundError(f"no config {path} (nor in {CONFIG_DIR})")
    return path


def _nested(path):
    data = yaml.safe_load(path.read_text()) or {}
    parent = data.pop("extends", None)
    merged = _nested(resolve(path.parent / parent)) if parent else {}
    for section, values in data.items():
        if not isinstance(values, dict):
            raise ValueError(f"{path}: section {section!r} must be a mapping")
        merged[section] = {**merged.get(section, {}), **values}
    return merged


# ---------------------------------------------------------------- arms


def load_arm(path, overrides=None):
    """An arm's parameters {name: value}, validated, with the derived fields
    corruption_matrix, corruption_curl, adapter_matrix, learned_adapter and method. `overrides`
    (parameter name -> value, e.g. a sweep's method and cell) win over the file."""
    path = resolve(path)
    params = {}
    for section, values in _nested(path).items():
        for key, value in values.items():
            if f"{section}.{key}" not in ARM_KEYS:
                raise ValueError(f"{path}: unknown key {section}.{key}")
            params[ARM_KEYS[f"{section}.{key}"]] = value
    missing = sorted(set(ARM_KEYS.values()) - set(params))
    if missing:
        raise ValueError(f"{path}: missing {missing} (does it extend base.yaml?)")
    params.update(overrides or {})
    params["name"] = path.stem
    return derive(validate_arm(params, path.name))


def validate_arm(params, where="arm"):
    params["mode"] = MODE_ALIASES.get(params["mode"], params["mode"])
    steps = params["flow_steps"]
    if params["mode"] not in MODES:
        raise ValueError(f"{where}: control.mode must be one of {MODES}, got {params['mode']!r}")
    # the cores' checks of the step knobs (Kao et al.'s tau: chunk steps whose initial condition carries the command;
    # lambda: the Euler steps it is written at; FRS's depth and pinned prefix)
    FlowControlSteering.check_steps(f"{where}: control.tau", params["tau"], 1, CHUNK_STEPS, "chunk steps")
    FlowControlSteering.check_steps(f"{where}: control.lambda", params["lambda"], 0, steps, "Euler steps")
    if params["ic_gain"] <= 0:
        raise ValueError(f"{where}: control.ic_gain must be positive")
    FlowReversalSteering.check_steps(f"{where}: control.n_reverse_steps", params["n_reverse_steps"], 1, steps,
                                     "Euler steps", optional=True)
    FlowReversalSteering.check_steps(f"{where}: control.pinned_steps", params["pinned_steps"], 1, CHUNK_STEPS,
                                     "chunk steps", optional=True)
    if params["curl"] and not params["velocity_tau"]:
        raise ValueError(f"{where}: task.curl needs task.velocity_tau > 0 (a force needs inertia to act on)")
    if not (isinstance(params["targets"], (list, tuple)) and len(params["targets"]) == 2):
        raise ValueError(f"{where}: task.targets must be [min, max]")
    reach = params["reach"]
    if not (isinstance(reach, (list, tuple)) and len(reach) == 2 and reach[0] >= 0
            and (reach[1] is None or reach[1] >= reach[0])):
        raise ValueError(f"{where}: task.reach must be [min, max] with max >= min or null, got {reach!r}")
    for key in ("target_radius", "min_target_sep", "dwell_s", "time_limit_s"):
        if not params[key] > 0:
            raise ValueError(f"{where}: task.{key} must be positive, got {params[key]!r}")
    if not isinstance(params["goal_free"], bool):
        raise ValueError(f"{where}: task.goal_free must be true or false, got {params['goal_free']!r}")
    palette = params["palette"]
    if not (isinstance(palette, int) and not isinstance(palette, bool) and 0 <= palette <= len(TARGET_COLORS)):
        raise ValueError(f"{where}: task.palette must be an integer from 0 to {len(TARGET_COLORS)}, got {palette!r}")
    if palette and palette < params["targets"][1]:
        raise ValueError(f"{where}: task.palette ({palette}) must colour every target ({params['targets'][1]} at most)")
    params["obstacle"] = obstacle_spec(params["obstacle"], f"{where}: task.obstacle", goal_free=params["goal_free"])
    return params


def derive(params):
    spec, where = params["reversal_adapter"], "control.reversal_adapter"
    params["corruption_matrix"], params["corruption_curl"] = corruption_spec(params["corruption"], "control.corruption")
    if isinstance(spec, dict) and spec and set(spec) <= {"user", "task"}:  # the session composes checkpoints by name
        for key, value in spec.items():
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{where}: {key} must be a checkpoint name or null, got {value!r}")
    # the fixed 2x2 user matrix F of the spec (lerobot's adapter grammar in the cursor's two dims), or None
    params["adapter_matrix"] = SteeringConfig.from_spec(spec, params["corruption_matrix"], where, n_dims=2,
                                                        device="cpu").fixed_matrix
    # the checkpoints the spec names: {learned: name} -> the name; {user: ..., task: ...} -> a dict of names
    if isinstance(spec, dict) and "learned" in spec:
        params["learned_adapter"] = spec["learned"]
    elif isinstance(spec, dict) and set(spec) <= {"user", "task"}:
        names = {k: spec.get(k) for k in ("user", "task")}
        params["learned_adapter"] = names if any(names.values()) else None
    else:
        params["learned_adapter"] = None
    has_adapter = params["adapter_matrix"] is not None or params["learned_adapter"] is not None
    params["method"] = method_name(params["mode"], has_adapter)
    return params


def adapter_names(arm):
    """The adapter checkpoints an arm loads, in user-then-task order."""
    names = arm["learned_adapter"]
    if isinstance(names, str):
        return [names]
    return [n for n in (names or {}).values() if n] if isinstance(names, dict) else []


# ---------------------------------------------------------------- protocols


def grid_cell(path, cells, task, user):
    """A protocol's cells that name a grid (`grid: <sweep config>`, `methods: {arm: <the grid's method>}`, settings) as
    the sweep of that grid's one cell, `user` on `task`: the grid's base arm, tuning, trials and seed, its user and
    task, its noise, and the named methods under the protocol's names."""
    if task is None or user is None:
        raise ValueError(f"{path}: its cells are the grid {cells['grid']}'s: pass --task and --user for one of them")
    grid = yaml.safe_load(resolve(cells["grid"]).read_text())
    users, tasks = grid["grid"]["users"], grid["grid"]["tasks"]
    if user not in users or task not in tasks:
        raise ValueError(f"{path}: {cells['grid']} has users {list(users)} and tasks {list(tasks)}, not {user} on {task}")
    methods = cells.get("methods")
    if not isinstance(methods, dict) or not set(methods.values()) <= set(grid["methods"]):
        raise ValueError(f"{path}: cells.methods maps each arm to one of {cells['grid']}'s methods "
                         f"{list(grid['methods'])}, got {methods!r}")

    def one_cell(spec):  # a value given per task or per user (every one of the grid's), at this cell's
        if isinstance(spec, dict):
            if set(spec) in (set(tasks), set(users)):
                return one_cell({k: v for k, v in spec.items() if k in (task, user)})
            return {k: one_cell(v) for k, v in spec.items()}
        return spec

    return dict(arm=grid["arm"], methods={m: one_cell(grid["methods"][g]) for m, g in methods.items()},
                tune=grid.get("tune") or {},
                grid=dict(users={user: users[user]}, tasks={task: tasks[task]}, noises=grid["grid"]["noises"]),
                trials=grid["trials"], seed=grid["seed"], settings=cells.get("settings"))


def load_protocol(path, task=None, user=None):
    """A protocol {name, study, cells, blocks, trial, expert, display, calibration}. `study` names the folder under results/ its runs
    go to (results/cursor_<study>/<participant>/<name>_s<visit>/; by default the name), so a study's visits share it.
    `cells` says what a participant plays: a sweep of its own in a sweep config's form (run_sweep.py), its users x
    tasks grid one user on one task (`run_experiment.protocol_arms`), the methods in the order given; or a grid's cell,
    `grid: <sweep config>` with `methods` naming the grid's method each arm plays (`grid_cell`: `task` and `user` pick
    the cell, and the protocol's name becomes <name>_<task>_<user>); beside either, settings, the tuned setting per
    method ('<user>x<task>|<noise>' -> method -> {knob: value}, as run_sweep.py's settings.yaml gives them). The
    sweep's keys are checked where it is built (run_sweep.load_sweep). `calibration`
    sizes a visit's own user module (run_experiment.py --calibrate): the reaches the cursor plays by itself, the
    practice ones before them, the training steps, and `slow`, the frames each recorded step is played over."""
    path = resolve(path)
    data = yaml.safe_load(path.read_text()) or {}
    unknown = set(data) - {"name", "study", "cells"} - set(PROTOCOL_DEFAULTS)
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    study = str(data.get("study") or data.get("name", path.stem))
    if not study or "/" in study or study.startswith("."):
        raise ValueError(f"{path}: study names the folder results/cursor_<study>/ its runs go to, one name; got {study!r}")
    cells, name = data.get("cells"), data.get("name", path.stem)
    if isinstance(cells, dict) and isinstance(cells.get("grid"), str):
        cells, name = grid_cell(path, cells, task, user), f"{name}_{task}_{user}"
    elif task is not None or user is not None:
        raise ValueError(f"{path}: its cells are its own; --task and --user pick a cell of a protocol that names a grid")
    if not isinstance(cells, dict) or set(CELLS_KEYS) - set(cells) or not isinstance(cells.get("methods"), dict):
        raise ValueError(f"{path}: cells takes a sweep's methods and grid (and its arm, tune, trials, seed) and settings, "
                         f"got {cells!r}")
    if not isinstance(cells["settings"], dict):
        raise ValueError(f"{path}: cells.settings maps '<user>x<task>|<noise>' to each method's tuned setting")
    protocol = dict(name=name, study=study, cells=cells)
    for section, defaults in PROTOCOL_DEFAULTS.items():
        given = data.get(section) or {}
        bad = set(given) - set(defaults)
        if bad:
            raise ValueError(f"{path}: unknown keys in {section}: {sorted(bad)}")
        protocol[section] = {**defaults, **given}
    if protocol["blocks"]["order"] not in ("latin_square", "listed"):
        raise ValueError(f"{path}: blocks.order must be latin_square or listed")
    return protocol
