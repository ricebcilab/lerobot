#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Run a shared-autonomy user study on LIBERO with pi0.5.

Runs `n_trials` trials from a YAML description (configs/): each trial shows *you*
the task and lets you attempt it with the VLA in the configured shared-autonomy mode, while
the VLA only ever sees the config's `prompt`.

    ./run.sh experiment --config <condition>.yaml [--set KEY=VALUE ...] [--sweep KEY=V1,V2,...] [--dry-run]

`--config` is looked up as given, then under configs/. `--set` overrides one YAML
key (dotted path, YAML value); `--sweep` runs one block per listed value with a single policy
load. Every block is written to `<output_dir>/<timestamp>_<config stem>[_<key>-<value>...]/`, or with
`--name ARM` to `<output_dir>/<timestamp>_<ARM>/` (an arm of a study: the file plus its `--set` items):

    config.yaml     the resolved configuration, schedule, scene and matrices in force
    trials.jsonl    one JSON record per completed trial, with that trial's matrices; in a scene with
                    obstacles also what was touched and `joint` (success without a touch)
    trial_XXX.npz   per-step arrays (operator input, executed action, robot state)
    trial_XXX.mp4   the rollout video

`--record-demos DIR` also keeps every trial that succeeded (and, in a scene with obstacles, touched none) as a
demonstration in DIR, for the trainers (demos.py).
"""

import argparse
import datetime as dt
import json
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import yaml
from config import (
    CONFIG_DIR,
    PROMPT_FROM_TASK,
    ExperimentSettings,
    load_experiment_settings,
    matrix_list,
    set_label,
    spec_label,
)
from demonstrator import CarryIntent, Demonstrator
from demos import DemoRecorder
from reproducibility import TrialSpec
from session import VIDEO_FPS, Session
from teleop import TeleopChain

from lerobot.policies.steering import N_ACTION_DIMS
from lerobot.utils.io_utils import write_video
from lerobot.utils.utils import init_logging

EXPERIMENT_CONFIG_DIR = CONFIG_DIR  # base.yaml and the study conditions, beside interactive.yaml
# what names a demonstration's trial in its dataset row, beside the arm that drove it
DEMO_IDENTITY = ("pair_id", "init_state_id", "layout_seed", "assignment")


def build_trial_specs(settings: ExperimentSettings, schedule: list[int]):
    """The schedule's trials, each with a layout seed when the scene has obstacles to lay out."""
    suite = settings.session.suite
    counts = {task: Session.initial_state_count(suite, task) for task in set(schedule)}
    layouts = bool((settings.session.scene or {}).get("obstacles"))
    return TrialSpec.for_schedule(
        schedule, suite, settings.seed, counts, settings.first_occurrence, layouts=layouts
    )


def plan_trials(settings: ExperimentSettings) -> tuple[list[int], list[TrialSpec]]:
    """A block's trials, decided up front: the task of each (the schedule) and its scene.

    - `experiment.trials`: the file's list, its first `n_trials` (a study whose trials are fixed).
    - `scene.environment`: every trial runs on that task's environment, so scenes are drawn for it (its initial
      states, seeds and layouts) and each is run once for every task of `scene.task_ids`, one after the other:
      the same scene under each goal.
    - otherwise each trial runs its own task's environment, in `task_order`.

    A drawn schedule may not start from an initial state of `experiment.held_out`'s trials (an evaluation's,
    which demonstrations must stay away from), and neither may a listed one unless the list is that file itself.

    Raises `ValueError` for a list shorter than `n_trials` or with a trial outside `scene.task_ids`, for an
    `n_trials` that does not cover every task of a shared scene, and for a drawn or listed trial on a held-out
    state."""
    session = settings.session
    task_ids = settings.task_ids
    if task_ids is None:
        task_ids = list(range(len(Session.list_tasks(session.suite))))
    if settings.trials is not None:
        rows = json.loads(Path(settings.trials).read_text())
        if settings.n_trials > len(rows):
            raise ValueError(
                f"experiment.n_trials is {settings.n_trials}, but {settings.trials} lists {len(rows)} trials"
            )
        specs = [TrialSpec.from_dict(row) for row in rows[: settings.n_trials]]
        for index, spec in enumerate(specs):
            if spec.suite != session.suite or spec.task_id not in task_ids:
                raise ValueError(
                    f"{settings.trials}: trial {index} is of {spec.suite} task {spec.task_id}, which is not in "
                    f"scene.task_ids {task_ids} of {session.suite}"
                )
        if (
            settings.held_out is not None
            and Path(settings.trials).resolve() != Path(settings.held_out).resolve()
        ):
            _refuse_held_out(settings, specs)
        return [spec.task_id for spec in specs], specs
    if session.environment is not None:
        if settings.n_trials % len(task_ids):
            raise ValueError(
                f"experiment.n_trials ({settings.n_trials}) must be a multiple of the {len(task_ids)} tasks of "
                "scene.task_ids: with scene.environment every drawn scene runs once per task"
            )
        scenes = build_trial_specs(settings, [session.environment] * (settings.n_trials // len(task_ids)))
        specs = [replace(scene, task_id=task) for scene in scenes for task in task_ids]
        _refuse_held_out(settings, specs)
        return [spec.task_id for spec in specs], specs
    schedule = build_schedule(task_ids, settings.n_trials, settings.task_order, settings.seed)
    specs = build_trial_specs(settings, schedule)
    _refuse_held_out(settings, specs)
    return schedule, specs


def _refuse_held_out(settings: ExperimentSettings, specs: list[TrialSpec]) -> None:
    """Raise `ValueError` if a drawn trial starts from an initial state of `experiment.held_out`'s trials. On a
    shared environment the states are that environment's, whatever task a trial names."""
    if settings.held_out is None:
        return
    shared = settings.session.environment is not None
    held = {
        (row["suite"], None if shared else row["task_id"], row["init_state_id"])
        for row in json.loads(Path(settings.held_out).read_text())
    }
    for index, spec in enumerate(specs):
        if (spec.suite, None if shared else spec.task_id, spec.init_state_id) in held:
            raise ValueError(
                f"trial {index} would start from initial state {spec.init_state_id}, which is held out for the "
                f"trials of {settings.held_out}: draw fewer trials, or another seed or experiment.first_occurrence"
            )


def build_schedule(task_ids: list[int], n_trials: int, order: str, seed: int) -> list[int]:
    """The task shown in each trial, decided up front so a run is reproducible."""
    rng = random.Random(seed)
    if order == "sequential":
        return [task_ids[i % len(task_ids)] for i in range(n_trials)]
    if order == "random":
        return [rng.choice(task_ids) for _ in range(n_trials)]
    schedule: list[int] = []  # shuffled: permute, cycling through the pool
    while len(schedule) < n_trials:
        block = list(task_ids)
        rng.shuffle(block)
        schedule.extend(block)
    return schedule[:n_trials]


class TrialRecorder:
    """Collects one trial's per-step data and writes it as a .npz."""

    def __init__(self, chain: TeleopChain):
        self._chain = chain
        self._reads = chain.served.reads  # the counter is session-wide, so baseline it
        self.rows: list[dict] = []
        self.scene_rows: list[dict | None] = []  # object positions / articulations before each step
        self.start = time.time()

    @property
    def scene_first(self) -> dict | None:
        return next((row for row in self.scene_rows if row is not None), None)

    @property
    def scene_last(self) -> dict | None:
        return next((row for row in reversed(self.scene_rows) if row is not None), None)

    @property
    def total_reads(self) -> int:
        """How many times the teleop input was sampled during *this* trial."""
        return sum(row["user_reads"] for row in self.rows)

    def __call__(
        self, step, observation, action, reward, terminated, truncated, info, scene=None, policy_action=None
    ):
        # `policy_action`: what the policy would have executed on its own; defaults to the action
        # (true wherever nothing steered it), so the array below is defined on every step.
        if policy_action is None:
            policy_action = action
        state = observation.get("robot_state", {}) if isinstance(observation, dict) else {}
        eef = state.get("eef", {})
        gripper = state.get("gripper", {})
        joints = state.get("joints", {})
        reads = self._chain.served.reads
        operator = self._chain.operator
        self.rows.append(
            {
                "t": time.time() - self.start,
                "action": np.asarray(action, dtype=np.float32)[0],
                "policy_translation": np.asarray(policy_action, dtype=np.float32)[0, :3],
                "user_translation": np.asarray(self._chain.served.last_translation, dtype=np.float32),
                "user_translation_raw": np.asarray(self._chain.raw.last_translation, dtype=np.float32),
                "user_gripper": float(self._chain.served.last_gripper),
                "user_reads": reads - self._reads,  # 0 = the input was not consulted this step
                "oracle_translation": (
                    operator.oracle_translation.copy() if operator is not None else np.full(3, np.nan)
                ),
                "operator_translation": (
                    operator.translation if operator is not None else np.full(3, np.nan)
                ),
                "operator_command_age_steps": operator.command_age_steps if operator is not None else -1,
                "operator_resting": bool(operator.resting) if operator is not None else False,
                "operator_query_count": operator.refreshes if operator is not None else 0,
                "eef_pos": self._first(eef.get("pos"), 3),
                "eef_quat": self._first(eef.get("quat"), 4),
                "gripper_qpos": self._first(gripper.get("qpos"), 2),
                "joint_pos": self._first(joints.get("pos"), 7),
                "reward": float(np.asarray(reward).reshape(-1)[0]),
                "terminated": bool(np.asarray(terminated).reshape(-1)[0]),
                "truncated": bool(np.asarray(truncated).reshape(-1)[0]),
            }
        )
        self.scene_rows.append(scene)
        self._reads = reads

    @staticmethod
    def _first(value, size: int) -> np.ndarray:
        """First sub-env's vector from a batched observation entry (NaNs if absent)."""
        if value is None:
            return np.full(size, np.nan, dtype=np.float32)
        array = np.asarray(value, dtype=np.float32)
        if array.ndim > 1:
            array = array[0]
        return array.reshape(-1)[:size]

    def save(self, path: Path, **scalars) -> None:
        arrays = {}
        if self.rows:
            for key in self.rows[0]:
                arrays[key] = np.stack([np.asarray(row[key]) for row in self.rows])
        first = self.scene_first
        if first is not None:
            k, j = len(first["object_names"]), len(first["articulation_names"])
            nan_pos, nan_q = np.full((k, 3), np.nan, np.float32), np.full(j, np.nan, np.float32)
            arrays["object_names"] = np.asarray(first["object_names"])
            arrays["articulation_names"] = np.asarray(first["articulation_names"])
            arrays["object_pos"] = np.stack(
                [nan_pos if r is None else r["object_pos"] for r in self.scene_rows]
            )
            arrays["articulation_qpos"] = np.stack(
                [nan_q if r is None else r["articulation_qpos"] for r in self.scene_rows]
            )
        np.savez_compressed(path, **arrays, **{k: np.asarray(v) for k, v in scalars.items()})


def summarize_scene_motion(
    start: dict | None, end: dict | None, object_threshold: float = 0.02, articulation_threshold: float = 0.01
) -> dict:
    """Which scene elements moved between two scene states, and the one that moved most (the mode).

    Objects count by displacement (m) above `object_threshold`, articulations (drawers, knobs)
    by joint change above `articulation_threshold`. Returns {"mode": name or None, "moved": {name: change}}.
    """
    if start is None or end is None:
        return {"mode": None, "moved": {}}
    moved: dict[str, float] = {}
    for name, p0, p1 in zip(start["object_names"], start["object_pos"], end["object_pos"], strict=True):
        d = float(np.linalg.norm(np.asarray(p1) - np.asarray(p0)))
        if d > object_threshold:
            moved[name] = d
    for name, q0, q1 in zip(
        start["articulation_names"], start["articulation_qpos"], end["articulation_qpos"], strict=True
    ):
        d = float(abs(q1 - q0))
        if d > articulation_threshold:
            moved[name] = d
    mode = max(moved, key=moved.get) if moved else None
    return {"mode": mode, "moved": moved}


def prompt_for(prompt_setting: str, task_description: str) -> str:
    """What the VLA is told: the setting, with `{task}` (or the whole of it, for `prompt: task`) replaced by the
    scene's own instruction."""
    if prompt_setting == PROMPT_FROM_TASK:
        return task_description
    return prompt_setting.replace("{task}", task_description)


@dataclass
class Block:
    """One run: a condition file plus the `--set` items in force (a sweep expands to several)."""

    name: str
    sets: list[str]


def expand_blocks(stem: str, sets: list[str], sweep: str | None, name: str | None = None) -> list[Block]:
    """The blocks a command line describes: one per sweep value, or a single block without --sweep. A block is
    named for the file and its `--set` items, or with `--name` by that name (a sweep adds its value)."""
    if sweep is None:
        return [Block(name or stem + (f"_{set_label(sets)}" if sets else ""), list(sets))]
    key, sep, values = sweep.partition("=")
    values = [v.strip() for v in values.split(",") if v.strip()]
    if not sep or not key.strip() or not values:
        raise ValueError(f"--sweep expects KEY=v1,v2,... such as control.tau=5,10,25, got {sweep!r}")
    blocks = []
    for value in values:
        block_sets = [*sets, f"{key.strip()}={value}"]
        label = f"{name}_{set_label(block_sets[-1:])}" if name else f"{stem}_{set_label(block_sets)}"
        blocks.append(Block(label, block_sets))
    return blocks


def parse_args() -> tuple[argparse.Namespace, list[Block]]:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config", required=True, metavar="PATH", help="condition YAML (bare name = shipped)"
    )
    parser.add_argument(
        "--set",
        dest="sets",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one YAML key by dotted path, value parsed as YAML (repeatable), "
        "e.g. --set control.tau=25 --set control.corruption=null",
    )
    parser.add_argument(
        "--sweep",
        default=None,
        metavar="KEY=V1,V2,...",
        help="run one block of n_trials per value of KEY, in this process with a single policy load, "
        "e.g. --sweep control.n_reversal_steps=2,4,6,8,10",
    )
    parser.add_argument(
        "--name",
        default=None,
        metavar="ARM",
        help="name the block (its run folder, and `arm` in its records) instead of deriving it from the file "
        "and the --set items: an arm of a study",
    )
    parser.add_argument(
        "--n-trials", dest="n_trials", type=int, default=None, help="= --set experiment.n_trials"
    )
    parser.add_argument("--seed", type=int, default=None, help="= --set experiment.seed")
    parser.add_argument("--output-dir", dest="output_dir", default=None, help="= --set experiment.output_dir")
    parser.add_argument("--port", type=int, default=None, help="= --set server.port")
    parser.add_argument(
        "--record-demos",
        dest="record_demos",
        type=Path,
        default=None,
        metavar="DIR",
        help="keep every trial that succeeds without touching an obstacle as a demonstration in DIR "
        "(<trial>.npz and dataset.json; demos.py)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="validate the config, print each block's schedule and exit"
    )
    args = parser.parse_args()
    if not Path(args.config).exists() and (EXPERIMENT_CONFIG_DIR / args.config).exists():
        args.config = str(EXPERIMENT_CONFIG_DIR / args.config)  # a bare condition name
    if not Path(args.config).exists():
        found = sorted(
            p.name
            for p in EXPERIMENT_CONFIG_DIR.glob("*.yaml")
            if not p.name.startswith(("base", "interactive"))
        )
        parser.error(
            f"--config: {args.config} not found. Available in {EXPERIMENT_CONFIG_DIR}: {', '.join(found)}"
        )
    try:
        blocks = expand_blocks(Path(args.config).stem, args.sets, args.sweep, args.name)
    except ValueError as e:
        parser.error(str(e))
    return args, blocks


def _load_block(args: argparse.Namespace, block: Block) -> ExperimentSettings:
    overrides = {k: getattr(args, k) for k in ("n_trials", "seed", "output_dir", "port")}
    settings = load_experiment_settings(args.config, overrides, sets=block.sets)
    settings.name = block.name
    return settings


def _resolve_task_ids(settings: ExperimentSettings, where: str) -> list[int]:
    n_tasks = len(Session.list_tasks(settings.session.suite))  # also validates the suite name
    if settings.task_ids is None:
        return list(range(n_tasks))
    for task_id in settings.task_ids:
        if not 0 <= task_id < n_tasks:
            raise ValueError(
                f"{where}: scene.task_ids: {task_id!r} is not a task of {settings.session.suite}"
            )
    return settings.task_ids


def _provenance(
    settings: ExperimentSettings, block: Block, schedule: list[int], specs, session: Session
) -> dict:
    control = settings.session.control
    resolved = {
        "name": settings.name,
        "arm": settings.name,
        "overrides": list(block.sets),
        "n_trials": settings.n_trials,
        "seed": settings.seed,
        "task_order": settings.task_order,
        "first_occurrence": settings.first_occurrence,
        "output_dir": str(settings.output_dir),
        "suite": settings.session.suite,
        "task_ids": settings.task_ids,
        "environment": settings.session.environment,
        "scene": settings.session.scene,
        "trials": None if settings.trials is None else str(settings.trials),
        "prompt": settings.prompt,
        "operator": settings.session.operator,
        "policy_operator": asdict(settings.session.policy_operator),
        "carry": None if settings.session.carry is None else asdict(settings.session.carry),
        "demonstrator": settings.demonstrator,
        "operator_dims": list(control.operator_dims),
        "policy_path": settings.session.policy_path,
        "policy_revision": settings.session.policy_revision,
        "action_expert": settings.session.action_expert,
        "n_action_steps": settings.session.n_action_steps,
        "compile": settings.session.compile,
        "mode": control.mode,
        "tau": control.tau,
        "lambda": control.lam,
        "ic_gain": control.ic_gain,
        "zeroed_dims": list(control.zeroed_dims),
        "n_reversal_steps": control.n_reversal_steps,
        "pinned_steps": control.pinned_steps,
        "reversal_adapter_modules": {
            "user": control.reversal_adapter_user_path,
            "task": control.reversal_adapter_task_path,
        },
        "translation_noise": control.translation_noise,
        "rotation_noise": control.rotation_noise,
        "gripper_noise": control.gripper_noise,
        "translation_gain": control.translation_gain,
        "resolved_translation_gain": control.resolved_translation_gain,
        "max_steps": control.max_steps,
        "corruption": control.corruption,
        "reversal_adapter": control.reversal_adapter,
        "port": settings.session.port,
        "schedule": schedule,
        "trial_specs": [spec.metadata() for spec in specs],
        "started_at": dt.datetime.now().isoformat(timespec="seconds"),
        **session.resolved_matrices(),
    }
    return resolved


_FIXED_PER_PROCESS = (
    "environment",
    "scene",
    "policy_path",
    "policy_revision",
    "action_expert",
    "n_action_steps",
    "compile",
    "port",
    "operator",
)


def _describe_block(settings: ExperimentSettings) -> str:
    """The settings a block runs under, as printed by the block header and --dry-run."""
    control = settings.session.control
    lines = [
        f'VLA prompt: "{settings.prompt}"'
        + ("  (the scene's own instruction)" if settings.prompt == PROMPT_FROM_TASK else ""),
        f"mode: {control.mode}   tau: {control.tau}   lambda: {control.lam}   ic_gain: {control.ic_gain}   zeroed_dims: {control.zeroed_dims}   "
        f"n_reversal_steps: {control.n_reversal_steps}   pinned_steps: {control.pinned_steps}",
        f"operator: {settings.session.operator}   operator commands: {', '.join(control.operator_dims)}",
    ]
    if settings.session.operator == "policy":
        lines.append(f"operator timing (environment steps): {asdict(settings.session.policy_operator)}")
    if control.resolved_translation_gain is not None:
        lines.append(
            f"translation gain: {control.resolved_translation_gain:g} ({control.translation_gain}): commands are limited to "
            "unit length and scaled by it, so the corruption cannot clip"
        )
    for name, spec, matrix in (
        ("corruption M", control.corruption, control.corruption_matrix),
        ("reversal adapter F", control.reversal_adapter, control.reversal_adapter_matrix),
    ):
        if matrix is not None:
            lines.append(f"{name} = {spec_label(spec)} = {np.array2string(matrix, precision=3)}")
        elif spec is not None:  # no single matrix: a curl field, a keypad, learned modules
            lines.append(f"{name} = {spec_label(spec)}")
    return "\n".join(lines)


def _print_block_header(index: int, total: int, settings: ExperimentSettings, session: Session) -> None:
    print("\n" + "#" * 78)
    print(
        f"BLOCK {index + 1}/{total}: {settings.name}: {settings.n_trials} trials, mode {session.mode_label()}"
    )
    print(_describe_block(settings))
    text = session.announce_mode()
    if text:
        print(text)
    print("#" * 78)


def _rate_line(results: list[dict]) -> str:
    wins = sum(r["success"] for r in results)
    return f"{len(results)} trials, {wins} success ({wins / len(results):.0%})" if results else "no trials"


def run_block(
    session: Session,
    settings: ExperimentSettings,
    specs: list[TrialSpec],
    run_dir: Path,
    demos: Path | None = None,
) -> list[dict]:
    """Run one block's trials in `session`, writing trials.jsonl and per-trial files under run_dir.

    Before each trial the live view offers "Start trial" / "Skip trial" buttons and the
    loop blocks until one is clicked. Returns the trial records; a KeyboardInterrupt
    (Ctrl+C in the terminal) propagates after the partial results are on disk. With `demos`
    (a folder) every trial that succeeded, without a touch where the scene has obstacles, is also
    kept there as a demonstration, named for the run and the trial. A study file's `demonstrator: true` puts the
    demonstrator (demonstrator.py) in the session's policy slot for the block, carrying along the `carry:` block's
    route, each trial's destination its goal, and its summary in each record.
    """
    demonstrator = None  # pi0.5 and a scripted carry by phase, in the policy's place (demonstrator.py)
    if settings.demonstrator:
        assert settings.session.carry is not None  # config.py refuses a demonstrator without a route
        demonstrator = Demonstrator(settings.session.carry, scene=lambda: session.libero_scene)
        session.demonstrator = demonstrator
    try:
        return _run_trials(session, settings, specs, run_dir, demos, demonstrator)
    finally:
        if demonstrator is not None:
            session.demonstrator = None


def _run_trials(
    session: Session,
    settings: ExperimentSettings,
    specs: list[TrialSpec],
    run_dir: Path,
    demos: Path | None,
    demonstrator: Demonstrator | None,
) -> list[dict]:
    """`run_block`'s trials, with `demonstrator` (or None) in the session's policy slot."""
    control = settings.session.control
    mode = session.mode
    results: list[dict] = []
    trials_path = run_dir / "trials.jsonl"
    corruption, adapter = control.corruption_matrix, control.reversal_adapter_matrix
    session.chain.readout.matrix, session.adapter.matrix = corruption, adapter  # in force, as the records say

    def or_nan(matrix, size: int) -> np.ndarray:  # NaN when off, so the step file needs no pickle
        return np.full((size, size), np.nan) if matrix is None else np.asarray(matrix, dtype=np.float64)

    environment = settings.session.environment
    for trial, spec in enumerate(specs):
        task_id = spec.task_id
        scene_task = task_id if environment is None else environment  # the task whose environment it runs on
        if (settings.session.suite, scene_task) != (session.suite, session.task_id):
            session.set_scene(
                settings.session.suite, scene_task
            )  # a new scene needs its own env + processors
        initial_observation = session.show_scene(
            spec
        )  # on a shared environment the reset sets the trial's goal
        task_description = session.task_description
        vla_prompt = prompt_for(settings.prompt, task_description)

        print("\n" + "=" * 78)
        print(f"TRIAL {trial + 1}/{settings.n_trials}   {settings.session.suite} task {task_id}")
        print(f"YOUR TASK: {task_description}")
        print(f'VLA prompt: "{vla_prompt}"   mode: {session.mode_label()}')
        print("=" * 78)
        identity = {**spec.metadata(), "initial_state_hash": session.initial_state_hash()}
        # `task` stays up for the whole trial; rollout only overwrites `prompt`,
        # which is already the VLA's, so nothing visibly changes when it starts.
        session.view.stream.set_status(
            task=f"TRIAL {trial + 1}/{settings.n_trials}: {task_description}",
            prompt=vla_prompt,
            state="get ready",
            mode=session.mode_label(),
        )
        if session.operator is None:
            print("Waiting for Start trial / Skip trial in the live view (Ctrl+C ends the run) ...")
            if session.view.wait_command(("start", "skip")) == "skip":
                print("Skipped.")
                continue
        else:
            print("operator=policy: starting the trial without waiting.")

        recorder = TrialRecorder(session.chain)
        demo = None if demos is None else DemoRecorder(session.policy_state, settings.session.n_action_steps)

        def record_step(recorder=recorder, demo=demo, **step):
            recorder(**step)
            if demo is not None:
                demo(**step)

        if demonstrator is not None:
            demonstrator.goal_task = task_id  # the destination its carry heads for
        started = time.time()
        result = session.rollout(
            vla_prompt,
            recorder=record_step,
            max_steps=control.max_steps,
            initial_observation=initial_observation,
            trial_spec=spec,
        )
        duration = time.time() - started

        video_name, steps_name = f"trial_{trial:03d}.mp4", f"trial_{trial:03d}.npz"
        write_video(run_dir / video_name, result.frames, fps=VIDEO_FPS)
        recorder.save(
            run_dir / steps_name,
            task_description=task_description,
            vla_prompt=vla_prompt,
            success=result.success,
            mode=mode,
            corruption_matrix=or_nan(corruption, 3),
            reversal_adapter_matrix=or_nan(adapter, N_ACTION_DIMS),
            translation_gain=np.nan
            if control.resolved_translation_gain is None
            else control.resolved_translation_gain,
            **identity,
        )
        motion = summarize_scene_motion(recorder.scene_first, recorder.scene_last)
        record = {
            **identity,
            "trial": trial,
            "arm": settings.name,
            "suite": settings.session.suite,
            "task_id": task_id,
            "task_description": task_description,
            "vla_prompt": vla_prompt,
            "operator": settings.session.operator,
            "policy_operator": asdict(settings.session.policy_operator),
            "operator_dims": list(control.operator_dims),
            "mode": mode,
            "tau": session.tau if mode == "shared_flow_control" else None,
            "lambda": session.lam if mode == "shared_flow_control" else None,
            "ic_gain": session.ic_gain if mode == "shared_flow_control" else None,
            "translation_noise": control.translation_noise,
            "translation_gain": control.resolved_translation_gain,
            "corruption": session.chain.readout.label,
            "reversal_adapter": session.adapter.label,
            "corruption_matrix": matrix_list(corruption),
            "reversal_adapter_matrix": matrix_list(adapter),
            "success": bool(result.success),
            "mode_expressed": motion["mode"],
            "moved": {k: round(v, 4) for k, v in motion["moved"].items()},
            "steps": int(result.steps),
            "duration_s": round(duration, 2),
            "user_reads": recorder.total_reads,
            "video": video_name,
            "steps_file": steps_name,
            "finished_at": dt.datetime.now().isoformat(timespec="seconds"),
            **result.metrics,  # n_reversal_steps and the steering statistics in the reversal modes
        }
        if demonstrator is not None:
            record["demonstrator"] = demonstrator.summary()
        touched = ""
        if result.scene is not None:  # a scene with obstacles or shared goals: what the trial did in it
            record.update(result.scene, joint=bool(result.success) and not result.scene["violation"])
            contact = result.scene["first_contact"]
            touched = f"   touched {contact['obstacle']} with {contact['with']}" if contact else ""
        if demo is not None and result.success and not (result.scene or {}).get("violation", False):
            kept = {"arm": settings.name, **{k: v for k, v in identity.items() if k in DEMO_IDENTITY}}
            name = f"{run_dir.name}_{trial:03d}"
            row = demo.save(demos, name, task_id, prompt_for(settings.demo_prompt, task_description), kept)
            record["demonstration"] = row["trial"]  # an earlier file's name if this trial was already kept
        results.append(record)
        with open(trials_path, "a") as f:
            f.write(json.dumps(record) + "\n")

        print(
            f"{'SUCCESS' if result.success else 'no success'} after {result.steps} steps ({duration:.0f}s)"
            + (f"   moved most: {motion['mode']}" if motion["mode"] else "")
            + touched
        )
        stats = session.stats_line()
        if stats:
            print(stats)
        print(f"saved {steps_name} + {video_name}")
    if results:
        print(
            f"\n{settings.name}: {_rate_line(results)}, mean {np.mean([r['steps'] for r in results]):.0f} steps"
        )
    print(f"Data: {run_dir}")
    return results


def main():
    args, blocks = parse_args()
    try:
        plan = []
        for block in blocks:
            settings = _load_block(args, block)
            settings.task_ids = _resolve_task_ids(settings, args.config)
            plan.append((block, settings, *plan_trials(settings)))
    except (OSError, ValueError) as e:
        raise SystemExit(f"--config: {e}") from e
    first = plan[0][1].session
    for _, settings, _, _ in plan[1:]:
        for key in _FIXED_PER_PROCESS:
            if getattr(settings.session, key) != getattr(first, key):
                raise SystemExit(f"--sweep/--set cannot change {key} between blocks (one policy per process)")

    if args.dry_run:
        for _block, settings, _schedule, specs in plan:
            tasks = Session.list_tasks(settings.session.suite)
            print(
                f"Config OK ({args.config}). Block {settings.name}: schedule ({settings.task_order}, seed {settings.seed}):"
            )
            for i, spec in enumerate(specs):
                print(
                    f"  trial {i:03d}: {spec.suite} task {spec.task_id}, "
                    f"init_state_id={spec.init_state_id}, env_seed={spec.env_seed}"
                    + ("" if spec.layout_seed is None else f", layout_seed={spec.layout_seed}")
                    + ("" if spec.assignment is None else f", assignment={list(spec.assignment)}")
                    + f": {tasks[spec.task_id]}"
                )
            print(_describe_block(settings) + "\n")
        return

    init_logging()
    first_settings = plan[0][1]
    first_settings.session.task_id = plan[0][3][0].task_id
    session = Session(first_settings.session)
    all_results: dict[str, list[dict]] = {}
    try:
        for index, (block, settings, schedule, specs) in enumerate(plan):
            session.apply_control(settings.session.control)
            if session.operator is not None:
                session.operator.configure(settings.session.policy_operator)
                session.carry = (
                    None if settings.session.carry is None else CarryIntent(settings.session.carry)
                )
            run_dir = settings.output_dir / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{settings.name}"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "config.yaml").write_text(
                yaml.safe_dump(_provenance(settings, block, schedule, specs, session), sort_keys=False)
            )
            _print_block_header(index, len(plan), settings, session)
            all_results[settings.name] = run_block(session, settings, specs, run_dir, args.record_demos)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        session.close()

    if len(all_results) > 1:
        print("\nSummary:")
        for name, results in all_results.items():
            print(f"  {name}: {_rate_line(results)}")


if __name__ == "__main__":
    main()
