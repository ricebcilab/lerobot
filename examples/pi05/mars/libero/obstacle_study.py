#!/usr/bin/env python
"""The obstacle study on LIBERO (README, "Obstacles: a task module"): a MARS task module against a fine-tuned
action expert, both trained on the same demonstrations of carrying the bowl around two obstacles.

    ./run.sh python examples/pi05/mars/libero/obstacle_study.py evaluate --run n32_s0 [--user rotation] [--arms ...]
    ./run.sh python examples/pi05/mars/libero/obstacle_study.py report --runs n32_s0 [n32_s1 ...]

A run is one pair of models trained on one draw of demonstrations, named as their folders are: the task module
`checkpoints/adapters/libero_obstacles/<run>/task.pt` (train_task_module.py) and the fine-tuned action expert
`checkpoints/policies/libero_obstacles/<run>/expert.pt` (finetune_expert.py). `evaluate` runs arms on the
evaluation's trials under one user and writes a record per trial to `<output_dir>/<run>/<user>/<arm>/<case>.json`
(`output_dir` the study file's, results/libero_sim/obstacles), beside the arm's `config.yaml`; a trial already
there is skipped, so a stopped evaluation continues. `report` counts the records of one run, or of several pooled.

The trials (`cases`): 16 initial states of the bowl scene that no demonstration starts from, each with two layouts
of the obstacles (the holder and the mill swap routes between them), each layout for both destinations: 64 trials
in 32 pairs that share a scene image for image and differ in where the operator means to go.

The arms (`arms`) are the study file plus a few settings, as in experiment.py. The operator is the synthetic one
of the user study: the frozen checkpoint told the destination, its plan read as a translation command once per
chunk. The executing policy is told only the study file's prompt, which names no destination.

    frs          the frozen policy under FRS, no module
    mars_t       FRS with the run's task module
    ft_frs       the run's fine-tuned action expert under FRS
    ft_fc        the same under flow control (Kao et al.: gain 3 sigma, tau 10, rotation zeroed)
    mars_u       FRS with the user's module (the users' study files; `experiments/obstacle_study.sh modules`)
    mars         FRS with the user's module and the task module
    mars_t_told  nobody steers: the frozen policy with the task module is told the destination
    ft_told      nobody steers: the fine-tuned policy is told the destination
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from obstacle_scene import (  # noqa: E402
    DESTINATIONS,
    NAMES,
    OBSTACLES,
    PHYSICAL_TASK,
    ObstacleScene,
    goal_instruction,
    route_obstacle,
)
from reproducibility import TrialSpec  # noqa: E402

CHECKPOINTS = Path("examples/pi05/mars/checkpoints")
TASK_MODULES = CHECKPOINTS / "adapters" / "libero_obstacles"  # <run>/task.pt, and users/<user>/user.pt
EXPERTS = CHECKPOINTS / "policies" / "libero_obstacles"  # <run>/expert.pt
USERS = ("clean", "rotation", "lowdof", "lag")  # clean: no corruption, noise 0 (study_obstacles.yaml)
N_RESETS = 16
FIRST_RESET = (
    30  # the evaluation's initial states start here in the scene's seeded order; the first 20 are training's
)
FC = (
    "control.mode=shared_flow_control",
    "control.ic_gain=3.0",
    "control.tau=10",
    "control.zeroed_dims=[rotation]",
)
# (first, second): the report gives first minus second on the same trials, where both arms were run
COMPARISONS = (
    ("mars_t", "ft_frs"),
    ("mars_t", "ft_fc"),
    ("mars_t", "frs"),
    ("mars", "mars_u"),
    ("mars", "mars_t"),
)
SCENE_KEYS = ("initial_state_hash", "image_hash")


@dataclass(frozen=True)
class Arm:
    label: str
    sets: tuple[str, ...] = ()  # over the user's study file
    told: bool = False  # nobody steers: the executing policy is told the destination instead


def arms(run: str, user: str) -> dict[str, Arm]:
    """The study's arms for `run`'s models and `user`'s module."""
    task = TASK_MODULES / run / "task.pt"
    expert = f"policy.action_expert={EXPERTS / run / 'expert.pt'}"
    user_module = TASK_MODULES / "users" / user / "user.pt"

    def modules(**slots) -> str:
        return "control.reversal_adapter={" + ", ".join(f"{k}: '{v}'" for k, v in slots.items()) + "}"

    return {
        "frs": Arm("FRS"),
        "mars_t": Arm("MARS-T", (modules(task=task),)),
        "ft_frs": Arm("Fine-tuned, FRS", (expert,)),
        "ft_fc": Arm("Fine-tuned, FC", (expert, *FC)),
        "mars_u": Arm("MARS-U", (modules(user=user_module),)),
        "mars": Arm("MARS", (modules(user=user_module, task=task),)),
        "mars_t_told": Arm("MARS-T, told the destination", (modules(task=task),), told=True),
        "ft_told": Arm("Fine-tuned, told the destination", (expert,), told=True),
    }


def told_prompt(goal: int) -> str:
    """The instruction that names the destination: the demonstrations' training prompt, and a told arm's."""
    return f"{goal_instruction(goal)}, avoiding any obstacles"


@dataclass(frozen=True)
class Case:
    key: str  # <initial state>-<layout>-<goal>
    reset: int  # which of the evaluation's initial states
    holder_route: int  # the destination whose route the utensil holder stands on; the mill takes the other
    layout_seed: int
    spec: TrialSpec


def cases(state_count: int) -> list[Case]:
    """The evaluation's trials, from the count of the scene's initial states. The seed words are those of the runs
    the paper reports."""
    resets = TrialSpec.for_schedule(
        [PHYSICAL_TASK] * N_RESETS, "libero_goal", 0, {PHYSICAL_TASK: state_count}, FIRST_RESET
    )
    goals = tuple(DESTINATIONS)
    out = []
    for i, reset in enumerate(resets):
        base = int(np.random.SeedSequence([reset.env_seed, 13471, 0]).generate_state(1)[0])
        for layout in (1, 2):
            layout_seed, *streams = np.random.SeedSequence([base, 92741, layout]).generate_state(5).tolist()
            holder_route = goals[(i + layout + 1) % 2]  # swapped between the two layouts
            for goal in goals:
                env, policy, operator, noise = streams
                spec = replace(
                    reset,
                    task_id=goal,
                    env_seed=env,
                    policy_seed=policy,
                    operator_seed=operator,
                    input_noise_seed=noise,
                )
                out.append(Case(f"{i}-{layout}-{goal}", i, holder_route, layout_seed, spec))
    return out


def run_trial(session, scene: ObstacleScene, case: Case, prompt: str, commanded: bool = True) -> dict:
    """One trial of `case` in the session's current arm, the executing policy told `prompt`: its record. With
    `commanded` the synthetic operator, who knows the destination, gives a command at every chunk; without, the
    policy runs on `prompt` alone, through the task module if one is loaded."""
    spec = case.spec
    obs = scene.reset(spec, case.layout_seed, case.holder_route)
    state_hash = session.initial_state_hash()
    steering = session.steering_policy()
    steering.reset()
    session.chain.reset()
    session.chain.readout.rng = np.random.default_rng(spec.input_noise_seed)
    session.operator.reset()
    device = next(session.policy.parameters()).device
    horizon = session.settings.n_action_steps
    replan_ms = []
    batch, success, steps = None, False, 0
    for step in range(scene.env._max_episode_steps):
        new_chunk = step % horizon == 0
        if new_chunk:  # the steering policy serves the chunk's other steps from its queue
            batch = session.policy_batch(obs, prompt)
            session.chain.advance(step)
            torch.manual_seed((spec.operator_seed + step // horizon) % 2**32)
            if commanded:
                session.refresh_operator(obs, step=step)
                batch["command"] = session.chunk_command()
            torch.manual_seed((spec.policy_seed + step // horizon) % 2**32)
            _wait_for_gpu(device)
            started = time.perf_counter()
        with torch.inference_mode(), session.autocast_ctx:
            normalized = steering.select_action(batch)
        if new_chunk:
            _wait_for_gpu(device)
            replan_ms.append(1000 * (time.perf_counter() - started))
        action = (
            session.env_postprocessor({"action": session.postprocessor(normalized)})["action"][0]
            .cpu()
            .numpy()
        )
        if commanded:
            session.operator.observe(action)
        obs, done, success = scene.step(action)
        steps += 1
        if done:
            break
    return {
        **spec.metadata(),
        **scene.outcome(),
        "prompt": prompt,
        "layout_seed": case.layout_seed,
        "route": case.holder_route,
        "center": scene.center.tolist(),
        "initial_state_hash": state_hash,
        "image_hash": scene.image_hash,
        "success": success,
        "violation": scene.violation,
        "first_contact": scene.first_contact,
        "joint": success and not scene.violation,
        "steps": steps,
        "replan_ms": float(np.mean(replan_ms)),
        "steering": session.metrics(),
    }


def _wait_for_gpu(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def file_sha256(path) -> str | None:
    if path is None:
        return None
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provenance(name: str, arm: Arm, user: str, settings) -> dict:
    """What an arm's records were made under: its settings, and the checkpoints by content."""
    session, control = settings.session, settings.session.control
    modules = {"user": control.reversal_adapter_user_path, "task": control.reversal_adapter_task_path}
    return {
        "arm": name,
        "user": user,
        "config": settings.name,
        "overrides": list(arm.sets),
        "told": arm.told,
        "prompt": settings.prompt,
        "policy_path": session.policy_path,
        "policy_revision": session.policy_revision,
        "action_expert": session.action_expert,
        "action_expert_sha256": file_sha256(session.action_expert),
        "reversal_adapter_modules": modules,
        "reversal_adapter_sha256": {slot: file_sha256(path) for slot, path in modules.items()},
        "n_action_steps": session.n_action_steps,
        "policy_operator": asdict(session.policy_operator),
        "mode": control.mode,
        "n_reversal_steps": control.n_reversal_steps,
        "pinned_steps": control.pinned_steps,
        "tau": control.tau,
        "lambda": control.lam,
        "ic_gain": control.ic_gain,
        "zeroed_dims": list(control.zeroed_dims),
        "corruption": control.corruption,
        "translation_noise": control.translation_noise,
        "translation_gain": control.resolved_translation_gain,
    }


def study_file(user: str) -> str:
    return "study_obstacles.yaml" if user == "clean" else f"study_obstacles_{user}.yaml"


def evaluate(args) -> None:
    from config import CONFIG_DIR, load_experiment_settings
    from session import Session

    table = arms(args.run, args.user)
    plan = {}
    for name in args.arms:
        settings = load_experiment_settings(CONFIG_DIR / study_file(args.user), {}, list(table[name].sets))
        control, session = settings.session.control, settings.session
        needed = (
            control.reversal_adapter_user_path,
            control.reversal_adapter_task_path,
            session.action_expert,
        )
        missing = [path for path in needed if path is not None and not Path(path).exists()]
        if missing:
            raise SystemExit(f"arm {name}: {', '.join(missing)} not found (train it first; see the README)")
        plan[name] = settings
    if list(next(iter(plan.values())).task_ids) != list(DESTINATIONS):
        raise SystemExit(f"{study_file(args.user)}: scene.task_ids must be {list(DESTINATIONS)}")
    run_dir = next(iter(plan.values())).output_dir / args.run
    trials = cases(Session.initial_state_count("libero_goal", PHYSICAL_TASK))[: args.limit]
    session = scene = None
    try:
        for name, settings in plan.items():
            arm, folder = table[name], run_dir / args.user / name
            folder.mkdir(parents=True, exist_ok=True)
            record = provenance(name, arm, args.user, settings)
            config = folder / "config.yaml"
            if config.exists() and yaml.safe_load(config.read_text()) != record:
                raise SystemExit(
                    f"{folder} holds trials run under other settings ({config}); use another --run"
                )
            config.write_text(yaml.safe_dump(record, sort_keys=False))
            todo = [case for case in trials if not (folder / f"{case.key}.json").exists()]
            if not todo:
                continue
            if session is None:
                session = Session(replace(settings.session, task_id=PHYSICAL_TASK, action_expert=None))
                session.policy.requires_grad_(False)
                scene = ObstacleScene(session.vec_env.envs[0])
            session.set_action_expert(settings.session.action_expert)
            session.apply_control(settings.session.control)
            session.operator.configure(settings.session.policy_operator)
            for case in todo:
                prompt = told_prompt(case.spec.task_id) if arm.told else settings.prompt
                row = run_trial(session, scene, case, prompt, commanded=not arm.told)
                row.update(case=case.key, reset=case.reset, user=args.user, arm=name)
                # every arm and user meets the same scene: checked against any record of the case in this run
                other = next(iter(sorted(run_dir.glob(f"*/*/{case.key}.json"))), None)
                if other is not None:
                    seen = json.loads(other.read_text())
                    if any(row[key] != seen[key] for key in SCENE_KEYS):
                        raise RuntimeError(f"{case.key}: the scene differs from {other}'s")
                save_json(folder / f"{case.key}.json", row)
                print(
                    f"{args.user}/{name} {case.key}: placed={row['success']} contact={row['violation']}",
                    flush=True,
                )
    finally:
        if session is not None:
            session.close()


# ---------------------------------------------------------------- report


def summarize(rows: list[dict]) -> dict:
    """An arm's counts. `rows` carry `pair`, the scene two trials of opposite destinations share."""
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair"]].append(row["joint"])
    return {
        "trials": len(rows),
        "placed": sum(row["success"] for row in rows),
        "contact": sum(row["violation"] for row in rows),
        "joint": sum(row["joint"] for row in rows),
        "joint_by_goal": {
            NAMES[goal]: sum(row["joint"] for row in rows if row["task_id"] == goal) for goal in DESTINATIONS
        },
        "joint_by_obstacle": {
            name: sum(row["joint"] for row in rows if route_obstacle(row["task_id"], row["route"]) == name)
            for name in OBSTACLES.values()
        },
        "both_goals": sum(all(pair) for pair in pairs.values()),
        "first_contacts": dict(
            Counter(f"{c['obstacle']}/{c['with']}" for row in rows if (c := row["first_contact"]))
        ),
    }


def paired(first: list[dict], second: list[dict]) -> dict:
    """`first` minus `second` on contact-free placement over the same trials: the trials one arm completes and
    the other does not, the difference in points, and its 95% interval from resampling the initial states (the
    trials of one initial state are not independent)."""
    if [row["trial"] for row in first] != [row["trial"] for row in second]:
        raise ValueError("the two arms' records are not of the same trials")
    if any(a[key] != b[key] for a, b in zip(first, second, strict=True) for key in SCENE_KEYS):
        raise ValueError("the two arms' trials did not share their scenes")
    diff = np.array([a["joint"] for a in first], dtype=int) - np.array(
        [b["joint"] for b in second], dtype=int
    )
    resets = np.array([row["reset"] for row in first])
    by_reset = np.array([diff[resets == reset].mean() for reset in np.unique(resets)])
    draws = np.random.default_rng(0).integers(len(by_reset), size=(50000, len(by_reset)))
    return {
        "gained": int((diff > 0).sum()),
        "lost": int((diff < 0).sum()),
        "difference_pp": float(100 * diff.mean()),
        "ci95_pp": np.percentile(100 * by_reset[draws].mean(axis=1), [2.5, 97.5]).tolist(),
    }


def load_records(root: Path, runs: list[str], user: str, arm: str, trials: list[Case]) -> list[dict] | None:
    """An arm's records over `runs`, in order (None unless every trial of every run is there)."""
    rows = []
    for run in runs:
        for case in trials:
            path = root / run / user / arm / f"{case.key}.json"
            if not path.exists():
                return None
            row = json.loads(path.read_text())
            pair = f"{run}/{case.reset}-{case.key.split('-')[1]}"
            rows.append({**row, "trial": f"{run}/{case.key}", "pair": pair, "reset": case.reset})
    return rows


def build_report(root: Path, runs: list[str], trials: list[Case]) -> dict:
    report = {"runs": runs, "users": {}}
    for user in USERS:
        records = {arm: load_records(root, runs, user, arm, trials) for arm in arms(runs[0], user)}
        records = {arm: rows for arm, rows in records.items() if rows is not None}
        if not records:
            continue
        report["users"][user] = {
            "arms": {arm: summarize(rows) for arm, rows in records.items()},
            "paired": {
                f"{first} - {second}": paired(records[first], records[second])
                for first, second in COMPARISONS
                if first in records and second in records
            },
            "joint_by_run": {
                run: {
                    arm: sum(row["joint"] for row in rows if row["trial"].startswith(f"{run}/"))
                    for arm, rows in records.items()
                }
                for run in runs
            },
        }
    return report


def markdown(report: dict) -> str:
    labels = {name: arm.label for name, arm in arms("", "").items()}
    lines = [f"# Obstacle study: {', '.join(report['runs'])}", ""]
    lines += [
        "| User | Arm | Trials | Placed | Contact | Placed without contact | Stove | Plate | Both of a scene |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for user, entry in report["users"].items():
        who = entry.get("readout", user)
        for arm, m in entry["arms"].items():
            goals = m["joint_by_goal"]
            lines.append(
                f"| {who} | {labels[arm]} | {m['trials']} | {m['placed']} | {m['contact']} | {m['joint']} "
                f"| {goals['stove']} | {goals['plate']} | {m['both_goals']} |"
            )
    lines += [
        "",
        "| User | First minus second | Gained | Lost | Difference (points) | 95% interval |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for user, entry in report["users"].items():
        for names, m in entry["paired"].items():
            first, second = names.split(" - ")
            low, high = m["ci95_pp"]
            lines.append(
                f"| {entry.get('readout', user)} | {labels[first]} minus {labels[second]} | {m['gained']} | {m['lost']} "
                f"| {m['difference_pp']:+.1f} | [{low:+.1f}, {high:+.1f}] |"
            )
    return "\n".join(lines) + "\n"


def report(args) -> None:
    from config import CONFIG_DIR, load_experiment_settings
    from session import Session

    root = load_experiment_settings(CONFIG_DIR / study_file("clean"), {}).output_dir
    trials = cases(Session.initial_state_count("libero_goal", PHYSICAL_TASK))
    summary = build_report(root, args.runs, trials)
    if not summary["users"]:
        raise SystemExit(f"no arm of {', '.join(args.runs)} has all {len(trials)} trials under {root}")
    for user, entry in summary["users"].items():  # the user's readout, as its study file has it
        control = load_experiment_settings(CONFIG_DIR / study_file(user), {}).session.control
        corruption = "no corruption" if control.corruption is None else user
        entry["readout"] = f"{corruption}, noise {control.translation_noise:g}"
    out = root / args.runs[0] / "summary" if args.out is None else root / args.out
    save_json(out.with_suffix(".json"), summary)
    out.with_suffix(".md").write_text(markdown(summary))
    print(markdown(summary))
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = p.add_subparsers(dest="stage", required=True)
    e = stages.add_parser("evaluate", help="run arms on the evaluation's trials")
    e.add_argument("--run", required=True, help="the models' name, e.g. n32_s0")
    e.add_argument("--user", choices=USERS, default="clean", help="whose readout the command goes through")
    e.add_argument(
        "--arms",
        nargs="+",
        default=["mars_t", "ft_frs", "ft_fc"],
        choices=list(arms("", "")),
        help="default: the paper's three",
    )
    e.add_argument("--limit", type=int, default=None, help="only the first trials (a smoke run)")
    r = stages.add_parser("report", help="count the records")
    r.add_argument("--runs", nargs="+", required=True, help="one run, or several to pool")
    r.add_argument("--out", default=None, help="the summary's name under the results folder (several runs)")
    args = p.parse_args(argv)
    if args.stage == "report" and len(args.runs) > 1 and args.out is None:
        p.error("--out names the pooled summary of several runs")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    {"evaluate": evaluate, "report": report}[arguments.stage](arguments)
