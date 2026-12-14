"""The goal-free redo's first check (docs/superpowers/specs/2026-12-08-cursor-goal-free-redo-design.md, 4.4 and 5): a
base policy alone with the goal shown, and the expert's completion times that the new time limits are proposed from.
The goal-hidden half of the check is a sweep (configs/check_base.yaml: FRS with the expert through each user).

    python tools/check_base.py goal-given --policy flow_goaldrop --out ../results/cursor_goal_free/check_base/reference
    python tools/check_base.py goal-given --policy goal_free/base_v2 --obstacle '{kind: disc, radius: 0.05, along: 0.5}' \
        --task-module goal_free/task_disc_n300_s0_with_gain025y --time-limit 4.0 --out ../results/cursor_goal_free/grid/checks/T2
    python tools/check_base.py times --tasks configs/goal_free_tasks.yaml --out ../results/cursor_goal_free/check_base/new

goal-given: --trials layouts of --arm (seed --seed), the policy alone with the goal shown (the expert_chunk agent, its
readout off, as train_policy.goal_given_scorer scores a fine-tune), the scene's tokens attached when the policy reads
it (a post-fusion base's prefix tokens behind the prompt naming each goal's colour). --obstacle and --time-limit set
the task (the arm's when absent); --task-module shapes the policy's chunks with that task module (the arm's reversal
adapter, as a sweep binds one; the old grid check's oracle_task). Writes <out>/goal_given_<policy>[_<module>].json
{policy, task_module, obstacle, arm, time_limit_s, hits, trials, seed}.

times: for every task of --tasks (name -> obstacle spec, null for none), --trials layouts of --arm with that obstacle:
the expert alone (teleop, readout off, a 60 s limit), its hit share and its hits' completion times (s, the hold
included) at the 50th, 95th and 99th percentiles; the demonstrator's demonstrations of the same layouts (what the
policies imitate, slower than the expert's full pushes), the share it completes and their durations' percentiles; and
the proposed limit, 1.5 x the larger 99th percentile, rounded up to 0.5 s. Writes <out>/times.json.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # cursor_sa and run_sweep sit one folder up

from cursor_sa import config  # noqa: E402
from cursor_sa.agents import make_agent  # noqa: E402
from cursor_sa.demos import draw_layouts, make_demos  # noqa: E402
from cursor_sa.paths import adapter_path, policy_path  # noqa: E402
from cursor_sa.policy import FlowPolicy, load_policy  # noqa: E402
from cursor_sa.session import arm_task, readout_for, run_trials  # noqa: E402
from run_sweep import attach_scene, scene_sources  # noqa: E402

from lerobot.policies.cursor_flow.modeling_cursor_flow import layout_prompts  # noqa: E402
from lerobot.policies.steering import AdapterModules, SceneEncoder  # noqa: E402
from lerobot.policies.steering.processor_steering import SCENE_VLM_PATH  # noqa: E402

TIMES_LIMIT_S = 60.0  # the expert's runs in `times` are not cut short
LIMIT_FACTOR, LIMIT_STEP = 1.5, 0.5  # proposed limit: this many times the 99th percentile, rounded up to this step


def goal_given_hits(name, arm_path, trials, seed, device, cache, vlm=SCENE_VLM_PATH, obstacle=None, task_module=None,
                    time_limit=None, min_target_sep=None):
    """The share of `trials` layouts of the arm (with `obstacle`, a `time_limit` in s and the targets `min_target_sep`
    apart when given) that the policy `name` hits with the goal shown: alone, or with the task module `task_module`
    shaping its chunks."""
    overrides = {"mode": "teleop"}
    if min_target_sep is not None:
        overrides["min_target_sep"] = min_target_sep
    if obstacle is not None:
        overrides["obstacle"] = obstacle
    if time_limit is not None:
        overrides["time_limit_s"] = time_limit
    if task_module is not None:
        overrides["reversal_adapter"] = {"task": task_module}
    arm = config.load_arm(arm_path, overrides)
    layouts = draw_layouts(np.random.default_rng(seed), trials, tuple(arm["targets"]), arm_task(arm))
    policy = load_policy(policy_path(name), device)
    adapters = {} if task_module is None else {task_module: AdapterModules.load(adapter_path(task_module), device)}
    sources = scene_sources(adapters, {name: policy})
    if sources:
        encoder = []

        def factory():
            if not encoder:
                encoder.append(SceneEncoder(vlm, device))
            return encoder[0]

        said = None  # a post-fusion base reads the goal's colour through its scene
        if "vlm_prefix" in sources and policy.config.prompts:
            said = layout_prompts(policy.config.prompts, layouts.colors, layouts.goal)
        attach_scene(layouts, sources, cache, "goal_given", factory, vlm, said)
    with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
        torch.manual_seed(seed + 1)
        readout = readout_for(arm, np.random.default_rng(seed + 1), off=True)
        records = run_trials(arm, layouts, make_agent("expert_chunk"), readout, policy, adapters, device)
    return float(np.mean([r["outcome"] == "hit" for r in records])), arm


def completion_times(arm_path, tasks, trials, seed, device):
    """Per task: the expert's hit share and completion-time percentiles alone, the demonstrator's success share and
    duration percentiles on the same layouts, and the proposed time limit (covering the slower of the two)."""
    out = {}
    for name, spec in tasks.items():
        arm = config.load_arm(arm_path, {"mode": "teleop", "obstacle": spec, "time_limit_s": TIMES_LIMIT_S})
        task = arm_task(arm)
        layouts = draw_layouts(np.random.default_rng(seed), trials, tuple(arm["targets"]), task)
        readout = readout_for(arm, np.random.default_rng(seed + 1), off=True)
        records = run_trials(arm, layouts, make_agent("expert"), readout, FlowPolicy(), {}, device)
        hits = [r["duration_s"] for r in records if r["outcome"] == "hit"]
        p50, p95, p99 = (float(v) for v in np.percentile(hits, [50, 95, 99]))
        _, lengths = make_demos(np.random.default_rng(seed + 2), layouts, task, allow_failed=True)
        demos = np.asarray(lengths)[np.asarray(lengths) > 0] * task.dt
        d50, d95, d99 = (float(v) for v in np.percentile(demos, [50, 95, 99]))
        limit = math.ceil(LIMIT_FACTOR * max(p99, d99) / LIMIT_STEP) * LIMIT_STEP
        out[name] = dict(hit_share=len(hits) / len(records), p50_s=p50, p95_s=p95, p99_s=p99,
                         demo_success=len(demos) / len(records), demo_p50_s=d50, demo_p95_s=d95, demo_p99_s=d99,
                         proposed_limit_s=limit)
        print(f"{name}: expert hits {len(hits)}/{len(records)}, p50 {p50:.2f} s, p99 {p99:.2f} s; demonstrations "
              f"{len(demos)}/{len(records)}, p50 {d50:.2f} s, p99 {d99:.2f} s -> {limit} s", flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    given = sub.add_parser("goal-given", help="a policy alone with the goal shown")
    given.add_argument("--policy", required=True, help="the policy, under checkpoints/policies/")
    given.add_argument("--obstacle", type=yaml.safe_load, help="the task's obstacle spec (default: the arm's)")
    given.add_argument("--task-module", help="a task module (under checkpoints/adapters/) shaping the policy's chunks")
    given.add_argument("--time-limit", type=float, help="the trials' time limit in s (default: the arm's)")
    given.add_argument("--min-target-sep", type=float, help="the targets at least this far apart (default: the arm's)")
    times = sub.add_parser("times", help="the expert's completion times and the proposed limits")
    times.add_argument("--tasks", required=True, help="YAML: task name -> obstacle spec (null: none)")
    for part, seed in ((given, 820), (times, 821)):
        part.add_argument("--arm", default="condition_goal_free.yaml", help="the controller and layout geometry")
        part.add_argument("--trials", type=int, default=500)
        part.add_argument("--seed", type=int, default=seed)
        part.add_argument("--out", required=True, help="folder the JSON is written to")
        part.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    given.add_argument("--vlm", default=SCENE_VLM_PATH, help="the pi0.5 checkpoint whose image tokens a policy reads")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "goal-given":
        hits, arm = goal_given_hits(args.policy, args.arm, args.trials, args.seed, args.device, out / "scene", args.vlm,
                                    args.obstacle, args.task_module, args.time_limit, args.min_target_sep)
        row = dict(policy=args.policy, task_module=args.task_module, obstacle=arm["obstacle"], arm=args.arm,
                   time_limit_s=arm["time_limit_s"], min_target_sep=arm["min_target_sep"], hits=hits,
                   trials=args.trials, seed=args.seed)
        name = args.policy + ("" if args.task_module is None else f"_{args.task_module}")
        (out / f"goal_given_{name.replace('/', '_')}.json").write_text(json.dumps(row, indent=1))
        with_module = "alone" if args.task_module is None else f"with {args.task_module}"
        print(f"{args.policy} {with_module}: {hits:.1%} hits with the goal shown ({args.trials} layouts, seed {args.seed})")
    else:
        tasks = yaml.safe_load(Path(args.tasks).read_text())
        rows = completion_times(args.arm, tasks, args.trials, args.seed, args.device)
        (out / "times.json").write_text(json.dumps(dict(arm=args.arm, trials=args.trials, seed=args.seed, tasks=rows),
                                                   indent=1))


if __name__ == "__main__":
    main()
