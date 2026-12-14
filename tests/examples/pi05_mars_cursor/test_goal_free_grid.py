"""The goal-free figures' scripts (examples/pi05/mars/cursor/experiments/): fig2b_grid.sh, the grid's driver, and
fig2c_demo_time.sh, the demonstration-time curve's."""

import os
import re
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[3] / "examples/pi05/mars/cursor/experiments/fig2b_grid.sh"
CURVE = SCRIPT.with_name("fig2c_demo_time.sh")
BUDGETS = (60, 120, 240, 480, 900, 1800)  # seconds of demonstrating: 1 to 30 minutes
USERS = {"U1": "gain025y", "U2": "gain025x", "U3": "rot60", "U4": "curl5_tau02"}
LOOP = {
    "disc": "U1",
    "clutter": "U2",
    "ring_target": "U3",
    "ring_start": "U4",
}  # the user in each task module's loop
ADAPTER_FLAGS = (
    "--goal-free --palette 6 --min-target-sep {apart} --targets 4 4 --reach 0.3 0.55 --seed {seed} "
)
POLICY_FLAGS = (
    "--goal_free --palette 6 --min_target_sep {apart} --targets 4 4 --reach 0.3 0.55 --seed {seed} "
)
CACHES = r"--scene-cache \S+/checkpoints/scene/goal_free/sweep --draw-cache \S+/checkpoints/scene/goal_free/sweep_draws "


def dry_run(seed, tmp_path, script=SCRIPT, **settings):
    """The driver's dry run at a seed: its commands, each one's stage, and each stage's jobs at once."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("SMOKE", "GPUS", "JOBS", "TUNE", "TEST", "KEEP_STORES")
    }
    env |= {"DRY": "1", "GPUS_FILE": str(tmp_path / "gpus"), **settings}  # not a running grid's file
    out = subprocess.run(
        ["bash", str(script), str(seed)], env=env, capture_output=True, text=True, check=True
    ).stdout
    cmds, stage_of, at_once = [], [], []
    for line in out.splitlines():
        if line.startswith("== "):
            at_once.append(int(re.search(r"\((\d+) at once\)", line).group(1)))
        elif line.startswith(("[run] ", "[kept] ", "[clear] ")):
            cmds.append(line + " ")
            stage_of.append(len(at_once) - 1)
    return cmds, stage_of, at_once


def test_seed0_dry_run_lists_the_recipe(tmp_path):
    cmds, stage_of, at_once = dry_run(0, tmp_path)

    def at(pattern):  # the positions of the commands matching pattern
        return [i for i, c in enumerate(cmds) if re.search(pattern, c)]

    user = {u: at(rf"--kind user --name goal_free/user_{n}_n100_s0 ") for u, n in USERS.items()}
    task = {
        k: at(
            rf"--kind task --name goal_free/task_{k}_n300_s0_with_{USERS[u]} .*--user-module "
            rf"goal_free/user_{USERS[u]}_n100_s0 .*--token-source vlm_prefix --token-geometry relative "
            rf"--scene-store \S+/checkpoints/scene/goal_free/{k} "
        )
        for k, u in LOOP.items()
    }
    tune = {
        k: at(
            rf"train_policy\.py --name goal_free/ft_{k}_n300_s0 --init goal_free/base_v2 "
            rf"--copies_from goal_free/task_{k}_n300_s0_with_{USERS[u]} "
        )
        for k, u in LOOP.items()
    }
    refit = {
        (u, k): at(
            rf"--kind user --name goal_free/user_{n}_n100_s0_on_ft_{k}_n300 --model goal_free/ft_{k}_n300_s0 "
        )
        for u, n in USERS.items()
        for k in LOOP
    }
    checks, parts, merge = (
        at(r"check_base\.py goal-given "),
        at(r"run_sweep\.py .*--cells "),
        at(r"run_sweep\.py .*--merge "),
    )
    assert all(len(v) == 1 for v in [*user.values(), *task.values(), *tune.values(), *refit.values()])
    # the modules learn from commands at the grid's noise (0.8 at every read, the user's pick of 12-13)
    modules = [i[0] for i in [*user.values(), *task.values(), *refit.values()]]
    assert all("--sigma-min 0.8 --sigma-max 0.8 --frozen-noise " in cmds[i] for i in modules)
    assert (
        r"--corruption \{curl:\ 5\,\ tau:\ 0.2\} " in cmds[user["U4"][0]]
    )  # U4's curl, the user's pick of 12-13
    assert (len(checks), len(merge)) == (12, 1)
    cells = {c for i in parts for c in re.search(r"--cells ((?:U\dxT\d )+)", cmds[i]).group(1).split()}
    assert cells == {f"U{u}xT{t}" for u in range(1, 5) for t in range(1, 6)}

    trainings = at(r"train_(adapter|policy)\.py ")
    assert len(trainings) == 4 + 4 + 4 + 16
    wide = (
        task["ring_target"] + tune["ring_target"]
    )  # T4's targets stand further apart: its rings need the room
    for i in trainings:
        flags = POLICY_FLAGS if "train_policy.py" in cmds[i] else ADAPTER_FLAGS
        assert flags.format(apart=0.35 if i in wide else 0.25, seed=0) in cmds[i]
    assert [("--min-target-sep 0.35 " in cmds[i]) for i in checks] == [True] * 3 + [False] * 9  # T4's first
    for i in [*user.values(), *refit.values()]:
        assert re.search(r"--policy-scene-store \S+/checkpoints/scene/goal_free/users ", cmds[i[0]])
    # a task's part of the sweep, played wide: its layouts and scenes into the caches before every stage, its
    # tuning and its test runs in shards, then the assembly
    for t in range(1, 6):
        part = [cmds[i] for i in parts if f"U1xT{t} " in cmds[i]]
        stages = [
            re.search(r"--precompute-scene|--stage \w+ (?:--shard \S+)?", c).group().strip() for c in part
        ]
        assert stages == [
            "--precompute-scene",
            "--stage tune --shard I/24",
            "--precompute-scene",
            "--stage test --shard I/12",
            "--precompute-scene",
            "--stage assemble",
        ]
        assert all(re.search(CACHES, c) for c in part)
        assert all(f"--out grid_s0_parts/T{t} " in c for c in part if "--stage" in c)
    assert (
        "--merge grid_s0_parts/T1 grid_s0_parts/T2 " in cmds[merge[0]] and "--out grid_s0 " in cmds[merge[0]]
    )
    # one writer per store: U1 fills the users' store alone first; a task's module fills its store before its
    # fine-tune; the sweep's parts share one scene cache, one part at a time
    first = stage_of[user["U1"][0]]
    assert stage_of.count(first) == 1 and all(first < stage_of[user[u][0]] for u in ("U2", "U3", "U4"))
    assert all(at_once[stage_of[i]] == 1 for i in parts + merge)
    assert all(
        user[u][0] < task[k][0] < tune[k][0] < refit[(v, k)][0] for k, u in LOOP.items() for v in USERS
    )
    assert max(trainings) < min(checks + parts) and max(parts) < merge[0]
    jobs = [c for c in cmds if not c.startswith("[clear] ")]
    # the trainings and the checks draw their layouts over 16 processes (T4's take seconds each on one core)
    assert all("MARS_DRAW_WORKERS=16 " in cmds[i] for i in trainings + checks)
    # a fine-tune holds its store's tokens on its GPU when they fit there (the trainer's call), so the default is
    # one job on GPU 1; a second listed GPU runs a second job beside it. A module gathers them from the disk: T2's
    # 20 GB did not fit beside the encoder (12-13), and T4's, which did, trained only a fifth faster
    assert not any("--scene-on-device " in cmds[i[0]] for i in task.values())
    assert all("--scene_on_device " in cmds[i[0]] for i in tune.values())
    assert all("CUDA_VISIBLE_DEVICES=1 " in c for c in jobs) and at_once[1] == 1
    assert dry_run(0, tmp_path, GPUS="1 0")[2][1] == 2


def test_another_seed_trains_its_own_checkpoints_and_plays_seed_0s_settings(tmp_path):
    cmds, _, _ = dry_run(3, tmp_path)
    trainings = [c for c in cmds if re.search(r"train_(adapter|policy)\.py ", c)]
    assert len(trainings) == 28 and all("--seed 3 " in c and "_s3" in c and "_s0" not in c for c in trainings)
    assert sum("--model goal_free/base_v2 " in c or "--init goal_free/base_v2 " in c for c in trainings) == 12
    sweeps = [c for c in cmds if "run_sweep.py " in c]
    assert all("--module-seed 3 " in c for c in sweeps) and not any("--stage tune " in c for c in sweeps)
    parts, merge = sweeps[:-1], sweeps[-1]
    assert all(re.search(r"--fixed-settings \S+/sweeps/grid_s0/settings\.yaml ", c) for c in parts)
    assert len(parts) == 5 * 4 and sum("--stage test --shard I/12 " in c for c in parts) == 5
    assert (
        "--merge grid_s3_parts/T1 " in merge and "--out grid_s3 " in merge and "--fixed-settings" not in merge
    )


def test_a_tasks_store_is_cleared_once_its_fine_tune_is_trained(tmp_path):
    """Only a task's module (it writes the store) and its fine-tune (it reads it) use the task's scene store, so the
    driver removes it right after the fine-tune (the user, 12-13); the users' and the sweep's stores, which every
    seed reads, stay. KEEP_STORES=1 keeps the task stores too."""
    cmds, _, _ = dry_run(2, tmp_path)
    clears = [i for i, c in enumerate(cmds) if c.startswith("[clear] ")]
    assert len(clears) == 4
    for kind in LOOP:
        (i,) = (
            i for i in clears if re.fullmatch(rf"\[clear\] \S+/checkpoints/scene/goal_free/{kind} ", cmds[i])
        )
        assert f"train_policy.py --name goal_free/ft_{kind}_n300_s2 " in cmds[i - 1]
    kept, _, _ = dry_run(2, tmp_path, KEEP_STORES="1")
    assert not any(c.startswith("[clear] ") for c in kept) and len(kept) == len(cmds) - 4


def test_the_curve_trains_the_grids_recipe_at_every_budget(tmp_path):
    """Fig. 2c's script at seed 0: the grid's user modules; per task its six budgets in turn, the module and then its
    fine-tune, each the grid's training on a time budget (the module's copies drawn per demonstration and its losses
    under bf16, the curve's cuts), on a store
    of the task's own that is removed after its last fine-tune; the grid's refits on every fine-tune; and the sweep of
    configs/grid_demo_time.yaml, the grid's parts for T2 to T5 on the grid's caches."""

    def body(cmds):  # the commands without their [run] / [kept] marks, one space after each
        return [
            (c.split("] ", 1)[1] if c.startswith(("[run] ", "[kept] ")) else c).rstrip() + " " for c in cmds
        ]

    grid = body(dry_run(0, tmp_path)[0])
    cmds, stage_of, at_once = dry_run(0, tmp_path, script=CURVE)
    curve = body(cmds)

    def of(lines, text):  # the one line holding text
        (line,) = (c for c in lines if text in c)
        return line

    for name in USERS.values():
        assert of(grid, f"--name goal_free/user_{name}_n100_s0 ") in curve
    expected = 4
    for kind, user in LOOP.items():
        order = []
        for s in BUDGETS:
            module = of(grid, f"--kind task --name goal_free/task_{kind}_n300_s0_with_{USERS[user]} ")
            module = module.replace("_n300", f"_t{s}").replace("--n-demos 300 ", f"--demo-seconds {s} ")
            module = module.replace(f"/scene/goal_free/{kind} ", f"/scene/goal_free/time_{kind} ")
            tune = of(grid, f"train_policy.py --name goal_free/ft_{kind}_n300_s0 ")
            tune = tune.replace("_n300", f"_t{s}").replace("--n_demos 300 ", f"--demo_seconds {s} ")
            order += [curve.index(module + "--copies-per-demo --bf16 "), curve.index(tune)]
            for name in USERS.values():
                refit = of(grid, f"--name goal_free/user_{name}_n100_s0_on_ft_{kind}_n300 ")
                assert curve.index(refit.replace("_n300", f"_t{s}")) > order[-1]
            expected += 2 + 4
        assert order == sorted(order) and order == list(
            range(order[0], order[0] + 12)
        )  # a task's budgets in turn
        assert re.fullmatch(rf"\[clear\] \S+/checkpoints/scene/goal_free/time_{kind} ", curve[order[-1] + 1])
    assert sum("train_adapter.py " in c or "train_policy.py " in c for c in curve) == expected == 148
    assert sum(c.startswith("[clear] ") for c in curve) == 4 and not any("check_base.py " in c for c in curve)
    for t in (2, 3, 4, 5):  # the grid's part of the sweep for the task, on the curve's config
        part = [c for c in grid if "run_sweep.py " in c and f"U1xT{t} " in c]
        part = [c.replace("--sweep grid ", "--sweep grid_demo_time ") for c in part]
        part = [c.replace("grid_s0_parts/", "demo_time_s0_parts/") for c in part]
        assert len(part) == 6 and [c for c in curve if "run_sweep.py " in c and f"U1xT{t} " in c] == part
    assert not any("U1xT1 " in c for c in curve)
    merge = of(curve, "--merge ")
    assert (
        "--merge demo_time_s0_parts/T2 demo_time_s0_parts/T3 demo_time_s0_parts/T4 demo_time_s0_parts/T5 "
        in merge
    )
    assert "--sweep grid_demo_time " in merge and "--out demo_time_s0 " in merge


def test_the_curves_other_seeds_play_seed_0s_settings(tmp_path):
    cmds, _, _ = dry_run(2, tmp_path, script=CURVE)
    trainings = [c for c in cmds if re.search(r"train_(adapter|policy)\.py ", c)]
    assert len(trainings) == 148 and all(
        "--seed 2 " in c and "_s2" in c and "_s0" not in c for c in trainings
    )
    sweeps = [c for c in cmds if "run_sweep.py " in c]
    assert all("--module-seed 2 " in c for c in sweeps) and not any("--stage tune " in c for c in sweeps)
    assert all(re.search(r"--fixed-settings \S+/sweeps/demo_time_s0/settings\.yaml ", c) for c in sweeps[:-1])
    refused = subprocess.run(["bash", str(CURVE), "3"], env={**os.environ, "DRY": "1"}, capture_output=True)
    assert refused.returncode == 2 and not refused.stdout  # three seeds: 0, 1, 2
