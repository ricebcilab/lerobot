"""The compositional adapter's grid: ring obstacles, the goal-free grid's design, and one tiny users x tasks sweep end
to end. The trainers are in test_training.py."""

import json

import numpy as np
import pytest
import torch

from cursor_sa import session
from lerobot.envs.cursor import obstacle_count, obstacle_spec, place_obstacles
from lerobot.policies.steering import LearnedTaskModule, LearnedUserModule
from run_sweep import load_sweep, main as sweep_main, method_arm

STUDY = dict(min_reach=0.35, max_reach=0.5)
DISC = {"kind": "disc", "radius": 0.08, "along": 0.5, "offset": [0.012, 0.024]}
RING_GOAL = {"kind": "ring", "around": "goal", "gap_away_from_start": [150, 165]}
RING_START = {"kind": "ring", "around": "start", "gap_away_from_goal": [150, 165]}


def _lateral(points, start, goal):
    """Signed distance of points across the reach (+ left)."""
    u = (goal - start) / np.linalg.norm(goal - start)
    return (points - start) @ np.array([-u[1], u[0]])


def test_ring_specs_place_an_arc_open_away_from_the_reach():
    ring = obstacle_spec(RING_GOAL)
    assert ring == {"kind": "ring", "around": "goal", "ring_radius": 0.14, "radius": 0.02, "gap": 0.16,
                    "gap_away_from_start": [150.0, 165.0], "side": "random", "decoy": False}
    assert obstacle_spec(RING_START)["gap_away_from_goal"] == [150.0, 165.0]   # a ring round the start: away from the goal
    assert obstacle_spec(DISC)["offset"] == [0.012, 0.024] and obstacle_spec({"kind": "disc", "radius": 0.04, "along": 0.5})["offset"] == 0.0
    for bad in ({"kind": "ring"}, {"kind": "ring", "around": "target"}, {"kind": "ring", "around": "goal", "gap": 0.3},
                {"kind": "ring", "around": "goal", "gap_away_from_start": 190}, {"kind": "ring", "around": "start", "gap_away_from_start": 160},
                {"kind": "disc", "radius": 0.04, "along": 0.5, "offset": [0.03, 0.01]},
                {"kind": "disc", "radius": 0.04, "along": 0.5, "pass": "left"}):
        with pytest.raises(ValueError, match="task.obstacle"):
            obstacle_spec(bad)
    start, goal = np.array([0.3, 0.5]), np.array([0.7, 0.5])
    behind = [obstacle_spec({"kind": "ring", "around": around}) for around in ("goal", "start")]   # the default: 180 degrees
    for spec, center, away in ((behind[0], goal, np.array([1.0, 0.0])), (behind[1], start, np.array([-1.0, 0.0]))):
        discs, mask, _ = place_obstacles(None, start, goal, spec)   # directly away: symmetric, no random number drawn
        assert mask.all() and len(discs) == obstacle_count(spec)
        assert np.allclose(np.linalg.norm(discs[:, :2] - center, axis=1), 0.14) and np.allclose(discs[:, 2], 0.02)
        assert (np.linalg.norm(np.diff(discs[:, :2], axis=0), axis=1) <= 0.04 + 1e-12).all()   # neighbors touch or overlap
        assert np.isclose(np.linalg.norm(discs[0, :2] - discs[-1, :2]) - 0.04, 0.16)             # the opening is the gap
        mouth = (discs[0, :2] + discs[-1, :2]) / 2
        assert np.allclose((mouth - center) / np.linalg.norm(mouth - center), away)              # facing away from the reach
    # the gap turned 150-165 degrees away from the start, to either side
    turns = []
    for seed in range(200):
        discs, _, sign = place_obstacles(np.random.default_rng(seed), start, goal, ring)
        mouth = (discs[0, :2] + discs[-1, :2]) / 2 - goal
        turns.append(np.degrees(np.arctan2(mouth[1], mouth[0])))   # from +x, the direction directly away from the start
        assert np.sign(turns[-1]) == sign
    from_start = 180 - np.abs(turns)   # the start lies along -x of the goal
    assert 150 - 1e-9 <= from_start.min() and from_start.max() <= 165 + 1e-9 and 0.35 < np.mean(np.array(turns) > 0) < 0.65


GRID = """name: tiny_grid
agent: expert
arm: condition_grid.yaml
methods:
  teleop: {mode: teleop}
  mars_user: {mode: frs, reversal_adapter: {user: cell}}
  mars: {mode: frs, reversal_adapter: {user: cell, task: cell}}
  per_task: {mode: frs, model: {T0: flow_goaldrop, T1: flow_goaldrop}, reversal_adapter: {user: {T0: cell, T1: {U1: user_b, U2: user_a}}}}
grid:
  users:
    U1: {corruption: {scale: [1.0, 0.25]}, adapter: user_a}
    U2: {corruption: {curl: 20, tau: 0.1}, adapter: user_b}
  tasks:
    T0: {obstacle: null, adapter: null, time_limit_s: 5.0}
    T1: {obstacle: {kind: disc, radius: 0.04, along: 0.5, offset: 0.0}, adapter: task_a}
  noises: [0.75]
  train: [[U1, T1]]
trials: {tune: 3, test: 3}
focus: mars
against: [teleop]
seed: 7
"""


# the run: one user, two tasks (resolution is pinned on GRID above), the shortest trials the checks allow
RUN_GRID = (GRID.replace("  per_task: {mode: frs, model: {T0: flow_goaldrop, T1: flow_goaldrop}, reversal_adapter: {user: {T0: cell, T1: {U1: user_b, U2: user_a}}}}\n", "")
            .replace("    U2: {corruption: {curl: 20, tau: 0.1}, adapter: user_b}\n", "")
            .replace("adapter: task_a}", "adapter: task_a, time_limit_s: 1.0}").replace("time_limit_s: 5.0", "time_limit_s: 1.0").replace("trials: {tune: 3, test: 3}", "trials: {tune: 1, test: 3}"))


def test_tiny_grid_sweep_end_to_end(tmp_path, monkeypatch):
    for name, module, kind in (("user_a", LearnedUserModule(16, n_dims=2), "user"), ("task_a", LearnedTaskModule(), "task")):
        (tmp_path / name).mkdir()
        torch.save(dict(kind=kind, config=module.config, state_dict=module.state_dict(), args={}, obstacle=None),
                   tmp_path / name / "adapter.pt")
    monkeypatch.setattr(session, "adapter_path", lambda name: tmp_path / name / "adapter.pt")
    assert "per_task" not in RUN_GRID and "U2" not in RUN_GRID and "time_limit_s: 1.0" in RUN_GRID and "tune: 1," in RUN_GRID
    (tmp_path / "grid.yaml").write_text(RUN_GRID + "tune: {frs: {n_reverse_steps: [5, 10]}}\n")
    argv = ["--sweep", str(tmp_path / "grid.yaml"), "--results", str(tmp_path), "--cpu", "--out", "grid"]
    sweep_main(argv)
    out = tmp_path / "cursor_sim" / "sweeps" / "grid"
    result = json.loads((out / "test.json").read_text())
    assert set(result["test"]) == {"U1xT0|0.75", "U1xT1|0.75"}
    cell = result["test"]["U1xT1|0.75"]
    assert cell["user"] == "U1" and cell["task"] == "T1" and cell["train_cell"] is True
    assert result["test"]["U1xT0|0.75"]["train_cell"] is False
    assert set(cell["metrics"]) == {"teleop", "mars_user", "mars"}
    assert set(cell["lead"]) == {"teleop", "mars_user"} and cell["best_other"] == "teleop"  # leads over all, best over `against`
    # every test trial is kept: its outcome per method and the side its route passes the obstacle on
    trials = {k: c["trials"] for k, c in result["test"].items()}
    assert len(trials["U1xT1|0.75"]["side"]) == 3
    assert set(trials["U1xT1|0.75"]["side"]) <= {"left", "right"} and set(trials["U1xT0|0.75"]["side"]) == {"straight"}
    assert trials["U1xT1|0.75"]["outcome"]["teleop"][0] in ("hit", "wrong_target", "collision", "timeout")
    by_side = cell["by_side"]
    assert sum(b["n"] for b in by_side.values()) == 3 and "by_side" not in result["test"]["U1xT0|0.75"]
    for side, b in by_side.items():
        hits = sum(o == "hit" for o, d in zip(trials["U1xT1|0.75"]["outcome"]["mars"], trials["U1xT1|0.75"]["side"]) if d == side)
        assert b["metrics"]["mars"]["hits"] == hits
    ranking = (out / "ranking.csv").read_text().splitlines()
    assert ranking[0].startswith("cell,level,noise,user,task,train_cell,") and "mars_collision" in ranking[0]
    assert (out / "figs" / "grid.png").exists() and (out / "grid_summary.md").exists()
    assert (out / "figs" / "summary.png").exists() and not (out / "figs" / "showcase.png").exists()  # every cell, not one
    assert "tiny_grid: test trials" in (out / "log.txt").read_text()  # the sweep's own log, in its folder
    summary = (out / "grid_summary.md").read_text()
    assert "held-out" in summary and "U1" in summary and "T1" in summary
    sweep_main(argv + ["--resume"])  # nothing left to run; the outputs are rewritten from the saved cells
    assert len(json.loads((out / "test.json").read_text())["test"]) == 2
    # run in two parts and merged, every cell comes out exactly as in the one run: its seeds are its own. A part loads
    # only its own cells' checkpoints (part_a runs while T1's task module is away)
    (tmp_path / "task_a").rename(tmp_path / "task_a_away")
    sweep_main(argv[:-2] + ["--out", "part_a", "--cells", "U1xT0"])
    (tmp_path / "task_a_away").rename(tmp_path / "task_a")
    sweep_main(argv[:-2] + ["--out", "part_b", "--cells", "U1xT1"])
    sweep_main(argv[:-2] + ["--out", "merged", "--merge", "part_a", "part_b"])
    merged = tmp_path / "cursor_sim" / "sweeps" / "merged"
    assert json.loads((merged / "test.json").read_text())["test"] == result["test"]
    assert (merged / "figs" / "grid.png").exists() and (merged / "ranking.csv").read_text() == (out / "ranking.csv").read_text()
    log = (merged / "log.txt").read_text()
    assert log.startswith("=== part_a") and "=== part_b" in log and log.index("=== part_b") < log.index("merging 2 parts")
    with pytest.raises(ValueError, match="not levels"):
        sweep_main(argv[:-2] + ["--out", "bad", "--cells", "U9xT0"])
    # split by setting: tuned in two shards and tested in two (separate processes in a real run), then assembled, every
    # file comes out as the one run wrote it; a stage does not start on missing shards

    def shard(stage, *more):
        sweep_main(argv[:-2] + ["--out", "sharded", "--stage", stage, *more])

    shard("tune", "--shard", "0/2")
    with pytest.raises(ValueError, match="missing"):
        shard("test", "--shard", "0/2")
    shard("tune", "--shard", "1/2")
    shard("test", "--shard", "0/2")
    shard("test", "--shard", "1/2")
    shard("assemble")
    sharded = tmp_path / "cursor_sim" / "sweeps" / "sharded"
    for name in ("tuning.json", "test.json", "settings.yaml", "ranking.csv", "grid_summary.md"):
        assert (sharded / name).read_text() == (out / name).read_text(), name


def test_the_grid_matches_the_design():
    """configs/grid.yaml (the goal-free redo, design 6 and 7): the baselines with their papers' one knob tuned, MARS over
    its depth x the pinned prefix, on the goal-free arm, the five goal-free tasks at the user's time limits, every
    checkpoint a goal-free one."""
    import yaml
    from cursor_sa import config
    from run_sweep import settings_for

    sweep = load_sweep("grid")
    tasks = yaml.safe_load((config.CONFIG_DIR / "goal_free_tasks.yaml").read_text())
    arms = {(m, c): method_arm(sweep, m, c) for m in sweep["methods"] for c in sweep["grid"]["levels"]}
    limits = {c.split("x")[1]: a["time_limit_s"] for (_, c), a in arms.items()}
    assert limits == {"T1": 4.0, "T2": 4.0, "T3": 4.0, "T4": 6.0, "T5": 6.0}
    assert arms[("teleop", "U4xT1")]["corruption_curl"] == {"curl": 5.0, "tau": 0.2}  # the user's pick of 12-13
    assert sweep["grid"]["noises"] == [0.8] and arms[("teleop", "U1xT1")]["input_noise"] == 0.8  # likewise
    apart = {c.split("x")[1]: a["min_target_sep"] for (_, c), a in arms.items()}
    assert apart == {"T1": 0.25, "T2": 0.25, "T3": 0.25, "T4": 0.35, "T5": 0.25}  # a task's own: T4's rings need room
    assert all(a["goal_free"] and a["palette"] == 6 for a in arms.values())
    assert all(a["obstacle"] == obstacle_spec(tasks[c.split("x")[1]], goal_free=True) for (_, c), a in arms.items())
    assert list(sweep["methods"]) == ["teleop", "ft_flow_control", "ft_frs", "mars_task", "mars", "ft_mars_user"]
    assert settings_for(sweep, "flow_control", "ft_flow_control") == [{"tau": t} for t in range(2, 17, 2)]
    assert settings_for(sweep, "frs", "ft_frs") == [{"pinned_steps": p} for p in (2, 4, 8, 16)]
    assert arms[("ft_frs", "U1xT1")]["n_reverse_steps"] is None and arms[("ft_flow_control", "U1xT1")]["lambda"] == 1
    assert all(len(settings_for(sweep, "frs", m)) == 10 * 4 for m in ("mars_task", "mars", "ft_mars_user"))
    assert sorted(c for c, cell in sweep["grid"]["cells"].items() if cell["train"]) == [
        "U1xT1", "U1xT2", "U2xT1", "U2xT3", "U3xT1", "U3xT4", "U4xT1", "U4xT5"]
    assert (sweep["trials"], sweep["seed"], sweep["against"]) == ({"tune": 200, "test": 500}, 800,
                                                                  ["teleop", "ft_flow_control", "ft_frs"])
    names = {a["model"] for a in arms.values()} | {n for a in arms.values() for n in config.adapter_names(a)}
    assert all(n.startswith("goal_free/") for n in names) and "goal_free/base_v2" in names
    assert len(names) == 1 + 4 + 4 + 4 + 16  # the base, the fine-tunes, user modules, task modules and refits


def test_goal_free_demo_time_curve_is_the_grids_obstacle_cells_per_budget():
    """configs/grid_demo_time.yaml (Fig. 2c, design 6; the full scope, the user's word of 12-13): the
    goal-free grid's 16 obstacle cells on the grid's trials, and per budget (1 to 30 minutes of demonstrating) the
    grid's arms on that budget's checkpoints, a `_t<seconds>` where the grid's names say `_n300`."""
    import json

    from cursor_sa import config

    sweep, grid = load_sweep("grid_demo_time"), load_sweep("grid")
    budgets = [60, 120, 240, 480, 900, 1800]
    arms = ("mars", "ft_flow_control", "ft_frs", "ft_mars_user")
    assert list(sweep["methods"]) == ["teleop"] + [f"{m}_t{s}" for s in budgets for m in arms]
    cells = sweep["grid"]["levels"]
    assert cells == [c for c in grid["grid"]["levels"] if not c.endswith("T1")] and len(cells) == 16
    assert (sweep["trials"], sweep["seed"], sweep["tune"]) == (grid["trials"], grid["seed"], grid["tune"])


    def text(arm):
        return json.dumps(arm, sort_keys=True, default=lambda v: np.asarray(v).tolist())

    assert all(text(method_arm(sweep, "teleop", c)) == text(method_arm(grid, "teleop", c)) for c in cells)
    for s in budgets:
        for m in arms:
            assert sweep["methods"][f"{m}_t{s}"].get("tune") == grid["methods"][m].get("tune")
            for c in cells:
                at_budget = text(method_arm(grid, m, c)).replace("_n300", f"_t{s}")
                assert text(method_arm(sweep, f"{m}_t{s}", c)) == at_budget, (m, s, c)
    seeded = load_sweep("grid_demo_time", module_seed=2)  # seeds 1-2: every checkpoint of that seed
    names = {
        n
        for m in seeded["methods"]
        for c in cells
        for a in [method_arm(seeded, m, c)]
        for n in (a["model"], *config.adapter_names(a))
    }
    assert len(names) == 1 + 4 + 6 * (4 + 4 + 16) and all("_s2" in n for n in names - {"goal_free/base_v2"})
