"""The user study's shipped protocols, each built from a grid cell's tuned arms."""

import pytest
import run_experiment
import yaml
from cursor_sa import config, session
from cursor_sa.steering import to_action

DISC = {"kind": "disc", "radius": 0.08, "along": 0.5}
CELLS = """
arm: condition_grid.yaml
methods:
  teleop: {mode: teleop}
  flow_control: {mode: flow_control, model: flow_other}
  mars:
    mode: frs
    tune: {n_reverse_steps: [2, 10], pinned_steps: [4, 16]}
    reversal_adapter: {user: cell, task: task_x}
tune:
  flow_control: {tau: [4, 8]}
grid:
  users:
    U3: {corruption: {rotation_deg: 60}, adapter: user_c}
  tasks:
    T2: {obstacle: {kind: disc, radius: 0.08, along: 0.5}, adapter: null}
  noises: [0.5]
seed: 7
"""
TUNED = {"teleop": None, "flow_control": {"tau": 8}, "mars": {"n_reverse_steps": 2, "pinned_steps": 4}}
PROTOCOL = {
    "name": "tiny",
    "blocks": {"trials": 2, "practice": 1, "order": "latin_square"},
    "trial": {"ready_s": 0.0, "feedback_s": 0.0},
    "expert": {"lag": 0, "slow_radius": 0.15},
}
USERS = ("U1", "U2", "U3", "U4")
TASKS = ("T1", "T2", "T3", "T4", "T5")
CALIBRATED = """
name: tiny
cells:
  arm: condition_study.yaml
  methods:
    teleop: {mode: teleop}
    mars: {mode: frs, reversal_adapter: {user: cell}, tune: {n_reverse_steps: [2], pinned_steps: [4]}}
  grid:
    users:
      U3: {corruption: {rotation_deg: 60}, adapter: shared_module}
    tasks:
      T1: {obstacle: null, adapter: null, time_limit_s: 5.0}
    noises: [0.5]
  settings:
    U3xT1|0.5:
      mars: {n_reverse_steps: 2, pinned_steps: 4}
blocks: {trials: 2, practice: 1}
trial: {ready_s: 0.0, feedback_s: 0.0}
calibration: {reaches: 6, practice: 1, steps: 3}
"""


def test_shipped_study_protocols_resolve():
    """study_T<t>_U<k>.yaml, each grid user on each task: the arms at their tuned settings under the grid's condition,
    noise 1.0, the condition hidden and no cues; on the obstacle tasks flow control and FRS play the task's fine-tuned
    policy and MARS adds its task module. A task's four protocols differ only in their user and its settings, and a
    user is the same readout and module on every task."""
    import run_sweep

    ic_gain = None
    files = {}
    for t in TASKS:
        for u in USERS:
            name = f"study_{t}_{u}"
            protocol = config.load_protocol(f"{name}.yaml")
            assert (protocol["name"], protocol["study"]) == (name, "study")  # results/cursor_study/
            assert protocol["display"] == {"blind": True, "cues": False}
            sweep = run_sweep.load_sweep(name)  # run_sweep.py --sweep <protocol>
            assert (sweep["grid"]["users"], sweep["grid"]["tasks"]) == ([u], [t])
            arms, user, task = run_experiment.protocol_arms(protocol)
            assert (user, task, list(arms)) == (u, t, ["teleop", "flow_control", "frs", "mars"])
            assert {arm["input_noise"] for arm in arms.values()} == {1.0}
            assert (
                arms["flow_control"]["lambda"] == 1 and arms["frs"]["n_reverse_steps"] is None
            )  # as their papers define them
            assert (arms["mars"]["learned_adapter"]["task"] is None) == (t == "T1")
            assert (arms["frs"]["model"] == "flow_goaldrop") == (t == "T1") and arms["mars"][
                "model"
            ] == "flow_goaldrop"
            if (
                ic_gain is None
            ):  # a full push, in action units, at the speed the recorded protocols were tuned at
                policy = session.load_checkpoints({"a": arms["teleop"]}, "cpu")[0]["flow_goaldrop"]
                ic_gain = float(
                    to_action(1.0, policy, max_speed=1.2)
                )  # retuned on the goal-free base in part 2
            assert arms["flow_control"]["ic_gain"] == pytest.approx(ic_gain, abs=1e-4)
            files[t, u] = yaml.safe_load((config.CONFIG_DIR / f"{name}.yaml").read_text())

    def shared(p):  # all of a protocol but its name, its user and that user's settings
        cells = {k: v for k, v in p["cells"].items() if k != "settings"}
        return {**p, "name": None, "cells": {**cells, "grid": {**cells["grid"], "users": None}}}

    for t in TASKS:
        assert all(shared(files[t, u]) == shared(files[t, USERS[0]]) for u in USERS), t
    for u in USERS:
        assert all(
            files[t, u]["cells"]["grid"]["users"] == files[TASKS[0], u]["cells"]["grid"]["users"]
            for t in TASKS
        ), u


VISIT = """
name: tiny
cells:
  arm: condition_grid.yaml
  methods:
    teleop: {mode: teleop}
  grid:
    users:
      U3: {corruption: {rotation_deg: 60}, adapter: null}
    tasks:
      T1: {obstacle: null, adapter: null, time_limit_s: 5.0}
    noises: [0.5]
  settings: {}
blocks: {trials: 2, practice: 1}
trial: {ready_s: 0.0, feedback_s: 0.0}
"""


def test_a_visits_scene_arrays_leave_the_cache_once_it_is_played(tmp_path, monkeypatch):
    """A visit's scene arrays (made by --prepare or at its start) are removed from the cache when every trial is
    played (the user, 12-13); a visit stopped midway keeps them for --resume, and other visits' arrays stay."""
    (tmp_path / "tiny.yaml").write_text(VISIT)
    cache = tmp_path / "scene"
    cache.mkdir()
    names = [
        f"sim_s{k}_T1_{split}_cnn_64_0123456789ab.npy" for k in (1, 2) for split in ("trials", "practice")
    ]
    for name in names:
        (cache / name).write_bytes(b"")
    visit = ["--protocol", str(tmp_path / "tiny.yaml"), "--participant", "sim", "--cpu"]
    visit += ["--results", str(tmp_path), "--scene-cache", str(cache)]

    def stopped(*args, **kwargs):
        raise session.Aborted([])

    with monkeypatch.context() as m:
        m.setattr(session, "run_trials", stopped)
        run_experiment.main(visit)
    assert sorted(p.name for p in cache.iterdir()) == sorted(names)
    run_experiment.main([*visit, "--resume"])
    assert sorted(p.name for p in cache.iterdir()) == sorted(names[2:])
