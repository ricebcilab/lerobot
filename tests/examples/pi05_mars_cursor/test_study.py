"""The user study's shipped protocols, each built from a grid cell's tuned arms."""

import pytest
import run_experiment
from cursor_sa import config, session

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


def test_the_study_plays_the_grids_cells():
    """configs/study.yaml: a visit (--task, --user) plays that cell of the grid (configs/grid.yaml), four of its arms
    as the grid builds them (its condition, the user, the task, the noise, the time limit and the checkpoints) at the
    study's settings, the condition hidden and no cues; a visit that names no cell is refused."""
    import json

    import numpy as np
    import run_sweep

    def text(arm):
        return json.dumps(arm, sort_keys=True, default=lambda v: np.asarray(v).tolist())

    grid = run_sweep.load_sweep("grid")
    methods = {"teleop": "teleop", "flow_control": "ft_flow_control", "frs": "ft_frs", "mars": "mars"}
    for t in TASKS:
        for u in USERS:
            protocol = config.load_protocol("study.yaml", task=t, user=u)
            assert (protocol["name"], protocol["study"]) == (
                f"study_{t}_{u}",
                "study",
            )  # results/cursor_study/
            assert protocol["display"] == {"blind": True, "cues": False}
            arms, user, task = run_experiment.protocol_arms(protocol)
            assert (user, task, list(arms)) == (u, t, list(methods))
            settings = protocol["cells"]["settings"][f"{u}x{t}|0.8"]
            for m, g in methods.items():
                arm = run_sweep.method_arm(grid, g, f"{u}x{t}")
                if run_sweep.is_tuned(arm):
                    arm = run_sweep.with_setting(arm, settings[m])
                assert text(arms[m]) == text({**arm, "input_noise": 0.8}), (t, u, m)
    with pytest.raises(ValueError, match="--task and --user"):
        config.load_protocol("study.yaml")


def test_a_visit_names_its_cell_of_the_study(capsys):
    """run_experiment.py --protocol study --task T4 --user U1 plays configs/study.yaml's cell U1xT4 (records under
    study_T4_U1); without both, the visit is refused."""
    args = run_experiment.parse_args(
        ["--protocol", "study", "--task", "T4", "--user", "U1", "--participant", "sim"]
    )
    assert args.protocol == "study.yaml"
    assert config.load_protocol(args.protocol, task=args.task, user=args.user)["name"] == "study_T4_U1"
    with pytest.raises(SystemExit):
        run_experiment.parse_args(["--protocol", "study", "--task", "T4", "--participant", "sim"])
    assert "--task and --user" in capsys.readouterr().err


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
