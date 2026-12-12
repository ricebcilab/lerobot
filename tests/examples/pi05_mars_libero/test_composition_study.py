"""The composition study (README, "Composition: the user module and the task module together"): its trial lists,
study files, launcher, report, demonstrator and the task trainer's reversal term."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from config import CONFIG_DIR, load_experiment_settings
from experiment import plan_trials
from reproducibility import TrialSpec

EXPERIMENTS = Path(__file__).resolve().parents[3] / "examples/pi05/mars/libero/experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))
import composition_trials  # noqa: E402


def test_the_composition_trial_lists_and_study_files(tmp_path):
    obstacles = json.loads((CONFIG_DIR / "trials/obstacles.json").read_text())
    lists = composition_trials.draw_lists(obstacles, n_states=50, seed=0)
    states = {name: {r["init_state_id"] for r in rows} for name, rows in lists.items()}
    assert {n: (len(states[n]), len(rows)) for n, rows in lists.items()} == {
        "demos": (24, 96),
        "tune": (10, 40),
        "test": (16, 64),
    }
    assert not states["demos"] & states["tune"]
    assert not (states["demos"] | states["tune"]) & states["test"]
    assert lists["test"] == obstacles  # the paper's 16 states and seeds; `avoid` redraws some layouts
    for rows in lists.values():  # per state: both layouts, each run for task 1 then task 8 on the same scene
        for a1, a8, b1, b8 in zip(*[iter(rows)] * 4, strict=True):
            assert [r["task_id"] for r in (a1, a8, b1, b8)] == [1, 8, 1, 8]
            assert {tuple(a1["assignment"]), tuple(b1["assignment"])} == {(0, 1), (1, 0)}
            for one, eight in ((a1, a8), (b1, b8)):
                assert {**one, "task_id": 8} == eight
    pair_ids = [TrialSpec.from_dict(r).metadata()["pair_id"] for rows in lists.values() for r in rows]
    assert len(set(pair_ids)) == 200
    shipped = {n: json.loads((CONFIG_DIR / f"trials/composition_{n}.json").read_text()) for n in lists}
    assert shipped == lists  # the files are the script's seed-0 draw

    settings = load_experiment_settings(CONFIG_DIR / "study_composition_rotation.yaml", {})
    s = settings.session
    assert (settings.prompt, settings.demo_prompt, settings.n_trials) == ("do something", "do something", 40)
    assert (settings.trials.name, settings.held_out.name) == (
        "composition_tune.json",
        "composition_test.json",
    )
    assert (s.scene["fixtures"], s.policy_operator.let_go_cosine, s.control.translation_noise) == (
        "avoid",
        None,
        0.063,
    )
    assert (s.control.n_reversal_steps, s.control.pinned_steps) == (None, None)
    assert s.control.corruption_matrix is not None
    assert s.policy_revision == "7152f13e34c6c115d808aea0e5d08aca74eac14b"

    leak = tmp_path / "leak.json"
    leak.write_text(json.dumps(lists["tune"][:3] + [obstacles[0]]))
    with pytest.raises(ValueError, match="held out"):
        plan_trials(
            load_experiment_settings(CONFIG_DIR / "study_composition.yaml", {}, [f"experiment.trials={leak}"])
        )
    test = load_experiment_settings(
        CONFIG_DIR / "study_composition.yaml", {}, ["experiment.trials=trials/composition_test.json"]
    )
    assert len(plan_trials(test)[1]) == 64  # the held-out list itself runs


def test_gate_one_keeps_a_depth_where_two_users_place_the_bowl_in_60_percent(tmp_path):
    import composition_report

    from .test_analyze import config, scene_records, write_run

    placed = {"rotation": {1: 3, 2: 1, 4: 4}, "lowdof": {1: 3, 2: 2, 4: 1}, "lag": {1: 1, 2: 2, 4: 3}}
    for user, cells in placed.items():
        for depth, k in cells.items():
            run = f"mars_u_d{depth}_p10"
            joints = [True] * k + [False] * (5 - k)
            write_run(
                tmp_path / user / "tune",
                f"20261210_10000{depth}_{run}",
                config(arm=run),
                scene_records(joints),
            )
    write_run(
        tmp_path / "lag" / "tune",
        "20261210_090000_mars_u_d2_p25",
        config(arm="mars_u_d2_p25"),
        scene_records([True, True]),
    )  # stopped after two trials
    counts = {user: composition_report.tuning_counts(tmp_path / user / "tune", trials=5) for user in placed}
    assert "mars_u_d2_p25" not in counts["lag"]
    assert counts["rotation"]["mars_u_d4_p10"] == {"trials": 5, "placed": 4, "touched": 0, "joint": 4}
    gate = composition_report.gate1(counts, trials=5)
    assert (gate["kept_depths"], gate["stop"]) == ([1, 4], False)
    assert composition_report.gate1({u: counts[u] for u in ("lowdof", "lag")}, trials=5)["stop"] is True
    write_run(
        tmp_path / "lag" / "tune",
        "20261210_110000_mars_u_d4_p10",
        config(arm="mars_u_d4_p10"),
        scene_records([True] * 5),
    )  # the same run complete twice
    with pytest.raises(ValueError, match="twice"):
        composition_report.tuning_counts(tmp_path / "lag" / "tune", trials=5)


def _cell(joint, placed=30):
    return {"trials": 40, "placed": placed, "touched": 0, "joint": joint}


def test_the_picks_follow_the_user_studys_rules_on_joint():
    import composition_report

    counts = {
        "fc_tau10": _cell(8),
        "fc_tau30": _cell(8),
        "fc_tau50": _cell(7),
        "frs_p10": _cell(6),
        "frs_p25": _cell(6),
        "ft_fc_tau5": _cell(9),
        "ft_frs_p50": _cell(4),
        "mars_d1_p25_b0.03": _cell(20),
        "mars_d2_p10_b0.03": _cell(20),
        "mars_d1_p50_b0.03": _cell(20),
        "mars_d1_p10_b1": _cell(30),  # another beta
        "mars_d10_p10_b0.03": _cell(35),  # a depth gate 1 dropped
        "mars_u_d4_p10": _cell(12, placed=20),
        "mars_u_d1_p10": _cell(11, placed=35),  # joint decides
        "mars_ref_d2_p50": _cell(3),
        "ft_mars_u_d1_p10": _cell(5),
    }
    assert composition_report.picks(counts, depths=[1, 2, 4], beta="0.03") == {
        "FC_TAU": 30,
        "FRS_PREFIX": 25,
        "FT_FC_TAU": 5,
        "FT_FRS_PREFIX": 50,
        "MARS_DEPTH": 1,
        "MARS_PREFIX": 25,
        "MARS_U_DEPTH": 4,
        "MARS_U_PREFIX": 10,
        "MARS_REF_DEPTH": 2,
        "MARS_REF_PREFIX": 50,
        "FT_MARS_U_DEPTH": 1,
        "FT_MARS_U_PREFIX": 10,
    }


LAUNCHER = EXPERIMENTS / "composition_study.sh"


def _launch(tmp_path, *args, **env):
    folders = {k: str(tmp_path / k.lower()) for k in ("ROOT", "MODULES", "EXPERTS", "USER_STUDY_MODULES")}
    return subprocess.run(
        [str(LAUNCHER), *args],
        env={**os.environ, **folders, **env},
        capture_output=True,
        text=True,
        timeout=120,
    )


def _finished(folder, trials, sets=None):
    folder.mkdir(parents=True)
    (folder / "trials.jsonl").write_text("{}\n" * trials)
    if sets is not None:
        (folder / "launch_sets.txt").write_text(sets)


def test_the_launcher_keeps_a_finished_run_only_at_the_settings_it_would_run(tmp_path):
    tune = tmp_path / "root" / "uncorrupted" / "tune"
    _finished(
        tune / "20261210_100000_frs_d1_p10", 40, "control.n_reversal_steps=1\ncontrol.pinned_steps=10\n"
    )
    _finished(
        tune / "20261210_100000_frs_d2_p10", 40, "control.n_reversal_steps=2\ncontrol.pinned_steps=50\n"
    )
    _finished(tmp_path / "root" / "demos_pilot" / "20261210_100000_demos_pilot", 16)
    lines = _launch(tmp_path, "gate1", "--dry-run").stdout.splitlines()
    kept = [line for line in lines if line.startswith("dry: tune uncorrupted frs_d1_p10 ")]
    assert len(kept) == 1 and "(kept: " in kept[0]
    redone = [line for line in lines if line.startswith("dry: tune uncorrupted frs_d2_p10 ")]
    assert "(sets aside " in redone[0] and "settings differ" in redone[0] and "--name frs_d2_p10" in redone[1]
    # a demonstration run is made again on every launch
    pilot = _launch(tmp_path, "demos-pilot", "--dry-run").stdout
    assert "(sets aside " in pilot and "--name demos_pilot" in pilot


def test_the_cross_report_flags_an_arm_short_of_its_draws(tmp_path):
    import composition_report

    from .test_analyze import config, scene_records, write_run

    for name in ("mars_s0", "mars_s1", "mars_t_s0", "mars_t_s1", "mars_t_s2", "fc"):
        write_run(tmp_path, f"20261210_100000_{name}", config(arm=name), scene_records([1, 0, 1, 0]))
    report, problems = composition_report.user_report(tmp_path, trials=4)
    assert report is not None and report["arms"]["mars"]["per_draw"] == {0: 2, 1: 2}
    assert any(
        "mars holds draws [0, 1]" in p for p in problems
    )  # a draw failed: reported, not pooled silently
    assert any("draws" in p for p in problems if "mars - mars_t" in p)  # paired over different draws: refused
