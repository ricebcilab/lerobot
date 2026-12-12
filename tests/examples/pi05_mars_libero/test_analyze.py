import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("scipy")
NOTEBOOKS = Path(__file__).resolve().parents[3] / "examples/pi05/mars/libero/notebooks"
if str(NOTEBOOKS) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS))
import analyze  # noqa: E402


def write_run(root: Path, name: str, config: dict, records: list[dict], task_of=lambda i: i % 2) -> Path:
    """A run directory with a config, trial records and minimal step arrays.

    A record's `arrays` entry (not written to the JSON) adds or overrides step arrays,
    e.g. `eef_pos` or `object_pos`, for the trajectory metrics.
    """
    run = root / name
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump({"schedule": [0, 1, 0], **config}))
    with open(run / "trials.jsonl", "w") as f:
        for i, r in enumerate(records):
            r = dict(r)
            arrays = r.pop("arrays", {})
            record = {
                "trial": i,
                "task_id": task_of(i),
                "task_description": f"task {task_of(i)}",
                "pair_id": f"task-{task_of(i)}-state-{i}",
                "initial_state_hash": f"state-{task_of(i)}-{i}",
                "steps": 100 + i,
                "duration_s": 5.0,
                "steps_file": f"trial_{i:03d}.npz",
                "mode_expressed": None,
                **r,
            }
            f.write(json.dumps(record) + "\n")
            raw = np.zeros((3, 3), dtype=np.float32)
            raw[1] = [0.5, 0.0, 0.0]
            action = np.zeros((3, 7), dtype=np.float32)
            action[:, 0] = 1.0  # executed motion follows the raw intent
            defaults = {
                "user_translation_raw": raw,
                "user_translation": raw * 0.9,
                "user_gripper": np.array([-1.0, -1.0, 1.0]),
                "user_reads": np.array([1, 0, 1]),
                "action": action,
                "eef_pos": np.zeros((3, 3), dtype=np.float32),
            }
            np.savez(run / f"trial_{i:03d}.npz", **{**defaults, **arrays})
    return run


def path(*points) -> dict:
    """Step arrays for an end-effector that visits `points` while a bowl tracks it and a knob turns."""
    eef = np.asarray(points, dtype=np.float32)
    return {
        "eef_pos": eef,
        "object_names": np.array(["bowl", "stove"]),
        "object_pos": np.stack([eef + [0.0, 0.0, -0.1], np.zeros_like(eef)], axis=1),
        "articulation_names": np.array(["stove_knob"]),
        "articulation_qpos": np.linspace(0.0, 1.0, len(eef), dtype=np.float32)[:, None],
    }


def config(mode="shared_flow_reversal_steering", **kw) -> dict:
    return {
        "mode": mode,
        "tau": 8,
        "n_reversal_steps": None,
        "prompt": "do something",
        "corruption_matrix": None,
        "reversal_adapter": None,
        "reversal_adapter_matrix": None,
        **kw,
    }


ROT = [[0.94, -0.34, 0.0], [0.34, 0.94, 0.0], [0.0, 0.0, 1.0]]
ADAPTED = {"translation": "corruption", "orientation": "identity", "gripper": "identity"}


def outcomes(*flags):
    return [{"success": s} for s in flags]


# ---------------------------------------------------------------- loading and describing


def test_operator_profiles_cannot_be_silently_pooled(tmp_path):
    a = write_run(tmp_path, "immediate", config(operator="policy"), outcomes(True))
    b = write_run(
        tmp_path, "delayed", config(operator="policy", policy_operator={"delay_steps": 4}), outcomes(False)
    )
    with pytest.raises(ValueError, match="operator timing profiles"):
        analyze.load_runs([a, b])
    c = write_run(
        tmp_path,
        "explicit_default",
        config(operator="policy", policy_operator={"update_every_steps": 10, "delay_steps": 0}),
        outcomes(True),
    )
    df, _ = analyze.load_runs([a, c])
    assert df.operator_profile.nunique() == 1


def test_wilson_bounds():
    low, high = analyze.wilson(2, 3)
    assert 0 <= low < 2 / 3 < high <= 1
    assert all(np.isnan(v) for v in analyze.wilson(0, 0))


# ---------------------------------------------------------------- paired tests


# ---------------------------------------------------------------- expressed behaviour


def test_paired_test_rejects_missing_mismatched_and_duplicate_pairs(tmp_path):
    write_run(tmp_path, "a", config(), outcomes(True))
    write_run(
        tmp_path,
        "b",
        config(reversal_adapter=ADAPTED, reversal_adapter_matrix=np.eye(7).tolist()),
        outcomes(False),
    )
    trials, _ = analyze.load_runs(analyze.find_runs(tmp_path))
    with pytest.raises(ValueError, match="Unverified pairing"):
        analyze.paired_test(trials.drop(columns="pair_id"), "method", "FRS", "MARS")
    bad = trials.copy()
    bad.loc[bad["method"] == "MARS", "initial_state_hash"] = "different"
    with pytest.raises(ValueError, match="Unmatched initial_state_hash"):
        analyze.paired_test(bad, "method", "FRS", "MARS")
    with pytest.raises(ValueError, match="Duplicate pairing"):
        analyze.paired_test(analyze.pd.concat([trials, trials]), "method", "FRS", "MARS")


# ---------------------------------------------------------------- step arrays and plots


# ---------------------------------------------------------------- authority per step


# ---------------------------------------------------------------- the report of a study with scene outcomes


def scene_records(joints, placed=None):
    """Trials of four scenes, each run for task 1 then task 8: two scenes per initial state."""
    rows = []
    for i, joint in enumerate(joints):
        scene, task = divmod(i, 2)
        success = joint if placed is None else placed[i]
        rows.append(
            {
                "task_id": (1, 8)[task],
                "pair_id": f"pair-{i}",
                "init_state_id": 10 + scene // 2,
                "layout_seed": scene,
                "assignment": [0, 1],
                "success": success,
                "violation": success and not joint,
                "joint": joint,
                "on_the_way": ("holder", "mill")[task],
                "first_contact": {"obstacle": "mill", "with": "robot"} if success and not joint else None,
                "initial_state_hash": f"state-{scene}",
                "image_hash": f"image-{scene}",
            }
        )
    return rows


def test_the_report_counts_each_arm_and_compares_arms_on_shared_scenes(tmp_path):
    a = write_run(
        tmp_path, "t1_a", config(arm="a"), scene_records([1, 1, 1, 0, 0, 1, 1, 1], placed=[True] * 8)
    )
    b = write_run(tmp_path, "t2_b", config(arm="b"), scene_records([1, 0, 0, 0, 0, 1, 1, 0]))
    report = analyze.build_report([a, b], metric="joint", comparisons=[("a", "b")])
    assert report["arms"]["a"] == {
        "trials": 8,
        "success": 8,
        "violation": 2,
        "joint": 6,
        "by_task": {1: 3, 8: 3},
        "by_obstacle": {"holder": 3, "mill": 3},
        "every_task": 2,  # the scenes in which the trial of every task met the metric
        "first_contacts": {"mill/robot": 2},
    }
    assert (report["arms"]["b"]["joint"], report["arms"]["b"]["every_task"]) == (3, 0)
    # two initial states, whose mean differences are 0.5 and 0.25: the resampled interval spans them
    assert report["paired"]["a - b"] == {
        "gained": 3,
        "lost": 0,
        "difference_pp": 37.5,
        "ci95_pp": [25.0, 50.0],
    }
    text = analyze.report_markdown(report)
    assert "| a | 8 | 8 | 2 | 6 |" in text and "| a minus b | 3 | 0 | +37.5 | [+25.0, +50.0] |" in text

    short = write_run(tmp_path, "t3_c", config(arm="c"), scene_records([1, 1, 1, 0]))
    with pytest.raises(ValueError, match="same trials"):
        analyze.build_report([a, short], comparisons=[("a", "c")])
    other = scene_records([1, 0, 0, 0, 0, 1, 1, 0])
    other[0]["image_hash"] = "another-image"
    moved = write_run(tmp_path, "t4_d", config(arm="d"), other)
    with pytest.raises(ValueError, match="scene"):
        analyze.build_report([a, moved], comparisons=[("a", "d")])


def test_the_report_pairs_an_arm_over_its_draws(tmp_path):
    joints = ([1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0])
    a = [
        write_run(tmp_path, f"t{k}_a_s{k}", config(arm=f"a_s{k}"), scene_records(j))
        for k, j in enumerate(joints)
    ]
    b = write_run(tmp_path, "t9_b", config(arm="b"), scene_records([0] * 8))
    report = analyze.build_report([*a, b], comparisons=[("a", "b")], demo_draws=True)
    assert (report["arms"]["a"]["trials"], report["arms"]["a"]["per_draw"]) == (24, {0: 4, 1: 2, 2: 1})
    assert "per_draw" not in report["arms"]["b"]
    paired = report["paired"]["a - b"]
    assert (paired["gained"], paired["lost"]) == (4, 0)
    assert paired["difference_pp"] == pytest.approx(100 * 7 / 24)
    c = [
        write_run(tmp_path, f"t{5 + k}_c_s{k}", config(arm=f"c_s{k}"), scene_records(j))
        for k, j in enumerate(joints[:2])
    ]
    with pytest.raises(ValueError, match="draws"):
        analyze.build_report([*a, *c], comparisons=[("a", "c")], demo_draws=True)
