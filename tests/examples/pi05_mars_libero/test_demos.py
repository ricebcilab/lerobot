"""Demonstrations (demos.py): what a trial records, and what the trainers read back."""

import json

import demos
import numpy as np
import pytest
import torch


def _demos(tmp_path, steps=(12, 25, 12, 12, 30)):
    rows = []
    for i, n in enumerate(steps):
        replans = -(-n // 10)
        np.savez(
            tmp_path / f"d{i}.npz",
            action=np.arange(n * 7, dtype=np.float32).reshape(n, 7),
            state=np.full((replans, 8), i, np.float32),
            stride=10,
            **{f"frame_{k}": np.full((2, 4, 4, 3), k, np.uint8) for k in range(replans)},
        )
        rows.append(
            {"trial": f"d{i}", "goal": (1, 8)[i % 2], "rescue": i >= 2, "prompt": f"p{i}", "accepted": True}
        )
    rows.append({"trial": "refused", "goal": 1, "rescue": True, "prompt": "p", "accepted": False})
    (tmp_path / "dataset.json").write_text(json.dumps(rows))
    return demos.Demonstrations.read_rows(tmp_path / "dataset.json")


def test_a_demonstration_window_repeats_and_masks_the_steps_past_the_trials_end(tmp_path):
    rows = _demos(tmp_path)
    assert [row["trial"] for row in rows] == ["d0", "d1", "d2", "d3", "d4"]  # the refused one is left out
    loaded = demos.Demonstrations(tmp_path, rows, horizon=6)
    batch, mask = loaded.window("d0", 1)  # the replan at step 10 of a 12-step trial
    assert batch["action"].shape == (1, 6, 7) and mask.tolist() == [[True, True, False, False, False, False]]
    assert loaded.valid_steps("d0", 1) == 2 and loaded.valid_steps("d1", 0) == 6
    torch.testing.assert_close(batch["action"][0, :, 0], torch.tensor([70.0, 77, 77, 77, 77, 77]))
    assert batch["observation.images.image"].shape == (1, 3, 4, 4) and batch["task"] == ["p0"]
    assert batch["observation.images.image2"].max().item() == pytest.approx(
        1 / 255
    )  # replan 1's views, in [0, 1]


def test_an_update_takes_one_example_per_group_and_a_budget_a_quarter_from_each(tmp_path):
    rows = _demos(tmp_path, steps=[12] * 12)
    for i, row in enumerate(rows):  # three demonstrations in each (goal, rescue) group
        row.update(goal=(1, 8)[i % 2], rescue=i % 4 >= 2)
    loaded = demos.Demonstrations(tmp_path, rows, horizon=6)
    schedule = loaded.balanced_schedule(5, seed=0)
    assert schedule == loaded.balanced_schedule(5, seed=0) != loaded.balanced_schedule(5, seed=1)
    groups = {row["trial"]: (row["goal"], row["rescue"]) for row in rows}
    for update in schedule:
        assert [groups[trial] for trial, _ in update] == [(1, False), (1, True), (8, False), (8, True)]
        assert all(replan in (0, 1) for _, replan in update)
    subset = demos.Demonstrations.draw_subset(rows, 8, seed=0)
    assert sorted(groups[row["trial"]] for row in subset) == sorted(
        [(1, False), (1, True), (8, False), (8, True)] * 2
    )
    assert (
        subset
        == demos.Demonstrations.draw_subset(rows, 8, seed=0)
        != demos.Demonstrations.draw_subset(rows, 8, seed=1)
    )
    with pytest.raises(ValueError, match="multiple"):
        demos.Demonstrations.draw_subset(rows, 6, seed=0)
    with pytest.raises(ValueError, match="per group"):
        demos.Demonstrations.draw_subset(rows, 16, seed=0)


def test_a_recorded_trial_reads_back_as_a_demonstration(tmp_path):
    prompt = "put the bowl on the plate, avoiding any obstacles"
    recorder = demos.DemoRecorder(state_of=lambda obs: np.full(8, obs["k"], np.float32), stride=10)
    for step in range(1, 13):  # a 12-step trial: the policy replans at its steps 0 and 10
        k = (step - 1) // 10
        views = {
            "image": np.full((1, 4, 4, 3), k, np.uint8),
            "image2": np.full((1, 4, 4, 3), 10 + k, np.uint8),
        }
        views["image"][0, 0, 0] = 99  # one corner, to see the view turned as the policy sees it
        recorder(step=step, observation={"k": k, "pixels": views}, action=np.full((1, 7), step, np.float32))
    identity = {"arm": "frs", "pair_id": "abc", "init_state_id": 4, "layout_seed": 9}
    row = recorder.save(tmp_path, "t0", goal=8, prompt=prompt, identity=identity)
    assert row == {"trial": "t0", "goal": 8, "rescue": False, "prompt": prompt, "accepted": True, **identity}
    recorder.save(tmp_path, "t1", goal=1, prompt="p")  # a second trial is added to the same dataset file
    # the same trial of the same arm again (a second launch) is the demonstration already there
    assert recorder.save(tmp_path, "t2", goal=8, prompt=prompt, identity=identity) == row
    assert not (tmp_path / "t2.npz").exists()
    rows = demos.Demonstrations.read_rows(tmp_path / "dataset.json")
    assert [r["trial"] for r in rows] == ["t0", "t1"] and rows[0] == row
    batch, mask = demos.Demonstrations(tmp_path, rows, horizon=6).window("t0", 1)
    assert mask.tolist() == [[True, True, False, False, False, False]] and batch["task"] == [prompt]
    torch.testing.assert_close(batch["action"][0, :, 0], torch.tensor([11.0, 12, 12, 12, 12, 12]))
    assert batch["observation.state"].tolist() == [[1.0] * 8]
    assert batch["observation.images.image"][0, :, -1, -1].tolist() == pytest.approx([99 / 255] * 3)
    assert batch["observation.images.image2"].max().item() == pytest.approx(11 / 255)
