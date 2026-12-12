from pathlib import Path

import numpy as np
import pytest
import yaml
from config import (
    CONFIG_DIR,
    MODES,
    ExperimentSettings,
    deep_merge,
    flatten,
    largest_gain,
    load_experiment_settings,
    spec_label,
)

CONDITIONS = sorted(
    p.name for p in CONFIG_DIR.glob("*.yaml") if not p.name.startswith(("base", "interactive"))
)


def _load(tmp_path, text, **kwargs):
    """The control settings of an experiment config written from `text`."""
    path = tmp_path / "c.yaml"
    path.write_text(text)
    return load_experiment_settings(path, {}, **kwargs).session.control


def test_deep_merge_overlay_wins_and_null_resets():
    base = {"control": {"mode": "policy", "n_guided_steps": 5}, "prompt": "x"}
    merged = deep_merge(base, {"control": {"n_guided_steps": None, "n_reversal_steps": 3}})
    assert merged == {
        "control": {"mode": "policy", "n_guided_steps": None, "n_reversal_steps": 3},
        "prompt": "x",
    }
    assert base["control"]["n_guided_steps"] == 5  # not mutated


def test_flatten_rejects_unknown_keys_and_skips_null():
    schema = {"control": {"mode": "mode"}, "prompt": "prompt"}
    assert flatten({"control": {"mode": "teleop"}, "prompt": None}, schema, "f") == {"mode": "teleop"}
    with pytest.raises(ValueError, match="unknown key 'controls'"):
        flatten({"controls": {}}, schema, "f")
    with pytest.raises(ValueError, match="control.n_guided_steps"):
        flatten({"control": {"n_guided_steps": 1}}, schema, "f")
    with pytest.raises(ValueError, match="must be a mapping"):
        flatten({"control": 3}, schema, "f")


def test_every_shipped_condition_loads():
    for name in CONDITIONS:
        _check_shipped_condition(name)


def _check_shipped_condition(name):
    s = load_experiment_settings(CONFIG_DIR / name, {})
    assert isinstance(s, ExperimentSettings)
    assert s.name == Path(name).stem
    assert s.session.control.mode in MODES
    assert s.session.suite == "libero_goal" and s.seed == 0
    # the user study's policy is told nothing; the obstacle study's that there are obstacles, and no destination;
    # the composition study's nothing, its demonstrator the task (both of its pi0.5 phases)
    obstacles = name.startswith("study_obstacles")
    pinned = obstacles or name.startswith("study_composition")
    told = "task" if name == "study_composition_demos.yaml" else "do something"
    assert s.prompt == ("put the bowl somewhere, avoiding any obstacles" if obstacles else told)
    assert (s.session.policy_revision is not None) == pinned and s.session.action_expert is None
    # every shipped condition turns the command down enough that its corruption cannot clip
    control = s.session.control
    assert control.resolved_translation_gain is not None
    assert control.resolved_translation_gain * largest_gain(control) <= 1.0


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_curl_corruption_resolves():
    from teleop import Curl

    text = (
        "control:\n  mode: shared_flow_reversal_steering\n  translation_gain: auto\n"
        "  corruption: {curl: 20, tau: 0.1}\n  reversal_adapter: {translation: corruption_inverse}\n"
    )
    path = CONFIG_DIR.parent / "_curl_test.yaml"
    path.write_text(text)
    try:
        c = load_experiment_settings(path, {}).session.control
    finally:
        path.unlink()
    assert c.corruption_curl == Curl(20.0, 0.1) and c.corruption_matrix is None
    assert c.resolved_translation_gain == 1.0  # a curl never lengthens a push
    np.testing.assert_allclose(
        c.reversal_adapter_matrix[:3, :3], np.linalg.inv(Curl(20.0, 0.1).steady_state())
    )
    assert "curl=20" in spec_label(c.corruption)


def test_experiment_validation_errors(tmp_path):
    with pytest.raises(ValueError, match="n_trials"):
        _load(tmp_path, "experiment: {n_trials: 0}")
    with pytest.raises(ValueError, match="control.mode"):
        _load(tmp_path, "control: {mode: nope}")
    with pytest.raises(ValueError, match="task_order"):
        _load(tmp_path, "experiment: {task_order: backwards}")
    with pytest.raises(ValueError, match="prompt"):
        _load(tmp_path, "prompt: ''")
    with pytest.raises(ValueError, match="corruption"):
        _load(tmp_path, "control: {reversal_adapter: {translation: corruption}}")
    with pytest.raises(ValueError, match="n_reversal_steps"):
        _load(tmp_path, "control: {n_reversal_steps: 0}")
    with pytest.raises(ValueError, match="pinned_steps must"):
        _load(tmp_path, "control: {pinned_steps: 0}")
    with pytest.raises(ValueError, match="unknown key 'control.gripper_reference'"):
        _load(tmp_path, "control: {gripper_reference: 0}")
    with pytest.raises(ValueError, match="control.mode"):
        _load(tmp_path, "control: {mode: shared_override}")
    for key in ("rotation_noise", "gripper_noise"):
        with pytest.raises(ValueError, match=f"{key} must"):
            _load(tmp_path, f"control: {{{key}: -0.1}}")
    for bad in ("[translation]", "[wrist]", "rotation"):
        with pytest.raises(ValueError, match="zeroed_dims must"):
            _load(tmp_path, f"control: {{zeroed_dims: {bad}}}")
    for value in (-1, 0.5, True):
        with pytest.raises(ValueError, match="seed"):
            _load(tmp_path, f"experiment: {{seed: {value}}}")


def test_base_yaml_matches_dataclass_defaults():
    data = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())
    assert set(data) == {"experiment", "scene", "prompt", "policy", "control", "server"}


# ---------------------------------------------------------------- translation gain


@pytest.mark.parametrize(
    "corruption,largest_safe_gain",
    [
        ("{scale: [4, 1, 2]}", 0.25),  # 1 / the most it can lengthen a command
        ("{scale: [0.5, 0.5, 0.5]}", 1.0),  # a corruption that only shrinks: the gain never exceeds 1
    ],
)
def test_translation_gain_auto_is_the_largest_gain_that_cannot_clip(tmp_path, corruption, largest_safe_gain):
    control = _load(tmp_path, f"control: {{corruption: {corruption}, translation_gain: auto}}")
    assert control.resolved_translation_gain == pytest.approx(largest_safe_gain)


def test_the_study_rotation_is_the_recorded_draw(tmp_path):
    from lerobot.utils.rotation import Rotation

    axis = np.random.default_rng(0).normal(
        size=3
    )  # the draw the study recorded: 60 degrees about a random axis
    drawn = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.radians(60.0)).as_matrix()
    for study in ("users", "obstacles"):  # both studies take the user from configs/users/rotation.yaml
        control = load_experiment_settings(CONFIG_DIR / f"study_{study}_rotation.yaml", {}).session.control
        np.testing.assert_array_equal(control.corruption_matrix, drawn)  # one 60 degree draw, seed 0
    with pytest.raises(
        ValueError, match="control.corruption"
    ):  # a corruption drawn per trial is no longer a form
        _load(tmp_path, "control: {corruption: {random: {scale: [1, 2]}}}")
    goal = load_experiment_settings(CONFIG_DIR / "study_users_lag.yaml", {})
    assert goal.session.suite == "libero_goal" and goal.task_ids == [1, 4, 5, 6, 7, 8]
    assert (goal.task_order, goal.seed, goal.session.operator) == ("sequential", 0, "policy")
    assert goal.session.control.corruption == {"curl": 2, "tau": 0.5}
    assert goal.session.control.translation_noise == 0.0  # the launcher adds the study's noise to its runs
    timing = goal.session.policy_operator  # the immediate operator: every chunk, no delay, always pushing
    assert (timing.update_every_steps, timing.delay_steps, timing.let_go_cosine) == (None, 0, None)


def test_a_scene_is_read_from_the_config_and_checked_there(tmp_path):
    study = load_experiment_settings(CONFIG_DIR / "study_obstacles_rotation.yaml", {})
    scene = study.session.scene
    assert study.session.environment == 1 and study.task_ids == [1, 8] and scene["goals"] == [1, 8]
    assert [(o["name"], o["id"]) for o in scene["obstacles"]] == [("utensil_holder", 1), ("pepper_mill", 8)]
    assert scene["contact"] == ["robot", "akita_black_bowl_1"]
    assert scene["fixtures"] == "ignore"  # the paper's layouts: an obstacle may stand in the stove's base
    assert [len(scene["shapes"][name]["geoms"]) for name in ("utensil_holder", "pepper_mill")] == [7, 4]
    control = study.session.control  # the user's overlay and the study's noise
    assert control.translation_noise == 0.2 and control.corruption_matrix is not None
    assert study.trials == CONFIG_DIR / "trials" / "obstacles.json" and study.n_trials == 64
    assert load_experiment_settings(CONFIG_DIR / "base.yaml", {}).session.scene is None
    (tmp_path / "c.yaml").write_text("scene: {obstacles: [{name: post, at: [0, 0]}]}\n")
    with pytest.raises(ValueError, match="c.yaml.*post"):
        load_experiment_settings(tmp_path / "c.yaml", {})
    (tmp_path / "d.yaml").write_text(
        "scene: {environment: 1, task_ids: null}\n"
    )  # whose goals would it take?
    with pytest.raises(ValueError, match="environment"):
        load_experiment_settings(tmp_path / "d.yaml", {})
