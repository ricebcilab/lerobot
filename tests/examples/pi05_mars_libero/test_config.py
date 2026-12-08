from pathlib import Path

import numpy as np
import pytest
import yaml
from config import (
    CONFIG_DIR,
    DEFAULT_INTERACTIVE_CONFIG,
    MODES,
    ExperimentSettings,
    SessionSettings,
    deep_merge,
    flatten,
    largest_gain,
    load_experiment_settings,
    load_interactive_settings,
    load_yaml_with_extends,
    parse_set,
    set_label,
    sets_to_tree,
    spec_label,
)

from lerobot.teleoperators import readout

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


def test_extends_resolves_relative_to_the_file(tmp_path):
    (tmp_path / "base.yaml").write_text("a: 1\nb: {c: 2, d: 3}\n")
    (tmp_path / "cond.yaml").write_text("extends: base.yaml\nb: {d: 4}\n")
    assert load_yaml_with_extends(tmp_path / "cond.yaml") == {"a": 1, "b": {"c": 2, "d": 4}}
    (tmp_path / "loop.yaml").write_text("extends: loop.yaml\n")
    with pytest.raises(ValueError, match="extends"):
        load_yaml_with_extends(tmp_path / "loop.yaml")


def test_spec_label():
    assert spec_label(None) is None
    assert spec_label({"rotation_z_deg": 20}) == "rotation_z_deg=20"
    assert spec_label({"translation": "corruption", "orientation": "zero", "gripper": "zero"}) == (
        "translation=corruption, orientation=zero, gripper=zero"
    )
    assert spec_label({"M": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}) == "M=literal"


def test_shipped_interactive_config_loads():
    s = load_interactive_settings(DEFAULT_INTERACTIVE_CONFIG, {})
    assert isinstance(s, SessionSettings)
    assert s.control.mode == "policy" and s.control.corruption_matrix is None
    assert s.output_dir == Path("examples/pi05/mars/results/libero_study/interactive")
    assert s.control.resolved_translation_gain is not None  # the REPL cannot clip either


def test_interactive_cli_overrides_win_over_file():
    s = load_interactive_settings(DEFAULT_INTERACTIVE_CONFIG, {"task_id": 3, "mode": "teleop"})
    assert s.task_id == 3 and s.control.mode == "teleop"
    s = load_interactive_settings(None, {})
    assert s.suite == "libero_spatial"


def test_every_shipped_condition_loads():
    for name in CONDITIONS:
        _check_shipped_condition(name)


def _check_shipped_condition(name):
    s = load_experiment_settings(CONFIG_DIR / name, {})
    assert isinstance(s, ExperimentSettings)
    assert s.name == Path(name).stem
    assert s.session.control.mode in MODES
    assert s.session.suite == "libero_goal" and s.seed == 0
    # the user study's policy is told nothing; the obstacle study's that there are obstacles, and no destination
    obstacles = name.startswith("study_obstacles")
    assert s.prompt == ("put the bowl somewhere, avoiding any obstacles" if obstacles else "do something")
    assert (s.session.policy_revision is not None) == obstacles and s.session.action_expert is None
    # every shipped condition turns the command down enough that its corruption cannot clip
    control = s.session.control
    assert control.resolved_translation_gain is not None
    assert control.resolved_translation_gain * largest_gain(control) <= 1.0


def test_the_base_with_an_arms_settings_resolves():
    """An arm is the base file plus its settings (the flags a launch adds): MARS with F = M, FRS, flow control
    and a learned user module."""
    base = CONFIG_DIR / "base.yaml"
    turned = "control.corruption={rotation_z_deg: 20}"
    adapter = "control.reversal_adapter={translation: corruption, orientation: identity, gripper: identity}"
    c = load_experiment_settings(base, {}, sets=[turned, adapter]).session.control
    assert c.mode == "shared_flow_reversal_steering" and c.n_reversal_steps is None
    np.testing.assert_allclose(c.corruption_matrix, readout.rotation(20))
    np.testing.assert_allclose(c.reversal_adapter_matrix[:3, :3], readout.rotation(20))
    np.testing.assert_allclose(c.reversal_adapter_matrix[3:, 3:], np.eye(4))  # orientation/gripper: identity
    np.testing.assert_allclose(c.reversal_adapter_matrix[:3, 3:], 0)
    np.testing.assert_allclose(c.reversal_adapter_matrix[3:, :3], 0)
    assert spec_label(c.corruption) == "rotation_z_deg=20"
    native = load_experiment_settings(base, {}, sets=[turned]).session.control
    assert native.reversal_adapter_matrix is None
    np.testing.assert_allclose(native.corruption_matrix, readout.rotation(20))
    fc = load_experiment_settings(base, {}, sets=["control.mode=shared_flow_control"]).session.control
    assert fc.mode == "shared_flow_control" and (fc.tau, fc.lam, fc.ic_gain) == (None, 1, "action")
    learned = load_experiment_settings(
        base,
        {},
        sets=[
            "control.reversal_adapter={learned: examples/pi05/mars/checkpoints/adapters/libero_sim/rotation/d1/user.pt}"
        ],
    ).session.control
    assert learned.reversal_adapter_user_path.endswith("user.pt") and learned.reversal_adapter_matrix is None


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_flow_control_knobs(tmp_path):
    arm = _write(
        tmp_path, "fc.yaml", "control:\n  mode: shared_flow_control\n  tau: 25\n  lambda: 2\n  ic_gain: 2.0\n"
    )
    c = load_experiment_settings(arm, {}).session.control
    assert (c.tau, c.lam, c.ic_gain) == (25, 2, 2.0)
    old = _write(tmp_path, "old.yaml", "control:\n  mode: shared_flow_control\n  n_guided_steps: 3\n")
    with pytest.raises(
        ValueError, match="unknown key 'control.n_guided_steps'"
    ):  # lambda's name before 2026-11
        load_experiment_settings(old, {})
    assert load_experiment_settings(arm, {}, sets=["control.lambda=0"]).session.control.lam == 0
    for bad, match in (
        ("  tau: 0\n", "control.tau"),
        ("  tau: 2.5\n", "control.tau"),
        ("  lambda: -1\n", "control.lambda"),
        ("  ic_gain: 0\n", "control.ic_gain"),
        ("  ic_gain: noise\n", "control.ic_gain"),
    ):
        with pytest.raises(ValueError, match=match):
            load_experiment_settings(
                _write(tmp_path, "bad.yaml", "control:\n  mode: shared_flow_control\n" + bad), {}
            )


def test_learned_and_composed_adapter_specs(tmp_path):
    from lerobot.policies.steering import AdapterModules, LearnedTaskModule, LearnedUserModule

    user = AdapterModules.save_module(
        LearnedUserModule(horizon=4, d=8, tdim=4), tmp_path / "user.pt", kind="user"
    )
    task = AdapterModules.save_module(
        LearnedTaskModule(horizon=4, d=8, tdim=4), tmp_path / "task.pt", kind="task"
    )
    base = "control:\n  mode: shared_flow_reversal_steering\n  corruption: {rotation_z_deg: 20}\n"
    c = load_experiment_settings(
        _write(tmp_path, "a.yaml", base + f"  reversal_adapter: {{learned: {user}}}\n"), {}
    ).session.control
    assert c.reversal_adapter_user_path == str(user) and c.reversal_adapter_task_path is None
    assert c.reversal_adapter_matrix is None
    spec = f"  reversal_adapter: {{user: {{translation: corruption}}, task: {task}}}\n"
    c = load_experiment_settings(_write(tmp_path, "b.yaml", base + spec), {}).session.control
    np.testing.assert_allclose(c.reversal_adapter_matrix[:3, :3], readout.rotation(20))
    assert c.reversal_adapter_task_path == str(task) and c.reversal_adapter_user_path is None
    spec = f"  reversal_adapter: {{user: {{learned: {user}}}, task: {task}}}\n"
    c = load_experiment_settings(_write(tmp_path, "c.yaml", base + spec), {}).session.control
    assert (c.reversal_adapter_user_path, c.reversal_adapter_task_path) == (str(user), str(task))
    for bad in ("  reversal_adapter: {learned: 1}\n", "  reversal_adapter: {user: {learned: u.pt}, F: []}\n"):
        with pytest.raises(ValueError):
            load_experiment_settings(_write(tmp_path, "d.yaml", base + bad), {})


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


def test_parse_set_and_tree():
    assert parse_set("control.n_guided_steps=4") == (["control", "n_guided_steps"], 4)
    assert parse_set("control.corruption=null") == (["control", "corruption"], None)
    assert parse_set("control.reversal_adapter={translation: corruption, gripper: zero}") == (
        ["control", "reversal_adapter"],
        {"translation": "corruption", "gripper": "zero"},
    )
    assert sets_to_tree(["control.n_guided_steps=4", "experiment.seed=3", "control.n_guided_steps=6"]) == {
        "control": {"n_guided_steps": 6},
        "experiment": {"seed": 3},
    }
    for bad in ("n_guided_steps", "=4", "control.bad key=1"):
        with pytest.raises(ValueError, match="--set"):
            parse_set(bad)
    assert (
        set_label(["control.n_guided_steps=4", "control.corruption=null"])
        == "n_guided_steps-4_corruption-null"
    )


def test_sets_override_the_file_and_are_validated():
    path = CONFIG_DIR / "study_users_rotation.yaml"
    assert load_experiment_settings(path, {}).session.control.corruption_matrix is not None
    s = load_experiment_settings(path, {}, sets=["control.lambda=4", "control.corruption=null"])
    assert s.session.control.lam == 4 and s.session.control.corruption_matrix is None
    s = load_experiment_settings(
        path, {}, sets=["control.mode=shared_flow_reversal_steering", "control.n_reversal_steps=5"]
    )
    assert s.session.control.n_reversal_steps == 5
    with pytest.raises(ValueError, match="unknown key"):
        load_experiment_settings(path, {}, sets=["control.depth=4"])
    with pytest.raises(ValueError, match="control.mode"):
        load_experiment_settings(path, {}, sets=["control.mode=nope"])


def test_policy_operator_timing_overrides_and_defaults():
    path = CONFIG_DIR / "base.yaml"
    default = load_experiment_settings(path, {}, sets=["operator=policy"])
    assert default.session.policy_operator.update_every_steps is None
    assert default.session.policy_operator.delay_steps == 0
    sets = ["policy_operator.update_every_steps=20", "policy_operator.delay_steps=4"]
    settings = load_experiment_settings(path, {}, sets=["operator=policy", *sets])
    assert settings.session.policy_operator.update_every_steps == 20
    assert settings.session.policy_operator.delay_steps == 4
    with pytest.raises(ValueError, match="unknown key 'policy_operator.intent'"):  # the scripted target user
        load_experiment_settings(path, {}, sets=["operator=policy", "policy_operator.intent=target"])
    with pytest.raises(ValueError, match="require operator=policy"):
        load_experiment_settings(path, {}, sets=sets)
    with pytest.raises(ValueError, match="positive integer"):
        load_experiment_settings(path, {}, sets=["operator=policy", "policy_operator.update_every_steps=0"])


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


def test_experiment_cli_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("prompt: task\n")
    s = load_experiment_settings(p, {"n_trials": 2, "mode": "teleop", "port": 9000, "output_dir": "o"})
    assert s.n_trials == 2 and s.session.control.mode == "teleop" and s.session.port == 9000
    assert s.output_dir == Path("o") and s.prompt == "task"


def test_base_yaml_matches_dataclass_defaults():
    data = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())
    assert set(data) == {"experiment", "scene", "prompt", "policy", "control", "server"}


def test_operator_settings():
    path = CONFIG_DIR / "base.yaml"
    default = load_experiment_settings(path, {})
    assert default.session.operator == "human"
    assert default.session.control.operator_dims == ["translation"]
    s = load_experiment_settings(
        path, {}, sets=["operator=policy", "control.operator_dims=[translation, gripper]"]
    )
    assert s.session.operator == "policy"
    assert s.session.control.operator_dims == ["translation", "gripper"]
    with pytest.raises(ValueError, match="operator"):
        load_experiment_settings(path, {}, sets=["operator=robot"])
    with pytest.raises(ValueError, match="operator_dims"):
        load_experiment_settings(path, {}, sets=["control.operator_dims=[wrist]"])
    with pytest.raises(ValueError, match="operator_dims"):
        load_experiment_settings(path, {}, sets=["control.operator_dims=translation"])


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


def test_translation_gain_is_off_by_default_and_a_number_is_checked_against_the_corruption(tmp_path):
    assert _load(tmp_path, "control: {corruption: {scale: [4, 1, 1]}}").resolved_translation_gain is None
    control = _load(tmp_path, "control: {corruption: {scale: [4, 1, 1]}, translation_gain: 0.2}")
    assert control.resolved_translation_gain == pytest.approx(0.2)
    with pytest.raises(ValueError, match=r"control.translation_gain.*0\.25"):  # names the largest safe gain
        _load(tmp_path, "control: {corruption: {scale: [4, 1, 1]}, translation_gain: 0.5}")
    for bad in ("0", "-1", "1.5", "fast", "true", "[0.5]"):
        with pytest.raises(ValueError, match="control.translation_gain"):
            _load(tmp_path, f"control: {{translation_gain: {bad}}}")


def test_quantize_and_singular_corruptions_resolve(tmp_path):
    keypad = _load(
        tmp_path,
        "control:\n  mode: shared_flow_reversal_steering\n  translation_gain: auto\n  corruption: {quantize: axes}\n",
    )
    assert keypad.corruption_quantize is True and keypad.corruption_matrix is None
    assert keypad.corruption_curl is None
    assert keypad.resolved_translation_gain == 1.0  # a snap is never clipped
    stick = _load(
        tmp_path,
        "control:\n  mode: shared_flow_reversal_steering\n  translation_gain: auto\n  corruption: {scale: [1, 1, 0]}\n",
    )
    np.testing.assert_array_equal(
        stick.corruption_matrix, np.diag([1.0, 1.0, 0.0])
    )  # a dropped axis is accepted
    assert stick.corruption_quantize is False and stick.resolved_translation_gain == 1.0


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


def test_study_runs_are_headless_and_a_human_cannot_be(tmp_path):
    """`server.headless`: no page, no frame stream, no browser tab (the study's runs: a synthetic operator); a
    human operator needs the page, so the pair is refused."""
    from live_view import HeadlessView
    from session import Session
    from teleop import KeyboardReader

    study = load_experiment_settings(CONFIG_DIR / "study_users_rotation.yaml", {}).session
    assert study.headless and not load_interactive_settings(DEFAULT_INTERACTIVE_CONFIG, {}).headless
    view = Session.build_view(study, KeyboardReader(), dict)
    assert isinstance(view, HeadlessView) and view.url is None
    view.start()  # binds nothing
    view.stream.publish(np.zeros((4, 4, 3), np.uint8))  # encodes nothing
    view.stream.set_status(state="running")
    view.open_in_browser()
    with pytest.raises(RuntimeError, match="headless"):
        view.wait_command(("start", "skip"))
    view.close()
    (tmp_path / "c.yaml").write_text("operator: human\nserver: {headless: true}\n")
    with pytest.raises(ValueError, match="headless"):
        load_experiment_settings(tmp_path / "c.yaml", {})


def test_extends_takes_a_list_merged_left_to_right(tmp_path):
    (tmp_path / "a.yaml").write_text("a: 1\nb: {c: 2, d: 3}\n")
    (tmp_path / "b.yaml").write_text("b: {d: 4, e: 5}\n")
    (tmp_path / "c.yaml").write_text("extends: [a.yaml, b.yaml]\nb: {e: 6}\n")
    assert load_yaml_with_extends(tmp_path / "c.yaml") == {"a": 1, "b": {"c": 2, "d": 4, "e": 6}}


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
