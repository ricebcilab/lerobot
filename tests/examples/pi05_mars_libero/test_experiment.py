import json
from types import SimpleNamespace

import experiment
import numpy as np
import pytest
import torch
from config import CONFIG_DIR, ExperimentSettings, SessionSettings, load_experiment_settings
from reproducibility import TrialSpec
from session import TELEOP_MAX_STEPS, RolloutResult, Session
from teleop import KeyboardReader, PolicyOperator, TeleopChain

from lerobot.policies.steering import AdapterModules


class FakeSession:
    """What run_block needs of a Session: a scene to show, a chain and an adapter to set, and a rollout."""

    suite, task_id = "libero_goal", 0
    task_description = "open drawer"
    view = SimpleNamespace(stream=SimpleNamespace(set_status=lambda **kw: None))
    operator = object()  # a synthetic operator: no Start button to wait for

    def __init__(self, mode="policy", show_scene=lambda spec: {}, rollout=None):
        self.mode, self.tau, self.lam, self.ic_gain = mode, None, 1, "action"
        self.chain = TeleopChain(KeyboardReader(clock=lambda: 0.0))
        self.adapter = AdapterModules(n_dims=None)
        self._show_scene, self._rollout = show_scene, rollout

    def set_scene(self, suite, task_id):
        self.suite, self.task_id = suite, task_id

    def show_scene(self, spec):
        return self._show_scene(spec)

    def initial_state_hash(self):
        return "verified-state"

    def policy_state(self, observation):
        return np.zeros(8, np.float32)

    def rollout(self, prompt, **kwargs):
        if self._rollout is not None:
            self._rollout(self, **kwargs)
        return RolloutResult(
            success=True, steps=1, frames=[], metrics={}, scene=getattr(self, "scene_result", None)
        )

    def mode_label(self):
        return self.mode

    def stats_line(self):
        return ""


@pytest.fixture
def run_block(monkeypatch):
    """run_block without videos or a simulator: `run(session, settings, schedule, directory)` -> records."""
    monkeypatch.setattr(experiment, "write_video", lambda *args, **kwargs: None)
    monkeypatch.setattr(Session, "initial_state_count", lambda suite, task: 50)

    def run(session, settings, schedule, directory, **kwargs):
        directory.mkdir(exist_ok=True)
        specs = experiment.build_trial_specs(settings, schedule)
        return experiment.run_block(session, settings, specs, directory, **kwargs)

    return run


def test_trial_specs_match_across_task_order_and_use_seeded_state_permutations():
    counts = {1: 50, 2: 50}
    a = TrialSpec.for_schedule([1, 2, 1], "libero_goal", seed=7, state_counts=counts)
    b = TrialSpec.for_schedule([1, 1, 2], "libero_goal", seed=7, state_counts=counts)
    assert [s.metadata() for s in a] == [b[i].metadata() for i in [0, 2, 1]]
    assert a[0].init_state_id != a[2].init_state_id
    assert len({s.metadata()["pair_id"] for s in a}) == 3
    other_seed = TrialSpec.for_schedule([1, 2, 1], "libero_goal", seed=8, state_counts=counts)
    assert [s.init_state_id for s in a] != [s.init_state_id for s in other_seed]
    extended = TrialSpec.for_schedule([1] * 100, "libero_goal", seed=7, state_counts=counts)
    assert extended[:2] == [a[0], a[2]]
    assert {s.init_state_id for s in extended[:50]} == set(range(50))
    assert {s.init_state_id for s in extended[50:]} == set(range(50))
    assert len({s.metadata()["pair_id"] for s in extended}) == 100
    assert len({a[0].env_seed, a[0].policy_seed, a[0].operator_seed, a[0].input_noise_seed}) == 4


def test_the_operator_carries_along_the_route_where_the_study_has_one(monkeypatch):
    """With a `carry:` block the synthetic operator goes around the obstacle on the bowl's route: during the carry
    its intent is the route's push (`CarryIntent`), not the policy's plan, and that push is the chunk it means;
    elsewhere it is the plan, as without the block."""
    from config import SessionSettings
    from demonstrator import CarrySettings

    session = Session.__new__(Session)
    session.settings = SessionSettings(n_action_steps=2, operator="policy", carry=CarrySettings())
    session.mode = "shared_flow_reversal_steering"
    session.operator = PolicyOperator(2)
    session.operator_mean, session.operator_std = np.full(7, 0.1), np.full(7, 2.0)
    plan = torch.zeros(1, 3, 7)
    plan[..., 0] = 0.3  # the plan means +x, through the obstacle
    session.policy_chunk = lambda observation, prompt: plan
    monkeypatch.setattr(Session, "task_description", property(lambda self: "put the bowl on the stove"))
    monkeypatch.setattr(Session, "libero_scene", property(lambda self: "the scene"))
    push = np.array([0.0, -0.6, 0.0, 0.0, 0.0, 0.0, 1.0])
    asked = []

    class Carry:
        def intent(self, scene, goal_task, step):
            asked.append((scene, goal_task, step))
            return push if step else None

    session.carry, session.goal_task = Carry(), 1
    session.refresh_operator({}, step=0)  # reaching: the plan
    np.testing.assert_allclose(session.operator.translation, [0.3 * 2.0 + 0.1, 0.1, 0.1])
    session.refresh_operator({}, step=2)  # carrying: around the obstacle
    np.testing.assert_allclose(session.operator.translation, [0.0, -0.6, 0.0])
    np.testing.assert_allclose(session.operator_chunk, np.tile((push - 0.1) / 2.0, (3, 1)))
    assert asked == [("the scene", 1, 0), ("the scene", 1, 2)]


# ---------------------------------------------------------------- per-trial corruption and translation gain

GAINS = "corruption: {scale: [4, 1, 2]}, translation_gain: auto"  # the largest safe gain is 0.25
ADAPTED = (
    "mode: shared_flow_reversal_steering, n_reversal_steps: 1, reversal_adapter: {translation: corruption}"
)


def _settings(tmp_path, control: str):
    path = tmp_path / "condition.yaml"
    path.write_text(
        f"scene: {{suite: libero_goal, task_ids: [4]}}\noperator: policy\ncontrol: {{{control}}}\n"
    )
    return load_experiment_settings(path, {})


def test_the_shared_modes_run_lerobots_steering_policy(tmp_path):
    """A shared mode's policy is lerobot's `SteeringPolicy` over the loaded base with the session's adapter and the
    mode's knobs (FRS pins the executed prefix), rebuilt only when a knob changes; the command it steers by is one
    read of the teleop chain per chunk, in the batch."""
    from lerobot.policies.steering import SteeringPolicy

    base = SimpleNamespace(
        config=SimpleNamespace(
            num_inference_steps=10, chunk_size=50, max_action_dim=32, n_action_steps=10, device="cpu"
        ),
        predict_action_chunk=lambda batch, **hooks: None,
        reset=lambda: None,
    )
    stats = SimpleNamespace(stats={"action": {"mean": np.zeros(7), "std": np.ones(7)}}, norm_map=None)
    session = Session.__new__(Session)
    session.settings = SessionSettings(policy_path="some/pi05")
    session.policy, session.policy_cfg = base, SimpleNamespace(type="pi05")
    session.postprocessor = SimpleNamespace(steps=[stats])
    keyboard = KeyboardReader(clock=lambda: 0.0)
    session.chain = TeleopChain(keyboard)
    session.adapter = AdapterModules(n_dims=None)
    session._steering = session._steering_fields = None  # as `__init__` leaves them
    session.operator = object()  # a synthetic operator, so no SpaceMouse is looked for
    control = _settings(tmp_path, "mode: shared_flow_reversal_steering, n_reversal_steps: 4").session.control
    session.apply_control(control)

    frs = session.steering_policy()
    assert isinstance(frs, SteeringPolicy) and frs.adapter is session.adapter and frs.base_policy is base
    assert (frs.config.mode, frs.config.n_reversal_steps, frs.config.pinned_steps) == ("frs", 4, 10)
    assert frs.core.operator_dims == ("translation",) and session.steering_policy() is frs
    session.set_mode("shared_flow_reversal_steering", n_reversal_steps=2)
    assert session.steering_policy() is not frs and session.steering_policy().core.n_reversal_steps == 2
    # FRS's own knob on the cursor: the leading chunk steps the reference pins (default: the executed prefix)
    pinned = _settings(tmp_path, "mode: shared_flow_reversal_steering, pinned_steps: 25").session.control
    assert pinned.pinned_steps == 25 and control.pinned_steps is None
    session.apply_control(pinned)
    core = session.steering_policy().config
    assert (core.n_reversal_steps, core.pinned_steps) == (None, 25)
    session.apply_control(control)
    assert session.steering_policy().config.pinned_steps == 10
    assert frs.core.gripper_reference is None  # the reference holds the model's last executed gripper command

    keyboard.update({"ArrowRight"}, toggles=0)
    reads = session.chain.served.reads
    command = session.chunk_command()
    assert (
        command.shape == (1, 3) and command.dtype == torch.float64 and session.chain.served.reads == reads + 1
    )
    np.testing.assert_array_equal(command[0], session.chain.served.last_translation)

    session.set_mode("shared_flow_control", tau=5, lam=0, ic_gain=2.0)
    fc = session.steering_policy()
    assert (fc.config.mode, fc.core.tau, fc.core.lam, fc.core.ic_gain) == ("flow_control", 5, 0, 2.0)
    assert session.chunk_command() is None and session.chain.served.reads == reads + 1  # lambda 0: no read
    assert session.metrics() == {"guided_steps": 0, "tau": 5, "lambda": 0, "ic_gain": 2.0}
    assert fc.config.zeroed_dims is None and fc.core.zeroed == ()
    # Kao et al.'s LIBERO recipe: rotation set to 0 in the steered steps
    zeroed = _settings(tmp_path, "mode: shared_flow_control, ic_gain: 1.5, tau: 10, zeroed_dims: [rotation]")
    session.apply_control(zeroed.session.control)
    fc = session.steering_policy()
    assert fc.config.zeroed_dims == ["rotation"] and fc.core.zeroed == (slice(3, 6),)


def _run_block_recording_what_is_in_force(tmp_path, run_block, settings, n_trials=3):
    """Run a block against the fake session; returns the (M, F) each rollout saw and the saved records."""
    in_force = []
    session = FakeSession(
        mode=settings.session.control.mode,
        rollout=lambda session, **kwargs: in_force.append(
            (session.chain.readout.matrix, session.adapter.matrix)
        ),
    )
    run_block(session, settings, [4] * n_trials, tmp_path)
    saved = [json.loads(line) for line in (tmp_path / "trials.jsonl").read_text().splitlines()]
    return in_force, saved


def test_teleop_executes_the_operators_whole_command():
    """Teleop is the operator alone: its translation (through the readout), rotation and gripper replace every dim
    of the action, for the suite's own episode length when the operator is synthetic (a person keeps the longer
    limit)."""
    session = Session.__new__(Session)
    session.chain = TeleopChain(KeyboardReader(clock=lambda: 0.0))
    session.operator = PolicyOperator(n_action_steps=1)
    session.chain.attach_operator(session.operator)
    session.operator.refresh(np.array([[0.5, 0.0, -0.2, 0.1, 0.0, -0.3, 1.0]]))
    session._zero_policy = session.policy = session.postprocessor = session.preprocessor = None
    session.env_preprocessor = session.env_postprocessor = None
    session.mode = "teleop"
    kwargs = session._rollout_kwargs()
    np.testing.assert_allclose(
        kwargs["action_hook"](np.zeros((1, 7))), [[0.5, 0.0, -0.2, 0.1, 0.0, -0.3, 1.0]]
    )
    assert kwargs["max_steps"] is None  # the suite's episode length, as in every other arm
    session.mode, session.operator = "teleop", None
    assert session._rollout_kwargs()["max_steps"] == TELEOP_MAX_STEPS


def test_run_block_puts_the_corruption_in_force_and_records_it(tmp_path, run_block):
    settings = _settings(tmp_path, f"{ADAPTED}, {GAINS}")
    in_force, saved = _run_block_recording_what_is_in_force(tmp_path, run_block, settings)
    assert len(in_force) == len(saved) == 3
    for trial, ((corruption, adapter), record) in enumerate(zip(in_force, saved, strict=True)):
        np.testing.assert_array_equal(
            adapter[:3, :3], corruption
        )  # the adapter in force followed the corruption
        # the record and the step file hold what was in force while the trial ran
        np.testing.assert_allclose(record["corruption_matrix"], corruption)
        np.testing.assert_allclose(record["reversal_adapter_matrix"], adapter)
        assert record["translation_gain"] == 0.25
        with np.load(tmp_path / f"trial_{trial:03d}.npz") as z:
            np.testing.assert_allclose(z["corruption_matrix"], corruption)
            np.testing.assert_allclose(z["reversal_adapter_matrix"], adapter)
            assert float(z["translation_gain"]) == 0.25
    np.testing.assert_array_equal(in_force[0][0], np.diag([4.0, 1.0, 2.0]))


# ---------------------------------------------------------------- scenes with obstacles


SHARED_SCENE = (
    "scene: {suite: libero_goal, task_ids: [1, 8], environment: 1, "
    "shapes: {post: {radius: 0.03, geoms: [{type: cylinder, size: [0.03, 0.05]}]}}, "
    "obstacles: [{name: post, shape: post, at: [0, 0]}]}\n"
    "experiment: {n_trials: 4, task_order: sequential}\n"
)


def test_run_block_records_the_scenes_outcome_and_the_arm(tmp_path, run_block):
    settings = ExperimentSettings("mars_t", SessionSettings(operator="policy", suite="libero_goal"))
    session = FakeSession()
    session.scene_result = {
        "violation": True,
        "first_contact": {"obstacle": "post", "with": "robot"},
        "picked": [],
        "max_lift_m": {},
        "goals_met": [0],
        "obstacles": {"post": [0.0, 0.1]},
        "on_the_way": "post",
        "image_hash": "abc",
    }
    (record,) = run_block(session, settings, [0], tmp_path / "a")
    assert record["arm"] == "mars_t" and record["success"] and record["joint"] is False
    assert (record["violation"], record["goals_met"], record["image_hash"]) == (True, [0], "abc")
    (plain,) = run_block(FakeSession(), settings, [0], tmp_path / "b")  # no scene: no outcome to record
    assert plain["arm"] == "mars_t" and "joint" not in plain


def test_a_trial_that_succeeds_without_a_touch_is_kept_as_a_demonstration(tmp_path, run_block):
    settings = ExperimentSettings(
        "demos", SessionSettings(operator="policy", suite="libero_goal"), demo_prompt="{task}, carefully"
    )
    views = {"image": np.zeros((1, 4, 4, 3), np.uint8), "image2": np.ones((1, 4, 4, 3), np.uint8)}

    def rollout(session, **kwargs):
        kwargs["recorder"](
            step=1,
            observation={"pixels": views},
            action=np.ones((1, 7), np.float32),
            reward=0.0,
            terminated=[True],
            truncated=[False],
            info={},
        )

    placed, touched = FakeSession(rollout=rollout), FakeSession(rollout=rollout)
    touched.scene_result = {"violation": True, "first_contact": {"obstacle": "post", "with": "robot"}}
    run_block(placed, settings, [0], tmp_path / "a", demos=tmp_path / "demos")
    run_block(touched, settings, [0], tmp_path / "b", demos=tmp_path / "demos")  # a touch is no demonstration
    rows = json.loads((tmp_path / "demos" / "dataset.json").read_text())
    assert [(r["goal"], r["prompt"], r["rescue"]) for r in rows] == [(0, "open drawer, carefully", False)]
    with np.load(tmp_path / "demos" / f"{rows[0]['trial']}.npz") as z:
        assert z["action"].shape == (1, 7) and int(z["stride"]) == 10 and z["frame_0"].shape == (2, 4, 4, 3)


def test_a_drawn_schedule_may_not_start_from_a_held_out_state(monkeypatch):
    """`experiment.held_out`: a trial list whose initial states a drawn schedule leaves alone (demonstrations
    must not start where the evaluation does)."""
    monkeypatch.setattr(Session, "initial_state_count", lambda suite, task: 50)
    study = CONFIG_DIR / "study_obstacles.yaml"
    drawn = ["experiment.trials=null"]
    assert load_experiment_settings(study, {}).held_out == CONFIG_DIR / "trials" / "obstacles.json"
    schedule, specs = experiment.plan_trials(load_experiment_settings(study, {"n_trials": 60}, sets=drawn))
    assert len(specs) == 60 and schedule[:2] == [1, 8]  # the 30 scenes before the evaluation's
    held = {spec.init_state_id for spec in experiment.plan_trials(load_experiment_settings(study, {}))[1]}
    assert not held & {spec.init_state_id for spec in specs}
    with pytest.raises(ValueError, match="held out"):
        experiment.plan_trials(load_experiment_settings(study, {"n_trials": 62}, sets=drawn))
