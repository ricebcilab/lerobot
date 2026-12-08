import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import experiment
import numpy as np
import pytest
import torch
from config import CONFIG_DIR, ExperimentSettings, SessionSettings, load_experiment_settings
from experiment import TrialRecorder, build_schedule, expand_blocks, prompt_for
from reproducibility import TrialSpec
from session import TELEOP_MAX_STEPS, RolloutResult, Session
from teleop import KeyboardReader, PolicyOperator, PolicyOperatorSettings, TeleopChain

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


def test_build_schedule_orders():
    assert build_schedule([1, 2, 3], 7, "sequential", 0) == [1, 2, 3, 1, 2, 3, 1]
    shuffled = build_schedule([1, 2, 3], 7, "shuffled", 0)
    assert sorted(shuffled[:3]) == [1, 2, 3] and sorted(shuffled[3:6]) == [1, 2, 3] and len(shuffled) == 7
    random_a = build_schedule([1, 2, 3], 20, "random", 5)
    assert random_a == build_schedule([1, 2, 3], 20, "random", 5)
    assert random_a != build_schedule([1, 2, 3], 20, "random", 6)
    assert set(random_a) <= {1, 2, 3}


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


def test_run_block_reuses_preview_and_records_matching_identity(tmp_path, run_block):
    settings = ExperimentSettings("test", SessionSettings(operator="policy", suite="libero_goal"))
    preview = {"observation": "preview"}
    seen = []

    def show_scene(spec):
        seen.append(spec)
        return preview

    def rollout(session, **kwargs):
        assert kwargs["initial_observation"] is preview
        assert kwargs["trial_spec"] == seen[-1]

    runs = [
        run_block(FakeSession(show_scene=show_scene, rollout=rollout), settings, [0, 0], tmp_path / block)
        for block in ("a", "b")
    ]
    assert seen[:2] == seen[2:]
    assert [r["pair_id"] for r in runs[0]] == [r["pair_id"] for r in runs[1]]
    with np.load(tmp_path / "a" / "trial_000.npz") as z:
        assert str(z["pair_id"]) == runs[0][0]["pair_id"]
        assert str(z["initial_state_hash"]) == "verified-state"


def test_show_scene_passes_explicit_reset_without_consuming_another_state():
    calls, published = [], []
    observation = {"pixels": {"image": np.arange(12, dtype=np.uint8).reshape(1, 2, 2, 3)}}

    def reset(**kwargs):
        calls.append(kwargs)
        return observation, {}

    session = Session.__new__(Session)
    session.vec_env = SimpleNamespace(reset=reset)
    session.view = SimpleNamespace(stream=SimpleNamespace(publish=published.append))
    session.settings = SimpleNamespace(environment=None)
    spec = TrialSpec.for_schedule([0], "libero_goal", seed=7, state_counts={0: 50})[0]
    assert session.show_scene(spec) is observation
    assert calls == [{"seed": spec.env_seed, "options": {"init_state_id": spec.init_state_id}}]
    np.testing.assert_array_equal(published[0], observation["pixels"]["image"][0][::-1, ::-1])
    # a trial with a layout on a shared environment: the env lays it out and takes the trial's task as its goal
    session.settings = SimpleNamespace(environment=1)
    laid = replace(spec, task_id=8, layout_seed=5, assignment=(1, 0))
    session.show_scene(laid)
    assert calls[-1]["options"] == {
        "init_state_id": laid.init_state_id,
        "layout_seed": 5,
        "assignment": [1, 0],
        "goal_task_id": 8,
    }


@pytest.mark.parametrize("chunk_steps,update_steps,delay,steps", [(1, None, 0, 2), (10, 20, 4, 31)])
def test_rollout_keeps_preview_state_and_separates_operator_policy_randomness(
    monkeypatch, chunk_steps, update_steps, delay, steps
):
    import session as session_module
    from config import SessionSettings

    preview = {"pixels": {"image": np.zeros((1, 2, 2, 3), dtype=np.uint8)}}
    monkeypatch.setattr(session_module, "preprocess_observation", lambda obs: dict(obs))
    spec = TrialSpec.for_schedule([0], "libero_goal", seed=7, state_counts={0: 50})[0]

    def run(operator_draws):
        actions = []
        query_steps, query_seeds, delivered = [], [], []

        def step(action):
            actions.append(action.copy())
            return preview, np.array([0.0]), np.array([False]), np.array([False]), {}

        def unexpected_reset(**kwargs):
            raise AssertionError("The prepared preview must not be reset again")

        session = Session.__new__(Session)
        session.settings = SessionSettings(n_action_steps=chunk_steps, operator="policy")
        session.mode = "policy"
        session.operator = PolicyOperator(chunk_steps, PolicyOperatorSettings(update_steps, delay))
        session.operator.refresh(np.ones((1, 7)), step=100)  # prior trial must be discarded
        session.chain = TeleopChain(KeyboardReader(clock=lambda: 0.0))
        session.view = SimpleNamespace(
            stream=SimpleNamespace(publish=lambda frame: None, set_status=lambda **kwargs: None)
        )
        session.vec_env = SimpleNamespace(
            reset=unexpected_reset,
            step=step,
            envs=[SimpleNamespace(render=lambda: preview["pixels"]["image"][0])],
        )

        def refresh_operator(obs, step=0):
            query_steps.append(step)
            query_seeds.append(torch.initial_seed())
            torch.rand(operator_draws)
            session.operator.refresh(np.full((1, 7), 0.25 + step / 100), step=step)

        session.refresh_operator = refresh_operator
        session.mode_label = lambda: "test"
        session.metrics = lambda: {}
        session.autocast_ctx = session_module.nullcontext()
        identity = lambda value: value  # noqa: E731
        cached_action = None

        def select_action(obs):
            nonlocal cached_action
            if len(actions) % chunk_steps == 0:
                cached_action = torch.rand(1, 7)
            delivered.append(session.operator.translation)
            return cached_action

        session._rollout_kwargs = lambda: {
            "policy": SimpleNamespace(reset=lambda: None, select_action=select_action),
            "action_hook": None,
            "preprocessor": identity,
            "postprocessor": identity,
            "env_preprocessor": identity,
            "env_postprocessor": identity,
        }
        result = session.rollout(
            "do something", initial_observation=preview, trial_spec=spec, max_steps=steps
        )
        assert result.steps == steps
        assert query_steps == list(range(0, steps, update_steps or chunk_steps))
        assert query_seeds == [(spec.operator_seed + i) % 2**32 for i in range(len(query_steps))]
        for step, command in enumerate(delivered):
            ready = [q for q in query_steps if q + delay <= step]
            np.testing.assert_allclose(command, 0.25 + ready[-1] / 100 if ready else 0)
        return np.stack(actions)

    a, b = run(1), run(100)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a[0], a[chunk_steps])  # consecutive chunks receive different draws


@pytest.mark.parametrize(
    "mode,rests", [("shared_flow_reversal_steering", True), ("policy", True), ("teleop", False)]
)
def test_the_operator_lets_go_unless_it_drives_the_robot_alone(monkeypatch, mode, rests):
    """The rollout shows the let-go operator every executed action: under a steering arm, or watching the policy
    alone (a calibration), it rests for the next chunk once the robot heads where it means; under teleop nothing
    else moves the robot, so it keeps pushing."""
    import session as session_module
    from config import SessionSettings

    preview = {"pixels": {"image": np.zeros((1, 2, 2, 3), dtype=np.uint8)}}
    monkeypatch.setattr(session_module, "preprocess_observation", lambda obs: dict(obs))
    session = Session.__new__(Session)
    session.settings = SessionSettings(n_action_steps=2, operator="policy")
    session.mode = mode
    session.operator = PolicyOperator(2, PolicyOperatorSettings(let_go_cosine=0.5))
    session.chain = TeleopChain(KeyboardReader(clock=lambda: 0.0))
    session.view = SimpleNamespace(
        stream=SimpleNamespace(publish=lambda frame: None, set_status=lambda **kwargs: None)
    )
    session.vec_env = SimpleNamespace(
        step=lambda action: (preview, np.array([0.0]), np.array([False]), np.array([False]), {})
    )
    plan = torch.zeros(1, 2, 7)
    plan[..., 0] = 0.6  # the operator means +x
    monkeypatch.setattr(Session, "task_description", property(lambda self: "the task"))
    session.operator_mean, session.operator_std = np.zeros(7), np.ones(7)
    session.policy_chunk = lambda observation, prompt: plan
    session.chunk_command = lambda: None
    session.mode_label = lambda: "test"
    session.metrics = lambda: {}
    session.autocast_ctx = session_module.nullcontext()
    delivered = []

    def select_action(obs):
        delivered.append(session.operator.translation)
        return torch.tensor([[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]])  # the robot heads +x

    identity = lambda value: value  # noqa: E731
    session._rollout_kwargs = lambda: {
        "policy": SimpleNamespace(reset=lambda: None, select_action=select_action),
        "action_hook": None,
        "preprocessor": identity,
        "postprocessor": identity,
        "env_preprocessor": identity,
        "env_postprocessor": identity,
    }
    session.rollout("do something", initial_observation=preview, max_steps=4)
    np.testing.assert_allclose(delivered[:2], [[0.6, 0.0, 0.0]] * 2)  # nothing executed yet: it pushes
    np.testing.assert_allclose(delivered[2:], [[0.0 if rests else 0.6, 0.0, 0.0]] * 2)
    np.testing.assert_allclose(
        session.operator_chunk, plan[0].numpy()
    )  # the chunk it meant, kept for calibration


def test_prompt_for():
    assert prompt_for("do something", "pick up the bowl") == "do something"
    assert prompt_for("task", "pick up the bowl") == "pick up the bowl"
    told = prompt_for("{task}, avoiding any obstacles", "put the bowl on the stove")
    assert told == "put the bowl on the stove, avoiding any obstacles"


def test_trial_recorder_rows_and_per_trial_reads(tmp_path):
    kb = KeyboardReader(clock=lambda: 0.0)
    kb.update({"ArrowUp"}, toggles=0)
    chain = TeleopChain(kb)
    chain.source.translation  # noqa: B018 -- a read before the trial must not count
    recorder = TrialRecorder(chain)
    obs = {"robot_state": {"eef": {"pos": np.zeros((1, 3)), "quat": np.zeros((1, 4))}}}
    chain.source.translation  # noqa: B018
    recorder(
        step=1,
        observation=obs,
        action=np.ones((1, 7)),
        reward=np.array([0.0]),
        terminated=np.array([False]),
        truncated=np.array([False]),
        info={},
    )
    recorder(
        step=2,
        observation={},
        action=np.zeros((1, 7)),
        policy_action=np.full((1, 7), 0.25),
        reward=np.array([1.0]),
        terminated=np.array([True]),
        truncated=np.array([False]),
        info={},
    )
    assert recorder.total_reads == 1
    assert [r["user_reads"] for r in recorder.rows] == [1, 0]
    assert np.isnan(recorder.rows[1]["eef_pos"]).all() and recorder.rows[1]["joint_pos"].shape == (7,)
    # The policy's own plan: given explicitly, else the action itself (nothing steered it).
    assert recorder.rows[0]["policy_translation"].tolist() == [1.0, 1.0, 1.0]
    assert recorder.rows[1]["policy_translation"].tolist() == [0.25, 0.25, 0.25]
    recorder.save(tmp_path / "t.npz", success=True, task_id=3)
    z = np.load(tmp_path / "t.npz")
    assert z["action"].shape == (2, 7) and bool(z["success"]) and int(z["task_id"]) == 3
    assert z["user_translation_raw"].shape == (2, 3) and z["terminated"].tolist() == [False, True]


def test_expand_blocks_names_and_sets():
    [single] = expand_blocks("study_users", [], None)
    assert single.name == "study_users" and single.sets == []
    [one] = expand_blocks("study_users", ["control.corruption=null"], None)
    assert one.name == "study_users_corruption-null"
    blocks = expand_blocks("study_users_lag", ["experiment.seed=1"], "control.n_reversal_steps=2, 4,10")
    assert [b.name for b in blocks] == [
        "study_users_lag_seed-1_n_reversal_steps-2",
        "study_users_lag_seed-1_n_reversal_steps-4",
        "study_users_lag_seed-1_n_reversal_steps-10",
    ]
    assert blocks[0].sets == ["experiment.seed=1", "control.n_reversal_steps=2"]
    with pytest.raises(ValueError, match="--sweep"):
        expand_blocks("x", [], "control.n_reversal_steps")
    # --name: an arm's own name in place of the file's and its settings' (a sweep still tells its blocks apart)
    [named] = expand_blocks("study_obstacles", ["control.tau=10", "control.ic_gain=1.5"], None, name="ft_fc")
    assert named.name == "ft_fc" and named.sets == ["control.tau=10", "control.ic_gain=1.5"]
    swept = expand_blocks("study_obstacles", ["control.ic_gain=1.5"], "control.tau=5,10", name="ft_fc")
    assert [b.name for b in swept] == ["ft_fc_tau-5", "ft_fc_tau-10"]


def test_summarize_scene_motion_picks_the_largest_change():
    from experiment import summarize_scene_motion

    start = {
        "object_names": ["bowl", "plate"],
        "object_pos": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        "articulation_names": ["cabinet_top", "cabinet_middle"],
        "articulation_qpos": np.array([0.0, 0.0]),
    }
    end = {
        "object_names": ["bowl", "plate"],
        "object_pos": np.array([[0.0, 0.0, 0.0], [1.0, 0.03, 0.0]]),
        "articulation_names": ["cabinet_top", "cabinet_middle"],
        "articulation_qpos": np.array([0.0, -0.15]),
    }
    summary = summarize_scene_motion(start, end)
    assert summary["mode"] == "cabinet_middle"
    assert summary["moved"] == pytest.approx({"plate": 0.03, "cabinet_middle": 0.15})
    assert summarize_scene_motion(start, start) == {"mode": None, "moved": {}}
    assert summarize_scene_motion(None, end) == {"mode": None, "moved": {}}


def test_trial_recorder_keeps_scene_rows_and_saves_them(tmp_path):
    from experiment import summarize_scene_motion

    recorder = TrialRecorder(TeleopChain(KeyboardReader(clock=lambda: 0.0)))
    common = {"observation": {}, "action": np.zeros((1, 7)), "reward": np.array([0.0]), "info": {}}

    def scene(x):
        return {
            "object_names": ["bowl"],
            "object_pos": np.array([[x, 0.0, 0.0]], dtype=np.float32),
            "articulation_names": ["drawer"],
            "articulation_qpos": np.array([0.0], dtype=np.float32),
        }

    recorder(step=1, terminated=np.array([False]), truncated=np.array([False]), scene=scene(0.0), **common)
    recorder(step=2, terminated=np.array([False]), truncated=np.array([False]), scene=None, **common)
    recorder(step=3, terminated=np.array([True]), truncated=np.array([False]), scene=scene(0.3), **common)
    assert recorder.scene_first["object_pos"][0, 0] == 0.0 and recorder.scene_last["object_pos"][0, 0] == 0.3
    assert summarize_scene_motion(recorder.scene_first, recorder.scene_last)["mode"] == "bowl"
    recorder.save(tmp_path / "t.npz", success=True)
    z = np.load(tmp_path / "t.npz")
    assert z["object_pos"].shape == (3, 1, 3) and np.isnan(z["object_pos"][1]).all()
    assert list(z["object_names"]) == ["bowl"] and z["articulation_qpos"].shape == (3, 1)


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


def _bare_session(control):
    """A Session without a policy or simulator, in the state `apply_control` leaves it."""
    session = Session.__new__(Session)
    session.chain = TeleopChain(KeyboardReader(clock=lambda: 0.0))
    session.adapter = AdapterModules(n_dims=None)
    session.policy = SimpleNamespace(config=SimpleNamespace(num_inference_steps=10))
    session.operator = object()  # a synthetic operator, so no SpaceMouse is looked for
    session.apply_control(control)
    return session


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


def test_run_block_records_empty_matrices_when_nothing_is_in_force(tmp_path, run_block):
    settings = _settings(tmp_path, "mode: shared_flow_control")
    in_force, saved = _run_block_recording_what_is_in_force(tmp_path, run_block, settings, n_trials=1)
    assert in_force == [(None, None)]
    record = saved[0]
    assert record["corruption_matrix"] is None and record["reversal_adapter_matrix"] is None
    assert record["translation_gain"] is None
    with np.load(tmp_path / "trial_000.npz") as z:  # loadable without pickle: NaN stands for "off"
        assert z["corruption_matrix"].shape == (3, 3) and np.isnan(z["corruption_matrix"]).all()
        assert z["reversal_adapter_matrix"].shape == (7, 7) and np.isnan(z["translation_gain"])


def test_apply_control_turns_the_translation_gain_on_and_off_with_the_block(tmp_path):
    session = _bare_session(_settings(tmp_path, f"mode: shared_flow_control, {GAINS}").session.control)
    assert session.chain.gain.gain == 0.25
    np.testing.assert_array_equal(session.chain.readout.matrix, np.diag([4.0, 1.0, 2.0]))
    fixed = _settings(tmp_path, "mode: shared_flow_control, corruption: {rotation_z_deg: 20}")
    session.apply_control(fixed.session.control)
    assert session.chain.gain.gain is None
    assert (session.chain.readout.rotation_noise, session.chain.readout.gripper_noise) == (0.0, 0.0)
    noisy = _settings(
        tmp_path, "mode: teleop, translation_noise: 0.5, rotation_noise: 0.04, gripper_noise: 1.0"
    )
    session.apply_control(noisy.session.control)  # the three parts of a command carry their own noise
    readout = session.chain.readout
    assert (readout.translation_noise, readout.rotation_noise, readout.gripper_noise) == (0.5, 0.04, 1.0)


def test_an_auto_gain_follows_a_live_corruption_change_but_a_number_does_not(tmp_path):
    session = _bare_session(
        _settings(tmp_path, "mode: shared_flow_control, translation_gain: auto").session.control
    )
    assert session.chain.gain.gain == 1.0
    session.chain.readout.matrix = np.diag([4.0, 1.0, 1.0])  # what the REPL's `corruption <file>` does
    assert "0.25" in session.refresh_translation_gain() and session.chain.gain.gain == 0.25
    session.chain.readout.matrix = None  # `corruption off`
    session.refresh_translation_gain()
    assert session.chain.gain.gain == 1.0
    session.apply_control(
        _settings(tmp_path, "mode: shared_flow_control, translation_gain: 0.2").session.control
    )
    session.chain.readout.matrix = np.diag([4.0, 1.0, 1.0])
    assert "0.2" in session.refresh_translation_gain() and session.chain.gain.gain == 0.2


def test_the_dry_run_description_states_the_corruption_and_the_gain_in_force(tmp_path):
    text = experiment._describe_block(_settings(tmp_path, f"mode: shared_flow_control, {GAINS}"))
    assert "corruption M = scale=literal" in text
    assert "translation gain: 0.25" in text


def test_first_occurrence_continues_a_tasks_states_where_a_shorter_run_stopped(tmp_path):
    counts = {0: 7, 1: 7}
    long = TrialSpec.for_schedule([0, 1] * 12, "libero_object", seed=3, state_counts=counts)
    later = TrialSpec.for_schedule(
        [0, 1] * 7, "libero_object", seed=3, state_counts=counts, first_occurrence=5
    )
    # each task's occurrences 5 to 11 of the long run, past the reshuffle at 7: same states, same seeds
    assert later == long[10:24]
    first = TrialSpec.for_schedule([0, 1] * 5, "libero_object", seed=3, state_counts=counts)
    assert first == long[:10]  # the default is unchanged
    assert not {s.metadata()["pair_id"] for s in first} & {s.metadata()["pair_id"] for s in later}
    assert {s.init_state_id for s in first[::2]}.isdisjoint(
        {s.init_state_id for s in later[:4:2]}
    )  # within a pass
    path = tmp_path / "split.yaml"
    path.write_text("experiment: {first_occurrence: 5}\noperator: policy\n")
    assert load_experiment_settings(path, {}).first_occurrence == 5
    assert load_experiment_settings(path, {}, ["experiment.first_occurrence=null"]).first_occurrence == 0
    with pytest.raises(ValueError, match="first_occurrence"):
        load_experiment_settings(path, {}, ["experiment.first_occurrence=-1"])


# ---------------------------------------------------------------- scenes with obstacles


def test_the_obstacle_studys_trials_are_the_recorded_list(monkeypatch):
    monkeypatch.setattr(Session, "initial_state_count", lambda suite, task: 50)
    study = CONFIG_DIR / "study_obstacles.yaml"
    schedule, specs = experiment.plan_trials(load_experiment_settings(study, {}))
    assert len(specs) == 64 and schedule == [1, 8] * 32
    # the first and last trial of the runs the paper reports
    assert asdict(specs[0]) == {
        "suite": "libero_goal",
        "task_id": 1,
        "init_state_id": 32,
        "env_seed": 3617613824,
        "policy_seed": 2923884472,
        "operator_seed": 3294102845,
        "input_noise_seed": 3546970015,
        "layout_seed": 1056748585,
        "assignment": (0, 1),
    }
    last = specs[-1]
    assert (last.task_id, last.init_state_id, last.policy_seed) == (8, 24, 2527158355)
    assert (last.layout_seed, last.assignment) == (1526217765, (0, 1))
    for stove, plate in zip(specs[::2], specs[1::2], strict=True):  # one scene, both destinations
        assert replace(stove, task_id=8) == plate
    for one, two in zip(
        specs[::4], specs[2::4], strict=True
    ):  # the obstacles swap places between the layouts
        assert one.init_state_id == two.init_state_id and {one.assignment, two.assignment} == {(0, 1), (1, 0)}
    # a smoke run takes the list's first trials; a list too short, or a trial of a task the scene does not name,
    # is refused before anything runs
    assert experiment.plan_trials(load_experiment_settings(study, {"n_trials": 4}))[1] == specs[:4]
    with pytest.raises(ValueError, match="64"):
        experiment.plan_trials(load_experiment_settings(study, {"n_trials": 65}))
    with pytest.raises(ValueError, match="task 8"):
        experiment.plan_trials(load_experiment_settings(study, {}, sets=["scene.task_ids=[1]"]))


SHARED_SCENE = (
    "scene: {suite: libero_goal, task_ids: [1, 8], environment: 1, "
    "shapes: {post: {radius: 0.03, geoms: [{type: cylinder, size: [0.03, 0.05]}]}}, "
    "obstacles: [{name: post, shape: post, at: [0, 0]}]}\n"
    "experiment: {n_trials: 4, task_order: sequential}\n"
)


def test_a_shared_environment_runs_each_drawn_scene_once_per_task(monkeypatch, tmp_path):
    monkeypatch.setattr(Session, "initial_state_count", lambda suite, task: 50)
    path = tmp_path / "c.yaml"
    path.write_text(SHARED_SCENE)
    schedule, specs = experiment.plan_trials(load_experiment_settings(path, {}))
    assert schedule == [1, 8, 1, 8]
    assert replace(specs[0], task_id=8) == specs[1] and replace(specs[2], task_id=8) == specs[3]
    assert specs[0].init_state_id != specs[2].init_state_id and specs[0].layout_seed != specs[2].layout_seed
    assert specs[0].layout_seed is not None and specs[0].assignment is None
    # the scenes are the environment's task's: its states and the seeds a plain run of that task draws
    plain = TrialSpec.for_schedule([1, 1], "libero_goal", 0, {1: 50})
    assert [replace(s, layout_seed=None) for s in specs[::2]] == plain
    # a layout does not change which trial pairs with which across arms
    assert specs[0].metadata()["pair_id"] == plain[0].metadata()["pair_id"]
    assert "layout_seed" in specs[0].metadata() and "layout_seed" not in plain[0].metadata()
    with pytest.raises(ValueError, match="multiple"):
        experiment.plan_trials(load_experiment_settings(path, {"n_trials": 3}))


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


def test_the_policy_alone_runs_through_a_loaded_task_module(tmp_path):
    """Mode `policy` executes the policy itself, and with a task module loaded lerobot's `SteeringPolicy` in mode
    `none`: the policy's own chunk through the module (an arm that is told the destination instead of steered)."""
    from lerobot.policies.steering import SteeringPolicy

    base = SimpleNamespace(
        config=SimpleNamespace(
            num_inference_steps=10, chunk_size=50, max_action_dim=32, n_action_steps=10, device="cpu"
        ),
        predict_action_chunk=lambda batch, **hooks: None,
        reset=lambda: None,
    )
    session = Session.__new__(Session)
    session.settings = SessionSettings(policy_path="some/pi05")
    session.policy, session.policy_cfg = base, SimpleNamespace(type="pi05")
    session.postprocessor = session.preprocessor = None
    session.env_preprocessor = session.env_postprocessor = None
    session.chain = TeleopChain(KeyboardReader(clock=lambda: 0.0))
    session.adapter = AdapterModules(n_dims=None)
    session._steering = session._steering_fields = None
    session.operator = object()
    session.apply_control(_settings(tmp_path, "mode: policy").session.control)
    assert session._rollout_kwargs()["policy"] is base
    session.adapter.task = torch.nn.Identity()  # a loaded task module
    told = session._rollout_kwargs()["policy"]
    assert isinstance(told, SteeringPolicy) and told.config.mode == "none"
    assert told.adapter is session.adapter and told.base_policy is base and session.metrics() == {}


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


class _TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.action_in_proj = torch.nn.Linear(2, 2)  # of the action expert
        self.model.backbone = torch.nn.Linear(2, 2)  # not of it

    def action_expert_parameters(self):  # as pi0.5 names its own
        return {name: p for name, p in self.named_parameters() if name.startswith("model.action_in_proj.")}


def test_a_fine_tuned_expert_executes_while_the_operator_keeps_the_checkpoint(tmp_path):
    session = Session.__new__(Session)
    session.policy = session.operator_policy = checkpoint = _TinyPolicy()
    session.policy_path, session.action_expert, session._steering = "tiny", None, object()
    expert = {name: torch.full_like(p, 7.0) for name, p in checkpoint.action_expert_parameters().items()}
    torch.save(expert, tmp_path / "expert.pt")
    before = checkpoint.model.action_in_proj.weight.clone()
    session.set_action_expert(tmp_path / "expert.pt")
    assert session.operator_policy is checkpoint and session.policy is not checkpoint
    assert session._steering is None  # built again over the executing policy
    assert (session.policy.model.action_in_proj.weight == 7).all()
    torch.testing.assert_close(checkpoint.model.action_in_proj.weight, before)  # the operator's is untouched
    assert session.policy.model.backbone.weight is checkpoint.model.backbone.weight  # shared, not copied
    session.set_action_expert(None)
    assert session.policy is checkpoint and session.action_expert is None
    torch.save({"model.backbone.weight": before}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="action expert"):
        session.set_action_expert(tmp_path / "other.pt")


def test_a_trial_list_runs_whole_unless_the_command_line_asks_for_fewer(tmp_path):
    rows = [asdict(spec) for spec in TrialSpec.for_schedule([1, 1, 1], "libero_goal", 0, {1: 50})]
    (tmp_path / "three.json").write_text(json.dumps(rows))
    path = tmp_path / "c.yaml"
    path.write_text(
        f"extends: {CONFIG_DIR / 'base.yaml'}\nexperiment: {{trials: {tmp_path / 'three.json'}}}\n"
        "scene: {task_ids: [1]}\n"
    )
    assert load_experiment_settings(path, {}).n_trials == 3  # the list, not base.yaml's 10 trials
    assert load_experiment_settings(path, {"n_trials": 2}).n_trials == 2
    assert load_experiment_settings(path, {}, sets=["experiment.n_trials=1"]).n_trials == 1
    assert len(experiment.plan_trials(load_experiment_settings(path, {}))[1]) == 3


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
