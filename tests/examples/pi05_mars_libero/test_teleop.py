import numpy as np
import pytest
import teleop
from teleop import (
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    KeyboardReader,
    PolicyOperator,
    PolicyOperatorSettings,
    ReadoutReader,
    TeleopChain,
)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Source:
    def __init__(self, translation=(0.0, 0.0, 0.0), gripper=GRIPPER_OPEN):
        self.translation = np.asarray(translation, dtype=np.float64)
        self.gripper = gripper


def test_noisy_reader_is_seeded_and_noises_an_idle_push_too():
    source = Source((0.5, 0.5, 0.5))
    a = ReadoutReader(source, translation_noise=0.1, rng=np.random.default_rng(1)).translation
    b = ReadoutReader(source, translation_noise=0.1, rng=np.random.default_rng(1)).translation
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, source.translation)
    source.translation = np.zeros(3)  # the operator rests: the readout still serves its noise
    rest = ReadoutReader(source, translation_noise=0.1, rng=np.random.default_rng(1)).translation
    np.testing.assert_allclose(rest, np.clip(0.1 * np.random.default_rng(1).normal(size=3), -1.0, 1.0))
    with pytest.raises(ValueError):
        ReadoutReader(source, translation_noise=-1)


def test_the_operator_lets_go_while_the_robot_heads_where_it_means():
    """With `let_go_cosine` the operator watches what the robot executed since its last update: heading with its
    new intent at that cosine or more, it rests (zero translation and rotation) until the next update; off course
    it pushes again; `may_rest=False` (teleop: nothing else moves the robot) and the default always push."""
    op = PolicyOperator(10, PolicyOperatorSettings(let_go_cosine=0.5))
    chunk = np.zeros((10, 7))
    chunk[:, 0], chunk[:, 3] = 0.6, 0.1  # the intent: +x, with a little rotation
    op.refresh(chunk, step=0)  # nothing executed yet: it pushes
    np.testing.assert_allclose(op.translation, [0.6, 0.0, 0.0])
    assert not op.resting

    def execute(direction):
        for _ in range(10):
            op.observe(np.array([*direction, 0.0, 0.0, 0.0, -1.0]))

    execute([0.5, 0.2, 0.0])  # on course (cosine 0.93)
    op.refresh(chunk, step=10)
    np.testing.assert_array_equal(op.translation, 0.0)
    np.testing.assert_array_equal(op.rotation, 0.0)
    np.testing.assert_allclose(op.oracle_translation, [0.6, 0.0, 0.0])  # the intent is still what it means
    assert op.resting
    execute([0.1, 0.5, 0.0])  # off course (cosine 0.20)
    op.refresh(chunk, step=20)
    np.testing.assert_allclose(op.translation, [0.6, 0.0, 0.0])
    assert not op.resting
    execute([0.5, 0.0, 0.0])
    op.refresh(chunk, step=30, may_rest=False)
    np.testing.assert_allclose(op.translation, [0.6, 0.0, 0.0])
    default = PolicyOperator(10)
    default.observe(np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
    default.refresh(chunk, step=10)
    np.testing.assert_allclose(default.translation, [0.6, 0.0, 0.0])
    with pytest.raises(ValueError, match="let_go_cosine"):
        PolicyOperatorSettings(let_go_cosine=1.5)


def test_teleop_chain_order_and_records():
    kb = KeyboardReader(clock=lambda: 0.0)
    kb.update({"ArrowRight"}, toggles=0)  # full push right at half speed
    chain = TeleopChain(kb, translation_noise=0.0)
    chain.readout.matrix = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    served = chain.source.translation
    raw = chain.raw.last_translation
    assert chain.served.reads == 1 and chain.raw.reads == 1
    np.testing.assert_allclose(served, chain.readout.matrix @ raw)
    assert chain.spacemouse is None
    assert chain.combined.sources == [kb]


def test_policy_operator_averages_the_executed_prefix_and_clips():
    op = teleop.PolicyOperator(n_action_steps=2)
    np.testing.assert_array_equal(op.translation, np.zeros(3))
    np.testing.assert_array_equal(op.rotation, np.zeros(3))
    assert op.gripper == GRIPPER_OPEN
    chunk = np.array(
        [
            [0.4, 0.0, 0.0, 0.2, 0, -0.4, 1.0],
            [0.8, 0.0, 0.0, 0.4, 0, -0.2, 1.0],
            [9.0, 9.0, 9.0, 9, 9, 9, -1.0],
        ]
    )
    op.refresh(chunk)
    np.testing.assert_allclose(op.translation, [0.6, 0.0, 0.0])
    np.testing.assert_allclose(op.rotation, [0.3, 0.0, -0.3])  # the whole command: the hand's turn too
    assert op.gripper == GRIPPER_CLOSE
    op.refresh(np.array([[2.0, -3.0, 0.0, 0, 5.0, 0, -1.0]]))
    np.testing.assert_allclose(op.translation, [1.0, -1.0, 0.0])
    np.testing.assert_allclose(op.rotation, [0.0, 1.0, 0.0])
    assert op.gripper == GRIPPER_OPEN


def test_operator_delays_snapshots_holds_continuous_commands_and_resets():
    op = teleop.PolicyOperator(10, teleop.PolicyOperatorSettings(update_every_steps=20, delay_steps=4))
    assert [step for step in range(41) if op.should_refresh(step)] == [0, 20, 40]
    chunk = np.array([[0.25, -0.37, 0.15, 0, 0, 0, 1]])
    op.refresh(chunk, step=0)
    chunk[:] = 0  # pending commands retain the earlier observation's intent
    op.advance(3)
    np.testing.assert_array_equal(op.translation, 0)
    assert op.gripper == GRIPPER_OPEN and op.command_age_steps == -1
    op.advance(4)
    np.testing.assert_allclose(op.translation, [0.25, -0.37, 0.15])
    assert op.gripper == GRIPPER_CLOSE and op.command_age_steps == 4
    op.refresh(np.array([[-0.5, 0, 0, 0, 0, 0, -1]]), step=20)
    op.advance(23)
    np.testing.assert_allclose(op.translation, [0.25, -0.37, 0.15])
    assert op.command_age_steps == 23
    op.advance(24)
    np.testing.assert_allclose(op.translation, [-0.5, 0, 0])
    assert op.command_age_steps == 4 and op.refreshes == 2
    op.refresh(np.ones((1, 7)), step=40)
    op.reset()
    op.advance(100)
    np.testing.assert_array_equal(op.translation, 0)
    assert op.command_age_steps == -1 and op.refreshes == 0 and op.gripper == GRIPPER_OPEN


# ---------------------------------------------------------------- translation gain: no clipping


def test_chain_with_translation_gain_never_clips_a_corruption():
    stick = Source()
    chain = TeleopChain(KeyboardReader(clock=lambda: 0.0))
    chain.combined.sources.insert(0, stick)
    rng = np.random.default_rng(0)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    pushes = rng.uniform(-1, 1, size=(200, 3))
    pushes = pushes[np.linalg.norm(pushes, axis=1) >= 0.5]  # clearly commanding, not idle
    turned = ReadoutReader.matrix_from_spec({"rotation_z_deg": 40}) @ np.diag([1.0, 3.0, 1.0])
    for matrix in (np.diag([4.0, 1.0, 2.0]), turned):
        longest = np.linalg.norm(matrix, 2)  # the most the corruption can lengthen a command
        chain.gain.gain = 1 / longest
        chain.readout.matrix = matrix
        for push in np.vstack([corners, np.eye(3), pushes]):
            stick.translation = push
            served = chain.source.translation
            raw = chain.raw.last_translation
            assert np.max(np.abs(served)) <= 1.0
            # what the policy is served is exactly M @ what was recorded as the operator's command
            np.testing.assert_allclose(served, chain.readout.matrix @ raw, atol=1e-12)
            # and that recorded command is the push itself, only shorter
            assert np.linalg.norm(raw) <= 1 / longest + 1e-12
            assert raw @ push == pytest.approx(np.linalg.norm(raw) * np.linalg.norm(push))


# ---------------------------------------------------------------- curl corruption
