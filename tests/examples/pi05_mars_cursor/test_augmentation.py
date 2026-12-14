"""The rigid copies of the demonstrations (`augment_demos`): each copy is a rigid image of its original, and a copy
off the screen or without success is refused."""

import numpy as np
import pytest
from cursor_sa.demos import augment_demos, copy_rng, demo_positions, make_demos, replay

from lerobot.envs.cursor import (
    Layouts,
    TaskConfig,
    layouts_on_screen,
    obstacle_spec,
    sample_layouts,
)

STUDY = {"min_reach": 0.35, "max_reach": 0.5}
TASK = TaskConfig(
    **STUDY, obstacle=obstacle_spec({"kind": "disc", "radius": 0.04, "along": 0.5, "offset": 0.05})
)
FREE = TaskConfig(**STUDY)
DISC = "{kind: disc, radius: 0.08, along: 0.5}"
FIELDS = ("start", "targets", "mask", "goal", "obstacles", "obstacle_mask")


def _demos(task=TASK, n=6, seed=0):
    rng = np.random.default_rng(seed)
    lay = sample_layouts(rng, n, 4, task)
    return (lay, *make_demos(rng, lay, task))


def _one(start, goal, discs=()):
    """A one-trial layout from a start, a goal and optional discs (x, y, radius)."""
    discs = np.array(discs, float).reshape(1, -1, 3)
    mask = np.ones(discs.shape[:2], bool)
    start, goal = np.array([start], float), np.array([[goal]], float)
    return Layouts(start, goal, np.ones((1, 1), bool), np.array([0]), discs, mask)


def _lay():
    rng = np.random.default_rng(0)
    targets = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]], bool)
    discs = np.concatenate([rng.uniform(0.2, 0.8, (3, 2, 2)), rng.uniform(0.02, 0.08, (3, 2, 1))], 2)
    start, points = rng.uniform(0.2, 0.8, (3, 2)), rng.uniform(0.2, 0.8, (3, 4, 2))
    return Layouts(
        start, points, targets, np.array([0, 1, 2]), discs, np.array([[1, 1], [1, 0], [0, 0]], bool)
    )


def reach(a, b):
    return np.linalg.norm(a - b, axis=-1)


def test_copies_are_rigid_images_of_their_originals_and_the_originals_come_first():
    for task in (FREE, TASK):
        lay, actions, lengths = _demos(task)
        push = np.random.default_rng(2).normal(size=actions.shape)
        rng = np.random.default_rng(1)
        out, acts, lens, kept, moved = augment_demos(rng, lay, actions, lengths, 2, task, push=push)
        assert kept.dtype.kind == "i" and kept.sum() > 0 and (kept <= 2).all()
        assert len(out) == len(acts) == len(lens) == len(moved) == 6 + kept.sum()
        assert all(np.array_equal(getattr(out, name)[:6], getattr(lay, name)) for name in FIELDS)
        assert np.array_equal(acts[:6], actions) and np.array_equal(lens[:6], lengths)
        assert np.array_equal(moved[:6], push)
        env = replay(acts[6:], out[6:], task)
        assert env.success.all() and np.array_equal(lens[6:], env.steps)
        path = demo_positions(out[6:], acts[6:])  # the start plus the running sum of the actions
        assert np.array_equal(path[:, 1:], out[6:].start[:, None] + np.cumsum(acts[6:], 1))
        assert np.array_equal(path[:, 0], out[6:].start) and ((path >= 0) & (path <= 1)).all()
        assert layouts_on_screen(out[6:], margin=task.margin).all()
        origin = np.repeat(np.arange(6), kept)  # the copies come grouped by original, in original order
        copy, base = out[6:], lay[origin]
        assert np.allclose(reach(copy.start, copy.goal_pos), reach(base.start, base.goal_pos))
        assert np.allclose(np.linalg.norm(acts[6:], axis=-1), np.linalg.norm(actions[origin], axis=-1))
        # a rigid motion keeps dot products: per step, moved push . moved action == the original's
        dots = (push[origin] * actions[origin]).sum(-1)
        assert np.allclose((moved[6:] * acts[6:]).sum(-1), dots, atol=1e-9)
    for a, b in ((copy.start, base.start), (copy.goal_pos, base.goal_pos)):  # the disc where it was
        assert np.allclose(reach(a, copy.obstacles[:, 0, :2]), reach(b, base.obstacles[:, 0, :2]))
    assert np.array_equal(copy.obstacles[..., 2], base.obstacles[..., 2])
    assert augment_demos(np.random.default_rng(1), lay, actions, lengths, 2, task)[4] is None
    with pytest.raises(ValueError, match="push"):
        augment_demos(np.random.default_rng(1), lay, actions, lengths, 2, task, push=push[:3])


def test_a_copy_is_refused_off_the_screen_or_without_success():
    # a reach across the whole screen: few motions keep it on screen, so the copies run out short of k
    start, goal = np.array([0.02, 0.5]), np.array([0.98, 0.5])
    targets = np.array([[goal, (0.3, 0.2), (0.7, 0.2), (0.5, 0.8)]])
    lay = Layouts(start[None], targets, np.ones((1, 4), bool), np.array([0]))
    actions = np.concatenate([np.tile((goal - start) / 60, (1, 60, 1)), np.zeros((1, 30, 2))], 1)
    lengths = replay(actions, lay, FREE).steps
    out, acts, _, kept, _ = augment_demos(np.random.default_rng(0), lay, actions, lengths, 8, FREE, tries=1)
    assert lengths[0] < FREE.max_steps and kept[0] < 8 and len(out) == 1 + kept[0]
    # out to x = 0.96 and back to a goal beside the start: the layout has room to move, the path barely has
    start, far, goal = np.array([0.45, 0.5]), np.array([0.96, 0.5]), np.array([0.55, 0.5])
    leg = np.linspace(0, 1, 26)[None, :, None]
    legs = np.diff(leg * (far - start), axis=1), np.diff(leg * (goal - far), axis=1), np.zeros((1, 30, 2))
    actions = np.concatenate(legs, 1)
    lay = Layouts(start[None], goal[None, None], np.ones((1, 1), bool), np.array([0]))
    lengths = replay(actions, lay, FREE).steps
    out, acts, _, kept, _ = augment_demos(np.random.default_rng(0), lay, actions, lengths, 200, FREE, tries=1)
    path = demo_positions(out[1:], acts[1:])
    assert 0 < kept[0] < 200 and ((path >= 0) & (path <= 1)).all()
    lay, actions, lengths = _demos(FREE)  # layouts and path fit, but the cursor never moves: no copy succeeds
    still = augment_demos(np.random.default_rng(1), lay, np.zeros_like(actions), lengths, 2, FREE, tries=1)
    assert still[3].sum() == 0


def test_copies_drawn_per_demonstration_begin_with_a_smaller_sets_copies():
    """With a stream per demonstration (`copy_rng(..., per_demo=True)`) a demonstration's copies depend on it alone: the
    copies of a set's first demonstrations are those the smaller set of them gets, byte for byte (a smaller time
    budget's copies are rows its seed's largest budget already put in the store)."""
    lay, actions, lengths = _demos(TASK)
    big = augment_demos(copy_rng(3, 6, per_demo=True), lay, actions, lengths, 2, TASK)
    small = augment_demos(copy_rng(3, 4, per_demo=True), lay[:4], actions[:4], lengths[:4], 2, TASK)
    copies = int(small[3].sum())
    assert copies > 0 and np.array_equal(big[3][:4], small[3])
    rows = np.r_[0:4, 6 : 6 + copies]  # the four originals, then their copies
    assert all(getattr(big[0], name)[rows].tobytes() == getattr(small[0], name).tobytes() for name in FIELDS)
    assert big[1][rows].tobytes() == small[1].tobytes() and np.array_equal(big[2][rows], small[2])
