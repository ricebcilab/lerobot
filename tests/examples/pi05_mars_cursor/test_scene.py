"""The env's pictures: the overhead render, and the frame each of the sampler's samples reads."""

import hashlib

import numpy as np
import pytest
import torch
from cursor_sa.demos import DemoSampler, frame_steps, make_demos
from cursor_sa.policy import FlowPolicy

from lerobot.envs.cursor import (
    RENDER_PALETTE,
    SCENE_SIZE,
    TaskConfig,
    obstacle_spec,
    render_layouts,
    sample_layouts,
)

DISC = {"kind": "disc", "radius": 0.08, "along": 0.5}
RING = {"kind": "ring", "around": "goal", "gap_away_from_start": [150, 165]}


def _layouts(n=3, spec=None, seed=4, reach=(0.3, 0.5)):
    cfg = TaskConfig(min_reach=reach[0], max_reach=reach[1], obstacle=obstacle_spec(spec))
    return sample_layouts(np.random.default_rng(seed), n, 4, cfg)


def test_render_draws_discs_walls_and_targets_and_never_the_goal():
    lay = _layouts(2, DISC)
    img = render_layouts(lay, size=SCENE_SIZE)
    assert img.shape == (2, 3, SCENE_SIZE, SCENE_SIZE) and img.dtype == np.uint8
    x, y, _ = lay.real_obstacles(0)[0]
    assert tuple(img[0, :, int(y * SCENE_SIZE), int(x * SCENE_SIZE)]) == RENDER_PALETTE["obstacle"]
    assert tuple(img[0, :, 2, 2]) == RENDER_PALETTE["bg"]  # a corner is background
    gx, gy = (lay.goal_pos[0] * SCENE_SIZE).astype(int)
    ox, oy = (lay.targets[0, (lay.goal[0] + 1) % 4] * SCENE_SIZE).astype(int)
    assert (
        tuple(img[0, :, gy, gx]) == tuple(img[0, :, oy, ox]) == RENDER_PALETTE["target_fill"]
    )  # the goal is any target
    no_obstacle = render_layouts(_layouts(1))
    assert not (no_obstacle == np.array(RENDER_PALETTE["obstacle"])[None, :, None, None]).all(1).any()
    wall = _layouts(
        1, {"kind": "wall", "along": 0.5, "gap": 0.16, "gap_offset": 0.14, "radius": 0.015, "extent": 0.4}
    )
    img = render_layouts(wall).astype(int)
    for x, y, _ in wall.real_obstacles(0)[
        ::3
    ]:  # along the wall every disc centre is well darker than the background
        assert img[0, :, int(y * SCENE_SIZE), int(x * SCENE_SIZE)].mean() < 128
    ring = render_layouts(_layouts(4, RING, seed=0, reach=(0.35, 0.5)))  # the pixels as they were
    assert (
        hashlib.sha256(ring.tobytes()).hexdigest()
        == "6f2b3fdd5379ee5b294c7ef59a09f1b031f83805eb538c8e6acbcef9c2decf5b"
    )


def test_the_sampler_reads_each_samples_own_frame():
    demo, step, start = frame_steps(np.array([5, 0, 4, 1]), 2)
    assert (
        demo.tolist() == [0, 0, 0, 2, 2, 3]
        and step.tolist() == [0, 2, 4, 0, 2, 0]
        and start.tolist() == [0, 3, 3, 5]
    )
    assert frame_steps(np.array([3]), 1)[1].tolist() == [0, 1, 2]
    rng, task, policy = np.random.default_rng(0), TaskConfig(min_reach=0.35, max_reach=0.5), FlowPolicy()
    lay = sample_layouts(rng, 6, 4, task)
    actions, lengths = make_demos(rng, lay, task)
    demo, step, start = frame_steps(lengths, 2)
    tokens = torch.stack([torch.as_tensor(demo), torch.as_tensor(step)], -1).float()[
        :, None
    ]  # each frame names itself
    args = (lay, actions, lengths, policy.horizon, policy.hist, "cpu")
    sampler = DemoSampler(*args, frames={"vlm_views": (tokens, start, 2)})
    obs, _, i, k = sampler.sample(512, indexed=True)
    assert (k % 2 == 0).all() and (k < sampler.lengths[i]).all() and set(k.tolist()) >= {0, 2, 4}
    got = obs["scene"]["vlm_views"][:, 0]
    assert torch.equal(got[:, 0].long(), i) and torch.equal(got[:, 1].long(), k)
    torch.testing.assert_close(obs["pos"], sampler.pos[i, k])
    plain = DemoSampler(*args)
    assert "scene" not in plain.sample(8)[0]
    torch.manual_seed(5)
    a = plain.sample(64, indexed=True)
    torch.manual_seed(5)
    b = DemoSampler(*args, frames=None).sample(64, indexed=True)
    assert torch.equal(a[3], b[3]) and (a[3] % 2 == 1).any()  # no frames: every step, the same draws
    with pytest.raises(ValueError):
        DemoSampler(*args, frames={"a": (tokens, start, 2), "b": (tokens, start, 4)})
