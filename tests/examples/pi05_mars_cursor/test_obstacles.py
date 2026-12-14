"""Obstacle tasks: the collision outcome and the waypoint planner."""


import numpy as np
import pytest


from cursor_sa.analysis import trial_metrics
from lerobot.envs.cursor import (CursorEnv, Layouts, TaskConfig, plan_route, segment_distance)
from cursor_sa.records import OUTCOMES, outcome_of, summarize

DISC = {"kind": "disc", "radius": 0.04, "along": 0.5, "offset": 0.05}
WALL = {"kind": "wall", "along": 0.5, "gap": 0.16, "gap_offset": 0.14}
STUDY = dict(min_reach=0.35, max_reach=0.5)
GRID_DISC = {"kind": "disc", "radius": 0.08, "along": 0.5, "offset": [0.012, 0.024]}
GRID_WALL = {"kind": "wall", "along": 0.5, "gap": 0.16, "gap_offset": 0.14, "radius": 0.015, "extent": 0.4}
RING_GOAL = {"kind": "ring", "around": "goal", "gap_away_from_start": [150, 165]}
RING_START = {"kind": "ring", "around": "start", "gap_away_from_goal": [150, 165]}


def _one(start, goal, obstacles, extra_targets=()):
    """A single-trial layout with the goal first."""
    targets = np.array([goal, *extra_targets], float)[None]
    obstacles = np.array(obstacles, float).reshape(1, -1, 3)
    return Layouts(np.array([start], float), targets, np.ones(targets.shape[:2], bool), np.array([0]),
                   obstacles, np.ones(obstacles.shape[:2], bool))


def _lateral(points, start, goal):
    """Signed distance of points across the reach (+ left)."""
    u = (goal - start) / np.linalg.norm(goal - start)
    return (points - start) @ np.array([-u[1], u[0]])


def test_collision_ends_the_trial_and_is_an_outcome():
    assert "collision" in OUTCOMES
    layouts = _one((0.2, 0.5), (0.8, 0.5), [[0.5, 0.5, 0.05]])
    env, path = CursorEnv(layouts, TaskConfig()), [layouts.start.copy()]
    while not env.done.all():
        env.step(np.array([[0.024, 0.0]]))
        path.append(env.pos.copy())
    assert env.collided[0] and env.selected[0] == -1 and env.steps[0] == env.t and env.t < 30
    assert env.pos[0, 0] < 0.5 and outcome_of(env, 0) == "collision"
    metrics = trial_metrics(env, np.stack(path, 1), layouts, TaskConfig())
    assert metrics["collision"][0] and not metrics["timeout"][0] and not metrics["success"][0]
    # a step that jumps across a thin disc still collides (segment test, not a point test); beside it, nothing
    for y, hit in ((0.5, True), (0.6, False)):
        env = CursorEnv(_one((0.45, 0.5), (0.8, 0.5), [[0.5, y, 0.01]]), TaskConfig())
        env.step(np.array([[0.1, 0.0]]))
        assert env.collided[0] == env.done[0] == hit
    recs = [dict(outcome="hit", duration_s=1.0), dict(outcome="collision", duration_s=0.5), dict(outcome="timeout", duration_s=5.0)]
    assert summarize(recs)["collision"] == pytest.approx(1 / 3)


def test_waypoints_route_around_discs_and_through_the_gap():
    start, goal = np.array([0.2, 0.5]), np.array([0.8, 0.5])
    np.testing.assert_array_equal(plan_route(start, goal, np.zeros((0, 3))), [goal])
    disc = np.array([[0.5, 0.5, 0.06]])
    path = plan_route(start, goal, disc, clearance=0.03)
    assert len(path) >= 2 and np.allclose(path[-1], goal)
    for p0, p1 in zip(np.vstack([start, path[:-1]]), path):
        assert segment_distance(p0, p1, disc[0, :2]) >= 0.09 - 1e-9
    # a start already inside the clearance zone still gets a finite route out
    inside = plan_route(np.array([0.43, 0.5]), goal, disc, clearance=0.03)
    assert np.isfinite(inside).all() and np.allclose(inside[-1], goal)
    # hysteresis: the hint keeps the side on a symmetric disc
    first = path[0]
    again = plan_route(start, goal, disc, clearance=0.03, hint=first * [1, -1] + [0, 1.0])  # the mirror image hint
    assert np.sign(again[0, 1] - 0.5) == -np.sign(first[1] - 0.5)
    # a wall with a gap: the route crosses the wall line inside the gap
    ys = np.arange(0.25, 0.751, 0.06)
    wall = np.array([[0.5, y, 0.03] for y in ys if not 0.56 < y < 0.72])
    pts = np.vstack([start, plan_route(start, goal, wall, clearance=0.03)])
    i = next(i for i in range(len(pts) - 1) if (pts[i, 0] - 0.5) * (pts[i + 1, 0] - 0.5) <= 0)
    y_cross = pts[i, 1] + (0.5 - pts[i, 0]) / (pts[i + 1, 0] - pts[i, 0]) * (pts[i + 1, 1] - pts[i, 1])
    assert 0.56 < y_cross < 0.72
