#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Headless 2D cursor-reaching task with a variable number of targets.

Same rules as CursorControlTask in ../shared_autonomy_benchmark/task_env.py
(cursor += action + noise, clipped to the screen), but batched, in normalized
screen coordinates ([0, 1]^2), timed in steps rather than wall-clock seconds,
and with dwell selection: holding the cursor on any target for `dwell_steps`
selects that target and ends the trial.

Optionally the cursor has inertia and feels a curl force field (Shadmehr &
Mussa-Ivaldi 1994). The action then sets a commanded velocity u = action / dt,
and the cursor's velocity follows dv/dt = (u - v) / velocity_tau + curl * R v,
with R a 90-degree clockwise rotation. At steady state this turns the command
clockwise by atan(velocity_tau * curl) and scales the speed by
1 / sqrt(1 + (velocity_tau * curl)^2); the curl acts most while speeding up.

Optionally a task has obstacles: static discs placed relative to the line from
the cursor's start to the goal (`obstacle_spec`): one disc, a wall of discs with
a gap, or a ring of discs around the goal or the start with a gap facing away
from the reach. Touching one ends the trial (outcome `collision`).
`plan_route` routes around them; the simulated expert follows its route, and
the demonstrations follow the expert.
"""

import functools
import heapq
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from lerobot.teleoperators import readout

OBSTACLE_KINDS = ("disc", "wall", "ring", "clutter")
TARGET_CLEARANCE, START_CLEARANCE = 0.01, 0.03  # an obstacle keeps this far from a target's edge / the start
LANE = 0.1  # a disc leaves a lane this wide between itself and the screen edge on at least one side
SCREEN_EDGE = 0.01  # routes keep this far from the screen edge
ROUTE_CLEARANCE = 0.05  # a ring needs a route this clear of it (the expert's clearance)
AVOID_CLEARANCE = (
    0.01  # routes keep this far from the edge of a distractor target (crossing one briefly selects nothing)
)
RING_PATIENCE = 300  # starts a set of targets may refuse a ring before the targets are drawn again
GAP_PATIENCE = (
    200  # gap angles a start may refuse (a goal-free ring round the start) before the start is refused
)
CLUTTER_SPACING = 0.02  # clutter discs keep this far apart, edge to edge
CLUTTER_EDGE = 0.02  # clutter centres stay inside [CLUTTER_EDGE, 1 - CLUTTER_EDGE]^2
CLUTTER_DRAWS = 20_000  # draws to place one layout's clutter before its start is refused
GOAL_FREE_CLEARANCES = (0.05, 0.03, 0.015)  # a goal-free layout needs a route to every target at one of these
START_BATCH = 1024  # a goal-free layout's candidate starts are drawn this many at a time
# (start, targets, discs) -> keep the layout
LayoutCheck = Callable[[np.ndarray, np.ndarray, np.ndarray], bool]
TARGET_COLORS: tuple[
    tuple[str, tuple[int, int, int]], ...
] = (  # a goal-free task's target colours: name, RGB
    ("red", (220, 40, 40)),
    ("blue", (40, 90, 220)),
    ("green", (40, 170, 70)),
    ("yellow", (235, 200, 20)),
    ("purple", (150, 60, 190)),
    ("cyan", (20, 190, 210)),
)


@dataclass
class TaskConfig:
    dt: float = 0.02  # s per step (50 Hz, a typical BCI bin)
    target_radius: float = 0.05
    min_target_sep: float = 0.12  # center-to-center distance between targets
    min_reach: float = 0.2  # cursor start to goal, at least
    max_reach: float | None = None  # and at most (None: no limit)
    margin: float = 0.05  # targets and start stay this far from the screen edge
    dwell_steps: int = 15  # 0.3 s hold selects a target
    max_steps: int = 250  # 5 s timeout
    cursor_noise: float = 0.0  # std of Gaussian noise added to each cursor step
    velocity_tau: float = 0.0  # s; > 0 gives the cursor inertia (velocity follows the command)
    curl: float = 0.0  # 1/s; curl force field strength, + = clockwise (needs velocity_tau > 0)
    obstacle: dict | None = None  # a normalized obstacle spec (see obstacle_spec), or None
    goal_free: bool = (
        False  # the layout is drawn without the goal, every rule over every target (`goal_free_layout`)
    )
    palette: int = (
        0  # > 0: the targets get distinct colours, indices into TARGET_COLORS[:palette], drawn per trial
    )


@dataclass
class Layouts:
    """A batch of trial layouts. Target rows where mask is False are padding;
    obstacle rows where obstacle_mask is False too."""

    start: np.ndarray  # [B, 2] cursor start
    targets: np.ndarray  # [B, N, 2] target centers
    mask: np.ndarray  # [B, N] True for real targets
    goal: np.ndarray  # [B] index of the goal target
    obstacles: np.ndarray | None = None  # [B, K, 3] disc center x, y and radius
    obstacle_mask: np.ndarray | None = None  # [B, K] True for real discs
    scene: dict[str, np.ndarray] | None = None  # per-layout scene arrays, each [B, ...]; None when absent
    colors: np.ndarray | None = (
        None  # [B, N] int, each target's index into TARGET_COLORS (-1 on padding); None: plain
    )

    def __post_init__(self):
        if self.obstacles is None:
            self.obstacles = np.zeros((len(self.start), 0, 3))
        if self.obstacle_mask is None:
            self.obstacle_mask = np.zeros(self.obstacles.shape[:2], dtype=bool)

    def __len__(self):
        return len(self.start)

    def __getitem__(self, idx):
        return Layouts(
            self.start[idx],
            self.targets[idx],
            self.mask[idx],
            self.goal[idx],
            self.obstacles[idx],
            self.obstacle_mask[idx],
            None if self.scene is None else {k: v[idx] for k, v in self.scene.items()},
            None if self.colors is None else self.colors[idx],
        )

    @property
    def goal_pos(self):
        return self.targets[np.arange(len(self)), self.goal]

    def goal_mask(self):
        """[B, N] True at the goal target (the policy's goal flag)."""
        return np.arange(self.mask.shape[1])[None] == self.goal[:, None]

    def real_obstacles(self, b):
        """The discs of trial b, [k, 3]."""
        return self.obstacles[b, self.obstacle_mask[b]]

    def distractors(self, b, radius):
        """Trial b's non-goal targets as discs [m, 3]: a route around obstacles keeps clear of them,
        since lingering on one would select it."""
        pts = self.targets[b, self.mask[b] & ~self.goal_mask()[b]]
        return np.concatenate([pts, np.full((len(pts), 1), radius)], 1)

    def tile(self, k):
        """The whole batch k times over: trial i of copy j is row j * B + i."""
        return Layouts(
            np.tile(self.start, (k, 1)),
            np.tile(self.targets, (k, 1, 1)),
            np.tile(self.mask, (k, 1)),
            np.tile(self.goal, k),
            np.tile(self.obstacles, (k, 1, 1)),
            np.tile(self.obstacle_mask, (k, 1)),
            None
            if self.scene is None
            else {key: np.tile(v, (k,) + (1,) * (v.ndim - 1)) for key, v in self.scene.items()},
            None if self.colors is None else np.tile(self.colors, (k, 1)),
        )

    @staticmethod
    def concat(parts):
        """One batch from several, padding the target and obstacle rows to the widest."""

        def pad(a, n):
            return np.concatenate([a, np.zeros((a.shape[0], n - a.shape[1]) + a.shape[2:], a.dtype)], 1)

        n = max(p.mask.shape[1] for p in parts)
        k = max(p.obstacle_mask.shape[1] for p in parts)
        scenes = [p.scene for p in parts]
        scene: dict[str, np.ndarray] | None = None
        if any(sc is not None for sc in scenes):
            if any(sc is None for sc in scenes) or any(set(sc) != set(scenes[0]) for sc in scenes):
                raise ValueError("scene: some parts carry one and some do not")
            scene = {key: np.concatenate([sc[key] for sc in scenes]) for key in scenes[0]}
        colors: np.ndarray | None = None
        if any(p.colors is not None for p in parts):
            if any(p.colors is None for p in parts):
                raise ValueError("colors: some parts carry them and some do not")
            colors = np.concatenate(
                [np.pad(p.colors, ((0, 0), (0, n - p.colors.shape[1])), constant_values=-1) for p in parts]
            )
        return Layouts(
            np.concatenate([p.start for p in parts]),
            np.concatenate([pad(p.targets, n) for p in parts]),
            np.concatenate([pad(p.mask, n) for p in parts]),
            np.concatenate([p.goal for p in parts]),
            np.concatenate([pad(p.obstacles, k) for p in parts]),
            np.concatenate([pad(p.obstacle_mask, k) for p in parts]),
            scene,
            colors,
        )


# ---------------------------------------------------------------- rigid motions


def _rotations(angle: np.ndarray) -> np.ndarray:
    """[B, 2, 2] counter-clockwise rotation matrices for angles [B] in radians."""
    cos, sin = np.cos(angle), np.sin(angle)
    return np.stack([np.stack([cos, -sin], -1), np.stack([sin, cos], -1)], -2)


def move_layouts(layouts: Layouts, angle: np.ndarray, shift: np.ndarray, mirror: np.ndarray) -> Layouts:
    """Every point p of each layout becomes R(angle) (M(p) - c) + c + shift, with c the screen centre,
    M the mirror x -> 1 - x where `mirror` is set and R the counter-clockwise rotation: the start, the
    targets (padding rows too) and the disc centres move; radii, masks and the goal index are copied
    and the scene (which no longer matches) is dropped; the colours are kept. angle [B], shift [B, 2], mirror [B] bool."""
    centre = np.array([0.5, 0.5])
    rot = _rotations(np.asarray(angle, float))
    flip = np.where(np.asarray(mirror, bool), -1.0, 1.0)

    def move(points: np.ndarray) -> np.ndarray:  # [B, ..., 2]
        # the middle size given explicitly: a -1 cannot be inferred from an empty batch
        flat = points.reshape(len(points), int(np.prod(points.shape[1:-1])), 2) - centre
        flat = flat * np.stack([flip, np.ones_like(flip)], -1)[:, None]
        out = np.einsum("bij,bnj->bni", rot, flat) + centre + np.asarray(shift, float)[:, None]
        return out.reshape(points.shape)

    assert layouts.obstacles is not None and layouts.obstacle_mask is not None  # set by __post_init__
    obstacles = layouts.obstacles.copy()
    obstacles[..., :2] = move(layouts.obstacles[..., :2])
    return Layouts(
        move(layouts.start),
        move(layouts.targets),
        layouts.mask.copy(),
        layouts.goal.copy(),
        obstacles,
        layouts.obstacle_mask.copy(),
        colors=None if layouts.colors is None else layouts.colors.copy(),
    )


def move_actions(actions: np.ndarray, angle: np.ndarray, mirror: np.ndarray) -> np.ndarray:
    """Displacements [B, L, 2] under the motion of `move_layouts` (no shift): the x component is flipped
    where `mirror` is set, then every displacement is rotated by `angle` [B]."""
    flip = np.where(np.asarray(mirror, bool), -1.0, 1.0)
    flipped = actions * np.stack([flip, np.ones_like(flip)], -1)[:, None]
    return np.einsum("bij,blj->bli", _rotations(np.asarray(angle, float)), flipped)


def layouts_on_screen(layouts: Layouts, edge: float = SCREEN_EDGE, margin: float | None = None) -> np.ndarray:
    """[B] True where every real disc (centre plus and minus its radius) lies inside [edge, 1 - edge]^2 and the
    start and every real target inside [margin, 1 - margin]^2 (`margin` defaults to `edge`; the layout sampler keeps
    them `TaskConfig.margin` from the edge)."""
    margin = edge if margin is None else margin

    def inside(points: np.ndarray, bound: float) -> np.ndarray:  # [B, ..., 2] -> [B, ...]
        return ((points >= bound) & (points <= 1 - bound)).all(-1)

    assert layouts.obstacles is not None and layouts.obstacle_mask is not None  # set by __post_init__
    centres, radii = layouts.obstacles[..., :2], layouts.obstacles[..., 2:]
    discs = inside(centres - radii, edge) & inside(centres + radii, edge)
    return (
        inside(layouts.start, margin)
        & (inside(layouts.targets, margin) | ~layouts.mask).all(1)
        & (discs | ~layouts.obstacle_mask).all(1)
    )


# ---------------------------------------------------------------- obstacles


def obstacle_spec(spec: Any, where: str = "task.obstacle", goal_free: bool = False) -> dict[str, Any] | None:
    """A normalized obstacle spec, or None. Obstacles are placed relative to the reach (the line from the
    start to the goal): `along` is the fraction of the reach, `offset` the distance across it, `side`
    whether the side is drawn per trial (random) or always the left of the reach (fixed).

        {kind: disc, radius: r, along: a, offset: o, side: random}
        {kind: wall, along: a, gap: g, gap_offset: go, radius: 0.03, extent: 0.25, side: random}
        {kind: ring, around: goal, ring_radius: 0.14, radius: 0.02, gap: 0.16, gap_away_from_start: 180, side: random}
        {kind: ring, around: start, ring_radius: 0.14, radius: 0.02, gap: 0.16, gap_away_from_goal: 180, side: random}

    A wall is a row of touching discs across the reach, `extent` to each side, with a gap of width
    `gap` centered `gap_offset` across the line (on the drawn side). A ring is an arc of touching discs
    of radius `radius` on a circle of radius `ring_radius` around the goal or the start, open by `gap`
    (between the discs' edges). Round the goal its gap is turned `gap_away_from_start` degrees away from
    the start, to the drawn side: at 0 it faces the start, at 180 (the default) it faces directly away
    from it, behind the goal. Round the start it is turned `gap_away_from_goal` degrees away from the
    goal, alike. A disc's `offset` and a ring's `gap_away_from_start` or `gap_away_from_goal` may be a
    range [lo, hi], drawn per trial: an off-center disc or a turned gap makes one way round shorter, so
    the side to pass is part of the scene.

    `decoy: true` (any kind, default false) places the obstacle on a decoy reach instead: from the start to a
    non-goal target drawn per trial (`_layout`), so the obstacle no longer points at the goal; `decoy: any` places
    it on the reach to a target drawn uniformly over all of them, the goal among them, so its position carries no
    cue about the goal at all (training data for a module that must learn avoidance, not the goal's direction).
    Whether the layout is passable, and everything else, is still about the goal.

    `goal_free` (a `TaskConfig.goal_free` task, `goal_free_layout`): nothing may be placed about the goal, which is
    drawn after the layout. A disc is then placed on every target's reach, a ring `around: target` round every target
    (its gap turned `gap_away_from_start` degrees away from the start), a ring `around: start` with its gap facing a
    random direction (redrawn while any target's straight line from the start leaves through it; `gap_away_from_goal`
    must be left out) or, given `gap_away_from_targets`, turned that many degrees away from the targets, to the drawn
    side: away from their mean direction as seen from the start, whichever targets' straight lines it then leaves
    open. A goal-free ring may give `arc` in place of `gap`: the degrees of the circle its discs span (`arc: 180` is
    a half circle, the other half open). And a new kind,

        {kind: clutter, count: n, radius: r, within: w, start_clearance: c}

    n discs of radius r scattered uniformly within w of the start, every disc's edge at least c from the start
    (default START_CLEARANCE). A wall, `around: goal` and `decoy` are refused under
    `goal_free`; `clutter`, `around: target` and `arc` without it."""
    if spec is None:
        return None
    if not isinstance(spec, dict) or spec.get("kind") not in OBSTACLE_KINDS:
        raise ValueError(f"{where}: kind must be one of {OBSTACLE_KINDS}, got {spec!r}")
    # a ring's gap is turned away from the other end of its reach, and it is open by its gap or spans its arc
    turned, other = "gap_away_from_start", "gap_away_from_goal"
    if spec.get("around") == "start":
        turned, other = other, turned
    if spec["kind"] == "ring" and other in spec:
        raise ValueError(
            f"{where}: a ring round the {spec.get('around')} turns its gap by {turned}, not {other}"
        )
    if spec["kind"] == "ring" and "arc" in spec and "gap" in spec:
        raise ValueError(f"{where}: a ring is given by its gap or by its arc, not both")
    if "gap_away_from_targets" in spec and not (
        goal_free and spec["kind"] == "ring" and spec.get("around") == "start"
    ):
        raise ValueError(f"{where}: only a goal-free ring round the start takes gap_away_from_targets")
    table: dict[str, dict[str, Any]] = {  # each kind's keys and their defaults (None: required)
        "disc": {"radius": None, "along": None, "offset": 0.0, "side": "random", "decoy": False},
        "wall": {
            "along": None,
            "gap": None,
            "gap_offset": 0.0,
            "radius": 0.03,
            "extent": 0.25,
            "side": "random",
            "decoy": False,
        },
        "ring": {
            "around": None,
            "ring_radius": 0.14,
            "radius": 0.02,
            **({"arc": None} if "arc" in spec else {"gap": 0.16}),
            turned: 180.0,
            **({"gap_away_from_targets": None} if "gap_away_from_targets" in spec else {}),
            "side": "random",
            "decoy": False,
        },
        "clutter": {"count": None, "radius": None, "within": None, "start_clearance": START_CLEARANCE},
    }
    defaults = table[spec["kind"]]
    unknown = set(spec) - set(defaults) - {"kind"}
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)} for kind {spec['kind']}")
    out = {"kind": spec["kind"], **{k: spec.get(k, v) for k, v in defaults.items()}}
    for key, value in out.items():
        if value is None:
            raise ValueError(f"{where}: {key} is required for kind {spec['kind']}")
    if "decoy" in out and out["decoy"] != "any" and not isinstance(out["decoy"], bool):
        raise ValueError(f"{where}: decoy must be true, false or any, got {out['decoy']!r}")
    if "side" in out and out["side"] not in ("random", "fixed"):
        raise ValueError(f"{where}: side must be random or fixed, got {out['side']!r}")
    if "around" in out and out["around"] not in ("goal", "start", "target"):
        raise ValueError(f"{where}: around must be goal, start or target, got {out['around']!r}")
    if goal_free:
        if out["kind"] == "wall" or out.get("around") == "goal" or out.get("decoy", False) is not False:
            raise ValueError(
                f"{where}: a goal-free task places nothing about the goal (no wall, around goal or decoy)"
            )
        if out.get("around") == "start" and out["gap_away_from_goal"] != 180:
            raise ValueError(
                f"{where}: a goal-free ring round the start draws its gap's direction; leave gap_away_from_goal out"
            )
    elif out["kind"] == "clutter" or out.get("around") == "target" or "arc" in out:
        raise ValueError(
            f"{where}: clutter, rings round every target and a ring given by its arc need a goal-free task"
        )
    if out["kind"] == "clutter" and not (
        isinstance(out["count"], int) and not isinstance(out["count"], bool) and out["count"] > 0
    ):
        raise ValueError(f"{where}: count must be a positive integer, got {out['count']!r}")
    if "along" in out and not 0 < out["along"] < 1:
        raise ValueError(f"{where}: along must be in (0, 1), got {out['along']!r}")
    for key in ("radius", "gap", "extent", "ring_radius", "within"):
        if key in out and not out[key] > 0:
            raise ValueError(f"{where}: {key} must be positive, got {out[key]!r}")
    if "start_clearance" in out and not out["start_clearance"] >= 0:
        raise ValueError(f"{where}: start_clearance must be >= 0, got {out['start_clearance']!r}")
    # each a number, or a range [lo, hi] drawn per trial
    for key, top in (("offset", np.inf), (turned, 180.0), ("gap_away_from_targets", 180.0)):
        if key in out:
            value = out[key]
            ok = (isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= top) or (
                isinstance(value, (list, tuple)) and len(value) == 2 and 0 <= value[0] <= value[1] <= top
            )
            if not ok:
                raise ValueError(
                    f"{where}: {key} must be a number from 0 to {top} or a range [lo, hi] within that, got {value!r}"
                )
            out[key] = [float(v) for v in value] if isinstance(value, (list, tuple)) else float(value)
    if "arc" in out and not 0 < out["arc"] < 360:
        raise ValueError(f"{where}: a ring's arc must be above 0 and below 360 degrees, got {out['arc']!r}")
    if "gap" in out and out["kind"] == "ring" and not out["gap"] / 2 + out["radius"] < out["ring_radius"]:
        raise ValueError(f"{where}: a ring's gap/2 + radius must be below its ring_radius, got {out!r}")
    return {
        k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "count" else v)
        for k, v in out.items()
    }


def _draw(rng, value):
    """A spec value: the number itself, or a uniform draw from a range [lo, hi]."""
    return rng.uniform(*value) if isinstance(value, list) else value


def _ring_angles(spec):
    """Angles of a ring's discs from the axis of its gap: an arc from the gap's edge round to its other
    edge, discs at most 2 * radius apart (so they touch or overlap). The opening is exactly `gap` wide, or
    the discs' centers span `arc` degrees."""
    R, r = spec["ring_radius"], spec["radius"]
    # the centers span `arc` degrees, or the discs flanking the gap are gap + 2r apart, center to center
    edge = np.pi - np.radians(spec["arc"]) / 2 if "arc" in spec else np.arcsin((spec["gap"] / 2 + r) / R)
    n = int(np.ceil(R * (2 * np.pi - 2 * edge) / (2 * r) - 1e-9)) + 1
    return np.linspace(edge, 2 * np.pi - edge, n)


def obstacle_count(spec: dict[str, Any] | None, n_targets: int = 1) -> int:
    """Rows per layout the spec needs (its discs, dropped ones included); a spec placed on every target (a disc, a
    ring round every target: goal-free tasks pass their target count) needs its rows `n_targets` times."""
    if spec is None:
        return 0
    if spec["kind"] == "clutter":
        return int(spec["count"])
    if spec["kind"] == "disc":
        return n_targets
    if spec["kind"] == "ring":
        return len(_ring_angles(spec)) * (n_targets if spec["around"] == "target" else 1)
    return 2 * int(np.floor(spec["extent"] / (2 * spec["radius"]) + 1e-9)) + 1


def place_obstacles(rng, start, goal, spec):
    """The spec's discs for one reach: ([K, 3], mask [K], side). Dropped discs (a wall's gap) are masked out.
    A ring whose gap faces directly away (180 degrees, the default) draws no random number (it is symmetric about
    the reach)."""
    u = (goal - start) / np.linalg.norm(goal - start)
    n = np.array([-u[1], u[0]])
    r = spec["radius"]
    if spec["kind"] == "ring":
        center, away = (goal, u) if spec["around"] == "goal" else (start, -u)
        # the gap is turned away from the reach's other end; `turn` is what is left of that from directly away
        turned = spec["gap_away_from_goal" if spec["around"] == "start" else "gap_away_from_start"]
        sign, turn = 1.0, 0.0
        if turned != 180.0:
            sign = 1.0 if spec["side"] == "fixed" else (1.0 if rng.random() < 0.5 else -1.0)
            back = [180.0 - turned[1], 180.0 - turned[0]] if isinstance(turned, list) else 180.0 - turned
            turn = sign * np.radians(_draw(rng, back))
        ang = np.arctan2(away[1], away[0]) + turn + _ring_angles(spec)
        discs = np.concatenate(
            [
                center + spec["ring_radius"] * np.stack([np.cos(ang), np.sin(ang)], 1),
                np.full((len(ang), 1), r),
            ],
            1,
        )
        return discs, np.ones(len(ang), dtype=bool), sign
    sign = 1.0 if spec["side"] == "fixed" else (1.0 if rng.random() < 0.5 else -1.0)
    c0 = start + spec["along"] * np.linalg.norm(goal - start) * u
    if spec["kind"] == "disc":
        return np.array([[*(c0 + sign * _draw(rng, spec["offset"]) * n), r]]), np.ones(1, dtype=bool), sign
    k2 = (obstacle_count(spec) - 1) // 2
    across = np.arange(-k2, k2 + 1) * 2 * r
    keep = np.abs(across - sign * spec["gap_offset"]) >= spec["gap"] / 2 + r
    discs = np.concatenate([c0 + across[:, None] * n, np.full((len(across), 1), r)], 1)
    discs[~keep] = 0.0
    return discs, keep, sign


def _passable(obstacles, mask, start, pts, goal, sign, cfg):
    """Clear of the targets and the start, and passable: a disc leaves a lane on screen on at least
    one side of the reach; a wall's gap is on screen; a ring has a lane round it on screen and clear of
    the other targets on at least one side, and a route (`plan_route`, ROUTE_CLEARANCE)."""
    real, goal_pos = obstacles[mask], pts[goal]
    if not len(real):
        return True
    d_targets = np.linalg.norm(pts[None] - real[:, None, :2], axis=-1)
    d_start = np.linalg.norm(start - real[:, :2], axis=-1)
    clear = real[:, 2] + cfg.target_radius + TARGET_CLEARANCE
    if not ((d_targets >= clear[:, None]).all() and (d_start >= real[:, 2] + START_CLEARANCE).all()):
        return False
    spec = cfg.obstacle
    u = (goal_pos - start) / np.linalg.norm(goal_pos - start)
    n = np.array([-u[1], u[0]])
    on_screen = lambda p: bool(((p >= SCREEN_EDGE) & (p <= 1 - SCREEN_EDGE)).all())
    if spec["kind"] == "disc":
        c, r = real[0, :2], real[0, 2]
        return on_screen(c + (r + LANE) * n) or on_screen(c - (r + LANE) * n)
    if spec["kind"] == "wall":
        return on_screen(
            start + spec["along"] * np.linalg.norm(goal_pos - start) * u + sign * spec["gap_offset"] * n
        )
    # a ring, cheap first: a lane round it, from its gap to the far side, on screen and free on one side at least
    center = goal_pos if spec["around"] == "goal" else start
    away = (real[0, :2] + real[-1, :2]) / 2 - center  # toward the gap's mouth, between the arc's two ends
    away /= np.linalg.norm(away)
    across = np.array([-away[1], away[0]])
    rho = spec["ring_radius"] + spec["radius"] + ROUTE_CLEARANCE + SCREEN_EDGE
    phi = np.linspace(0.0, np.pi, 13)[:, None]
    others = np.delete(pts, goal, 0)
    free = lambda lane: (
        on_screen(lane)
        and bool(
            (
                np.linalg.norm(lane[:, None] - others[None], axis=-1) >= cfg.target_radius + AVOID_CLEARANCE
            ).all()
        )
    )
    if not any(
        free(center + rho * (np.cos(phi) * away + np.sin(phi) * side * across)) for side in (1.0, -1.0)
    ):
        return False
    avoid = np.concatenate([others, np.full((len(others), 1), cfg.target_radius)], 1)
    return plan_route(start, goal_pos, real, ROUTE_CLEARANCE, avoid=avoid) is not None


def segment_distance(p0, p1, c):
    """Distance from points c [..., 2] to the segments p0-p1 [..., 2] (broadcasting)."""
    p0, p1, c = np.asarray(p0, float), np.asarray(p1, float), np.asarray(c, float)
    d = p1 - p0
    dd = (d * d).sum(-1)
    tau = np.clip(((c - p0) * d).sum(-1) / np.where(dd > 0, dd, 1.0), 0.0, 1.0)
    return np.linalg.norm(c - (p0 + tau[..., None] * d), axis=-1)


def _visibility_graph(
    start: np.ndarray, goal: np.ndarray, obstacles: Any, clearance: float, n_angles: int, avoid: Any
) -> tuple[np.ndarray, Callable[[int], tuple[np.ndarray, np.ndarray]]] | None:
    """`plan_route`'s graph: (nodes [N, 2], the start node 0 and the goal node 1 among them, and `edges(i)`, node i's
    valid neighbours and the distance [N] to every node), or None when there are no discs. Node i's edges are computed
    when asked for: an edge is valid when it clears every inflated disc, except discs that already contain one of its
    endpoints."""
    obstacles = np.asarray(obstacles, float).reshape(-1, 3)
    if not len(obstacles):
        return None
    R = obstacles[:, 2] + clearance
    if avoid is not None and len(avoid):
        avoid = np.asarray(avoid, float).reshape(-1, 3)
        obstacles = np.concatenate([obstacles, avoid])
        R = np.concatenate([R, avoid[:, 2] + min(clearance, AVOID_CLEARANCE)])
    c = obstacles[:, :2]
    u = goal - start
    angles = np.arctan2(u[1], u[0]) + np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    ring = c[:, None] + (1.06 * R)[:, None, None] * np.stack([np.cos(angles), np.sin(angles)], -1)[None]
    nodes = np.concatenate([start[None], goal[None], ring.reshape(-1, 2)])
    inside = np.linalg.norm(nodes[:, None] - c[None], axis=-1) < R[None]  # [N, K] node inside inflated disc k
    keep: np.ndarray = np.ones(len(nodes), dtype=bool)
    keep[2:] = ~inside[2:].any(1) & ((nodes[2:] >= SCREEN_EDGE) & (nodes[2:] <= 1 - SCREEN_EDGE)).all(
        1
    )  # on screen, outside other discs
    nodes, inside = nodes[keep], inside[keep]  # the start and the goal stay nodes 0 and 1
    R2 = R**2

    def edges(i):
        d = nodes - nodes[i]  # [N, 2]
        rel = c - nodes[i]  # [K, 2]
        dd = np.maximum((d * d).sum(-1), 1e-12)[:, None]  # [N, 1]
        tau = np.clip((rel[None] * d[:, None, :]).sum(-1) / dd, 0.0, 1.0)  # [N, K]
        dist2 = ((rel[None] - tau[..., None] * d[:, None, :]) ** 2).sum(-1)  # [N, K]
        valid = ((dist2 >= R2) | (inside[i][None] | inside)).all(-1)
        valid[i] = False
        return np.flatnonzero(valid), np.linalg.norm(d, axis=-1)

    return nodes, edges


def _reaches(
    nodes: np.ndarray, edges: Callable[[int], tuple[np.ndarray, np.ndarray]], source: int, target: int
) -> bool:
    """Whether node `target` is reachable from node `source` along `edges`, searched best first (nearest to the target
    first): the same reachability as a shortest-path search over the same edges, usually after far fewer nodes."""
    seen: np.ndarray = np.zeros(len(nodes), dtype=bool)
    seen[source], heap = True, [(0.0, source)]
    while heap:
        _, i = heapq.heappop(heap)
        if i == target:
            return True
        for j in edges(i)[0]:
            if not seen[j]:
                seen[j] = True
                heapq.heappush(heap, (float(np.linalg.norm(nodes[j] - nodes[target])), int(j)))
    return False


def route_exists(
    start: Any, goal: Any, obstacles: Any, clearance: float = 0.03, n_angles: int = 12, avoid: Any = None
) -> bool:
    """Whether `plan_route` with these arguments finds a route, without finding the shortest: a search from the goal
    side first (edges taken both ways; when it runs out, as it does fast for a goal in a pocket, there is none), then
    a best-first search from the start over exactly the planner's edges."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    graph = _visibility_graph(start, goal, obstacles, clearance, n_angles, avoid)
    if graph is None:
        return True
    nodes, edges = graph
    return _reaches(nodes, edges, 1, 0) and _reaches(nodes, edges, 0, 1)


def plan_route(start, goal, obstacles, clearance=0.03, n_angles=12, hint=None, avoid=None):
    """Waypoints [W, 2] from the start to the goal around the discs `obstacles` [K, 3], the goal last, or
    None when there is no way through; the straight line when there are no discs. A visibility graph
    over the discs inflated by `clearance` (nodes on each inflated circle, laid out from the reach's
    direction, so a disc centered on the reach gives two mirror-image routes), shortest path by
    Dijkstra. `hint` (a previous first waypoint) penalizes first legs on the other side of the reach
    line, so a route does not flip sides between re-plans. `avoid` [M, 3] are further discs (the distractor targets) a route keeps AVOID_CLEARANCE clear
    of once it has to detour at all. A start (or goal) already inside an inflated disc ignores that disc."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    graph = _visibility_graph(start, goal, obstacles, clearance, n_angles, avoid)
    if graph is None:
        return np.array([goal])
    nodes, edges = graph
    u = goal - start
    side = u[0] * (nodes[:, 1] - start[1]) - u[1] * (nodes[:, 0] - start[0])  # > 0: left of the reach
    side = np.where(np.abs(side) > 1e-9, np.sign(side), 0.0)
    penalty = None
    if hint is not None:
        hint_side = np.sign(u[0] * (hint[1] - start[1]) - u[1] * (hint[0] - start[0]))
        penalty = (side != 0) & (hint_side != 0) & (side != hint_side)

    def edges_from(i):
        """Node i's valid edges and their weights (the first leg's side penalty from the start)."""
        reachable, weight = edges(i)
        if i == 0 and penalty is not None:
            weight[penalty] += 0.25
        return reachable, weight

    best, prev, done = np.full(len(nodes), np.inf), np.full(len(nodes), -1), np.zeros(len(nodes), bool)
    best[0], heap = 0.0, [(0.0, 0)]
    while heap:
        d0, i = heapq.heappop(heap)
        if done[i]:
            continue
        done[i] = True
        if i == 1:
            break
        reachable, weight = edges_from(i)
        for j in reachable:
            if d0 + weight[j] < best[j]:
                best[j], prev[j] = d0 + weight[j], i
                heapq.heappush(heap, (best[j], j))
    if not np.isfinite(best[1]):
        return None
    path, i = [], 1
    while i != 0:
        path.append(nodes[i])
        i = prev[i]
    return np.array(path[::-1])


def route_side(route, start, goal, tol=1e-6):
    """Which side of the reach a route passes on: "left", "right", or "straight" when its waypoints keep to
    the line (no detour); by the sign of the waypoint farthest from the line."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    u = (goal - start) / np.linalg.norm(goal - start)
    lateral = (np.asarray(route, float) - start) @ np.array([-u[1], u[0]])
    far = lateral[np.abs(lateral).argmax()]
    return "straight" if abs(far) <= tol else ("left" if far > 0 else "right")


def densify(points, spacing):
    """Points every `spacing` (at most) along the polyline `points` [W, 2], its first point left out and
    every later vertex kept."""
    out = []
    for p0, p1 in zip(points[:-1], points[1:]):
        k = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / spacing)))
        out.append(p0 + (np.arange(1, k + 1) / k)[:, None] * (p1 - p0))
    return np.concatenate(out) if out else points[1:]


# ---------------------------------------------------------------- layouts


def _ring_crowded(pts, goal, cfg):
    """True when a ring around the goal could not clear the other targets, whatever the start."""
    spec = cfg.obstacle
    if spec is None or spec["kind"] != "ring" or spec["around"] != "goal":
        return False
    reach = spec["ring_radius"] + spec["radius"] + cfg.target_radius + TARGET_CLEARANCE
    return bool((np.linalg.norm(np.delete(pts, goal, 0) - pts[goal], axis=1) < reach).any())


def _layout(rng, n, goal, cfg, max_tries=20_000, rounds=20):
    """n targets at least min_target_sep apart, a start clear of all of them with the goal within
    reach, and the task's obstacles clear of the targets and the start. Rejection sampling: up to
    max_tries starts per set of targets, and a set that admits none is redrawn, up to `rounds`
    times. Raises when the constraints cannot be met (too many targets for the spacing, an
    impossible reach, an obstacle that cannot fit). Without obstacles no extra random numbers are
    drawn, so layouts reproduce those of a task without them."""
    k, reach_ok = obstacle_count(cfg.obstacle), 0
    for _ in range(rounds):
        pts = np.empty((0, 2))
        for _ in range(max_tries):
            p = rng.uniform(cfg.margin, 1 - cfg.margin, 2)
            if np.all(np.linalg.norm(pts - p, axis=1) >= cfg.min_target_sep):
                pts = np.vstack([pts, p])
                if len(pts) == n:
                    break
        else:
            raise ValueError(f"cannot place {n} targets at least {cfg.min_target_sep} apart")
        if _ring_crowded(pts, goal, cfg):
            reach_ok += 1
            continue
        obstacles, mask = np.zeros((k, 3)), np.zeros(k, dtype=bool)
        refused = 0
        for _ in range(max_tries):
            s = rng.uniform(cfg.margin, 1 - cfg.margin, 2)
            d = np.linalg.norm(pts - s, axis=1)
            if not (
                cfg.min_reach <= d[goal] <= (np.inf if cfg.max_reach is None else cfg.max_reach)
                and d.min() >= 2 * cfg.target_radius
            ):
                continue
            reach_ok += 1
            if cfg.obstacle is not None:
                toward = goal  # the target the obstacle is placed for; `decoy` draws another below
                decoy = cfg.obstacle.get("decoy")
                if decoy == "any":  # uniform over the targets, the goal among them
                    toward = int(rng.integers(n))
                elif decoy:
                    if n < 2:
                        raise ValueError("decoy needs at least two targets")
                    d = int(rng.integers(n - 1))
                    toward = d if d < goal else d + 1
                obstacles, mask, sign = place_obstacles(rng, s, pts[toward], cfg.obstacle)
                if not _passable(obstacles, mask, s, pts, goal, sign, cfg):
                    refused += 1
                    if refused >= RING_PATIENCE and cfg.obstacle["kind"] == "ring":
                        break  # these targets hardly ever leave a way round a ring: draw new ones
                    continue
            return s, pts, obstacles, mask
    if cfg.obstacle is not None and reach_ok:
        raise ValueError(
            f"cannot place obstacles {cfg.obstacle} clear of the targets and the start among {n} targets"
        )
    raise ValueError(f"cannot place a start {cfg.min_reach}-{cfg.max_reach} from the goal among {n} targets")


def _goal_free_targets(rng: np.random.Generator, n: int, cfg: TaskConfig, max_tries: int) -> np.ndarray:
    """n targets uniformly on the screen (inside `cfg.margin`), at least `cfg.min_target_sep` apart: [n, 2]."""
    pts = np.empty((0, 2))
    for _ in range(max_tries):
        p = rng.uniform(cfg.margin, 1 - cfg.margin, 2)
        if np.all(np.linalg.norm(pts - p, axis=1) >= cfg.min_target_sep):
            pts = np.vstack([pts, p])
            if len(pts) == n:
                return pts
    raise ValueError(f"cannot place {n} targets at least {cfg.min_target_sep} apart")


def _goal_free_obstacles(
    rng: np.random.Generator, start: np.ndarray, pts: np.ndarray, cfg: TaskConfig
) -> np.ndarray | None:
    """The discs [k, 3] a goal-free task's spec places for this start and these targets, every target alike (see
    `obstacle_spec`), or None when this start admits none (a ring round it whose gap opens onto some target's
    straight line at every angle drawn, or clutter that does not fit)."""
    spec = cfg.obstacle
    if spec is None:
        return np.zeros((0, 3))
    if spec["kind"] == "disc" or (spec["kind"] == "ring" and spec["around"] == "target"):
        about = (
            {**spec, "around": "goal"} if spec["kind"] == "ring" else spec
        )  # the reach-relative geometry, per target
        parts = []
        for p in pts:
            discs, mask, _ = place_obstacles(rng, start, p, about)
            parts.append(discs[mask])
        return np.concatenate(parts)
    if spec["kind"] == "ring" and "gap_away_from_targets" in spec:
        # round the start, its gap turned away from the targets' mean direction as from a goal that way
        reach = pts - start
        mean = (reach / np.linalg.norm(reach, axis=1, keepdims=True)).sum(0)
        if not np.linalg.norm(mean) > 1e-9:
            return None  # targets evenly round the start: no direction to turn the gap away from
        about = {**spec, "gap_away_from_goal": spec["gap_away_from_targets"]}
        discs, mask, _ = place_obstacles(rng, start, start + mean, about)
        return np.asarray(discs[mask])
    if spec["kind"] == "ring":  # round the start, its gap facing a drawn angle
        for _ in range(GAP_PATIENCE):
            angle = rng.uniform(0.0, 2 * np.pi)
            away = np.array([np.cos(angle), np.sin(angle)])
            discs, mask, _ = place_obstacles(
                rng, start, start - away, spec
            )  # the gap faces away from that "goal"
            discs = discs[mask]
            if all(bool((segment_distance(start, p, discs[:, :2]) < discs[:, 2]).any()) for p in pts):
                return discs
        return None
    # clutter: uniform in the disc of radius `within` about the start
    radius, placed = spec["radius"], list[list[float]]()
    for _ in range(CLUTTER_DRAWS):
        if len(placed) == spec["count"]:
            break
        rho, phi = spec["within"] * np.sqrt(rng.uniform()), rng.uniform(0.0, 2 * np.pi)
        c = start + rho * np.array([np.cos(phi), np.sin(phi)])
        if not ((c >= CLUTTER_EDGE) & (c <= 1 - CLUTTER_EDGE)).all():
            continue
        if np.linalg.norm(pts - c, axis=1).min() < radius + cfg.target_radius + TARGET_CLEARANCE:
            continue
        if np.linalg.norm(start - c) < radius + spec["start_clearance"]:
            continue
        if (
            placed
            and np.linalg.norm(np.array(placed)[:, :2] - c, axis=1).min() < 2 * radius + CLUTTER_SPACING
        ):
            continue
        placed.append([c[0], c[1], radius])
    return np.array(placed) if len(placed) == spec["count"] else None


def _goal_free_valid(start: np.ndarray, pts: np.ndarray, discs: np.ndarray, cfg: TaskConfig) -> bool:
    """Every disc clear of every target and of the start, and the expert's planner finds a route from the start to
    every target (at one of GOAL_FREE_CLEARANCES, the other targets avoided): no rule singles out any target."""
    if len(discs):
        d_targets = np.linalg.norm(pts[None] - discs[:, None, :2], axis=-1)
        if not (d_targets >= (discs[:, 2] + cfg.target_radius + TARGET_CLEARANCE)[:, None]).all():
            return False
        if not (np.linalg.norm(start - discs[:, :2], axis=-1) >= discs[:, 2] + START_CLEARANCE).all():
            return False
    for t in range(len(pts)):
        others = np.delete(pts, t, 0)
        avoid = np.concatenate([others, np.full((len(others), 1), cfg.target_radius)], 1)
        if not any(route_exists(start, pts[t], discs, c, avoid=avoid) for c in GOAL_FREE_CLEARANCES):
            return False
    return True


def goal_free_layout(
    rng: np.random.Generator,
    n: int,
    cfg: TaskConfig,
    max_tries: int = 20_000,
    rounds: int = 20,
    accept: LayoutCheck | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A layout drawn without the goal: n targets at least `min_target_sep` apart, a start with every target
    `min_reach`-`max_reach` from it (and clear of it), and the task's obstacles placed alike for every target or
    about the start, kept when `_goal_free_valid` and the caller's `accept(start, targets, discs)` (if given; it
    draws nothing from `rng`) hold. Rejection sampling: up to `max_tries` starts per set of targets (a
    ring task redraws the targets after RING_PATIENCE refused starts), the targets redrawn up to `rounds` times.
    Returns the start [2], the targets [n, 2], the discs [k, 3] and their mask [k] (all True). The goal is drawn by
    the caller, after this."""
    hi = np.inf if cfg.max_reach is None else cfg.max_reach
    ring = cfg.obstacle is not None and cfg.obstacle["kind"] == "ring"
    for _ in range(rounds):
        pts = _goal_free_targets(rng, n, cfg, max_tries)
        refused = 0
        for _ in range(0, max_tries, START_BATCH):  # candidate starts in batches, taken in the order drawn
            starts = rng.uniform(cfg.margin, 1 - cfg.margin, (START_BATCH, 2))
            d = np.linalg.norm(pts[None] - starts[:, None], axis=-1)
            fits = ((d >= cfg.min_reach) & (d <= hi)).all(1) & (d.min(1) >= 2 * cfg.target_radius)
            for s in starts[fits]:
                discs = _goal_free_obstacles(rng, s, pts, cfg)
                if (
                    discs is not None
                    and _goal_free_valid(s, pts, discs, cfg)
                    and (accept is None or accept(s, pts, discs))
                ):
                    return s, pts, discs, np.ones(len(discs), dtype=bool)
                refused += 1
                if ring and refused >= RING_PATIENCE:
                    break
            if ring and refused >= RING_PATIENCE:
                break  # these targets hardly ever leave a way: draw new ones
    raise ValueError(
        f"cannot draw a goal-free layout of {n} targets {cfg.min_target_sep} apart, {cfg.min_reach}-{cfg.max_reach} "
        f"from the start, with obstacles {cfg.obstacle}"
    )


def _sample_goal_free(
    rng: np.random.Generator,
    n_trials: int,
    n_targets: int | tuple[int, int],
    cfg: TaskConfig,
    accept: LayoutCheck | None = None,
    trial_map: Callable[..., Iterable[Any]] | None = None,
) -> Layouts:
    """`sample_layouts` for a goal-free task: every trial's layout (`goal_free_layout`, each from its own stream
    spawned from `rng`, `accept` passed on, mapped over the trials with `trial_map`), then every trial's colours, then
    every goal, uniform over the trial's targets, drawn last."""
    lo, hi = (n_targets, n_targets) if isinstance(n_targets, (int, np.integer)) else n_targets
    lo, hi = int(lo), int(hi)
    if cfg.palette and cfg.palette < hi:
        raise ValueError(f"a palette of {cfg.palette} colours cannot colour {hi} targets apart")
    counts = rng.integers(lo, hi + 1, n_trials)
    k = obstacle_count(cfg.obstacle, hi)
    start, targets = np.zeros((n_trials, 2)), np.zeros((n_trials, hi, 2))
    mask: np.ndarray = np.zeros((n_trials, hi), dtype=bool)
    obstacles = np.zeros((n_trials, k, 3))
    obstacle_mask: np.ndarray = np.zeros((n_trials, k), dtype=bool)
    draw = functools.partial(goal_free_layout, cfg=cfg, accept=accept)
    # a stream per trial: drawn in any order, the same layouts
    drawn = (trial_map or map)(draw, rng.spawn(n_trials), [int(c) for c in counts])
    for b, (s, pts, discs, real) in enumerate(drawn):
        start[b], targets[b, : counts[b]], mask[b, : counts[b]] = s, pts, True
        obstacles[b, : len(discs)], obstacle_mask[b, : len(discs)] = discs, real
    colors: np.ndarray | None = None
    if cfg.palette:
        colors = np.full((n_trials, hi), -1, dtype=np.int64)
        for b in range(n_trials):
            colors[b, : counts[b]] = rng.permutation(cfg.palette)[: counts[b]]
    goal = rng.integers(0, counts)
    return Layouts(start, targets, mask, goal, obstacles, obstacle_mask, colors=colors)


def straight_blocked(layouts: Layouts) -> np.ndarray:
    """[B] True where the straight line from the start to the goal comes within a real disc's radius."""
    assert layouts.obstacles is not None and layouts.obstacle_mask is not None  # set by __post_init__
    if not layouts.obstacles.shape[1]:
        return np.zeros(len(layouts), dtype=bool)
    dist = segment_distance(layouts.start[:, None], layouts.goal_pos[:, None], layouts.obstacles[..., :2])
    blocked: np.ndarray = ((dist < layouts.obstacles[..., 2]) & layouts.obstacle_mask).any(1)
    return blocked


def center_out(n=8, radius=0.32):
    """n trials: the cursor at the center, n targets on a ring, each one the goal once."""
    angles = np.radians(90 - 360 / n * np.arange(n))
    targets = 0.5 + radius * np.stack([np.cos(angles), np.sin(angles)], 1)
    return Layouts(np.full((n, 2), 0.5), np.repeat(targets[None], n, 0), np.ones((n, n), bool), np.arange(n))


def curl_discretization(tau: float, curl: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """(decay, drive): the exact one-step update v <- decay v + drive u of dv/dt = (u - v) / tau + curl * R v,
    R a 90-degree clockwise rotation, for a command u held over the step (the operator readout's curl, in 2D)."""
    return readout.curl_discretization(tau, curl, dt, n_dims=2)


def curl_steady_state(tau: float, curl: float) -> np.ndarray:
    """The linear map from commanded to steady-state cursor velocity under a curl field:
    a clockwise turn by atan(tau * curl) and a slowdown by 1 / sqrt(1 + (tau * curl)^2)."""
    return readout.curl_steady_state(tau, curl, n_dims=2)


def sample_layouts(
    rng: np.random.Generator,
    n_trials: int,
    n_targets: int | tuple[int, int],
    cfg: TaskConfig = TaskConfig(),
    accept: LayoutCheck | None = None,
    trial_map: Callable[..., Iterable[Any]] | None = None,
) -> Layouts:
    """Random start, targets, goal (and the task's obstacles) for each trial.

    n_targets is an int, or an inclusive (lo, hi) range drawn per trial. A goal-free task (`cfg.goal_free`) draws
    every layout first, without the goal, then the targets' colours (`cfg.palette`), then the goals. `accept`
    (start [2], targets [n, 2], discs [k, 3]) -> bool refuses a goal-free layout as the generator's own rules do
    (e.g. a demonstrator that cannot reach every target); a goal-free task only. `trial_map(fn, *iterables)` (like
    the builtin `map`, results in order, e.g. a process pool's) is what a goal-free task maps its trials' layouts
    with: each comes from its own stream, so any map draws the same layouts.
    """
    if cfg.goal_free:
        return _sample_goal_free(rng, n_trials, n_targets, cfg, accept, trial_map)
    if accept is not None:
        raise ValueError("accept checks a goal-free layout; this task draws its layouts with the goal")
    lo, hi = (n_targets, n_targets) if isinstance(n_targets, (int, np.integer)) else n_targets
    lo, hi = int(lo), int(hi)
    counts = rng.integers(lo, hi + 1, n_trials)
    goal = rng.integers(0, counts)
    k = obstacle_count(cfg.obstacle)
    start = np.zeros((n_trials, 2))
    targets = np.zeros((n_trials, hi, 2))
    mask: np.ndarray = np.zeros((n_trials, hi), dtype=bool)
    obstacles = np.zeros((n_trials, k, 3))
    obstacle_mask: np.ndarray = np.zeros((n_trials, k), dtype=bool)
    for b in range(n_trials):
        start[b], targets[b, : counts[b]], obstacles[b], obstacle_mask[b] = _layout(
            rng, counts[b], goal[b], cfg
        )
        mask[b, : counts[b]] = True
    return Layouts(start, targets, mask, goal, obstacles, obstacle_mask)


RENDER_PALETTE: dict[str, tuple[int, int, int]] = {
    "bg": (255, 255, 255),
    "obstacle": (40, 40, 40),
    "obstacle_edge": (0, 0, 0),
    "target_fill": (205, 218, 242),
    "target_edge": (60, 100, 200),
}
SCENE_SIZE: int = 224
RENDER_TARGET_RADIUS: float = 0.05  # a target's disc, in screens
RENDER_SUPERSAMPLE: int = 2  # drawn at this multiple of the size, then resized down
RENDER_MIN_RADIUS: float = 1.5  # no disc is drawn smaller than this many pixels (at the final size)


RENDER_CURSOR: tuple[int, int, int] = (
    230,
    60,
    30,
)  # the cursor's mark in the views; not a RENDER_PALETTE entry
RENDER_CURSOR_RADIUS: float = 0.02  # in screens
VIEWS: tuple[str, ...] = ("overhead", "wrist")


def _draw_window(
    layouts: Layouts,
    b: int,
    origin: tuple[float, float],
    side: float,
    cursor: tuple[float, float] | None,
    size: int,
    target_radius: float,
    supersample: int,
) -> np.ndarray:
    """Trial b's square window of the screen as uint8 [3, size, size]: the window's top-left corner is the screen
    point `origin`, its side `side` screens; every radius is divided by `side`. What lies outside the screen is
    background (cut at the screen's edge). The cursor mark, if any, is drawn last. Pillow is imported here."""
    from PIL import Image, ImageDraw

    big = size * supersample
    scale = big / side
    radius_px = max(target_radius / side * size, RENDER_MIN_RADIUS) * supersample
    ox, oy = origin
    img = Image.new("RGB", (big, big), RENDER_PALETTE["bg"])
    draw = ImageDraw.Draw(img)
    for x, y, r in layouts.real_obstacles(b):
        rr = max(float(r) / side * size, RENDER_MIN_RADIUS) * supersample
        px, py = (x - ox) * scale, (y - oy) * scale
        draw.ellipse(
            (px - rr, py - rr, px + rr, py + rr),
            fill=RENDER_PALETTE["obstacle"],
            outline=RENDER_PALETTE["obstacle_edge"],
            width=supersample,
        )
    colors = None if layouts.colors is None else layouts.colors[b, layouts.mask[b]]
    for j, (x, y) in enumerate(layouts.targets[b, layouts.mask[b]]):
        px, py = (x - ox) * scale, (y - oy) * scale
        fill, edge = RENDER_PALETTE["target_fill"], RENDER_PALETTE["target_edge"]
        if colors is not None:  # a goal-free task's colour, outlined in a darker shade of it
            fill = TARGET_COLORS[int(colors[j])][1]
            edge = (int(fill[0] * 0.6), int(fill[1] * 0.6), int(fill[2] * 0.6))
        draw.ellipse(
            (px - radius_px, py - radius_px, px + radius_px, py + radius_px),
            fill=fill,
            outline=edge,
            width=2 * supersample,
        )
    # what lies beyond the unit screen is background, as the overhead picture cuts it at the image border
    x0, x1 = round(-ox * scale), round((1 - ox) * scale)
    y0, y1 = round(-oy * scale), round((1 - oy) * scale)
    bg = RENDER_PALETTE["bg"]
    if x0 > 0:
        draw.rectangle((0, 0, x0 - 1, big), fill=bg)
    if x1 < big:
        draw.rectangle((x1, 0, big, big), fill=bg)
    if y0 > 0:
        draw.rectangle((0, 0, big, y0 - 1), fill=bg)
    if y1 < big:
        draw.rectangle((0, y1, big, big), fill=bg)
    if cursor is not None:
        px, py = (cursor[0] - ox) * scale, (cursor[1] - oy) * scale
        rc = max(RENDER_CURSOR_RADIUS / side * size, RENDER_MIN_RADIUS) * supersample
        draw.ellipse((px - rc, py - rc, px + rc, py + rc), fill=RENDER_CURSOR)
    if supersample != 1:
        img = img.resize((size, size), Image.LANCZOS)
    return np.asarray(img).transpose(2, 0, 1)


def render_layouts(
    layouts: Layouts,
    size: int = SCENE_SIZE,
    target_radius: float = RENDER_TARGET_RADIUS,
    supersample: int = RENDER_SUPERSAMPLE,
) -> np.ndarray:
    """The layouts as pictures, uint8 [B, 3, size, size]: the unit screen fills the square, x to the right and
    y downward (as the pygame renderer's `to_px`). Obstacles first, targets on top (in their colours when the layouts
    have them); no goal mark, no cursor.
    Drawn at `size * supersample` and resized down. Pillow is imported on drawing, so the module needs it only
    when rendering."""
    out = [
        _draw_window(layouts, b, (0.0, 0.0), 1.0, None, size, target_radius, supersample)
        for b in range(len(layouts))
    ]
    return np.stack(out) if out else np.zeros((0, 3, size, size), np.uint8)


def render_views(
    layouts: Layouts,
    pos: np.ndarray,
    wrist_span: float,
    size: int = SCENE_SIZE,
    target_radius: float = RENDER_TARGET_RADIUS,
    supersample: int = RENDER_SUPERSAMPLE,
) -> np.ndarray:
    """Two pictures per trial, uint8 [B, 2, 3, size, size], in the order of `VIEWS`. "overhead" is the unit
    screen as `render_layouts` draws it plus the cursor mark at `pos[b]`. "wrist" is the square window of side
    `wrist_span` screens centred on `pos[b]`: a screen point p lands at pixel (p - pos + wrist_span / 2) /
    wrist_span * size, every radius is divided by `wrist_span`, and what lies outside the screen is background;
    the mark sits at its centre."""
    pos = np.asarray(pos, dtype=float)
    if wrist_span <= 0:
        raise ValueError(f"wrist_span must be positive, got {wrist_span}")
    if pos.shape != (len(layouts), 2):
        raise ValueError(f"pos must have shape ({len(layouts)}, 2), got {pos.shape}")
    half = wrist_span / 2
    out = []
    for b in range(len(layouts)):
        x, y = float(pos[b, 0]), float(pos[b, 1])
        overhead = _draw_window(layouts, b, (0.0, 0.0), 1.0, (x, y), size, target_radius, supersample)
        wrist = _draw_window(
            layouts, b, (x - half, y - half), wrist_span, (x, y), size, target_radius, supersample
        )
        out.append(np.stack([overhead, wrist]))
    return np.stack(out) if out else np.zeros((0, 2, 3, size, size), np.uint8)


# ---------------------------------------------------------------- environment


class CursorEnv:
    """Runs a batch of trials in lockstep; finished trials ignore further actions."""

    def __init__(self, layouts, cfg=TaskConfig(), rng=None):
        self.layouts, self.cfg = layouts, cfg
        self.rng = rng if rng is not None else np.random.default_rng()
        B = len(layouts)
        self.pos = layouts.start.copy()
        self.t = 0
        self.on = np.full(B, -1)  # target under the cursor (-1: none)
        self.dwell = np.zeros(B, dtype=int)  # consecutive steps on that target
        self.done = np.zeros(B, dtype=bool)
        self.selected = np.full(B, -1)  # target selected by dwell (-1: none)
        self.collided = np.zeros(B, dtype=bool)  # the trial ended on an obstacle
        self.steps = np.full(B, cfg.max_steps)  # step at which each trial ended
        self.vel = np.zeros((B, 2))  # cursor velocity (screens/s), with inertia only
        if cfg.curl and not cfg.velocity_tau:
            raise ValueError("a curl force field needs velocity_tau > 0")
        if cfg.velocity_tau:
            self._decay, self._drive = curl_discretization(cfg.velocity_tau, cfg.curl, cfg.dt)

    @property
    def success(self):
        return self.selected == self.layouts.goal

    def step(self, action):
        cfg, live = self.cfg, ~self.done
        if cfg.cursor_noise:
            action = action + self.rng.normal(0, cfg.cursor_noise, action.shape)
        if cfg.velocity_tau:
            vel = self.vel @ self._decay.T + (action / cfg.dt) @ self._drive.T
            action = 0.5 * (self.vel + vel) * cfg.dt
            self.vel[live] = vel[live]
        prev = self.pos.copy()
        self.pos[live] = np.clip(self.pos[live] + action[live], 0, 1)
        self.t += 1

        hit = np.zeros(len(live), dtype=bool)
        if self.layouts.obstacles.shape[1]:  # the step's segment touches a disc
            dist = segment_distance(prev[:, None], self.pos[:, None], self.layouts.obstacles[..., :2])
            hit = live & ((dist < self.layouts.obstacles[..., 2]) & self.layouts.obstacle_mask).any(1)
            self.collided[hit] = True
            self.steps[hit] = self.t

        d = np.linalg.norm(self.layouts.targets - self.pos[:, None], axis=-1)
        d[~self.layouts.mask] = np.inf
        near = d.argmin(1)
        on = np.where(d[np.arange(len(d)), near] < cfg.target_radius, near, -1)
        self.dwell = np.where(on < 0, 0, np.where(on == self.on, self.dwell + 1, 1))
        self.on = on

        sel = live & ~hit & (self.dwell >= cfg.dwell_steps)
        self.selected[sel] = on[sel]
        self.steps[sel] = self.t
        self.done |= sel | hit | (self.t >= cfg.max_steps)
        return self.done
