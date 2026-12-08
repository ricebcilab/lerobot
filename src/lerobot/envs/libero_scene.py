#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
"""Obstacles in a LIBERO scene, from a spec (`LiberoEnv(scene=...)`).

An obstacle is a fixed body added to the task's own model: it adds no simulator state, so LIBERO's recorded
initial states stay valid, and it cannot be pushed. A touch is recorded, not prevented.

    shapes:                       # bodies built from primitives, by name
      post:
        radius: 0.028             # footprint, m: what the placement rules measure
        geoms:
          - {type: cylinder, pos: [0, 0, 0.057], size: [0.028, 0.057], rgba: [0.26, 0.54, 0.55, 1]}
    obstacles:
      - {name: post, shape: post, between: [akita_black_bowl_1, flat_stove_1]}
      - {name: ketchup, object: ketchup, scale: 1.2, at: [0.05, 0.12]}
      - {name: pot, object: moka_pot, region: [[-0.10, 0.00], [0.10, 0.20]]}
    contact: [robot, akita_black_bowl_1]   # touching an obstacle with any of these voids the trial
    clearance: {margin: 0.012, carried: 0.05}
    fixtures: avoid               # or `ignore`: an obstacle may stand in a fixture's volume
    goals: [1, 8]                 # the suite's tasks whose goals may be asked of this environment

A body is a `shape` (a name under `shapes`) or an `object` of LIBERO's own catalogue (ketchup, milk, moka_pot,
...), at `scale` (default 1). A place is `at` a point of the table (world x, y in metres; with `relative_to` an
offset from that object), `between` two things of the scene (on their line, a fraction `along` it, default
[0.38, 0.62], and at most `within` metres to either side, default footprint + `carried` - 0.003: it blocks what is
carried along the line), or in a `region` ([[x0, y0], [x1, y1]]). A drawn place is redrawn until the obstacle is
more than its footprint + `margin` from every `between` endpoint, more than footprint + `carried` from every other
`between` line, footprint + footprint + `margin` from an obstacle already placed, and touches nothing, neither an
object nor a fixture; a fixed one that fails is an error. The simulator reports no contact between two fixed
bodies, so a fixture is asked for by distance; `fixtures: ignore` leaves that out (the first study's layouts were
drawn without it, and some of its obstacles stand in the stove's base). Draws come from
`SeedSequence([layout_seed, id])`, `id` the place's (default: its index).
An `assignment` permutes the bodies over the places: obstacle j stands at the place written under obstacle
`assignment[j]`.
"""

from __future__ import annotations

import copy
import logging
import xml.etree.ElementTree as ET  # nosec B405 - the XML is the simulator's own model
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

ROBOT = "robot"  # the contact group of the arm and the gripper
PICK_LIFT = 0.025  # m above its start, both finger pads on it: an object counts as picked up
PARKED = (0.0, 0.0, -2.0)  # where an obstacle waits while the places are drawn
BODY_PREFIX = "mars_"
GEOM_TYPES = ("box", "capsule", "cylinder", "ellipsoid", "sphere")
PLACES = ("at", "between", "region")
ALONG = (0.38, 0.62)
CLEARANCE = {"margin": 0.012, "carried": 0.05}
STANDS_ABOVE = 0.0001  # m over the table: a fixed body resting on it without touching it
MAX_DRAWS = 1000
_SCENE_KEYS = ("shapes", "obstacles", "contact", "clearance", "fixtures", "goals")
FIXTURES = ("avoid", "ignore")  # whether an obstacle must stand clear of what is fixed in the scene
_OBSTACLE_KEYS = ("name", "shape", "object", "scale", "id", "relative_to", "along", "within", *PLACES)
_ROBOT_GEOMS = ("robot0_", "gripper0_")
# MuJoCo's geom type numbers
_SPHERE, _CAPSULE, _ELLIPSOID, _CYLINDER, _BOX, _MESH = 2, 3, 4, 5, 6, 7


def _numbers(value: Any, sizes: tuple[int, ...], what: str) -> list[float]:
    if (
        not isinstance(value, list | tuple)
        or len(value) not in sizes
        or any(isinstance(v, bool) or not isinstance(v, int | float) for v in value)
    ):
        raise ValueError(f"{what} must be a list of {' or '.join(map(str, sizes))} numbers, got {value!r}")
    return [float(v) for v in value]


def _positive(value: Any, what: str, zero: bool = False) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or value < 0
        or (value == 0 and not zero)
    ):
        raise ValueError(f"{what} must be a {'non-negative' if zero else 'positive'} number, got {value!r}")
    return float(value)


def _keys(value: Any, allowed: tuple[str, ...], what: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{what} must be a mapping of {', '.join(allowed)}, got {value!r}")
    unknown = [key for key in value if key not in allowed]
    if unknown:
        raise ValueError(f"{what}: unknown key {unknown[0]!r} (expected one of {', '.join(allowed)})")
    return dict(value)


def _shape(value: Any, what: str) -> dict[str, Any]:
    shape = _keys(value, ("radius", "geoms"), what)
    geoms = shape.get("geoms")
    if not isinstance(geoms, list) or not geoms:
        raise ValueError(f"{what}.geoms must be a non-empty list of geoms")
    out = []
    for i, item in enumerate(geoms):
        where = f"{what}.geoms[{i}]"
        geom = _keys(item, ("type", "pos", "size", "rgba"), where)
        if geom.get("type") not in GEOM_TYPES:
            raise ValueError(f"{where}.type must be one of {', '.join(GEOM_TYPES)}, got {geom.get('type')!r}")
        out.append(
            {
                "type": geom["type"],
                "pos": _numbers(geom.get("pos", [0, 0, 0]), (3,), f"{where}.pos"),
                "size": _numbers(geom.get("size"), (1, 2, 3), f"{where}.size"),
                "rgba": _numbers(geom.get("rgba", [0.5, 0.5, 0.5, 1]), (4,), f"{where}.rgba"),
            }
        )
    return {"radius": _positive(shape.get("radius"), f"{what}.radius"), "geoms": out}


def _place(obstacle: dict[str, Any], what: str) -> dict[str, Any]:
    given = [kind for kind in PLACES if obstacle.get(kind) is not None]
    if len(given) != 1:
        raise ValueError(f"{what} needs one place of {', '.join(PLACES)}, got {given or 'none'}")
    kind = given[0]
    for key, owner in (("relative_to", "at"), ("along", "between"), ("within", "between")):
        if obstacle.get(key) is not None and kind != owner:
            raise ValueError(f"{what}.{key} belongs to a place `{owner}`, not `{kind}`")
    if kind == "at":
        anchor = obstacle.get("relative_to")
        if anchor is not None and not isinstance(anchor, str):
            raise ValueError(f"{what}.relative_to must name an object of the scene, got {anchor!r}")
        return {"kind": "at", "xy": _numbers(obstacle["at"], (2,), f"{what}.at"), "relative_to": anchor}
    if kind == "between":
        ends = obstacle["between"]
        if not isinstance(ends, list | tuple) or len(ends) != 2 or not all(isinstance(e, str) for e in ends):
            raise ValueError(f"{what}.between must name two things of the scene, got {ends!r}")
        along = _numbers(obstacle.get("along", list(ALONG)), (2,), f"{what}.along")
        if not 0 <= along[0] <= along[1] <= 1:
            raise ValueError(f"{what}.along must be an increasing pair of fractions in [0, 1], got {along}")
        within = obstacle.get("within")
        return {
            "kind": "between",
            "a": ends[0],
            "b": ends[1],
            "along": along,
            "within": None if within is None else _positive(within, f"{what}.within", zero=True),
        }
    region = obstacle["region"]
    if not isinstance(region, list | tuple) or len(region) != 2:
        raise ValueError(f"{what}.region must be [[x0, y0], [x1, y1]], got {region!r}")
    low, high = (_numbers(corner, (2,), f"{what}.region") for corner in region)
    if low[0] > high[0] or low[1] > high[1]:
        raise ValueError(
            f"{what}.region must be [[x0, y0], [x1, y1]] with x0 <= x1 and y0 <= y1, got {region!r}"
        )
    return {"kind": "region", "low": low, "high": high}


def _as_written(obstacle: Any) -> Any:
    """A normalized obstacle (its place under `place`) in the form a spec writes it; anything else as it is."""
    if not isinstance(obstacle, Mapping) or not isinstance(obstacle.get("place"), Mapping):
        return obstacle
    place = obstacle["place"]
    written = {key: value for key, value in obstacle.items() if key != "place" and value is not None}
    if place.get("kind") == "at":
        written.update(at=place.get("xy"), relative_to=place.get("relative_to"))
    elif place.get("kind") == "between":
        written.update(
            between=[place.get("a"), place.get("b")], along=place.get("along"), within=place.get("within")
        )
    elif place.get("kind") == "region":
        written.update(region=[place.get("low"), place.get("high")])
    return written


def scene_spec(spec: Mapping[str, Any] | None, where: str = "scene") -> dict[str, Any] | None:
    """A normalized scene spec (see the module docstring), or None for no spec or one that asks for nothing
    (no obstacle and no `goals`). A normalized spec is returned as it is. Raises `ValueError`, starting with
    `where`, for anything it does not know. An `object`'s name is checked when the scene is built: LIBERO is not
    imported here."""
    if spec is None:
        return None
    spec = _keys(spec, _SCENE_KEYS, where)
    shapes = {
        str(name): _shape(shape, f"{where}.shapes.{name}")
        for name, shape in _keys(spec.get("shapes") or {}, tuple(spec.get("shapes") or {}), where).items()
    }
    items = spec.get("obstacles") or []
    if not isinstance(items, list):
        raise ValueError(f"{where}.obstacles must be a list, got {items!r}")
    obstacles: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        obstacle = _keys(_as_written(item), _OBSTACLE_KEYS, f"{where}.obstacles[{index}]")
        name = obstacle.get("name")
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"{where}.obstacles[{index}].name must be an identifier, got {name!r}")
        what = f"{where}: obstacle {name}"
        if any(name == other["name"] for other in obstacles):
            raise ValueError(f"{what} is named twice")
        shape, catalogue = obstacle.get("shape"), obstacle.get("object")
        if (shape is None) == (catalogue is None):
            raise ValueError(
                f"{what} needs one body, `shape` or `object`, got shape {shape!r}, object {catalogue!r}"
            )
        if shape is not None and shape not in shapes:
            raise ValueError(f"{what}: shape {shape!r} is not under shapes ({', '.join(shapes) or 'none'})")
        if catalogue is not None and not isinstance(catalogue, str):
            raise ValueError(f"{what}: object must name an object of LIBERO's catalogue, got {catalogue!r}")
        place_id = obstacle.get("id", index)
        if type(place_id) is not int or place_id < 0:
            raise ValueError(f"{what}: id must be a non-negative integer, got {place_id!r}")
        obstacles.append(
            {
                "name": name,
                "shape": shape,
                "object": catalogue,
                "scale": _positive(obstacle.get("scale", 1.0), f"{what}: scale"),
                "id": place_id,
                "place": _place(obstacle, what),
            }
        )
    contact = spec.get("contact")
    if contact is not None and (
        not isinstance(contact, list) or not all(isinstance(c, str) for c in contact)
    ):
        raise ValueError(f"{where}.contact must be a list of `{ROBOT}` and object names, got {contact!r}")
    clearance = {**CLEARANCE, **_keys(spec.get("clearance") or {}, tuple(CLEARANCE), f"{where}.clearance")}
    clearance = {
        key: _positive(value, f"{where}.clearance.{key}", zero=True) for key, value in clearance.items()
    }
    goals = spec.get("goals")
    if goals is not None and (
        not isinstance(goals, list) or not goals or not all(type(g) is int and g >= 0 for g in goals)
    ):
        raise ValueError(f"{where}.goals must be a non-empty list of task ids, got {goals!r}")
    fixtures = spec.get("fixtures") or FIXTURES[0]
    if fixtures not in FIXTURES:
        raise ValueError(f"{where}.fixtures must be one of {', '.join(FIXTURES)}, got {fixtures!r}")
    if not obstacles and goals is None:
        return None
    return {
        "shapes": shapes,
        "obstacles": obstacles,
        "contact": contact,
        "clearance": clearance,
        "fixtures": fixtures,
        "goals": goals,
    }


def layout_options(options: Mapping[str, Any] | None, obstacles: int) -> dict[str, Any]:
    """The scene's part of `LiberoEnv.reset`'s options, checked: `layout_seed` (the places' seed), `assignment`
    (a permutation of the `obstacles` obstacles over the places) and `goal_task_id` (the task whose goal and
    instruction the trial takes). Other keys are the env's own. Raises `ValueError` naming the option."""
    out: dict[str, Any] = {}
    for key in ("layout_seed", "goal_task_id"):
        value = (options or {}).get(key)
        if value is not None:
            if type(value) is not int or value < 0:
                raise ValueError(f"reset option {key} must be a non-negative integer, got {value!r}")
            out[key] = value
    assignment = (options or {}).get("assignment")
    if assignment is not None:
        order = list(assignment)
        if not all(type(i) is int for i in order) or sorted(order) != list(range(obstacles)):
            raise ValueError(
                f"reset option assignment must be a permutation of the scene's {obstacles} obstacles, got {order}"
            )
        out["assignment"] = order
    return out


def task_goal(bddl_file: str) -> list[list[str]]:
    """The goal predicates of a LIBERO task, from its BDDL file."""
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    return [list(predicate) for predicate in robosuite_parse_problem(bddl_file)["goal_state"]]


class LiberoScene:
    """A scene spec's obstacles in one LIBERO environment: `xml` adds their bodies to the model (robosuite's XML
    processor), `reset` lays a trial out and starts watching for touches, `after_step` keeps the trial's books
    and `outcome` reports them. `spec` is `scene_spec`'s."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.obstacles: list[dict[str, Any]] = spec["obstacles"]
        self.footprints: dict[str, float] = {}
        self.rest: dict[str, float] = {}  # how far a body's origin stands over its lowest point
        self.centres: dict[str, np.ndarray] = {}
        self.goals: dict[int, list[list[str]]] = {}  # the goals this scene may be asked for, by task
        self.first_contact: dict[str, Any] | None = None
        self.violation = False
        self.on_the_way: str | None = None
        self.picked: list[str] = []
        self.max_lift: dict[str, float] = {}
        self.image_hash: str | None = None  # the env's: the two views at reset
        self._kept: dict[str, Any] | None = None  # a finished episode's outcome, until the next one steps

    # ------------------------------------------------------------ the model

    def xml(self, xml: str) -> str:
        """The scene's model with one fixed (mocap) body per obstacle, parked under the table."""
        if not self.obstacles:
            return xml
        root = ET.fromstring(xml)  # nosec B314
        world = root.find("worldbody")
        if world is None:
            raise ValueError("the scene's model has no worldbody")
        for index, obstacle in enumerate(self.obstacles):
            name, scale = obstacle["name"], obstacle["scale"]
            body = ET.SubElement(
                world, "body", name=BODY_PREFIX + name, mocap="true", pos=f"0 0 {-(index + 1)}"
            )
            if obstacle["shape"] is None:
                self._catalogue_body(root, body, obstacle)
                continue
            for part, geom in enumerate(self.spec["shapes"][obstacle["shape"]]["geoms"]):
                ET.SubElement(
                    body,
                    "geom",
                    name=f"{name}_{part}",
                    type=geom["type"],
                    pos=self._vector(geom["pos"], scale),
                    size=self._vector(geom["size"], scale),
                    rgba=self._vector(geom["rgba"]),
                    group="1",
                    contype="1",
                    conaffinity="1",
                )
        return ET.tostring(root, encoding="unicode")

    @staticmethod
    def _catalogue_body(root: ET.Element, body: ET.Element, obstacle: Mapping[str, Any]) -> None:
        """An object of LIBERO's catalogue as the fixed body `body`: its geoms and assets under the body's name,
        its joints dropped, standing as LIBERO's samplers stand it, at the obstacle's scale."""
        from libero.libero.envs.objects import get_object_dict

        catalogue = get_object_dict()
        key, scale = str(obstacle["object"]).lower(), float(obstacle["scale"])
        if key not in catalogue:
            raise ValueError(
                f"scene: obstacle {obstacle['name']}: {obstacle['object']!r} is not an object of LIBERO's "
                f"catalogue ({', '.join(sorted(catalogue))})"
            )
        source = catalogue[key](name=body.get("name"))
        body.set(
            "quat",
            LiberoScene._upright(getattr(source, "rotation", None), getattr(source, "rotation_axis", None)),
        )
        for child in copy.deepcopy(source.get_obj()):
            body.append(child)
        for parent in list(body.iter()):
            for child in list(parent):
                if child.tag == "joint":
                    parent.remove(child)
                elif child.tag in ("geom", "site", "body"):
                    LiberoScene._scaled(child, "pos", scale)
                    if child.tag == "geom" and child.get("type", "sphere") != "mesh":
                        LiberoScene._scaled(child, "size", scale)
        assets = root.find("asset")
        if assets is None:
            assets = ET.SubElement(root, "asset")
        for asset in source.asset:
            if any(a.tag == asset.tag and a.get("name") == asset.get("name") for a in assets):
                continue
            asset = copy.deepcopy(asset)
            if asset.tag == "mesh":
                asset.set(
                    "scale",
                    LiberoScene._vector([float(v) for v in asset.get("scale", "1 1 1").split()], scale),
                )
            assets.append(asset)

    @staticmethod
    def _upright(rotation: Any, axis: Any) -> str:
        """The orientation LIBERO's samplers stand an object in (the middle of each rotation range), as a MuJoCo
        quaternion (w x y z). `rotation` is a range about `axis`, or a mapping of axes to ranges applied in order."""
        turns = rotation.items() if isinstance(rotation, Mapping) else [(axis, rotation)]
        matrix = np.eye(3)
        for name, span in turns:
            if span is None or name not in ("x", "y", "z"):
                continue
            angle = float(np.mean(span))
            c, s = np.cos(angle), np.sin(angle)
            i = "xyz".index(name)
            j, k = (i + 1) % 3, (i + 2) % 3
            turn = np.eye(3)
            turn[j, j], turn[j, k], turn[k, j], turn[k, k] = c, -s, s, c
            matrix = turn @ matrix
        w = np.sqrt(max(0.0, 1.0 + np.trace(matrix))) / 2
        if w > 1e-6:
            x, y, z = (
                (matrix[2, 1] - matrix[1, 2]) / (4 * w),
                (matrix[0, 2] - matrix[2, 0]) / (4 * w),
                (matrix[1, 0] - matrix[0, 1]) / (4 * w),
            )
        else:  # a half turn: the axis is the eigenvector of eigenvalue 1
            values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
            x, y, z = vectors[:, int(np.argmax(values))]
        return LiberoScene._vector([w, x, y, z])

    @staticmethod
    def _scaled(element: ET.Element, attribute: str, scale: float) -> None:
        value = element.get(attribute)
        if value is not None:
            element.set(attribute, LiberoScene._vector([float(v) for v in value.split()], scale))

    @staticmethod
    def _vector(values: Sequence[float], scale: float = 1.0) -> str:
        return " ".join(repr(float(v) * scale) for v in values)

    def _measure(self, domain: Any) -> None:
        """Each obstacle's footprint and how far its origin stands over its lowest point: a shape's as declared,
        a catalogue object's from its collision geoms in the compiled model."""
        sim = domain.sim
        model, data = sim.model, sim.data
        roots = np.asarray(model.body_rootid)[np.asarray(model.geom_bodyid)]
        for obstacle in self.obstacles:
            name = obstacle["name"]
            if obstacle["shape"] is not None:
                self.footprints[name] = self.spec["shapes"][obstacle["shape"]]["radius"] * obstacle["scale"]
                self.rest[name] = 0.0
                continue
            body = model.body_name2id(BODY_PREFIX + name)
            geoms = [int(g) for g in np.flatnonzero(roots == body)]
            solid = [g for g in geoms if model.geom_contype[g] or model.geom_conaffinity[g]] or geoms
            origin = np.asarray(data.body_xpos[body], dtype=float)
            extents = [self._geom_extent(model, data, g, origin) for g in solid]
            self.footprints[name] = max(reach for reach, _ in extents)
            self.rest[name] = -min(low for _, low in extents)

    @staticmethod
    def _geom_extent(model: Any, data: Any, geom: int, origin: np.ndarray) -> tuple[float, float]:
        """How far a geom reaches sideways from `origin` and how low it comes relative to it, where it stands: the
        height exactly (a primitive's support along the vertical, a box's corners, a mesh's vertices), the reach from
        its surface points."""
        kind, size = int(model.geom_type[geom]), np.asarray(model.geom_size[geom], dtype=float)
        turn = np.asarray(data.geom_xmat[geom], dtype=float).reshape(3, 3)
        centre = np.asarray(data.geom_xpos[geom], dtype=float) - origin
        points = LiberoScene._geom_points(model, geom) @ turn.T + centre
        up = turn[2]  # the world's vertical in the geom's own axes
        if kind == _SPHERE:
            low = centre[2] - size[0]
        elif kind == _CAPSULE:
            low = centre[2] - abs(up[2]) * size[1] - size[0]
        elif kind == _CYLINDER:
            low = centre[2] - abs(up[2]) * size[1] - size[0] * float(np.hypot(up[0], up[1]))
        elif kind == _ELLIPSOID:
            low = centre[2] - float(np.linalg.norm(up * size))
        else:
            low = points[:, 2].min()
        return float(np.linalg.norm(points[:, :2], axis=1).max()), float(low)

    @staticmethod
    def _geom_points(model: Any, geom: int) -> np.ndarray:
        """Points on a geom's surface that span its extent, in its own frame."""
        kind, size = int(model.geom_type[geom]), np.asarray(model.geom_size[geom], dtype=float)
        if kind == _MESH:
            mesh = int(model.geom_dataid[geom])
            start = int(model.mesh_vertadr[mesh])
            return np.asarray(model.mesh_vert[start : start + int(model.mesh_vertnum[mesh])], dtype=float)
        if kind == _BOX:
            return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
        if kind == _SPHERE:
            return LiberoScene._unit_sphere() * size[0]
        if kind == _ELLIPSOID:
            return LiberoScene._unit_sphere() * size
        if kind in (_CAPSULE, _CYLINDER):
            angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
            ring = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=1) * size[0]
            ends = np.concatenate([ring + [0, 0, size[1]], ring - [0, 0, size[1]]])
            if kind == _CYLINDER:
                return ends
            ball = LiberoScene._unit_sphere() * size[0]
            return np.concatenate([ends, ball + [0, 0, size[1]], ball - [0, 0, size[1]]])
        raise ValueError(f"a geom of MuJoCo type {kind} cannot be part of an obstacle")

    @staticmethod
    def _unit_sphere(count: int = 128) -> np.ndarray:
        index = np.arange(count) + 0.5
        polar, turn = np.arccos(1 - 2 * index / count), np.pi * (1 + 5**0.5) * index
        points = np.stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)], axis=1)
        return np.concatenate([points, np.eye(3), -np.eye(3)])

    # ------------------------------------------------------------ the places

    @staticmethod
    def place_obstacles(
        obstacles: Sequence[Mapping[str, Any]],
        footprints: Mapping[str, float],
        assignment: Sequence[int] | None,
        layout_seed: int,
        clearance: Mapping[str, float],
        position: Callable[[str], np.ndarray],
        free: Callable[[str, np.ndarray], bool],
    ) -> dict[str, np.ndarray]:
        """Where each obstacle stands (name to x, y), by the module docstring's rules. `position(name)` is a scene
        object's or fixture's x, y; `free(name, xy)` puts the obstacle there and says whether it touches nothing (the
        obstacle is left where its last call put it). Raises `ValueError` naming the obstacle when a fixed place
        cannot stand or no draw does, and when `assignment` is not a permutation of the obstacles."""
        count = len(obstacles)
        order = list(range(count)) if assignment is None else [int(i) for i in assignment]
        if sorted(order) != list(range(count)):
            raise ValueError(
                f"assignment must be a permutation of the {count} obstacles, got {list(assignment or [])}"
            )
        margin, carried = clearance["margin"], clearance["carried"]
        lines = {
            k: (np.asarray(position(spot["place"]["a"]))[:2], np.asarray(position(spot["place"]["b"]))[:2])
            for k, spot in enumerate(obstacles)
            if spot["place"]["kind"] == "between"
        }
        endpoints = [point for line in lines.values() for point in line]
        centres: dict[str, np.ndarray] = {}
        placed: list[tuple[np.ndarray, float]] = []
        for k, spot in enumerate(obstacles):
            body = obstacles[order.index(k)]
            name, place = body["name"], spot["place"]
            footprint = footprints[name]

            def fails(
                centre: np.ndarray, k: int = k, name: str = name, footprint: float = footprint
            ) -> str | None:
                if not all(np.linalg.norm(centre - p) > footprint + margin for p in endpoints):
                    return "it stands on an end of a route"
                if any(
                    LiberoScene.segment_distance(*line, centre) <= footprint + carried
                    for j, line in lines.items()
                    if j != k
                ):
                    return "it blocks another obstacle's route"
                if any(np.linalg.norm(centre - c) < footprint + other + margin for c, other in placed):
                    return "it stands against another obstacle"
                return None if free(name, centre) else "it touches something there"

            rng = np.random.default_rng(np.random.SeedSequence([layout_seed, spot["id"]]))
            if place["kind"] == "at":
                centre = np.asarray(place["xy"], dtype=float)
                if place["relative_to"] is not None:
                    centre = np.asarray(position(place["relative_to"]))[:2] + centre
                reason = fails(centre)
                if reason is not None:
                    raise ValueError(f"obstacle {name} cannot stand at {centre.tolist()}: {reason}")
            else:
                for _ in range(MAX_DRAWS):
                    if place["kind"] == "between":
                        start, end = lines[k]
                        delta = end - start
                        side = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
                        width = footprint + carried - 0.003 if place["within"] is None else place["within"]
                        low, high = place["along"]
                        centre = start + rng.uniform(low, high) * delta + rng.uniform(-width, width) * side
                    else:
                        (x0, y0), (x1, y1) = place["low"], place["high"]
                        centre = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
                    if fails(centre) is None:
                        break
                else:
                    raise ValueError(
                        f"no place for obstacle {name} in {MAX_DRAWS} draws (layout seed {layout_seed})"
                    )
            centres[name] = centre
            placed.append((centre, footprint))
        return centres

    @staticmethod
    def segment_distance(start: np.ndarray, end: np.ndarray, point: np.ndarray) -> float:
        """The distance from `point` to the segment from `start` to `end`."""
        delta = end - start
        t = np.clip(np.dot(point - start, delta) / max(np.dot(delta, delta), 1e-12), 0, 1)
        return float(np.linalg.norm(start + t * delta - point))

    # ------------------------------------------------------------ a trial

    def position(self, name: str) -> np.ndarray:
        """Where an object or fixture of the scene is."""
        domain = self.domain
        thing = domain.objects_dict.get(name) or domain.fixtures_dict.get(name)
        if thing is None:
            known = ", ".join([*domain.objects_dict, *domain.fixtures_dict])
            raise ValueError(f"scene: {name!r} is not an object or fixture of this environment ({known})")
        position: np.ndarray = domain.sim.data.body_xpos[
            domain.sim.model.body_name2id(thing.root_body)
        ].copy()
        return position

    def reset(
        self,
        domain: Any,
        goals: Mapping[int, list[list[str]]],
        goal_task: int,
        layout_seed: int = 0,
        assignment: Sequence[int] | None = None,
        lenient: bool = False,
    ) -> None:
        """Lay the obstacles out for a trial of `goal_task` in the settled environment `domain` (LIBERO's BDDL
        domain) and start watching for touches. `goals` holds the goal predicates of every task this scene may be
        asked for (`goal_task`'s among them); the layout does not depend on the goal. Raises `ValueError` for a
        goal that names something the scene does not hold and for an obstacle that cannot stand; with `lenient`
        (the env's own reset after an episode, where nobody is there to be told) obstacles that cannot stand are
        left parked instead, with a warning."""
        for task, predicates in goals.items():
            missing = [a for p in predicates for a in p[1:] if a not in domain.object_states_dict]
            if missing:
                raise ValueError(
                    f"scene: the goal of task {task} names {missing[0]!r}, which this environment does not hold"
                )
        self.domain = domain
        self.goals = {task: [list(p) for p in predicates] for task, predicates in goals.items()}
        self._kept = None
        goal = self.goals[goal_task]
        sim = domain.sim
        model = sim.model
        names = [model.geom_id2name(i) or "" for i in range(model.ngeom)]
        bodies = {model.body_name2id(BODY_PREFIX + o["name"]): o["name"] for o in self.obstacles}
        self._mocap = {name: int(model.body_mocapid[body]) for body, name in bodies.items()}
        roots = np.asarray(model.body_rootid)[np.asarray(model.geom_bodyid)]
        self.obstacle_geoms = {i: bodies[int(b)] for i, b in enumerate(roots) if int(b) in bodies}
        solid = [bool(model.geom_contype[g] or model.geom_conaffinity[g]) for g in range(model.ngeom)]
        self._solid = {
            name: [g for g, owner in self.obstacle_geoms.items() if owner == name and solid[g]]
            for name in bodies.values()
        }
        # what stands fixed in the scene (the table, the fixtures): MuJoCo makes no contact between two fixed
        # bodies, so an obstacle's distance to these is asked directly (`_free`)
        welded = np.asarray(model.body_weldid)[np.asarray(model.geom_bodyid)]
        self._fixed = [
            g for g in range(model.ngeom) if welded[g] == 0 and solid[g] and g not in self.obstacle_geoms
        ]
        moved = goal[0][1] if goal and len(goal[0]) > 1 else None
        self.moved: str | None = moved if moved in domain.objects_dict else None
        contact = self.spec["contact"]
        if contact is None:
            contact = [ROBOT, *([self.moved] if self.moved else [])]
        unknown = [c for c in contact if c != ROBOT and c not in domain.objects_dict]
        if unknown:
            raise ValueError(
                f"scene.contact: {unknown[0]!r} is not `{ROBOT}` or an object of this environment"
            )
        self.contact_groups: dict[int, str] = {}
        for i, name in enumerate(names):
            if ROBOT in contact and name.startswith(_ROBOT_GEOMS):
                self.contact_groups[i] = ROBOT
            for thing in contact:
                if thing != ROBOT and name.startswith(thing + "_"):
                    self.contact_groups[i] = thing
        self.first_contact = None
        self.violation = False
        self.control_step = 0
        self._table = float(domain.workspace_offset[2])
        # A route's start is read as the reset left it, everything else once the obstacles are out of the way:
        # the order the study's first scripts read them in, kept so that their layouts come out to the last bit
        # (the two readings of a settled object differ in the last digit of a float).
        starts = {spot["place"]["a"] for spot in self.obstacles if spot["place"]["kind"] == "between"}
        settled = {name: self.position(name) for name in starts}
        for index in self._mocap.values():  # out of the scene while the places are drawn
            sim.data.mocap_pos[index] = PARKED
        sim.forward()
        if self.obstacles and not self.footprints:
            self._measure(domain)
        order = list(range(len(self.obstacles))) if assignment is None else [int(i) for i in assignment]
        try:
            self.centres = self.place_obstacles(
                self.obstacles,
                self.footprints,
                order,
                layout_seed,
                self.spec["clearance"],
                lambda name: settled[name] if name in settled else self.position(name),
                self._free,
            )
        except ValueError as error:
            if not lenient:
                raise
            logging.warning(f"scene: the obstacles stay out of this episode ({error})")
            for index in self._mocap.values():
                sim.data.mocap_pos[index] = PARKED
            sim.forward()
            self.centres = {}
        arguments = [argument for predicate in goal for argument in predicate[1:]]
        self.on_the_way = None
        for k, spot in enumerate(self.obstacles if self.centres else []):
            end = spot["place"].get("b")
            if end is not None and any(a == end or a.startswith(end + "_") for a in arguments):
                self.on_the_way = self.obstacles[order.index(k)]["name"]
                break

        # Robosuite integrates several physics steps per control step: a contact that comes and goes within one
        # is latched too.
        step = getattr(sim, "_unmonitored_step", sim.step)
        sim._unmonitored_step = step

        def monitored_step(*args: Any, **kwargs: Any) -> None:
            step(*args, **kwargs)
            if self.first_contact is None:
                for obstacle_geom, other in self._obstacle_contacts():
                    if other in self.contact_groups:
                        self.first_contact = {
                            "step": self.control_step,
                            "with": self.contact_groups[other],
                            "geom": names[other],
                            "obstacle": self.obstacle_geoms[obstacle_geom],
                            "link": model.body_id2name(model.geom_bodyid[other]),
                        }
                        self.violation = True
                        break

        sim.step = monitored_step
        self._initial_z = {name: float(self.position(name)[2]) for name in domain.objects_dict}
        self.picked = []
        self.max_lift = dict.fromkeys(self._initial_z, 0.0)

    def _obstacle_contacts(self) -> Any:
        """The contacts in force with an obstacle: (the obstacle's geom, the other geom)."""
        data = self.domain.sim.data
        for contact in data.contact[: data.ncon]:
            if contact.dist <= 0:
                if contact.geom1 in self.obstacle_geoms:
                    yield contact.geom1, contact.geom2
                elif contact.geom2 in self.obstacle_geoms:
                    yield contact.geom2, contact.geom1

    def _free(self, name: str, centre: np.ndarray) -> bool:
        """Stand the obstacle at `centre`; whether it touches nothing there, neither an object or the robot (a
        contact) nor anything fixed (the table, a fixture: its geoms reach into theirs)."""
        import mujoco

        sim = self.domain.sim
        sim.data.mocap_pos[self._mocap[name]] = [*centre, self._table + STANDS_ABOVE + self.rest[name]]
        sim.forward()
        if next(self._obstacle_contacts(), None) is not None:
            return False
        if self.spec["fixtures"] == "ignore":
            return True
        model, data = sim.model._model, sim.data._data  # the simulator's own structs behind robosuite's views
        return not any(
            mujoco.mj_geomDistance(model, data, geom, fixed, 1.0, None) < 0
            for geom in self._solid[name]
            for fixed in self._fixed
        )

    def _holds(self, name: str) -> bool:
        domain = self.domain
        return bool(domain._check_grasp(domain.robots[0].gripper, domain.objects_dict[name].contact_geoms))

    def after_step(self, raw_obs: Mapping[str, Any]) -> None:
        """The books of one executed control step: the grasp at a first touch, what was lifted and picked up."""
        self._kept = None  # an episode is under way: the outcome is its own again
        if self.first_contact is not None and "grasped" not in self.first_contact:
            self.first_contact.update(
                grasped=self._holds(self.moved) if self.moved else False,
                finger_positions=np.asarray(raw_obs["robot0_gripper_qpos"]).ravel().tolist(),
            )
        self.control_step += 1
        for name, initial in self._initial_z.items():
            lift = float(self.position(name)[2] - initial)
            self.max_lift[name] = max(lift, self.max_lift[name])
            if lift >= PICK_LIFT and name not in self.picked and self._holds(name):
                self.picked.append(name)

    def keep(self, outcome: dict[str, Any]) -> None:
        """Hold a finished episode's `outcome` (taken before the env reset itself) as this scene's outcome until
        the next episode steps or the scene is reset again."""
        self._kept = outcome

    def outcome(self) -> dict[str, Any]:
        """What the trial did: whether an obstacle was touched and the first touch, the objects picked up (in
        order) and each one's highest lift, the tasks of the scene's goals whose goal holds now, where the
        obstacles stand, the obstacle on the way to this trial's goal, and the views' hash at reset. A finished
        episode's is the one `keep` holds."""
        if self._kept is not None:
            return self._kept
        domain = self.domain
        return {
            "violation": self.violation,
            "first_contact": None if self.first_contact is None else dict(self.first_contact),
            "picked": list(self.picked),
            "max_lift_m": dict(self.max_lift),
            "goals_met": [
                task
                for task, goal in self.goals.items()
                if all(bool(domain._eval_predicate(predicate)) for predicate in goal)
            ],
            "obstacles": {name: centre.tolist() for name, centre in self.centres.items()},
            "on_the_way": self.on_the_way,
            "image_hash": self.image_hash,
        }
