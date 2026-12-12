"""The composition study's demonstrator and its operator's carry (README, "Composition"; design §2). The
demonstrator: a skilled person's demonstrations stood in for by pi0.5 and a script taking control by phase, each
doing the part it is reliable at.

1. reach and grasp: pi0.5 alone, told the task, unsteered;
2. carry: the script alone, from the moment the bowl is held and lifted (`LiberoScene.picked`) when an obstacle
   stands on its route: up to a carry height, past the obstacle with a clearance (its footprint, the scene's carried
   clearance and a margin) on the side away from the other obstacles and the fixtures, to a hand-back point past it,
   rotation held and the gripper closed;
3. place: pi0.5 alone again, from a fresh chunk, told the task.

The test's operator (`CarryIntent`) goes around the obstacle the same way: during the carry it pushes along the same
route instead of meaning the policy's plan, which heads straight through the obstacle.

Both read the simulator's state (`LiberoScene`: where the obstacles stand, whether the bowl is held). That is
simulator knowledge standing in for a person's eyes and never part of the method: no module is trained on it, only on
the demonstrations it produces and on what the operator commands. A study file's `carry:` block sets the route
(configs/study_composition.yaml) and turns the operator's carry on; `demonstrator: true` adds the demonstrator
(configs/study_composition_demos.yaml), which `Session._rollout_kwargs` puts in the policy's place and its `hook` on
the executed action.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from lerobot.policies.steering import GRIPPER_CLOSE, GRIPPER_DIM

if TYPE_CHECKING:
    from lerobot.envs.libero_scene import LiberoScene

PHASES = ("reach", "carry", "place")


@dataclass(frozen=True)
class CarrySettings:
    """The carry's route and pace, starting values to be tuned on the demonstrations' pilot. The demonstrator drives
    along the route; the test's operator pushes along it."""

    margin: float = 0.02  # m, added to the obstacle's footprint and the scene's carried clearance
    lift: float = 0.08  # m, the carry height above where the bowl was grasped
    handback: float = 0.03  # m past the far passing point, along the route, where pi0.5 takes over
    gain: float = 20.0  # translation command per metre of the bowl's distance to its waypoint
    speed: float = 0.6  # the largest translation command (the action's units)
    tolerance: float = 0.015  # m: a waypoint counts as reached within this distance
    max_carry_steps: int = 150  # a carry that has not reached its last waypoint by then hands back anyway

    @classmethod
    def from_spec(cls, spec: dict | None, where: str) -> CarrySettings | None:
        """The settings of a study file's `carry:` block (None: no carry; `{}`: the defaults).
        Raises `ValueError` for a key that is not one of the settings."""
        if spec is None:
            return None
        if not isinstance(spec, dict):
            raise ValueError(f"{where}: carry must be a mapping of {', '.join(cls.__dataclass_fields__)}")
        unknown = sorted(set(spec) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(
                f"{where}: unknown key(s) carry.{', carry.'.join(unknown)} "
                f"(expected one of {', '.join(cls.__dataclass_fields__)})"
            )
        return cls(**spec)

    def command(self, bowl: np.ndarray, waypoint: np.ndarray) -> np.ndarray:
        """The translation command (3,) toward `waypoint`: `gain` times the bowl's distance to it, at most `speed`."""
        command = self.gain * (waypoint - bowl)
        norm = float(np.linalg.norm(command))
        return command * (self.speed / norm) if norm > self.speed else command


class Demonstrator:
    """pi0.5 (`policy`, set by the session) with the script's carry in between. `goal_task` is the trial's task (its
    destination), set before each rollout; `scene()` gives the episode's `LiberoScene` (None without one: pi0.5
    does the whole trial). `select_action` stands in for the policy, `hook` for the executed action."""

    def __init__(self, settings: CarrySettings, scene: Callable[[], LiberoScene | None]):
        self.settings, self.scene = settings, scene
        self.policy = None
        self.goal_task: int | None = None
        self._start()

    def _start(self) -> None:
        self.phase = "reach"
        self.path: np.ndarray | None = None
        self._step = self._carry_steps = self._target = 0
        self._last: torch.Tensor | None = None
        self._carry_from: int | None = None
        self._place_from: int | None = None
        self._reached = False

    def reset(self) -> None:
        """A new episode: back to the reach, the policy's chunk queue emptied."""
        self._start()
        self.policy.reset()

    def select_action(self, batch) -> torch.Tensor:
        """pi0.5's action, except during the carry, which does not call it (the hook writes the carry's action)."""
        if self.phase == "carry" and self._last is not None:
            return torch.zeros_like(self._last)
        self._last = self.policy.select_action(batch)
        return self._last

    def hook(self, action: np.ndarray) -> np.ndarray:
        """The executed action (1, 7) in the environment's units: the phase is brought up to date from the scene,
        then the carry replaces the action and the other phases pass it through."""
        step, self._step = self._step, self._step + 1
        scene = self.scene()
        if scene is None:
            return action
        if self.phase == "reach" and scene.on_the_way and scene.moved in scene.picked:
            self.phase, self._carry_from = "carry", step
            assert self.goal_task is not None
            self.path = Demonstrator.carry_path(scene, self.goal_task, self.settings)
        if self.phase != "carry":
            return action
        bowl = np.asarray(scene.position(scene.moved), dtype=np.float64)
        assert self.path is not None
        while (
            self._target < len(self.path)
            and np.linalg.norm(bowl - self.path[self._target]) < self.settings.tolerance
        ):
            self._target += 1
        self._carry_steps += 1
        carried = np.zeros_like(action)
        carried[:, :3] = self.settings.command(bowl, self.path[min(self._target, len(self.path) - 1)])
        carried[:, GRIPPER_DIM] = GRIPPER_CLOSE
        if self._target >= len(self.path) or self._carry_steps >= self.settings.max_carry_steps:
            self._reached = self._target >= len(self.path)
            self.phase, self._place_from = "place", step
            self.policy.reset()  # pi0.5 places from a fresh chunk
        return carried

    def summary(self) -> dict:
        """What the trial's record keeps: the steps the carry and the place began at, and whether the carry reached
        its last waypoint (None and False when there was no carry)."""
        return {"carry_from": self._carry_from, "place_from": self._place_from, "reached": self._reached}

    @staticmethod
    def carry_path(scene: LiberoScene, goal_task: int, settings: CarrySettings) -> np.ndarray:
        """The carry's waypoints (4, 3), from where the bowl is when it starts: past the obstacle on its route to
        task `goal_task`'s destination, away from the other obstacles and the fixtures (the table and the destination
        excepted)."""
        start = np.asarray(scene.position(scene.moved), dtype=np.float64)
        assert scene.on_the_way is not None
        destination = Demonstrator.destination(scene, goal_task)
        obstacle = scene.centres[scene.on_the_way]
        clearance = scene.footprints[scene.on_the_way] + scene.spec["clearance"]["carried"] + settings.margin
        avoid = [np.asarray(c) for name, c in scene.centres.items() if name != scene.on_the_way]
        avoid += [
            np.asarray(scene.position(name))
            for name in scene.domain.fixtures_dict
            if name not in ("main_table", destination)
        ]
        return Demonstrator.waypoints(
            start,
            np.asarray(scene.position(destination), dtype=np.float64),
            np.asarray(obstacle, dtype=np.float64),
            clearance,
            avoid,
            settings.lift,
            settings.handback,
        )

    @staticmethod
    def waypoints(
        start: np.ndarray,
        destination: np.ndarray,
        obstacle: np.ndarray,
        clearance: float,
        avoid: list[np.ndarray],
        lift: float,
        handback: float,
    ) -> np.ndarray:
        """Four waypoints (4, 3), all `lift` above `start`: straight up, then two passing points `clearance` to the
        side of the obstacle (which may stand off the route line) at its position along the route minus and plus
        `clearance`, then the hand-back point `handback` further on. The side is the one whose passing points lie
        farther from the nearest of `avoid` (horizontal distances; the left of the route when there is nothing to
        avoid). Positions along the route are kept between the start and the destination."""
        u = (destination - start)[:2]
        length = float(np.linalg.norm(u))
        u = u / length
        normal = np.array([-u[1], u[0]])
        to_obstacle = obstacle[:2] - start[:2]  # the scene places obstacles by their centre's (x, y)
        along = float(to_obstacle @ u)
        offset = float(to_obstacle @ normal)  # how far the obstacle stands off the route line

        def at(s: float, side: float) -> np.ndarray:
            lateral = offset + side * clearance if side else 0.0
            return np.array([*(start[:2] + np.clip(s, 0.0, length) * u + lateral * normal), start[2] + lift])

        def room(side: float) -> float:
            points = [at(along - clearance, side)[:2], at(along + clearance, side)[:2]]
            return min(float(np.linalg.norm(p - np.asarray(a)[:2])) for p in points for a in avoid)

        side = 1.0 if not avoid or room(1.0) >= room(-1.0) else -1.0
        return np.stack(
            [
                at(0.0, 0.0),
                at(along - clearance, side),
                at(along + clearance, side),
                at(along + clearance + handback, side),
            ]
        )

    @staticmethod
    def destination(scene, goal_task: int) -> str:
        """The object or fixture the goal's first predicate puts the moved object on: its last argument, or the
        object or fixture whose name that argument starts with (a region, `flat_stove_1_cook_region`)."""
        target = scene.goals[goal_task][0][-1]
        names = [*scene.domain.objects_dict, *scene.domain.fixtures_dict]
        if target in names:
            return target
        for name in names:
            if target.startswith(name + "_"):
                return name
        raise ValueError(
            f"task {goal_task}'s goal names {target}, which is no object or fixture of the scene"
        )


class CarryIntent:
    """The test's operator during the carry: a person who goes around the obstacle. Before the carry it means the
    policy's plan (`intent` gives None). Once the bowl is held and lifted with an obstacle on its route, at each of
    its updates it pushes toward the first waypoint of the demonstrator's route (`Demonstrator.carry_path`, from where
    the bowl is then) the bowl has not passed, at the carry's pace, rotation still and the gripper closed. A waypoint
    counts as passed once the bowl is past it, or within `tolerance` of it, along its leg of the route seen from
    above. The operator does not drive the robot, so the bowl may cut a corner or never reach the carry height: the
    rise is in every push (the waypoints stand at the carry height) but never holds the operator back, and the
    straight rise of the route's first leg is folded into the push toward the first passing point. Past the last
    waypoint, or `max_carry_steps` environment steps into the carry, it means the plan again, for good. The session
    resets it with the operator and asks it at each of the operator's updates.
    """

    def __init__(self, settings: CarrySettings):
        self.settings = settings
        self.reset()

    def reset(self) -> None:
        """A new episode: back to the reach."""
        self.phase = "reach"
        self.path: np.ndarray | None = None
        self._legs: np.ndarray | None = None
        self._target = self._carry_from = 0

    def intent(self, scene: LiberoScene | None, goal_task: int | None, step: int) -> np.ndarray | None:
        """The operator's push (7,) in the environment's units at environment step `step`, or None where it means
        the policy's plan (no scene or task, before the carry and after it)."""
        if scene is None or goal_task is None or self.phase == "place":
            return None
        bowl = np.asarray(scene.position(scene.moved), dtype=np.float64) if scene.moved else None
        if self.phase == "reach":
            if bowl is None or not (scene.on_the_way and scene.moved in scene.picked):
                return None
            self.phase, self._carry_from = "carry", step
            self.path = Demonstrator.carry_path(scene, goal_task, self.settings)
            legs = np.diff(np.vstack([bowl, self.path]), axis=0)
            legs[:, 2] = 0.0  # progress is judged from above
            norms = np.linalg.norm(legs, axis=1, keepdims=True)
            self._legs = np.divide(legs, norms, out=np.zeros_like(legs), where=norms > 0)
        assert self.path is not None and self._legs is not None and bowl is not None
        while (
            self._target < len(self.path)
            and (bowl - self.path[self._target]) @ self._legs[self._target] >= -self.settings.tolerance
        ):
            self._target += 1
        if self._target >= len(self.path) or step - self._carry_from >= self.settings.max_carry_steps:
            self.phase = "place"
            return None
        push = np.zeros(7)
        push[:3] = self.settings.command(bowl, self.path[self._target])
        push[GRIPPER_DIM] = GRIPPER_CLOSE
        return push
