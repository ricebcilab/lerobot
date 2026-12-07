"""The obstacle study's scene: LIBERO-Goal's bowl scene with a utensil holder and a pepper mill on the bowl's two
routes (README, "Obstacles: a task module").

The bowl can go on the stove (LIBERO-Goal task 1) or on the plate (task 8). One obstacle stands on each straight
route from the bowl, at a seeded place; which obstacle takes which route is the layout's `holder_route`. A trial of
either destination runs on the same LIBERO reset (task 1's environment, its goal predicate switched), so the two
intentions meet the same scene, image for image. A trial counts when the bowl is placed where it was asked
(`success`) and neither obstacle was touched by the robot or the bowl on the way (`violation` false); `joint` in the
records is both.
"""

import hashlib
import xml.etree.ElementTree as ET  # nosec B405 - the XML is the simulator's own model

import numpy as np
from torch.utils._pytree import tree_map

BOWL = "akita_black_bowl_1"
PHYSICAL_TASK = 1  # the LIBERO-Goal task whose environment and initial states every trial runs on
# a goal is the LIBERO-Goal task it comes from: the fixture the bowl goes on, the region LIBERO's `on` predicate
# reads, and its name in an instruction
DESTINATIONS = {1: "flat_stove_1", 8: "plate_1"}
REGIONS = {1: "flat_stove_1_cook_region", 8: "plate_1"}
NAMES = {1: "stove", 8: "plate"}
HOLDER, MILL = "mars_utensil_holder", "mars_pepper_mill"  # the obstacles' bodies
OBSTACLES = {HOLDER: "utensil_holder", MILL: "pepper_mill"}  # their names in the records
RADIUS = 0.028  # m, either obstacle's footprint
BOWL_RADIUS = (
    0.050  # m, the bowl's approximate rim: an obstacle within RADIUS + BOWL_RADIUS of a route blocks it
)
PICK_LIFT = 0.025  # m above its start, both finger pads on it: an object counts as picked up


def goal_instruction(goal: int) -> str:
    """What the operator means: the scene's instruction for this destination."""
    return f"put the bowl on the {NAMES[goal]}"


def route_obstacle(goal: int, holder_route: int) -> str:
    """The obstacle on the way to `goal` when the holder stands on `holder_route`'s."""
    return OBSTACLES[HOLDER if goal == holder_route else MILL]


def segment_distance(start, end, point) -> float:
    delta = end - start
    t = np.clip(np.dot(point - start, delta) / max(np.dot(delta, delta), 1e-12), 0, 1)
    return float(np.linalg.norm(start + t * delta - point))


def obstacle_xml(xml: str) -> str:
    """The scene's model with the two obstacles added, each a fixed (mocap) body of solid geoms: a ceramic crock
    with two wooden utensils, 18.4 cm tall with them, and a wooden pepper mill. Dimensions in metres."""
    root = ET.fromstring(xml)  # nosec B314
    ceramic, wood = "0.26 0.54 0.55 1", "0.73 0.45 0.22 1"
    bodies = {
        (HOLDER, "holder_", "0 0 -1"): [
            ("cup", "cylinder", "0 0 .057", ".028 .057", ceramic),
            ("rim", "cylinder", "0 0 .114", ".029 .002", ceramic),
            ("inside", "cylinder", "0 0 .116", ".024 .0005", ".12 .18 .18 1"),
            ("spoon_handle", "capsule", ".010 0 .136", ".0035 .025", wood),
            ("spoon", "ellipsoid", ".010 0 .165", ".011 .004 .016", wood),
            ("turner_handle", "capsule", "-.012 .003 .14", ".003 .028", wood),
            ("turner", "box", "-.012 .003 .172", ".009 .0025 .012", wood),
        ],
        (MILL, "mill_", "0 0 -2"): [
            ("base", "cylinder", "0 0 .014", ".028 .014", ".31 .13 .055 1"),
            ("waist", "capsule", "0 0 .060", ".018 .035", ".31 .13 .055 1"),
            ("top", "ellipsoid", "0 0 .119", ".026 .026 .031", ".31 .13 .055 1"),
            ("knob", "sphere", "0 0 .152", ".006", ".7 .7 .7 1"),
        ],
    }
    for (name, prefix, pos), parts in bodies.items():
        body = ET.SubElement(root.find("worldbody"), "body", name=name, mocap="true", pos=pos)
        for part, kind, at, size, color in parts:
            ET.SubElement(
                body,
                "geom",
                name=prefix + part,
                type=kind,
                pos=at,
                size=size,
                rgba=color,
                group="1",
                contype="1",
                conaffinity="1",
            )
    return ET.tostring(root, encoding="unicode")


class ObstacleScene:
    """The two obstacles in a session's LIBERO-Goal task-1 environment (`Session.set_scene("libero_goal", 1)`,
    then `ObstacleScene(session.vec_env.envs[0])`): `reset` lays a trial out, `step` executes one action on the
    simulator itself (the vector env would reset the scene on success, before the bowl's final pose is read)."""

    def __init__(self, env):
        self.env = env.unwrapped
        self.env._ensure_env()
        self.domain = self.env._env.env
        self.domain.set_xml_processor(obstacle_xml)

    def position(self, name: str) -> np.ndarray:
        model = self.domain.sim.model
        obj = self.domain.objects_dict.get(name) or self.domain.fixtures_dict[name]
        return self.domain.sim.data.body_xpos[model.body_name2id(obj.root_body)].copy()

    def reset(self, spec, layout_seed: int, holder_route: int):
        """Reset to `spec`'s initial state with the goal `spec.task_id` (1 the stove, 8 the plate), the holder on
        `holder_route`'s route and the mill on the other, each at the place `layout_seed` draws; returns the
        observation. The scene and both obstacles' places do not depend on the goal."""
        self.env.reset(seed=spec.env_seed, options={"init_state_id": spec.init_state_id})
        sim = self.domain.sim
        self.start = self.position(BOWL)
        self.goal = self.position(DESTINATIONS[spec.task_id])
        self.first_contact = None
        self.violation = False
        self.control_step = 0
        names = [sim.model.geom_id2name(i) or "" for i in range(sim.model.ngeom)]
        labels = {sim.model.body_name2id(body): name for body, name in OBSTACLES.items()}
        self.obstacle_geoms = {i: labels[b] for i, b in enumerate(sim.model.geom_bodyid) if b in labels}
        self.contact_groups = {
            i: "bowl" if name.startswith(BOWL) else "robot"
            for i, name in enumerate(names)
            if name.startswith((BOWL, "robot0_", "gripper0_"))
        }
        for body in OBSTACLES:  # out of the scene while the places are drawn
            sim.data.mocap_pos[sim.model.body_mocapid[sim.model.body_name2id(body)]] = [0, 0, -2]
        sim.forward()
        self.centers = {}
        for destination in DESTINATIONS:
            body = HOLDER if destination == holder_route else MILL
            self.centers[destination] = self._draw_center(
                body, destination, np.random.SeedSequence([layout_seed, destination])
            )
        self.center = self.centers[spec.task_id]  # the obstacle on the way to this trial's goal
        self._place(HOLDER if spec.task_id == holder_route else MILL, self.center)
        obs = self._observation(self.domain._get_observations(force_update=True))

        # Robosuite integrates several physics steps per control step: a contact that comes and goes within one
        # is latched too.
        step = getattr(sim, "_unmonitored_step", sim.step)
        sim._unmonitored_step = step

        def monitored_step(*args, **kwargs):
            step(*args, **kwargs)
            if self.first_contact is None:
                for obstacle_id, gid in self.obstacle_contacts():
                    if gid in self.contact_groups:
                        self.first_contact = {
                            "step": self.control_step,
                            "with": self.contact_groups[gid],
                            "geom": names[gid],
                            "obstacle": self.obstacle_geoms[obstacle_id],
                            "link": sim.model.body_id2name(sim.model.geom_bodyid[gid]),
                        }
                        self.violation = True
                        break

        sim.step = monitored_step

        # One physical reset serves both intentions: LIBERO reads this predicate for its reward and its
        # termination, and the session reads the instruction as the operator's task.
        self.domain.parsed_problem["goal_state"] = [["on", BOWL, REGIONS[spec.task_id]]]
        self.env.task_description = goal_instruction(spec.task_id)
        for destination, center in self.centers.items():
            anchor = self.position(DESTINATIONS[destination])[:2]
            if segment_distance(self.start[:2], anchor, center) > RADIUS + BOWL_RADIUS:
                raise RuntimeError("an obstacle missed its route")
        self.image_hash = hashlib.sha256(
            b"".join(obs["pixels"][k].tobytes() for k in ("image", "image2"))
        ).hexdigest()
        self._initial_z = {name: self.position(name)[2] for name in self.domain.objects_dict}
        self.picked: list[str] = []
        self.max_lift = dict.fromkeys(self._initial_z, 0.0)
        return obs

    def obstacle_contacts(self):
        """The contacts in force with an obstacle: (the obstacle's geom, the other geom)."""
        data = self.domain.sim.data
        for contact in data.contact[: data.ncon]:
            if contact.dist <= 0:
                if contact.geom1 in self.obstacle_geoms:
                    yield contact.geom1, contact.geom2
                elif contact.geom2 in self.obstacle_geoms:
                    yield contact.geom2, contact.geom1

    def _draw_center(self, body: str, destination: int, seed) -> np.ndarray:
        """A place for `body` on the straight route from the bowl to `destination`: between 38% and 62% of the
        way, close enough to the line to block a carried bowl, clear of the bowl, both destinations, the other
        route and the obstacle already placed, and standing free. The body is left there."""
        anchor = self.position(DESTINATIONS[destination])
        other = self.position(DESTINATIONS[next(d for d in DESTINATIONS if d != destination)])
        rng = np.random.default_rng(seed)
        delta = anchor[:2] - self.start[:2]
        side = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
        width = RADIUS + BOWL_RADIUS - 0.003
        keep_clear = (self.start[:2], *(self.position(name)[:2] for name in DESTINATIONS.values()))
        for _ in range(1000):
            center = self.start[:2] + rng.uniform(0.38, 0.62) * delta + rng.uniform(-width, width) * side
            if not all(np.linalg.norm(center - p) > RADIUS + 0.012 for p in keep_clear):
                continue
            if segment_distance(self.start[:2], other[:2], center) <= RADIUS + BOWL_RADIUS:
                continue
            if any(np.linalg.norm(center - placed) < 2 * RADIUS + 0.012 for placed in self.centers.values()):
                continue
            self._place(body, center)
            if (
                next(self.obstacle_contacts(), None) is None
            ):  # it stands just above the table, touching nothing
                return center
        raise ValueError(f"no place for {OBSTACLES[body]} on the route from {self.start} to {anchor}")

    def _place(self, body: str, center) -> None:
        sim = self.domain.sim
        index = sim.model.body_mocapid[sim.model.body_name2id(body)]
        sim.data.mocap_pos[index] = [*center, self.domain.table_offset[2] + 0.0001]
        sim.forward()

    def _observation(self, raw):
        return tree_map(lambda x: np.expand_dims(x, 0), self.env._format_raw_obs(raw))

    def step(self, action):
        """Execute one env action: (observation, done, success)."""
        raw, _, done, _ = self.env._env.step(action)
        if self.first_contact and "grasped" not in self.first_contact:
            self.first_contact.update(
                grasped=self._holds(BOWL), finger_positions=raw["robot0_gripper_qpos"].ravel().tolist()
            )
        self.control_step += 1
        success = self.env._env.check_success()
        for name, initial in self._initial_z.items():
            lift = float(self.position(name)[2] - initial)
            self.max_lift[name] = max(lift, self.max_lift[name])
            if lift >= PICK_LIFT and name not in self.picked and self._holds(name):
                self.picked.append(name)
        return self._observation(raw), bool(done or success), bool(success)

    def _holds(self, name: str) -> bool:
        return bool(
            self.domain._check_grasp(
                self.domain.robots[0].gripper, self.domain.objects_dict[name].contact_geoms
            )
        )

    def outcome(self) -> dict:
        """What the trial did with the objects: those picked up (in order), each one's highest lift, and where the
        bowl ended."""
        states = self.domain.object_states_dict
        return {
            "picked": self.picked,
            "max_lift_m": self.max_lift,
            "bowl_final_on": [
                name for goal, name in NAMES.items() if states[REGIONS[goal]].check_ontop(states[BOWL])
            ],
        }
