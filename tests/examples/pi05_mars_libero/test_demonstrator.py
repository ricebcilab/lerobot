"""The composition study's demonstrator (demonstrator.py): pi0.5 reaches and grasps, a script carries the bowl
past the obstacle on its route with a clearance, pi0.5 places it; and the obstacle-aware operator, who pushes along
that route during the carry."""

from types import SimpleNamespace

import numpy as np
import torch
from demonstrator import CarryIntent, CarrySettings, Demonstrator

from lerobot.envs.libero_scene import LiberoScene
from lerobot.policies.steering import GRIPPER_CLOSE

BOWL = "akita_black_bowl_1"


class _Scene:
    """What the demonstrator reads of `LiberoScene`."""

    moved, on_the_way = BOWL, "utensil_holder"
    centres = {"utensil_holder": np.array([0.2, 0.0]), "pepper_mill": np.array([0.2, 0.15])}  # (x, y)
    footprints = {"utensil_holder": 0.028, "pepper_mill": 0.028}
    spec = {"clearance": {"carried": 0.05}}
    goals = {1: [["On", BOWL, "flat_stove_1_cook_region"]]}
    domain = SimpleNamespace(fixtures_dict={"main_table": 0, "flat_stove_1": 0}, objects_dict={BOWL: 0})

    def __init__(self):
        self.picked, self.bowl = [], np.array([0.0, 0.0, 0.9])

    def position(self, name):
        return {BOWL: self.bowl, "flat_stove_1": np.array([0.4, 0.0, 0.9])}[name]


class _Policy:
    def __init__(self):
        self.calls = self.resets = 0

    def reset(self):
        self.resets += 1

    def select_action(self, batch):
        self.calls += 1
        return torch.ones(1, 7)


def test_the_demonstrator_hands_over_at_the_grasp_and_past_the_obstacle_with_the_clearance():
    start, stove, holder = np.array([0.0, 0.0, 0.9]), np.array([0.4, 0.0, 0.9]), np.array([0.2, 0.0, 0.9])
    path = Demonstrator.waypoints(start, stove, holder, 0.1, [np.array([0.2, 0.15, 0.9])], 0.08, 0.03)
    assert path.shape == (4, 3) and np.allclose(path[:, 2], 0.98) and np.allclose(path[0, :2], 0)
    assert (path[1:3, 1] < 0).all()  # past the holder on the side away from the mill
    for offset in (0.0, -0.06, 0.06):  # the scene stands an obstacle up to 0.075 m off the route line
        off = holder + [0.0, offset, 0.0]
        path_off = Demonstrator.waypoints(start, stove, off, 0.1, [np.array([0.2, 0.15, 0.9])], 0.08, 0.03)
        for a, b in zip(path_off, [*path_off[1:], stove], strict=True):
            assert LiberoScene.segment_distance(a[:2], b[:2], off[:2]) >= 0.1 - 1e-9, offset
    assert Demonstrator.destination(_Scene(), 1) == "flat_stove_1"

    scene, policy = _Scene(), _Policy()
    demo = Demonstrator(CarrySettings(), scene=lambda: scene)
    demo.policy, demo.goal_task = policy, 1
    demo.reset()
    executed = demo.hook(demo.select_action({}).numpy())
    assert demo.phase == "reach" and policy.calls == 1 and np.allclose(executed, 1)
    scene.picked.append(BOWL)  # held and lifted: the script takes the translation
    executed = demo.hook(demo.select_action({}).numpy())
    assert demo.phase == "carry" and executed[0, 2] > 0 and np.allclose(executed[0, 3:6], 0)
    assert executed[0, 6] == 1.0 and np.linalg.norm(executed[0, :3]) <= 0.6 + 1e-9
    clearance = 0.028 + 0.05 + 0.02
    assert np.isclose(LiberoScene.segment_distance(demo.path[1, :2], demo.path[2, :2], holder[:2]), clearance)
    for waypoint in demo.path:  # the bowl arrives at each waypoint in turn
        scene.bowl = waypoint.copy()
        demo.hook(demo.select_action({}).numpy())
    # pi0.5 again, from a fresh chunk
    assert demo.phase == "place" and policy.calls == 2 and policy.resets == 2
    assert demo.summary() == {"carry_from": 1, "place_from": 5, "reached": True}

    stuck = Demonstrator(CarrySettings(max_carry_steps=5), scene=lambda: scene)
    stuck.policy, stuck.goal_task = policy, 1
    stuck.reset()
    scene.bowl = np.array([0.0, 0.0, 0.9])
    for _ in range(6):
        stuck.hook(stuck.select_action({}).numpy())
    assert stuck.phase == "place" and stuck.summary()["reached"] is False  # it hands back what it reached


def test_the_operator_pushes_along_the_route_during_the_carry_and_means_the_plan_elsewhere():
    """The obstacle-aware operator (`CarryIntent`): the policy's plan (None) until the bowl is held and lifted with
    an obstacle on its route; then, at each update, a push toward the first waypoint of the demonstrator's route the
    bowl has not passed seen from above (up and around at once), rotation still and the gripper closed, so a bowl
    that never reaches the carry height does not hold it back; the plan again, for good, past the last one."""
    scene, carry = _Scene(), CarryIntent(CarrySettings())
    carry.reset()
    assert carry.intent(scene, 1, step=0) is None  # reaching: the policy's plan
    scene.picked.append(BOWL)
    push = carry.intent(scene, 1, step=10)
    path = Demonstrator.carry_path(scene, 1, CarrySettings())
    toward = path[1] - scene.bowl
    np.testing.assert_allclose(
        push[:3], 0.6 * toward / np.linalg.norm(toward)
    )  # the first passing point, rising
    assert toward[2] > 0 and np.allclose(push[3:6], 0) and push[6] == GRIPPER_CLOSE
    scene.bowl = np.array([path[1][0] + 0.01, path[1][1], 0.9])  # past the first passing point, never lifted
    push = carry.intent(scene, 1, step=20)
    toward = path[2] - scene.bowl
    np.testing.assert_allclose(push[:3], 0.6 * toward / np.linalg.norm(toward))  # on to the second
    scene.bowl = path[3] + [0.01, 0.0, 0.0]  # past the hand-back point
    assert carry.intent(scene, 1, step=30) is None and carry.intent(scene, 1, step=40) is None  # placing
    stuck = CarryIntent(CarrySettings(max_carry_steps=5))
    stuck.reset()
    scene.bowl = np.array([0.0, 0.0, 0.9])
    assert (
        stuck.intent(scene, 1, step=0) is not None and stuck.intent(scene, 1, step=5) is None
    )  # gives up the route
