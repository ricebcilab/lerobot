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
"""A LIBERO scene's obstacles from a spec (`lerobot.envs.libero_scene`): the parts that need no simulator."""

from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.envs.libero_scene import LiberoScene, scene_spec

HOLDER = {
    "radius": 0.028,
    "geoms": [
        {"type": "cylinder", "pos": [0, 0, 0.057], "size": [0.028, 0.057], "rgba": [0.26, 0.54, 0.55, 1]}
    ],
}
SPEC = {
    "shapes": {"holder": HOLDER, "mill": HOLDER},
    "obstacles": [
        {"name": "holder", "shape": "holder", "between": ["bowl", "stove"], "id": 1},
        {"name": "mill", "shape": "mill", "between": ["bowl", "plate"], "id": 8},
    ],
}
POS = {"bowl": np.array([-0.05, 0.0]), "stove": np.array([-0.2, 0.25]), "plate": np.array([0.05, 0.25])}


def test_a_spec_gets_its_defaults_and_refuses_what_it_does_not_know():
    out = scene_spec(SPEC)
    assert out["clearance"] == {"margin": 0.012, "carried": 0.05}
    assert out["obstacles"][0]["place"] == {
        "kind": "between",
        "a": "bowl",
        "b": "stove",
        "along": [0.38, 0.62],
        "within": None,
    }
    assert out["obstacles"][0]["scale"] == 1.0 and out["obstacles"][1]["id"] == 8
    assert out["fixtures"] == "avoid" and scene_spec({**SPEC, "fixtures": "ignore"})["fixtures"] == "ignore"
    assert scene_spec(None) is None and scene_spec({}) is None
    assert (
        scene_spec(out) == out
    )  # a normalized spec is a spec: a config checks it, the env takes it as it is
    for bad in (
        {"obstacles": [{"name": "x", "shape": "holder", "object": "ketchup", "at": [0, 0]}]},  # two bodies
        {"obstacles": [{"name": "x", "shape": "holder"}]},  # no place
        {
            "obstacles": [{"name": "x", "shape": "holder", "at": [0, 0], "region": [[0, 0], [1, 1]]}]
        },  # two places
        {"obstacles": [{"name": "x", "shape": "nowhere", "at": [0, 0]}]},  # a shape nobody defined
        {"walls": []},
        {"fixtures": "sometimes"},
    ):
        with pytest.raises(ValueError, match="scene"):
            scene_spec({"shapes": {"holder": HOLDER}, **bad})


def test_places_follow_the_seed_the_assignment_and_the_clearances():
    spec = scene_spec(SPEC)
    args = (spec["obstacles"], {"holder": 0.028, "mill": 0.028})
    kw = {"clearance": spec["clearance"], "position": POS.__getitem__, "free": lambda name, xy: True}
    own = LiberoScene.place_obstacles(*args, assignment=[0, 1], layout_seed=7, **kw)
    again = LiberoScene.place_obstacles(*args, assignment=[0, 1], layout_seed=7, **kw)
    swapped = LiberoScene.place_obstacles(*args, assignment=[1, 0], layout_seed=7, **kw)
    other = LiberoScene.place_obstacles(*args, assignment=[0, 1], layout_seed=8, **kw)
    assert all(np.array_equal(own[k], again[k]) for k in own)
    assert not np.array_equal(own["holder"], other["holder"])
    # swapped: each stands at the place written under the other
    assert np.array_equal(own["holder"], swapped["mill"]) and np.array_equal(own["mill"], swapped["holder"])
    assert (
        LiberoScene.segment_distance(POS["bowl"], POS["stove"], own["holder"]) <= 0.078
    )  # it blocks its own route
    assert (
        LiberoScene.segment_distance(POS["bowl"], POS["plate"], own["holder"]) > 0.078
    )  # and leaves the other free
    assert np.linalg.norm(own["holder"] - own["mill"]) >= 0.068
    assert all(np.linalg.norm(own["holder"] - p) > 0.040 for p in POS.values())
    with pytest.raises(ValueError, match="permutation"):
        LiberoScene.place_obstacles(*args, assignment=[0, 0], layout_seed=7, **kw)


# ---------------------------------------------------------------- in a simulator (MuJoCo alone, no LIBERO)

TABLE = """
<mujoco>
  <worldbody>
    <geom name="table" type="box" pos="0 0 0.45" size="0.6 0.6 0.45"/>
    <body name="stove" pos="-0.3 0.2 0.91"><geom name="stove_g0" type="box" size="0.08 0.08 0.01"/></body>
    <body name="bowl" pos="0 0 0.921"><freejoint/><geom name="bowl_g0" type="cylinder" size="0.04 0.02"/></body>
    <body name="plate" pos="0.25 0.2 0.906"><freejoint/><geom name="plate_g0" type="cylinder" size="0.06 0.005"/></body>
    <body name="robot0_hand" pos="0 -0.4 1.3" gravcomp="1">
      <joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
      <joint name="z" type="slide" axis="0 0 1"/>
      <geom name="gripper0_finger" type="sphere" size="0.02"/>
    </body>
  </worldbody>
</mujoco>
"""
GOALS = {1: [["on", "bowl", "stove"]], 8: [["on", "bowl", "plate"]]}


class _Named:
    """robosuite's view of a MuJoCo struct: its fields, and names by id."""

    def __init__(self, mujoco, struct, model=None):
        self._mujoco, self._struct, self._names = mujoco, struct, model or struct
        self._model = self._data = struct

    def __getattr__(self, name):
        return getattr(self._struct, name)

    @property
    def body_xpos(self):
        return self._struct.xpos

    def body_name2id(self, name):
        return self._mujoco.mj_name2id(self._names, self._mujoco.mjtObj.mjOBJ_BODY, name)

    def body_id2name(self, index):
        return self._mujoco.mj_id2name(self._names, self._mujoco.mjtObj.mjOBJ_BODY, int(index))

    def geom_id2name(self, index):
        return self._mujoco.mj_id2name(self._names, self._mujoco.mjtObj.mjOBJ_GEOM, int(index))


class _Domain:
    """What `LiberoScene` asks of LIBERO's BDDL domain, on a table with a stove (a fixture), a bowl and a plate
    (objects) and one robot geom on three slides."""

    workspace_offset = (0.0, 0.0, 0.9)

    def __init__(self, scene):
        import mujoco

        self._mujoco = mujoco
        model = mujoco.MjModel.from_xml_string(scene.xml(TABLE))
        self.sim = SimpleNamespace(
            model=_Named(mujoco, model), data=_Named(mujoco, mujoco.MjData(model), model)
        )
        self.sim.forward = lambda: mujoco.mj_forward(model, self.sim.data._struct)
        self.sim.step = lambda: mujoco.mj_step(model, self.sim.data._struct)
        self.sim.forward()
        self.objects_dict = {n: SimpleNamespace(root_body=n, contact_geoms=[n]) for n in ("bowl", "plate")}
        self.fixtures_dict = {"stove": SimpleNamespace(root_body="stove")}
        self.object_states_dict = dict.fromkeys(("bowl", "plate", "stove"))
        self.robots = [SimpleNamespace(gripper=None)]

    def _check_grasp(self, gripper, geoms):
        return False

    def _eval_predicate(self, predicate):  # ["on", a, b]: a is within 5 cm of b, seen from above
        here, there = (self.sim.data.body_xpos[self.sim.model.body_name2id(n)] for n in predicate[1:])
        return bool(np.linalg.norm((here - there)[:2]) < 0.05)

    def move(self, joint: str, value: float):
        model = self.sim.model._struct
        address = model.jnt_qposadr[self._mujoco.mj_name2id(model, self._mujoco.mjtObj.mjOBJ_JOINT, joint)]
        self.sim.data.qpos[address] = value
        self.sim.forward()


def _scene(*obstacles, **keys):
    pytest.importorskip("mujoco")
    scene = LiberoScene(
        scene_spec({"shapes": {"holder": HOLDER, "mill": HOLDER}, "obstacles": list(obstacles), **keys})
    )
    return scene, _Domain(scene)


RAW = {"robot0_gripper_qpos": np.zeros(2)}


def test_a_trial_is_laid_out_and_the_first_touch_is_latched():
    scene, domain = _scene(*SPEC["obstacles"])
    scene.reset(domain, GOALS, 1, layout_seed=3)
    assert scene.on_the_way == "holder" and set(scene.centres) == {"holder", "mill"}
    body = domain.sim.model.body_name2id("mars_holder")
    np.testing.assert_allclose(domain.sim.data.body_xpos[body], [*scene.centres["holder"], 0.9001])
    scene.after_step(RAW)
    assert scene.outcome()["violation"] is False and scene.outcome()["goals_met"] == []
    x, y = scene.centres["holder"]  # the robot's one geom comes down into the holder
    for joint, value in (("x", x), ("y", y + 0.4), ("z", -0.3)):
        domain.move(joint, value)
    domain.sim.step()
    scene.after_step(RAW)
    outcome = scene.outcome()
    assert outcome["violation"] and outcome["first_contact"] == {
        "step": 1,
        "with": "robot",
        "geom": "gripper0_finger",
        "obstacle": "holder",
        "link": "robot0_hand",
        "grasped": False,
        "finger_positions": [0.0, 0.0],
    }
    assert outcome["obstacles"]["holder"] == [x, y] and outcome["on_the_way"] == "holder"


def test_a_place_in_a_fixture_is_refused_though_fixed_bodies_make_no_contact():
    post = {"name": "post", "shape": "holder"}
    scene, domain = _scene(
        {**post, "at": [-0.3, 0.2]}
    )  # on the stove: two fixed bodies, so no contact arises
    with pytest.raises(ValueError, match="post.*touches"):
        scene.reset(domain, GOALS, 1)
    scene, domain = _scene({**post, "at": [-0.3, 0.2]}, fixtures="ignore")  # a scene may say it does not mind
    scene.reset(domain, GOALS, 1)
    assert scene.centres["post"].tolist() == [-0.3, 0.2]
    scene, domain = _scene({**post, "at": [0.0, 0.0]})  # on the bowl: an object, which does make contact
    with pytest.raises(ValueError, match="post.*touches"):
        scene.reset(domain, GOALS, 1)
    scene, domain = _scene({**post, "at": [-0.3, -0.2]})  # on the free table, a hair above it
    scene.reset(domain, GOALS, 1)
    assert scene.centres["post"].tolist() == [-0.3, -0.2]
