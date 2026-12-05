"""Properties of the station port: the manifest, the action, the observation batch, the fake.

No torch and no threepio here. The real station is constructed against a stub ``threepio`` module whose
``Robot`` is a fake, because constructing ``ThreepioStation`` would otherwise need a station; the
subprocess test pins that importing the module does not import threepio at all. The letterbox test
checks aspect preservation against a frame whose content can only land where a letterbox puts it.
"""

import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from bridge import ARM_DIMS
from station import (
    IMAGE_SIZE,
    NEODROID_TIMEOUT_S,
    SCENE_IMAGES,
    STATE_DIMS,
    FakeStation,
    StationManifest,
    ThreepioStation,
    _manifest_from_observations,
    observation_batch,
    resize_with_pad,
    served_action,
)

CAMERAS = {"exterior": "scene_rgb", "wrist": "wrist_rgb"}
"""The config's camera role -> station feed mapping for a two-camera observation."""

ARM = "follower"

_ARM_OBSERVATION = {
    "observation/joint_position": np.arange(ARM_DIMS, dtype=np.float32) / 10.0,
    "observation/joint_velocity": np.zeros(ARM_DIMS, dtype=np.float32),
    "observation/gripper_position": np.array([0.25], dtype=np.float32),
    "observation/wrist_image_left": np.zeros((4, 4, 3), dtype=np.uint8),
    "neodroid/tick": 0,
}
"""One threepio observation: the three arm-state keys, a camera and one ``neodroid/*`` diagnostic."""


def _frame(height: int = 720, width: int = 1280) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def _observation() -> dict[str, np.ndarray]:
    """One station observation: two camera feeds plus the arm state, and a spare third feed."""
    exterior = _frame()
    exterior[:, : exterior.shape[1] // 2] = 255  # left half white, right half black
    return {
        "follower/joint_position": np.arange(ARM_DIMS, dtype=np.float64) / 10.0,
        "follower/gripper_position": np.array([0.25]),
        "scene_rgb": exterior,
        "wrist_rgb": _frame(480, 640),
        "extra_rgb": _frame(240, 320),
    }


def _canned(count: int = 3) -> list[dict[str, np.ndarray]]:
    """``count`` distinguishable observations, for the fake's sequence."""
    return [
        {
            "follower/joint_position": np.full(ARM_DIMS, float(index)),
            "follower/gripper_position": np.full(1, 0.5 * index),
            "front_rgb": np.full((8, 8, 3), 10 * index, dtype=np.uint8),
        }
        for index in range(count)
    ]


def _batch(obs: dict[str, np.ndarray], cameras: dict | None = None) -> dict:
    return observation_batch(
        obs, arm="follower", cameras=CAMERAS if cameras is None else cameras, task="pick the cube"
    )


# ---------------------------------------------------------------- the real station's client


class _FakeRobot:
    """threepio's ``Robot`` as ``ThreepioStation`` uses it: a manifest, warnings and one session."""

    instances: list["_FakeRobot"] = []

    def __init__(self, host: str, port: int, rate: float, timeout: float) -> None:
        self.init = (host, port, rate, timeout)
        self.manifest = SimpleNamespace(
            station="artoo",
            rate_hz=15.0,
            cameras={"observation/wrist_image_left": SimpleNamespace(width=320, height=180)},
            action=SimpleNamespace(shape=(8,)),
            build={"artoo": "0.1.0", "protocol": "1.0", "station_config": "test-v0"},
        )
        self._warnings: list[str] = []
        self.warning_reads = 0
        self.actions: list[np.ndarray | None] = []
        self.observation = _ARM_OBSERVATION
        self.closed = 0
        type(self).instances.append(self)

    @property
    def control_rate(self) -> float:
        return self.manifest.rate_hz

    @property
    def last_warnings(self) -> list[str]:
        self.warning_reads += 1
        warnings, self._warnings = self._warnings, []
        return warnings

    def reset(self) -> dict[str, np.ndarray]:
        return {key: np.array(value, copy=True) for key, value in self.observation.items()}

    def step(self, action=None) -> dict[str, np.ndarray]:
        self.actions.append(None if action is None else np.array(action, copy=True))
        self._warnings.append("late_action")
        return {key: np.array(value, copy=True) for key, value in self.observation.items()}

    def spec(self) -> dict:
        return {
            "control_rate_hz": 15.0,
            "achieved_rate_hz": 14.97,
            "late_actions": 1,
            "action_normalizations": 0,
            "tick_jitter_ms": 1.4,
            "build": {"artoo": "0.1.0", "protocol": "1.0"},
        }

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def threepio(monkeypatch):
    """A stub ``threepio`` module: ``ThreepioStation`` imports ``Robot`` from it inside ``__init__``."""
    _FakeRobot.instances = []
    module = types.ModuleType("threepio")
    module.Robot = _FakeRobot
    monkeypatch.setitem(sys.modules, "threepio", module)
    return module


def _station() -> ThreepioStation:
    return ThreepioStation("10.42.0.1", 9090, 15.0, ARM)


# ---------------------------------------------------------------- the real station


def test_the_constructor_passes_host_port_rate_and_the_neodroid_timeout(threepio):
    station = _station()
    robot = _FakeRobot.instances[-1]
    assert robot.init == ("10.42.0.1", 9090, 15.0, NEODROID_TIMEOUT_S)
    assert station.arm == ARM


def test_the_manifest_is_the_configured_arm_and_the_threepio_cameras(threepio):
    """The port's camera names are whatever the station streams; the arm and its two keys are ours."""
    assert _station().manifest == StationManifest(
        arms=(ARM,),
        cameras=("observation/wrist_image_left",),
        action_keys=(f"{ARM}/joint_velocity", f"{ARM}/gripper_position"),
        control_rate=15.0,
    )


def test_reset_normalizes_the_arm_state_and_leaves_cameras_and_diagnostics(threepio):
    observation = _station().reset()
    assert set(observation) == {
        f"{ARM}/joint_position",
        f"{ARM}/joint_velocity",
        f"{ARM}/gripper_position",
        "observation/wrist_image_left",
        "neodroid/tick",
    }
    np.testing.assert_array_equal(
        observation[f"{ARM}/joint_position"], _ARM_OBSERVATION["observation/joint_position"]
    )
    assert observation["observation/wrist_image_left"].shape == (4, 4, 3)
    assert observation["neodroid/tick"] == 0


def test_step_sends_the_served_action_and_returns_normalized_keys(threepio):
    station = _station()
    observation = station.step(np.array([2.0, -3.0, 0.5, -0.25, 1.0, -1.0, 0.0, 0.9]))
    robot = _FakeRobot.instances[-1]
    np.testing.assert_array_equal(robot.actions[-1], np.array([1.0, -1.0, 0.5, -0.25, 1.0, -1.0, 0.0, 0.9]))
    assert f"{ARM}/joint_position" in observation


def test_a_none_step_is_a_read_only_hold(threepio):
    """The probe sends no action: ``step(None)`` forwards threepio's own hold."""
    station = _station()
    station.step(None)
    assert _FakeRobot.instances[-1].actions == [None]


def test_action_shape_and_spec_are_the_stations_own(threepio):
    station = _station()
    assert station.action_shape == (8,)
    spec = station.spec()
    assert spec["achieved_rate_hz"] == 14.97 and spec["build"]["artoo"] == "0.1.0"


def test_warnings_are_drained_after_every_reset_and_step(threepio):
    """``last_warnings`` grows one entry per late tick; reading it (which drains it) must happen."""
    station = _station()
    robot = _FakeRobot.instances[-1]
    station.reset()
    assert robot._warnings == [] and robot.warning_reads >= 1
    station.step(np.zeros(ARM_DIMS + 1))
    assert robot._warnings == [] and robot.warning_reads >= 2


def test_the_hold_and_the_cancel_touch_nothing_else(threepio):
    """neodroid records nothing: the port's cancel is a no-op, and close is the client's own."""
    station = _station()
    station.cancel_episode()
    station.close()
    robot = _FakeRobot.instances[-1]
    assert robot.closed == 1 and robot.actions == []


def test_a_missing_client_names_the_install_step(monkeypatch):
    monkeypatch.setitem(sys.modules, "threepio", None)
    with pytest.raises(ImportError, match="threepio is not installed") as error:
        _station()
    assert "pip install" in str(error.value) and "neodroid-threepio" in str(error.value)


# ---------------------------------------------------------------- served_action


def test_served_action_clips_joints_and_keeps_the_gripper_continuous():
    """The old stack binarized the gripper; neodroid's action is the position itself."""
    served = served_action(np.array([2.0, -3.0, 0.5, -0.25, 1.0, -1.0, 0.0, 0.9]))
    np.testing.assert_array_equal(served, np.array([1.0, -1.0, 0.5, -0.25, 1.0, -1.0, 0.0, 0.9]))
    assert served.dtype == np.float64


@pytest.mark.parametrize(
    ("gripper", "expected"), [(0.0, 0.0), (0.5, 0.5), (0.25, 0.25), (1.0, 1.0), (1.7, 1.0), (-0.3, 0.0)]
)
def test_served_action_clips_the_gripper_into_zero_one_but_does_not_binarize(gripper, expected):
    served = served_action(np.array([0, 0, 0, 0, 0, 0, 0, gripper], dtype=np.float64))
    assert served[ARM_DIMS] == expected


@pytest.mark.parametrize(
    ("gripper", "expected"),
    [(0.5, 0.0), (0.5000001, 1.0), (1.0, 1.0), (0.0, 0.0), (-0.3, 0.0), (1.7, 1.0)],
)
def test_served_action_binarizes_the_gripper_at_half_in_binary_mode(gripper, expected):
    """The M3 runner's DROID postprocessing: strictly above 0.5 closes, 0.5 itself stays open."""
    served = served_action(np.array([0, 0, 0, 0, 0, 0, 0, gripper], dtype=np.float64), "binary")
    assert served[ARM_DIMS] == expected
    np.testing.assert_array_equal(served[:ARM_DIMS], np.zeros(ARM_DIMS))


def test_served_action_refuses_an_unknown_gripper_mode():
    with pytest.raises(ValueError, match="continuous.*binary"):
        served_action(np.zeros(ARM_DIMS + 1), "soft")


def test_the_station_sends_the_gripper_in_its_configured_mode(threepio):
    continuous = _station()
    continuous.step(np.array([0, 0, 0, 0, 0, 0, 0, 0.9]))
    binary = ThreepioStation("10.42.0.1", 9090, 15.0, ARM, gripper="binary")
    binary.step(np.array([0, 0, 0, 0, 0, 0, 0, 0.9]))
    continuous_robot, binary_robot = _FakeRobot.instances[-2:]
    assert continuous_robot.actions[-1][-1] == 0.9  # continuous: the position passes through
    assert binary_robot.actions[-1][-1] == 1.0  # binary: the DROID postprocessing


@pytest.mark.parametrize(
    "action", [np.zeros(ARM_DIMS), np.zeros(ARM_DIMS + 2), np.zeros((1, ARM_DIMS + 1))], ids=["7", "9", "2d"]
)
def test_served_action_rejects_a_wrong_width(action):
    with pytest.raises(ValueError, match=r"action8 must be \(8,\)"):
        served_action(action)


# ---------------------------------------------------------------- the fake's manifest


def test_the_manifest_from_observations_orders_arms_and_actions():
    """The fake's manifest: arms in observation order, the remaining keys as cameras, action keys
    ``joint_velocity`` then ``gripper_position`` per arm (the station's action is exactly this pair)."""
    obs = {
        "left_follower/joint_position": np.zeros(ARM_DIMS),
        "right_follower/joint_position": np.zeros(ARM_DIMS),
        "left_follower/gripper_position": np.zeros(1),
        "right_follower/gripper_position": np.zeros(1),
        "front_rgb": _frame(8, 8),
    }
    manifest = _manifest_from_observations(obs, 15.0)
    assert manifest.arms == ("left_follower", "right_follower")
    assert manifest.cameras == ("front_rgb",)
    assert manifest.action_keys == (
        "left_follower/joint_velocity",
        "left_follower/gripper_position",
        "right_follower/joint_velocity",
        "right_follower/gripper_position",
    )
    assert manifest.control_rate == 15.0


# ---------------------------------------------------------------- the arm


def test_the_fake_station_names_its_single_arm():
    """The loop drives exactly one arm; the fake derives it from its observation like the manifest."""
    assert FakeStation(_canned(2), rate=15.0).arm == "follower"


def test_the_fake_station_refuses_an_arm_it_cannot_name():
    """A station with no arm or two arms is not this example's: the same refusal as the real station."""
    two_arms = [
        {
            "left_follower/joint_position": np.zeros(ARM_DIMS),
            "left_follower/gripper_position": np.zeros(1),
            "right_follower/joint_position": np.zeros(ARM_DIMS),
            "right_follower/gripper_position": np.zeros(1),
            "front_rgb": np.zeros((8, 8, 3), dtype=np.uint8),
        }
    ]
    station = FakeStation(two_arms, rate=15.0)
    with pytest.raises(ValueError, match="arms"):
        _ = station.arm


# ---------------------------------------------------------------- the images


def test_the_batch_images_are_float32_channel_first_in_unit_range():
    obs = _observation()
    batch = _batch(obs)
    for feature, feed in (
        ("observation.images.base_0_rgb", "scene_rgb"),
        ("observation.images.left_wrist_0_rgb", "wrist_rgb"),
    ):
        image = batch[feature]
        assert image.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
        assert image.dtype == np.float32
        assert image.min() >= 0.0 and image.max() <= 1.0
        expected = np.moveaxis(resize_with_pad(obs[feed]).astype(np.float32) / 255.0, -1, 0)
        np.testing.assert_array_equal(image, expected)
    assert batch["task"] == "pick the cube"


def test_the_letterbox_stretches_nothing_and_bars_top_and_bottom():
    """A 720x1280 frame keeps its 16:9 shape: scaled to 224 wide it is 126 high, so the 49-row
    bars are top and bottom and the frame reaches both side edges (no left or right bar)."""
    frame = _frame()
    frame[:, :640] = 255
    padded = resize_with_pad(frame)
    assert padded.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert padded.dtype == np.uint8

    content_height = round(720 * IMAGE_SIZE / 1280)
    assert content_height * 1280 == 720 * IMAGE_SIZE  # aspect preserved, not stretched
    top = (IMAGE_SIZE - content_height) // 2
    inside = padded[top : top + content_height]
    assert inside.shape == (content_height, IMAGE_SIZE, 3)
    assert np.all(padded[:top] == 0)  # top bar
    assert np.all(padded[top + content_height :] == 0)  # bottom bar
    assert np.all(inside[:, 0] == 255)  # left edge is the frame's own white half
    assert np.all(inside[:, -1] == 0)  # right edge is the frame's own black half
    middle = padded[IMAGE_SIZE // 2]
    assert np.all(middle[:100] == 255) and np.all(middle[124:] == 0)

    white = resize_with_pad(np.full((720, 1280, 3), 255, dtype=np.uint8))
    assert np.all(white[top : top + content_height] == 255)  # full width: no side bars


def test_the_batch_image_places_the_letterboxed_content_in_the_model_frame():
    """Channel-first means the bars are the first and last rows, not the first and last columns."""
    image = _batch(_observation())["observation.images.base_0_rgb"]
    assert np.all(image[:, :49, :] == 0.0)  # top bar, all three channels
    assert np.all(image[:, :49, :].shape == (3, 49, IMAGE_SIZE))
    assert np.all(image[:, 49:175, 0] == 1.0)  # the white half spans the width...
    assert np.all(image[:, 49:175, -1] == 0.0)  # ...and the black half is the right edge


def test_the_third_image_is_omitted_until_a_feed_is_named():
    """DESIGN.md: an absent third feature is -1 with a zero mask; a zeros image would be a real
    unmasked input, so the key is omitted rather than filled."""
    obs = _observation()
    batch = _batch(obs)
    assert set(batch) == {
        "observation.images.base_0_rgb",
        "observation.images.left_wrist_0_rgb",
        "observation.state",
        "task",
    }
    assert "observation.images.right_wrist_0_rgb" not in _batch(obs, {**CAMERAS, "third": None})

    named = _batch(obs, {**CAMERAS, "third": "extra_rgb"})["observation.images.right_wrist_0_rgb"]
    assert named.shape == (3, IMAGE_SIZE, IMAGE_SIZE) and named.dtype == np.float32
    expected = np.moveaxis(resize_with_pad(obs["extra_rgb"]).astype(np.float32) / 255.0, -1, 0)
    np.testing.assert_array_equal(named, expected)


# ---------------------------------------------------------------- the scene picture


def _scene_batch(obs: dict[str, np.ndarray], scene, scene_size: int | None = 112) -> dict:
    return observation_batch(
        obs,
        arm="follower",
        cameras=CAMERAS,
        task="pick the cube",
        scene=scene,
        scene_size=scene_size,
    )


def test_the_batch_has_no_scene_picture_unless_one_is_given():
    """A bundle without a scene step has nothing to encode: the raw batch is exactly the policy's."""
    assert SCENE_IMAGES not in _batch(_observation())


def test_the_scene_picture_is_the_letterboxed_scene_camera_channel_first():
    """The scene step takes uint8 pictures, so the scene camera's frame is letterboxed and channel-first
    but not scaled to [0, 1] as the policy's own images are."""
    obs = _observation()
    pictures = _scene_batch(obs, obs["scene_rgb"])[SCENE_IMAGES]
    assert pictures.shape == (3, 112, 112) and pictures.dtype == np.uint8
    np.testing.assert_array_equal(pictures, np.moveaxis(resize_with_pad(obs["scene_rgb"], 112), -1, 0))
    assert set(_scene_batch(obs, obs["scene_rgb"])) == {
        "observation.images.base_0_rgb",
        "observation.images.left_wrist_0_rgb",
        "observation.state",
        "task",
        SCENE_IMAGES,
    }


def test_the_batch_takes_scene_pictures_already_letterboxed():
    """``scene.scene_images`` makes the picture the loop passes in; the batch adds it as it is."""
    pictures = np.full((3, 112, 112), 7, dtype=np.uint8)
    batch = _scene_batch(_observation(), pictures)
    np.testing.assert_array_equal(batch[SCENE_IMAGES], pictures)
    assert batch[SCENE_IMAGES].dtype == np.uint8


def test_scene_pictures_need_their_render_size():
    with pytest.raises(ValueError, match="scene_size"):
        _scene_batch(_observation(), _observation()["scene_rgb"], scene_size=None)


# ---------------------------------------------------------------- the state


def test_the_state_is_the_eight_real_dims_padded_with_zeros_to_32():
    obs = _observation()
    state = _batch(obs)["observation.state"]
    assert state.shape == (STATE_DIMS,)
    assert state.dtype == np.float32
    np.testing.assert_array_equal(state[:ARM_DIMS], obs["follower/joint_position"].astype(np.float32))
    np.testing.assert_array_equal(state[ARM_DIMS : ARM_DIMS + 1], np.array([0.25], dtype=np.float32))
    assert np.all(state[ARM_DIMS + 1 :] == 0.0)


def test_a_wrong_shape_joint_position_raises_naming_it():
    obs = _observation()
    obs["follower/joint_position"] = np.zeros(ARM_DIMS - 1)
    with pytest.raises(ValueError, match=r"follower/joint_position.*\(7,\)"):
        _batch(obs)


def test_a_missing_joint_position_raises_naming_it():
    obs = _observation()
    del obs["follower/joint_position"]
    with pytest.raises(ValueError, match="follower/joint_position"):
        _batch(obs)


def test_a_wrong_shape_gripper_position_raises_naming_it():
    obs = _observation()
    obs["follower/gripper_position"] = np.zeros(2)
    with pytest.raises(ValueError, match=r"gripper_position.*\(1,\)"):
        _batch(obs)


# ---------------------------------------------------------------- the fake station


def test_the_fake_returns_its_observations_in_order_and_wraps():
    station = FakeStation(_canned(3), rate=15.0)
    np.testing.assert_array_equal(station.reset()["follower/joint_position"], np.zeros(ARM_DIMS))
    for expected in (1.0, 2.0, 0.0, 1.0):
        observation = station.step(np.zeros(ARM_DIMS + 1))
        np.testing.assert_array_equal(observation["follower/joint_position"], np.full(ARM_DIMS, expected))
    np.testing.assert_array_equal(station.reset()["follower/joint_position"], np.zeros(ARM_DIMS))


def test_the_fake_returns_copies_of_its_observations():
    station = FakeStation(_canned(3), rate=15.0)
    first = station.reset()
    first["follower/joint_position"][0] = 99.0
    first["front_rgb"][:] = 0
    np.testing.assert_array_equal(station.reset()["follower/joint_position"], np.zeros(ARM_DIMS))
    second = station.step(np.zeros(ARM_DIMS + 1))
    second["follower/joint_position"][0] = 99.0
    np.testing.assert_array_equal(
        station.step(np.zeros(ARM_DIMS + 1))["follower/joint_position"], np.full(ARM_DIMS, 2.0)
    )


def test_the_fake_records_only_the_actions_it_was_sent():
    station = FakeStation(_canned(3), rate=15.0)
    station.reset()
    actions = [np.arange(ARM_DIMS + 1, dtype=np.float64) + index for index in range(3)]
    station.step(actions[0])
    station.step(None)  # a read-only step, the same hold ThreepioStation.step(None) sends
    station.step(actions[1])
    station.step(actions[2])
    assert len(station.actions) == 3
    for recorded, sent in zip(station.actions, actions, strict=True):
        assert isinstance(recorded, np.ndarray)
        np.testing.assert_array_equal(recorded, sent)


def test_the_fake_manifest_is_derived_from_its_observations():
    manifest = FakeStation(_canned(3), rate=15.0).manifest
    assert manifest.arms == ("follower",)
    assert manifest.cameras == ("front_rgb",)
    assert manifest.action_keys == ("follower/joint_velocity", "follower/gripper_position")
    assert manifest.control_rate == 15.0


def test_the_fake_rejects_a_wrong_width_action():
    station = FakeStation(_canned(1), rate=15.0)
    station.reset()
    with pytest.raises(ValueError, match=r"action8 must be \(8,\)"):
        station.step(np.zeros(ARM_DIMS))


def test_the_fake_station_has_nothing_to_cancel():
    """Neodroid has no recording API, so the port's cancel is a no-op on every station."""
    station = FakeStation(_canned(2), rate=15.0)
    station.reset()
    station.cancel_episode()
    assert station.actions == []
    station.step(np.zeros(ARM_DIMS + 1))
    assert len(station.actions) == 1


# ---------------------------------------------------------------- the boundaries


def test_a_missing_camera_feed_raises_naming_it():
    with pytest.raises(ValueError, match="missing_rgb"):
        _batch(_observation(), {"exterior": "missing_rgb", "wrist": "wrist_rgb"})


def test_a_camera_role_that_names_no_feed_raises_naming_the_role():
    with pytest.raises(ValueError, match="exterior"):
        _batch(_observation(), {"exterior": None, "wrist": "wrist_rgb"})


def test_a_camera_feed_that_is_not_a_uint8_frame_raises_naming_it():
    obs = _observation()
    obs["scene_rgb"] = obs["scene_rgb"].astype(np.float32)
    with pytest.raises(ValueError, match="scene_rgb"):
        _batch(obs)


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
        np.zeros((10, 10, 4), dtype=np.uint8),
    ],
    ids=["2d", "float", "rgba"],
)
def test_resize_with_pad_accepts_only_an_rgb_uint8_frame(frame):
    with pytest.raises(ValueError, match="uint8"):
        resize_with_pad(frame)


def test_the_module_imports_without_threepio_or_torch():
    """threepio is optional: it is imported inside ``ThreepioStation.__init__``, never at module level."""
    example_dir = str(Path(__file__).resolve().parents[3] / "examples" / "pi05" / "mars" / "franka")
    code = (
        "import sys, station; "
        "assert 'threepio' not in sys.modules, 'station imported threepio at module level'; "
        "assert 'torch' not in sys.modules, 'station imported torch'; "
        "assert hasattr(station, 'ThreepioStation') and hasattr(station, 'served_action')"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": example_dir},
    )
