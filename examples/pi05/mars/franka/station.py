"""The neodroid station port: the real station, the fake, and the two dictionaries between them.

DESIGN.md freezes this module's interface. A ``Station`` is a dict-in, dict-out MDP port:
``reset()`` and ``step(action8)`` hand back the station's observation, and this module says what the
policy reads from it (the 32-wide state, the letterboxed camera images as [0,1] float) and what the
station receives back (the 8-wide action). ``ThreepioStation`` is the real client; its import is lazy,
so the fake, ``--dry-run`` and every test here run with no ``threepio`` -- and no torch -- installed.
The adapters are the previous project's ``examples-from-unrelated-project/droid.py`` (openpi's own
DROID client); the letterbox's provenance is on ``resize_with_pad``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from bridge import ARM_DIMS
from numpy.typing import NDArray
from PIL import Image

NEODROID_TIMEOUT_S = 20.0
"""threepio's per-receive timeout, in seconds: how long one reset or step waits for the station's
reply. It is longer than threepio's 5 s default because a real reset move takes 1-2 s. This is a
client setting; the station's own ``action_timeout_s`` (how long it waits for a request) is a server
setting and lives in ``artoo.toml``, not here."""

IMAGE_SIZE = 224
"""The checkpoint's image size: pi05_droid's example input is (224, 224, 3)."""

STATE_DIMS = 32
"""PI05 declares ``observation.state`` (32,). The model pads actions itself but not state, so the
station sends 32 wide: the arm and gripper in dims 0-7, zeros beyond (DESIGN.md)."""

SCENE_IMAGES = "observation.scene_images"
"""The scene step's input key: one scene camera picture, uint8 channel-first, in the raw batch.

The task module's scene step (``scene.Scene``) reads pictures of its render size and writes
``observation.scene_tokens``; a raw batch is one row, so the picture here is ``(3, size, size)`` (the
step itself takes a batch of them, ``[B, 3, size, size]``)."""

ACTION_DIMS = ARM_DIMS + 1
"""The station's action width: seven normalized joint velocities and the gripper position."""

_ARM_STATE_KEYS = ("joint_position", "joint_velocity", "gripper_position")
"""The threepio observation keys that become ``{arm}/<kind>``; cameras and diagnostics pass through."""


# ---------------------------------------------------------------- the manifest


@dataclass(frozen=True)
class StationManifest:
    """What a station is: the arms, camera feeds and action keys it exposes, and its control rate."""

    arms: tuple[str, ...]
    cameras: tuple[str, ...]
    action_keys: tuple[str, ...]
    control_rate: float


def _manifest_from_observations(obs: Mapping[str, NDArray], rate: float) -> StationManifest:
    """The manifest a canned observation implies: arm prefixes, the other keys as cameras.

    Action keys are ``{arm}/joint_velocity`` then ``{arm}/gripper_position`` per arm, in the
    observation's own order: the station's action is exactly this pair.
    """
    arms = tuple(key.removesuffix("/joint_position") for key in obs if key.endswith("/joint_position"))
    return StationManifest(
        arms=arms,
        cameras=tuple(key for key in obs if not _is_arm_state_key(key, arms)),
        action_keys=tuple(f"{arm}/{kind}" for arm in arms for kind in ("joint_velocity", "gripper_position")),
        control_rate=float(rate),
    )


def _is_arm_state_key(key: str, arms: tuple[str, ...]) -> bool:
    """True for a per-arm observation key, so the manifest's cameras are the remaining keys."""
    arm, _, kind = key.rpartition("/")
    return arm in arms and kind in set(_ARM_STATE_KEYS)


# ---------------------------------------------------------------- the port and its implementations


class Station(Protocol):
    """The port the loop drives: the station owns the clock, one ``step`` per control step.

    ``arm`` is the single arm this example drives (a station may expose none or two); ``cancel_episode``
    is the port's episode hook: neodroid records nothing, so it is a no-op for every implementation.
    """

    @property
    def manifest(self) -> StationManifest: ...

    @property
    def arm(self) -> str: ...

    def reset(self) -> dict[str, NDArray]: ...
    def step(self, action8: NDArray | None) -> dict[str, NDArray]: ...
    def close(self) -> None: ...
    def cancel_episode(self) -> None: ...


class ThreepioStation:
    """The real station through threepio. threepio is imported here, not at module level."""

    def __init__(self, host: str, port: int, rate: float, arm: str, gripper: str = "continuous") -> None:
        try:
            from threepio import Robot
        except ImportError as error:  # the example's one optional hardware dependency
            raise ImportError(
                "threepio is not installed; build and install the neodroid client wheel: "
                "`python -m pip install --find-links dist neodroid-threepio`"
            ) from error

        self._robot = Robot(host=host, port=port, rate=rate, timeout=NEODROID_TIMEOUT_S)
        self._arm = arm
        self._gripper = gripper
        self._manifest = StationManifest(
            arms=(arm,),
            cameras=tuple(self._robot.manifest.cameras),
            action_keys=(f"{arm}/joint_velocity", f"{arm}/gripper_position"),
            control_rate=float(self._robot.control_rate),
        )

    @property
    def manifest(self) -> StationManifest:
        return self._manifest

    @property
    def arm(self) -> str:
        """The single arm this example drives (the DROID station is single-arm)."""
        return self._arm

    @property
    def action_shape(self) -> tuple[int, ...]:
        """The station's canonical action shape: ``(8,)``, the probe's action contract."""
        return tuple(self._robot.manifest.action.shape)

    def reset(self) -> dict[str, NDArray]:
        observation = self._normalize(self._robot.reset())
        self._drain()
        return observation

    def step(self, action8: NDArray | None = None) -> dict[str, NDArray]:
        """Send one action, or ``None`` for a read-only hold (the probe sends no action)."""
        action = None if action8 is None else served_action(action8, self._gripper)
        observation = self._normalize(self._robot.step(action))
        self._drain()
        return observation

    def spec(self) -> dict[str, Any]:
        """The station's timing and build report; call it after ``reset``."""
        return self._robot.spec()

    def close(self) -> None:
        self._robot.close()

    def cancel_episode(self) -> None:
        """Neodroid has no recording API (M4): there is nothing to discard, and this is not a fake one."""

    def _normalize(self, observation: Mapping[str, NDArray]) -> dict[str, NDArray]:
        """threepio's keys as the port's: arm state under ``{arm}/``, cameras and diagnostics as is."""
        normalized: dict[str, NDArray] = {}
        for key, value in observation.items():
            kind = key.removeprefix("observation/")
            normalized[f"{self._arm}/{kind}" if kind in _ARM_STATE_KEYS else key] = value
        return normalized

    def _drain(self) -> None:
        """Read ``robot.last_warnings`` so it cannot grow; reading it is what drains it."""
        _warnings = self._robot.last_warnings


class FakeStation:
    """A deterministic station for ``--dry-run`` and the loop tests: canned observations, in order.

    ``step`` returns the next canned observation and wraps, so a loop runs to whatever step count
    the caller asks for. It records the ``(8,)`` actions it was sent; a ``None`` action is a
    read-only step and is not recorded (the same hold ``ThreepioStation.step(None)`` sends).
    """

    def __init__(self, observations: Sequence[Mapping[str, NDArray]], rate: float) -> None:
        if not observations:
            raise ValueError("a FakeStation needs at least one observation")
        self._observations = [_copy_observation(observation) for observation in observations]
        self._manifest = _manifest_from_observations(observations[0], rate)
        self._next = 1 % len(self._observations)
        self._actions: list[NDArray] = []

    @property
    def manifest(self) -> StationManifest:
        return self._manifest

    @property
    def actions(self) -> list[NDArray]:
        """The action8s sent, in order -- the policy's numbers, not the station's own."""
        return list(self._actions)

    @property
    def arm(self) -> str:
        """The single arm this example drives; a fake station may have none or two."""
        arms = self._manifest.arms
        if len(arms) != 1:
            raise ValueError(f"the station has {len(arms)} arms {arms}; this example drives exactly one")
        return arms[0]

    def reset(self) -> dict[str, NDArray]:
        self._next = 1 % len(self._observations)
        return _copy_observation(self._observations[0])

    def step(self, action8: NDArray | None) -> dict[str, NDArray]:
        if action8 is not None:
            self._actions.append(np.array(_action_vector(action8), copy=True))
        observation = self._observations[self._next]
        self._next = (self._next + 1) % len(self._observations)
        return _copy_observation(observation)

    def close(self) -> None:
        """Nothing to release: a fake station is a list."""

    def cancel_episode(self) -> None:
        """Nothing to discard: neodroid records no dataset."""


def is_client_error(error: BaseException) -> bool:
    """Whether ``error`` is one threepio raises: the station is down, busy, slow or misbehaving.

    Imported lazily so ``station`` stays importable without the client (the suite and ``--dry-run``).
    If threepio is not installed at all, the ImportError is already the user-facing error, so no
    client error can be in flight here.
    """
    try:
        import threepio
    except ImportError:
        return False
    return isinstance(error, threepio.ThreepioError)


# ---------------------------------------------------------------- the action and the two dictionaries


def served_action(action8: NDArray, gripper: str = "continuous") -> NDArray:
    """The (8,) vector the station receives: v clipped to [-1, 1], and the gripper in ``gripper`` mode.

    ``"continuous"`` (the default) clips the gripper to [0, 1]: neodroid's DROID action carries the
    position itself, so a half-closed command is sent as it is. ``"binary"`` binarizes at 0.5
    (``1.0 if g > 0.5 else 0.0``), the DROID postprocessing the M3 runner and the old n-droids stack
    both use -- the apples-to-apples comparison switch.
    """
    if gripper not in ("continuous", "binary"):
        raise ValueError(f"gripper must be 'continuous' or 'binary', got {gripper!r}")
    action = np.array(_action_vector(action8), dtype=np.float64, copy=True)
    action[:ARM_DIMS] = np.clip(action[:ARM_DIMS], -1.0, 1.0)
    if gripper == "binary":
        action[ARM_DIMS] = 1.0 if action[ARM_DIMS] > 0.5 else 0.0
    else:
        action[ARM_DIMS] = np.clip(action[ARM_DIMS], 0.0, 1.0)
    return action


def observation_batch(
    obs: Mapping[str, NDArray],
    *,
    arm: str,
    cameras: Mapping[str, str | None],
    task: str,
    scene: NDArray | None = None,
    scene_size: int | None = None,
) -> dict[str, NDArray | str]:
    """One station observation as the policy's raw batch, before any processor runs.

    Images are float32 (3, 224, 224) in [0, 1] because ``PI05Policy`` does ``img*2-1`` for SigLIP:
    a uint8 frame would be multiplied as 0-255 and destroyed. The third image is omitted unless
    ``cameras["third"]`` names a feed: ``PI05Policy.prepare_images`` fills an absent image feature
    with a -1 image and a zero mask, whereas a zeros image would be an unmasked real input.

    ``scene``/``scene_size`` add a task checkpoint's scene picture under ``SCENE_IMAGES``: the scene
    camera's frame letterboxed to the module's render size, uint8 channel-first. ``scene`` is the
    ``(H, W, 3)`` uint8 frame (letterboxed here) or the picture ``scene.scene_images`` already made;
    without it the batch is exactly the policy's and the scene step has nothing to encode.
    """
    batch: dict[str, NDArray | str] = {
        "observation.images.base_0_rgb": _camera_image(obs, _camera_feed(cameras, "exterior")),
        "observation.images.left_wrist_0_rgb": _camera_image(obs, _camera_feed(cameras, "wrist")),
        "observation.state": _state(obs, arm),
        "task": task,
    }
    third = cameras.get("third")
    if third is not None:
        batch["observation.images.right_wrist_0_rgb"] = _camera_image(obs, third)
    if scene is not None:
        if scene_size is None:
            raise ValueError(f"observation_batch needs scene_size with scene: {SCENE_IMAGES}'s render size")
        batch[SCENE_IMAGES] = _scene_pictures(scene, scene_size)
    return batch


def resize_with_pad(image: NDArray, size: int = IMAGE_SIZE) -> NDArray:
    """Letterbox one ``(H, W, 3)`` uint8 frame into ``(size, size, 3)``, stretching nothing.

    Copies ``openpi_client.image_tools.resize_with_pad`` via the previous project's
    ``examples-from-unrelated-project/droid.py``, the preparation pi0.5-DROID was trained on: one
    scale ratio for both axes, so nothing is stretched, and the remainder is black padding. PIL
    sizes are ``(width, height)`` where the array is ``(height, width, channels)``; a frame
    already at ``size`` is returned as is, which is what the reference does.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"expected an (H, W, 3) uint8 frame, got shape {image.shape} dtype {image.dtype}")
    if image.shape[:2] == (size, size):
        return image
    cur_height, cur_width = image.shape[:2]
    ratio = max(cur_width / size, cur_height / size)
    resized = Image.fromarray(image).resize(
        (int(cur_width / ratio), int(cur_height / ratio)), resample=Image.BILINEAR
    )
    padded = Image.new(resized.mode, (size, size), 0)
    padded.paste(resized, (int((size - resized.width) / 2), int((size - resized.height) / 2)))
    return np.asarray(padded)


# ---------------------------------------------------------------- validated pieces


def _camera_feed(cameras: Mapping[str, str | None], role: str) -> str:
    """The feed name ``cameras[role]`` names, refusing a role that names nothing."""
    feed = cameras.get(role)
    if not feed:
        raise ValueError(f"cameras[{role!r}] names no feed; the {role} image cannot be built")
    return feed


def _camera_image(obs: Mapping[str, NDArray], feed: str) -> NDArray:
    """One camera feed as the batch image: float32 (3, 224, 224) in [0, 1]."""
    if feed not in obs:
        raise ValueError(f"the observation has no camera feed {feed!r} (keys: {sorted(obs)})")
    frame = np.asarray(obs[feed])
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            f"camera feed {feed!r}: expected an (H, W, 3) uint8 frame, "
            f"got shape {frame.shape} dtype {frame.dtype}"
        )
    image = resize_with_pad(frame).astype(np.float32) / 255.0
    return np.moveaxis(image, -1, 0)


def _scene_pictures(scene: NDArray, size: int) -> NDArray:
    """The scene step's one picture: ``scene`` letterboxed to ``size``, uint8 channel-first.

    ``scene`` is the scene camera's (H, W, 3) uint8 frame -- letterboxed here through the same openpi
    ``resize_with_pad`` the policy's images take -- or the picture ``scene.scene_images`` already made
    (the loop's), which is returned as it is.
    """
    picture = np.asarray(scene)
    if picture.shape == (3, size, size):
        if picture.dtype != np.uint8:
            raise ValueError(f"{SCENE_IMAGES} must be uint8 pictures, got {picture.dtype}")
        return picture
    return np.moveaxis(resize_with_pad(picture, size), -1, 0)


def _state(obs: Mapping[str, NDArray], arm: str) -> NDArray:
    """The policy's state: ``[joint_position (7,), gripper_position (1,)]`` then zeros to 32."""
    joint = _obs_vector(obs, f"{arm}/joint_position", ARM_DIMS)
    gripper = _obs_vector(obs, f"{arm}/gripper_position", 1)
    state = np.zeros(STATE_DIMS, dtype=np.float32)
    state[: ARM_DIMS + 1] = np.concatenate([joint, gripper])
    return state


def _obs_vector(obs: Mapping[str, NDArray], key: str, size: int) -> NDArray:
    """One observation vector as float64 (size,), validated by name: a wrong shape is a wild arm."""
    if key not in obs:
        raise ValueError(f"the observation has no {key!r} (keys: {sorted(obs)})")
    value = np.asarray(obs[key], dtype=np.float64)
    if value.shape != (size,):
        raise ValueError(f"{key!r}: expected shape ({size},), got {value.shape}")
    return value


def _action_vector(action8: NDArray) -> NDArray:
    """The policy's ``(8,)`` action, validated: any other width is a wild arm, not a rounding error."""
    action = np.asarray(action8)
    if action.shape != (ACTION_DIMS,):
        raise ValueError(f"action8 must be ({ACTION_DIMS},), got shape {action.shape}")
    return action


def _copy_observation(obs: Mapping[str, NDArray]) -> dict[str, NDArray]:
    """A copy, so a caller that mutates the observation cannot mutate the fake's canned sequence."""
    return {key: np.array(value, copy=True) for key, value in obs.items()}
