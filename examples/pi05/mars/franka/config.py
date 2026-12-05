"""``configs/franka.toml`` -> frozen dataclasses: what a run is, checked before anything is loaded.

The example is driven by a config file, so the file is the one place a station address, a camera
key, a checkpoint, the operator's gains and the mode knobs are read. This module parses it with
``tomllib`` (standard library), rejects unknown keys, resolves the example's own relative paths,
and refuses knob combinations a mode cannot read. It is torch-free and client-free so a config can be
checked before a checkpoint, a camera or an arm is anywhere in sight.

TOML has no ``null``: an absent key means "the built-in default", and the built-in defaults are the
harmless ones (corruption off, no noise). The explicit offs are the strings ``corruption = "none"``
(equivalent to the absent default, so a variant file can turn off what it inherits) and
``mode = "none"``. Relative paths (``policy.stats``, ``steering.adapter_user``/``adapter_task``,
``states.dir``, ``user.states``/``out``/``checkpoint``) resolve against this
example's directory, not the caller's working directory. Phase B's ``[user]`` and ``[training]``
tables are the user-module trainer's knobs (DESIGN.md, "Phase B"); the ``null`` defaults there
(``horizon``, ``step_rank``, ``correct_by``) are the absent key, since TOML cannot spell a null.
Phase C's ``[task]`` table is the task-module trainer's (DESIGN.md, "Phase C"): the demonstrations
dataset, the output, and the module's scene and width knobs; ``[training]`` is shared with it. The
Phase C arms' tables assert their composition: ``[modes.mars-t]`` must name ``adapter_task`` and the
composed ``[modes.mars]`` both adapters, so an arm's name cannot describe a plain FRS run.

Phase D's ``[study]`` table is a block of trials (DESIGN.md, "Phase D"): the arms' command names, the
round count and the per-trial cap. ``mode = "none"`` reads ``adapter_task`` so the S2 build's
"policy + task module, no steering" anchor can be a mode table (the base policy's own chunk through
the task module, no reversal).
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from bridge import ARM_DIMS, TWIST_DIMS

EXAMPLE_DIR = Path(__file__).parent
"""A relative path in a config file means a path beside this file."""

STEERING_MODES = ("none", "flow_control", "frs")

_SECTIONS = frozenset(
    {
        "station",
        "cameras",
        "policy",
        "command",
        "readout",
        "steering",
        "modes",
        "spacemouse",
        "states",
        "user",
        "task",
        "training",
        "study",
    }
)
"""The config file's sections: station, cameras, policy, command, readout, steering, modes,
spacemouse, states, user, task, training, study."""

_MODE_KNOBS = {
    "none": frozenset({"adapter_task"}),
    "flow_control": frozenset({"tau", "lam", "ic_gain"}),
    "frs": frozenset({"n_reversal_steps", "pinned_steps", "adapter_matrix", "adapter_user", "adapter_task"}),
}
"""The knobs each steering mode reads; a mode table may not set another mode's knobs. ``mode = "none"``
reads ``adapter_task`` alone: the S2 anchor's task module runs on the base policy's own chunk, and the
user module (reversal only) would never act."""

_MODE_ADAPTERS = {
    "mars-t": ("task",),
    "mars": ("user", "task"),
}
"""The Phase C arms' names assert their composition: a ``mars-t`` table with no task module would be
plain FRS under the task arm's name, and the composed ``mars`` is user ∘ task, so it needs both. A
custom mode name (``fc``, ``frs``, a study's own table) requires nothing beyond its mode's knobs."""

_ADAPTER_TOOLS = {"user": ("[user] checkpoint", "train-user"), "task": ("[task] checkpoint", "train-task")}
"""Where an adapter checkpoint comes from, for the messages: its config section and the trainer that writes it."""

STEERED_COMMANDS = ("fc", "frs", "mars-f", "mars-u", "mars-t", "mars")
"""The fixed commands that steer the policy through their own ``[modes.<command>]`` table."""

SESSION_COMMANDS = ("autonomous", "teleop", *STEERED_COMMANDS)
"""The fixed commands a study arm may name: every fixed command that runs a control session (``probe``
and the trainers do not run one)."""


# ---------------------------------------------------------------- the config tree


@dataclass(frozen=True)
class StationConfig:
    host: str = "10.42.0.1"
    port: int = 9090
    arm: str = "follower"
    rate: float = 15.0
    gripper: str = "continuous"  # "continuous": clip [0, 1]; "binary": 1.0 if g > 0.5 else 0.0


@dataclass(frozen=True)
class CameraConfig:
    """The observation keys the two camera images come from; the DROID station streams them."""

    exterior: str = "observation/exterior_image_1_left"
    wrist: str = "observation/wrist_image_left"
    third: str | None = None  # absent: the third image key is omitted, not filled with zeros


@dataclass(frozen=True)
class PolicyConfig:
    path: str = "lerobot/pi05_droid"
    stats: Path = EXAMPLE_DIR / "assets" / "droid" / "norm_stats.json"
    device: str = "cuda"
    n_action_steps: int = 15
    dtype: str = "bfloat16"
    # The policy executor: "receding" executes each installed chunk from index 0 for n_action_steps
    # ticks and re-infers one compute before exhaustion; "ensemble" averages every chunk still covering
    # the tick (the opt-in A/B variant).
    execution: str = "receding"
    # The prompt's state values: "all" stringifies the normalized 32-wide state (8 meaningful dims and
    # 24 pad zeros, today's behaviour); "meaningful" tokenizes only the meaningful width, the order
    # openpi's pi05 transform uses (tokenize the raw state, pad the tensor afterwards).
    state_tokens: str = "all"
    # pi0.5 only: build on the meta device and read the checkpoint straight to the GPU, instead of
    # random-initializing 3 B parameters and copying the checkpoint over them. Any failure falls back
    # to the standard load with one warning line; `false` keeps it for the A/B (the default: other
    # callers and the shared policy class keep the standard load).
    fast_load: bool = False
    # The ensemble variant's exponential temporal ensemble: a chunk's weight is exp(-decay * age), age
    # in control ticks. 0 is the uniform mean of every chunk that still covers the tick; larger values
    # trust the newest chunk more. The loop's per-tick action is this mean in that mode, so the value also sets how
    # fast the readout's per-chunk noise is averaged down.
    ensemble_decay: float = 0.1


@dataclass(frozen=True)
class CommandConfig:
    """The ``[command]`` table: the study's interface calibration, the same values the shipped toml sets.

    ``translation_gain``/``rotation_gain`` set the command's magnitude in the checkpoint's action
    units, hence its signal-to-noise ratio against ``[readout] noise``; they are the 2026-11-30
    natural-feel calibration, part of the experiment. ``twist_length`` is the mixed-unit scale of the
    IK's 6-row solve, and on this full-row-rank 7-DoF arm its weighting cancels, so it is inert (not a
    feel knob). ``deadband = 0`` means the operator is never idle: the source's background jitter is
    present at rest too.
    """

    translation_gain: float = 0.6  # m/s at full deflection
    rotation_gain: float = 1.0  # rad/s at full deflection
    twist_length: float = 0.2  # m: the mixed-unit scale of bridge.joint_velocity, inert on this arm
    deadband: float = 0.0  # action units; 0 means always active (noise at rest is the premise)
    gain: str | float = "auto"  # "auto" = 1 / ||F||_2 with corruption on, else 1.0
    q0: tuple[float, ...] = ()  # () = the station's reset pose


@dataclass(frozen=True)
class ReadoutConfig:
    corruption: dict[str, Any] | None = None  # None = off; the TOML string "none" also parses here
    noise: float = 0.0  # std per joint, in action-standard-deviation units
    seed: int = 0


@dataclass(frozen=True)
class SteeringConfig:
    """One `[steering]`/`[modes.*]` table: the knobs every mode may inherit and the ones it uses.

    ``mode`` is set on a ``[modes.*]`` table only; the ``[steering]`` defaults leave it "none".
    ``tau``/``lam`` are FC's (Kao et al.'s DROID numbers) and ``ic_gain`` is its write's units:
    ``"action"`` is ``(command - mean) / std`` in the checkpoint's action units (the recorded study's
    arm), a positive number is a gain in the noise prior's sigma; ``n_reversal_steps`` is FRS's full
    reversal and ``pinned_steps`` its executed prefix (Tang et al.).
    """

    mode: str = "none"
    tau: int = 8
    lam: int = 1
    ic_gain: str | float = "action"
    n_reversal_steps: int = 10
    pinned_steps: int = 15
    adapter_matrix: str | tuple[tuple[float, ...], ...] | None = None
    adapter_user: Path | None = None
    adapter_task: Path | None = None


@dataclass(frozen=True)
class StatesConfig:
    """The `[states]` table: where a session's chunk-boundary states land (DESIGN.md, Phase B)."""

    dir: Path = EXAMPLE_DIR / "assets" / "states"


@dataclass(frozen=True)
class UserConfig:
    """The `[user]` table: the user-module trainer's input, output and module shape (DESIGN.md, Phase B).

    ``states`` names a states file or the directory holding one (``<dir>/states.npz``, which is what
    ``--record-states NAME`` writes); ``train-user`` writes ``<out>/user.pt`` and ``<out>/train_log.json``;
    ``checkpoint`` is where ``validate-user`` and ``[modes.mars-u]`` read the trained module from.
    ``sigma`` is the readout noise range in action-standard-deviation units (the study's), drawn per cue;
    ``horizon``, ``step_rank`` and ``correct_by`` are None unless a variant config sets them.
    """

    states: Path = EXAMPLE_DIR / "assets" / "states" / "pilot"
    out: Path = EXAMPLE_DIR / "assets" / "user" / "rotz20"
    checkpoint: Path = EXAMPLE_DIR / "assets" / "user" / "rotz20" / "user.pt"
    cues: int = 3  # cue draws per state: the calibration session's length
    sigma: tuple[float, float] = (0.2, 0.5)  # the readout's noise range, in action-std units
    horizon: int | None = None  # None = the checkpoint's chunk_size
    d: int = 256  # the module's width
    tdim: int = 64  # its time embedding's width
    time_embedding: str = "mars"  # "mars" (sinusoidal) or "pi05" (the policy's own)
    step_rank: int | None = None  # None = every chunk step's matrix free
    cross_step_rank: int = 0  # 0 = no coupling between the chunk's steps
    additive: bool = False  # U v + b: the module supplies a velocity term of its own
    correct_by: int | None = None  # the reversal step the correction is complete by; None = the last


@dataclass(frozen=True)
class TaskConfig:
    """The `[task]` table: the task-module trainer's input, output and module shape (DESIGN.md, Phase C).

    ``demos`` names the downloaded ``teleop --record`` dataset the module is trained on; ``train-task``
    writes ``<out>/task.pt`` and ``<out>/train_log.json``; ``checkpoint`` is where ``[modes.mars-t]`` and
    the composed ``[modes.mars]`` read the trained module from (Phase C4). ``token_source`` is the scene
    source the module records (``vlm_image`` only in this phase), ``render_size`` the side of the square
    scene render the VLM's tokens come from, and ``scene_rank`` the width of the fixed token reduction
    (None: full width). ``d``/``tdim`` are the module's width and time embedding's width; ``lambda_id`` is
    the identity pull in main's field loss. ``horizon`` is never a knob: it is the checkpoint's chunk.
    """

    demos: Path = EXAMPLE_DIR / "assets" / "demos" / "pilot"
    out: Path = EXAMPLE_DIR / "assets" / "task" / "pilot"
    checkpoint: Path = EXAMPLE_DIR / "assets" / "task" / "pilot" / "task.pt"
    token_source: str = "vlm_image"  # the scene source the module records: vlm_image only in this phase
    render_size: int = 224  # the side of the square scene render the VLM's tokens come from
    scene_rank: int | None = None  # None = full-width (2048) VLM tokens
    d: int = 128  # the module's width
    tdim: int = 64  # its time embedding's width
    lambda_id: float = 1e-3  # the pull of A, b toward the identity, in main's field loss


@dataclass(frozen=True)
class TrainingConfig:
    """The `[training]` table: the trainer's loop, split and device (DESIGN.md, Phase B)."""

    steps: int = 3000
    batch: int = 8
    lr: float = 1e-3
    val_frac: float = 0.1
    seed: int = 0
    log_every: int = 100
    val_depths: tuple[int, ...] = (10, 4)  # the reversal depths validate-user runs
    device: str = "cuda"  # where the checkpoint and the module live while training


@dataclass(frozen=True)
class StudyConfig:
    """The `[study]` table: one block of trials (DESIGN.md, Phase D).

    Each trial is one ``arm`` -- a command name: a fixed session command (``autonomous``, ``teleop``,
    ``fc``, ...) or a ``[modes.<name>]`` table. ``trials`` is the number of rounds, every arm once per
    round; ``order`` is ``"shuffled"`` (the seed fixes the order) or ``"blocked"`` (arm by arm);
    ``max_steps`` caps a trial; ``out`` is the parent of its run directories. The shipped
    ``configs/franka.toml`` names the S2 arms; a variant file writes the S1 or S2 block it runs.
    """

    arms: tuple[str, ...] = ()  # empty only for the absent table: a [study] table must name one
    trials: int = 10
    order: str = "shuffled"  # "shuffled" (seeded) or "blocked" (arm by arm)
    max_steps: int = 600  # a trial's cap, then the outcome question
    out: Path = EXAMPLE_DIR / "outputs" / "mars_franka" / "study"  # run directory parent
    seed: int = 0


@dataclass(frozen=True)
class SpaceMouseConfig:
    """The operator's ``[spacemouse]`` table: how the device is found and its six channels mapped.

    ``path`` and ``hid_id`` are ``SpaceMouseTwist``'s; the empty string means search (the library's
    default, ``SPACEMOUSE_HID_ID`` when unset). With both empty the source searches the device's
    hidraw nodes and takes the one that delivers translation reports (one device exposes several
    nodes and only one carries the motion), never the first by name. ``source`` maps the device's six
    channels (0: x, 1: y, 2: z, 3: rx, 4: ry, 5: rz) onto the twist's axes; ``sign`` flips them and
    is strictly +1/-1 (sensor semantics), while ``gain`` is a per-channel sensitivity applied after
    the sign. The scales are the device's counts per unit of full deflection. ``tare`` subtracts the
    device's rest six-vector, captured once at start after reports arrive and the stick settles (zero
    when the node never reports), from every later reading; the session measured a non-zero x at rest,
    and taring is what makes "released" mean a zero command. **The defaults are unverified on
    hardware**: ``rotation_full_scale`` in particular is a guess, and the probe measures the real
    scales and the channel mapping.
    """

    path: str = ""  # "" = search for the device
    hid_id: str = ""  # "" = search; otherwise a HID id such as 0000046D:0000C62B
    full_scale: float = 350.0
    rotation_full_scale: float = 350.0
    source: tuple[int, ...] = (0, 1, 2, 3, 4, 5)  # the device channels, in the twist's axis order
    sign: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)  # exactly +1/-1 per device channel
    gain: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)  # per-channel sensitivity, after sign
    tare: bool = True  # subtract the rest six-vector captured at start (a device property)


@dataclass(frozen=True)
class Config:
    station: StationConfig = field(default_factory=StationConfig)
    cameras: CameraConfig = field(default_factory=CameraConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    command: CommandConfig = field(default_factory=CommandConfig)
    readout: ReadoutConfig = field(default_factory=ReadoutConfig)
    steering: SteeringConfig = field(default_factory=SteeringConfig)
    modes: Mapping[str, SteeringConfig] = field(default_factory=lambda: MappingProxyType({}))
    spacemouse: SpaceMouseConfig = field(default_factory=SpaceMouseConfig)
    states: StatesConfig = field(default_factory=StatesConfig)
    user: UserConfig = field(default_factory=UserConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    study: StudyConfig = field(default_factory=StudyConfig)


# ---------------------------------------------------------------- value checks


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _integer(value: Any, where: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{where}: expected an integer of at least {minimum}, got {value!r}")
    return value


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: expected a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    return float(value)


def _positive(value: Any, where: str) -> float:
    number = _number(value, where)
    if not number > 0:
        raise ValueError(f"{where}: expected a positive number, got {value!r}")
    return number


def _non_negative(value: Any, where: str) -> float:
    number = _number(value, where)
    if number < 0:
        raise ValueError(f"{where}: expected a non-negative number, got {value!r}")
    return number


def _fraction(value: Any, where: str) -> float:
    number = _number(value, where)
    if not 0 < number <= 1:
        raise ValueError(f"{where}: expected a number in (0, 1], got {value!r}")
    return number


def _flag(value: Any, where: str) -> bool:
    """A TOML boolean (``true``/``false``): 1 and 0 are integers, not flags, and are refused."""
    if not isinstance(value, bool):
        raise ValueError(f"{where}: expected true or false, got {value!r}")
    return value


def _pair(value: Any, where: str) -> tuple[float, float]:
    """A ``[low, high]`` range of finite non-negative numbers, low <= high."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{where}: expected a [low, high] pair, got {value!r}")
    low, high = (_non_negative(item, f"{where}[{index}]") for index, item in enumerate(value))
    if low > high:
        raise ValueError(f"{where}: expected low <= high, got {value!r}")
    return low, high


def _time_embedding(value: Any, where: str) -> str:
    if value not in ("mars", "pi05"):
        raise ValueError(f"{where}: expected 'mars' or 'pi05', got {value!r}")
    return value


def _depths(value: Any, where: str) -> tuple[int, ...]:
    """A non-empty list of reversal depths (the positive Euler-step counts validate-user runs)."""
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{where}: expected a non-empty list of reversal depths, got {value!r}")
    return tuple(_integer(item, f"{where}[{index}]") for index, item in enumerate(value))


def _arms(value: Any, where: str) -> tuple[str, ...]:
    """A non-empty list of arm names: fixed session commands or ``[modes.<name>]`` tables."""
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{where}: expected a list of arm names, got {value!r}")
    if not value:
        raise ValueError(
            f"{where}: expected at least one arm (a command name or a [modes.<name>] table), got []"
        )
    return tuple(_text(item, f"{where}[{index}]") for index, item in enumerate(value))


def _study_order(value: Any, where: str) -> str:
    if value not in ("shuffled", "blocked"):
        raise ValueError(f"{where}: expected 'shuffled' or 'blocked', got {value!r}")
    return value


STATE_TOKEN_MODES = ("all", "meaningful")
"""Which state values the pi0.5 prompt carries: every padded dim, or only the meaningful ones."""


def _state_tokens_mode(value: Any, where: str) -> str:
    if value not in STATE_TOKEN_MODES:
        raise ValueError(f"{where}: expected 'all' or 'meaningful', got {value!r}")
    return value


EXECUTION_MODES = ("receding", "ensemble")
"""How the loop executes a computed chunk: sequentially from index 0, or as a temporal ensemble."""


def _execution_mode(value: Any, where: str) -> str:
    if value not in EXECUTION_MODES:
        raise ValueError(f"{where}: expected 'receding' or 'ensemble', got {value!r}")
    return value


GRIPPER_MODES = ("continuous", "binary")
"""How the station's gripper receives the policy's dim: clipped [0, 1], or binarized at 0.5."""


def _gripper_mode(value: Any, where: str) -> str:
    if value not in GRIPPER_MODES:
        raise ValueError(f"{where}: expected 'continuous' or 'binary', got {value!r}")
    return value


def _port(value: Any, where: str) -> int:
    port = _integer(value, where)
    if port > 65535:
        raise ValueError(f"{where}: expected a port number, got {value!r}")
    return port


def _path(value: Any, where: str) -> Path:
    """A path as written: relative ones resolve against the example directory."""
    path = Path(_text(value, where))
    return path if path.is_absolute() else EXAMPLE_DIR / path


def _gain(value: Any, where: str) -> str | float:
    if isinstance(value, str):
        if value != "auto":
            raise ValueError(f"{where}: expected 'auto' or a number in (0, 1], got {value!r}")
        return value
    return _fraction(value, where)


def _q0(value: Any, where: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{where}: expected a list of {ARM_DIMS} joint angles or [], got {value!r}")
    angles = tuple(_number(item, f"{where}[{index}]") for index, item in enumerate(value))
    if len(angles) not in (0, ARM_DIMS):
        raise ValueError(
            f"{where}: expected {ARM_DIMS} joint angles or [] (the reset pose), got {len(angles)}"
        )
    return angles


def _corruption(value: Any, where: str) -> dict[str, Any] | None:
    """A matrix/random corruption spec, or None for the explicit off (TOML has no null)."""
    if isinstance(value, str):
        if value != "none":
            raise ValueError(f"{where}: the only string corruption is 'none', got {value!r}")
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{where}: expected a corruption table or 'none', got {value!r}")
    return dict(value)


def _adapter_matrix(value: Any, where: str) -> str | tuple[tuple[float, ...], ...]:
    if isinstance(value, str):
        if value not in ("corruption", "corruption_inverse"):
            raise ValueError(
                f"{where}: expected 'corruption', 'corruption_inverse' or {ARM_DIMS} rows, got {value!r}"
            )
        return value
    shaped = isinstance(value, (list, tuple)) and len(value) == ARM_DIMS
    if not shaped or any(not isinstance(row, (list, tuple)) or len(row) != ARM_DIMS for row in value):
        raise ValueError(f"{where}: expected {ARM_DIMS} rows of {ARM_DIMS} numbers, got {value!r}")
    return tuple(tuple(_number(item, where) for item in row) for row in value)


def _search_text(value: Any, where: str) -> str:
    """A device path or HID id as written: the empty string means search for the device."""
    if not isinstance(value, str):
        raise ValueError(f"{where}: expected a string ('' = search), got {value!r}")
    return value


def _device_channels(value: Any, where: str) -> tuple[int, ...]:
    """The six device channels a twist reads, each an index into the device's six channels."""
    if not isinstance(value, (list, tuple)) or len(value) != TWIST_DIMS:
        raise ValueError(f"{where}: expected {TWIST_DIMS} device channel indexes, got {value!r}")
    channels = tuple(_integer(item, f"{where}[{index}]", 0) for index, item in enumerate(value))
    if any(channel >= TWIST_DIMS for channel in channels):
        raise ValueError(f"{where}: indexes the device channels 0-{TWIST_DIMS - 1}, got {value!r}")
    return channels


def _device_signs(value: Any, where: str) -> tuple[float, ...]:
    """One sign per device channel, strictly +1 or -1: a sensitivity belongs in ``gain``."""
    if not isinstance(value, (list, tuple)) or len(value) != TWIST_DIMS:
        raise ValueError(f"{where}: expected {TWIST_DIMS} signs, got {value!r}")
    signs = tuple(_number(item, f"{where}[{index}]") for index, item in enumerate(value))
    if any(sign not in (-1.0, 1.0) for sign in signs):
        raise ValueError(
            f"{where}: a sign is sensor semantics and must be +1 or -1, got {value!r}; "
            "put per-axis sensitivity in [spacemouse] gain"
        )
    return signs


def _device_gains(value: Any, where: str) -> tuple[float, ...]:
    """One finite non-negative multiplier per device channel, applied after the sign."""
    if not isinstance(value, (list, tuple)) or len(value) != TWIST_DIMS:
        raise ValueError(f"{where}: expected {TWIST_DIMS} gains, got {value!r}")
    return tuple(_non_negative(item, f"{where}[{index}]") for index, item in enumerate(value))


def _reject_unknown(table: dict, known: set[str] | frozenset[str], where: str) -> None:
    unknown = sorted(set(table) - known)
    if unknown:
        raise ValueError(f"{where}: unknown key {unknown[0]!r} (expected one of {', '.join(sorted(known))})")


def mode_tables(modes: Mapping[str, SteeringConfig]) -> str:
    """The config's ``[modes.*]`` names, for the messages that say what a command or arm may name."""
    return ", ".join(f"[modes.{name}]" for name in modes) or "no [modes.*] tables"


# ---------------------------------------------------------------- the sections


def _build(cls, table: Any, conversions: Mapping[str, Any], where: str):
    """A section dataclass from a TOML table, converting only the keys the file sets."""
    if not isinstance(table, dict):
        raise ValueError(f"{where}: expected a table, got {type(table).__name__}")
    _reject_unknown(table, frozenset(conversions), where)
    return cls(
        **{key: convert(table[key], f"{where}.{key}") for key, convert in conversions.items() if key in table}
    )


def _station(table: Any) -> StationConfig:
    return _build(
        StationConfig,
        table,
        {"host": _text, "port": _port, "arm": _text, "rate": _positive, "gripper": _gripper_mode},
        "[station]",
    )


def _cameras(table: Any) -> CameraConfig:
    return _build(CameraConfig, table, {"exterior": _text, "wrist": _text, "third": _text}, "[cameras]")


def _policy(table: Any) -> PolicyConfig:
    return _build(
        PolicyConfig,
        table,
        {
            "path": _text,
            "stats": _path,
            "device": _text,
            "n_action_steps": _integer,
            "dtype": _text,
            "fast_load": _flag,
            "ensemble_decay": _non_negative,
            "execution": _execution_mode,
            "state_tokens": _state_tokens_mode,
        },
        "[policy]",
    )


def _command(table: Any) -> CommandConfig:
    return _build(
        CommandConfig,
        table,
        {
            "translation_gain": _non_negative,
            "rotation_gain": _non_negative,
            "twist_length": _positive,
            "deadband": _non_negative,
            "gain": _gain,
            "q0": _q0,
        },
        "[command]",
    )


def _readout(table: Any) -> ReadoutConfig:
    return _build(
        ReadoutConfig,
        table,
        {
            "corruption": _corruption,
            "noise": _non_negative,
            "seed": lambda value, where: _integer(value, where, 0),
        },
        "[readout]",
    )


def _spacemouse(table: Any) -> SpaceMouseConfig:
    return _build(
        SpaceMouseConfig,
        table,
        {
            "path": _search_text,
            "hid_id": _search_text,
            "full_scale": _positive,
            "rotation_full_scale": _positive,
            "source": _device_channels,
            "sign": _device_signs,
            "gain": _device_gains,
            "tare": _flag,
        },
        "[spacemouse]",
    )


def _user(table: Any) -> UserConfig:
    """The `[user]` trainer table: the input, the output and the module's shape and knobs."""
    return _build(
        UserConfig,
        table,
        {
            "states": _path,
            "out": _path,
            "checkpoint": _path,
            "cues": _integer,
            "sigma": _pair,
            "horizon": _integer,
            "d": _integer,
            "tdim": _integer,
            "time_embedding": _time_embedding,
            "step_rank": _integer,
            "cross_step_rank": lambda value, where: _integer(value, where, 0),
            "additive": _flag,
            "correct_by": _integer,
        },
        "[user]",
    )


def _task(table: Any) -> TaskConfig:
    """The `[task]` trainer table: the demonstrations, the output and the module's scene and shape."""
    return _build(
        TaskConfig,
        table,
        {
            "demos": _path,
            "out": _path,
            "checkpoint": _path,
            "token_source": _text,
            "render_size": _integer,
            "scene_rank": _integer,
            "d": _integer,
            "tdim": _integer,
            "lambda_id": _non_negative,
        },
        "[task]",
    )


def _training(table: Any) -> TrainingConfig:
    """The `[training]` table: the loop, the split and the device."""
    return _build(
        TrainingConfig,
        table,
        {
            "steps": _integer,
            "batch": _integer,
            "lr": _positive,
            "val_frac": _fraction,
            "seed": lambda value, where: _integer(value, where, 0),
            "log_every": _integer,
            "val_depths": _depths,
            "device": _text,
        },
        "[training]",
    )


def _study(table: Any | None, modes: Mapping[str, SteeringConfig]) -> StudyConfig:
    """The `[study]` table: absent is the neutral default (no arms, nothing to run); present must resolve.

    A ``[study]`` table is a block the study command can run, so every arm is checked here: a fixed
    session command or this config's own ``[modes.<name>]`` table, named if it is neither. The tables
    are checked after ``[modes]``, so the S2 anchor's ``mode = "none"`` table is already resolved.
    """
    if table is None:
        return StudyConfig()
    study = _build(
        StudyConfig,
        table,
        {
            "arms": _arms,
            "trials": _integer,
            "order": _study_order,
            "max_steps": _integer,
            "out": _path,
            "seed": lambda value, where: _integer(value, where, 0),
        },
        "[study]",
    )
    if not study.arms:
        raise ValueError("[study].arms: expected at least one arm (a command name or a [modes.<name>] table)")
    for arm in study.arms:
        _check_study_arm(arm, modes)
    return study


def _check_study_arm(arm: str, modes: Mapping[str, SteeringConfig]) -> None:
    """One arm must resolve to a command the study can run: a fixed session command or a mode table."""
    if arm in ("autonomous", "teleop") or arm in modes:
        return
    if arm in STEERED_COMMANDS:
        raise ValueError(
            f"[study] arms: {arm!r} is a fixed command but this config has no [modes.{arm}] table for it to "
            f'run; add one, e.g.\n[modes.{arm}]\nmode = "frs"'
        )
    raise ValueError(
        f"[study] arms: {arm!r} is not a command that runs (expected one of {', '.join(SESSION_COMMANDS)}) "
        f"and has no [modes.{arm}] table (this config has {mode_tables(modes)})"
    )


def _ic_gain(value: Any, where: str) -> str | float:
    """FC's write units: ``"action"`` = ``(command - mean) / std``, or a positive gain in sigma."""
    if value == "action":
        return "action"
    try:
        return _positive(value, where)
    except ValueError:
        raise ValueError(f"{where}: expected 'action' or a positive number, got {value!r}") from None


_STEERING_KNOBS = {
    "tau": _integer,
    "lam": _integer,
    "ic_gain": _ic_gain,
    "n_reversal_steps": _integer,
    "pinned_steps": _integer,
    "adapter_matrix": _adapter_matrix,
    "adapter_user": _path,
    "adapter_task": _path,
}
"""The knobs a `[steering]` or `[modes.*]` table may set, and how each is read."""


def _steering(table: Any) -> SteeringConfig:
    """The `[steering]` defaults: every knob, no ``mode`` (a mode is named by a mode table)."""
    return _build(SteeringConfig, table, _STEERING_KNOBS, "[steering]")


def _mode(value: Any, where: str) -> str:
    if value not in STEERING_MODES:
        raise ValueError(f"{where}: expected one of {STEERING_MODES}, got {value!r}")
    return value


def _modes(table: Any, base: SteeringConfig) -> Mapping[str, SteeringConfig]:
    """One resolved ``SteeringConfig`` per named mode: the `[steering]` defaults overridden by the table."""
    if not isinstance(table, dict):
        raise ValueError(f"[modes]: expected a table of mode names, got {type(table).__name__}")
    resolved = {}
    for name, override in table.items():
        where = f"[modes.{name}]"
        if not isinstance(override, dict):
            raise ValueError(f"{where}: expected a table, got {type(override).__name__}")
        if "mode" not in override:
            raise ValueError(f"{where}: a mode names one of {STEERING_MODES} in 'mode'")
        mode = _mode(override["mode"], f"{where}.mode")
        knobs = {key: value for key, value in override.items() if key != "mode"}
        _reject_unknown(knobs, frozenset(_STEERING_KNOBS), where)
        stray = sorted(set(knobs) - _MODE_KNOBS[mode])
        if stray:
            allowed = ", ".join(sorted(_MODE_KNOBS[mode])) or "only its own 'mode'"
            raise ValueError(f"{where}: mode {mode!r} does not read {stray[0]!r}; it reads {allowed}")
        knobs = {
            key: convert(knobs[key], f"{where}.{key}")
            for key, convert in _STEERING_KNOBS.items()
            if key in knobs
        }
        resolved[name] = replace(base, mode=mode, **knobs)
        _check_arm_adapters(name, resolved[name], where)
    return MappingProxyType(resolved)


def _check_arm_adapters(name: str, steering: SteeringConfig, where: str) -> None:
    """The Phase C arms' tables must name the modules their names assert (``_MODE_ADAPTERS``).

    A study's data is the arms' names: a ``mars-t`` run that loaded no task module would be plain FRS
    reported as the task arm. The checkpoint itself is checked at run composition (it may not exist
    yet); this checks that the table asks for one.
    """
    for kind in _MODE_ADAPTERS.get(name, ()):
        if getattr(steering, f"adapter_{kind}") is None:
            section, tool = _ADAPTER_TOOLS[kind]
            raise ValueError(
                f"{where}: the {name!r} arm is FRS with the {kind} module, so it must name adapter_{kind} "
                f"(the checkpoint `mars-franka {tool}` writes, {section}); add `adapter_{kind} = ...`"
            )


# ---------------------------------------------------------------- reading a file


def load_config(path: str | Path) -> Config:
    """The config in ``path``: the built-in defaults for every absent key, unknown keys rejected."""
    path = Path(path)
    try:
        with open(path, "rb") as file:
            data = tomllib.load(file)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a table at the top level, got {type(data).__name__}")
    _reject_unknown(data, _SECTIONS, str(path))
    steering = _steering(data.get("steering", {}))
    modes = _modes(data.get("modes", {}), steering)
    return Config(
        station=_station(data.get("station", {})),
        cameras=_cameras(data.get("cameras", {})),
        policy=_policy(data.get("policy", {})),
        command=_command(data.get("command", {})),
        readout=_readout(data.get("readout", {})),
        steering=steering,
        modes=modes,
        spacemouse=_spacemouse(data.get("spacemouse", {})),
        states=_build(StatesConfig, data.get("states", {}), {"dir": _path}, "[states]"),
        user=_user(data.get("user", {})),
        task=_task(data.get("task", {})),
        training=_training(data.get("training", {})),
        study=_study(data.get("study"), modes),
    )
