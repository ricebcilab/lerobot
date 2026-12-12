"""YAML settings for the LIBERO shared-autonomy runners.

Both entry points read the same nested YAML shape (policy / scene / control /
server) into dataclasses. A file may say `extends: other.yaml` (relative to
itself) to overlay on another, or a list of files merged left to right (a
study and a user's overlay); a key set to null keeps the built-in default,
and unknown keys are rejected. Matrix specs under `control` are resolved here
into arrays (the forms: `lerobot.teleoperators.readout.matrix_spec` for a
matrix, `SteeringConfig.from_spec` for a reversal adapter), and an experiment's
scene (obstacles, a shared environment) into the spec lerobot's LIBERO env takes
(`lerobot.envs.libero_scene.scene_spec`).
"""

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from demonstrator import CarrySettings
from teleop import (
    Curl,
    PolicyOperatorSettings,
    ReadoutReader,
    TranslationGain,
)

from lerobot.envs.libero_scene import scene_spec
from lerobot.policies.steering import OPERATOR_DIM_GROUPS, SteeringConfig
from lerobot.teleoperators import readout

MODES = ("policy", "shared_flow_control", "shared_flow_reversal_steering", "teleop")
TASK_ORDERS = ("random", "shuffled", "sequential")
OPERATORS = ("human", "policy")  # who drives: SpaceMouse/keyboard, or the task-prompted policy itself
PROMPT_FROM_TASK = "task"  # `prompt: task` gives the VLA the scene's own instruction

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
DEFAULT_INTERACTIVE_CONFIG = CONFIG_DIR / "interactive.yaml"


@dataclass
class ControlSettings:
    mode: str = "policy"
    tau: int | None = None  # FC: chunk steps the command is written into; None = the whole chunk
    lam: int = 1  # FC: Euler steps at whose start it is written (YAML `lambda`)
    ic_gain: float | str = (
        "action"  # FC: the command's scale in the noise prior; "action" = the checkpoint's action units
    )
    zeroed_dims: list[str] = field(default_factory=list)  # FC: dim groups set to 0 in the steered steps
    n_reversal_steps: int | None = None
    pinned_steps: int | None = None  # FRS: leading chunk steps the reference pins; None = the executed prefix
    translation_noise: float = 0.0  # std on each axis of the translation command
    rotation_noise: float = 0.0  # std on each axis of the rotation command (teleop mode reads it)
    gripper_noise: float = 0.0  # std on the gripper command, served as its sign (teleop mode reads it)
    translation_gain: float | str | None = None  # null = off, `auto`, or a number in (0, 1]
    max_steps: int | None = None
    corruption: dict | list | None = None  # spec as written
    reversal_adapter: dict | None = None  # spec as written
    operator_dims: list[str] = field(default_factory=lambda: ["translation"])  # what the operator commands
    # Resolved from the specs above, not settings.
    corruption_matrix: np.ndarray | None = field(default=None, repr=False)
    reversal_adapter_matrix: np.ndarray | None = field(default=None, repr=False)
    corruption_curl: Curl | None = field(default=None, repr=False)
    corruption_quantize: bool = field(default=False, repr=False)  # the keypad readout, {quantize: axes}
    reversal_adapter_user_path: str | None = field(default=None, repr=False)  # learned MARS user module
    reversal_adapter_task_path: str | None = field(default=None, repr=False)  # learned MARS task module
    resolved_translation_gain: float | None = field(default=None, repr=False)


@dataclass
class SessionSettings:
    policy_path: str = "lerobot/pi05_libero_finetuned"
    policy_revision: str | None = None  # a Hub checkpoint's commit; None = its latest
    # a fine-tuned action expert (finetune_expert.py's file) executes in place of the checkpoint's; the
    # synthetic operator keeps the checkpoint's own
    action_expert: str | None = None
    n_action_steps: int = 10
    compile: bool = False
    suite: str = "libero_spatial"
    task_id: int = 0
    # an experiment's scene: the task whose environment and initial states every trial runs on, each with its
    # own task's goal and instruction (None: each task on its own), and the obstacles and goals lerobot's
    # LIBERO env adds to it (`scene_spec`'s; None: the task as it is)
    environment: int | None = None
    scene: dict | None = None
    port: int = 8765
    headless: bool = False  # no live view: no page, no frame stream, no browser tab (experiments of the synthetic operator)
    output_dir: Path = Path("examples/pi05/mars/results/libero_study/interactive")
    operator: str = "human"
    policy_operator: PolicyOperatorSettings = field(default_factory=PolicyOperatorSettings)
    # the route around the obstacle on the bowl's way (demonstrator.py): the synthetic operator pushes along it
    # while it carries the bowl, the demonstrator drives along it (None: the operator means the plan throughout)
    carry: CarrySettings | None = None
    control: ControlSettings = field(default_factory=ControlSettings)


@dataclass
class ExperimentSettings:
    name: str
    session: SessionSettings
    n_trials: int = 10
    seed: int = 0
    task_order: str = "random"
    first_occurrence: int = (
        0  # each task's trials start at this occurrence of its initial states (a split's offset)
    )
    output_dir: Path = Path("examples/pi05/mars/results/libero_sim/experiments")
    task_ids: list[int] | None = None  # None = every task in the suite
    prompt: str = "do something"  # `task` or a text with `{task}` takes the scene's own instruction
    trials: Path | None = None  # a JSON list of trials (TrialSpec's fields) run in place of a drawn schedule
    held_out: Path | None = None  # a trial list whose initial states a drawn schedule may not start from
    demo_prompt: str = "{task}"  # the instruction a trial recorded as a demonstration is trained under
    demonstrator: bool = False  # pi0.5 and a scripted carry along `carry:`'s route by phase (demonstrator.py)


# YAML key -> flat settings name. The `control:` and `policy_operator:` blocks mirror
# their dataclasses (the resolved fields are not settings).
_RESOLVED = (
    "corruption_matrix",
    "reversal_adapter_matrix",
    "corruption_curl",
    "corruption_quantize",
    "reversal_adapter_user_path",
    "reversal_adapter_task_path",
    "resolved_translation_gain",
)
# `lambda` is the YAML key of the `lam` field (a Python keyword).
_CONTROL_SCHEMA = {k: k for k in ControlSettings.__dataclass_fields__ if k not in _RESOLVED and k != "lam"}
_CONTROL_SCHEMA["lambda"] = "lam"
_POLICY_SCHEMA = {
    "path": "policy_path",
    "revision": "policy_revision",
    "action_expert": "action_expert",
    "n_action_steps": "n_action_steps",
    "compile": "compile",
}
_OPERATOR_SCHEMA = {k: k for k in PolicyOperatorSettings.__dataclass_fields__}

INTERACTIVE_SCHEMA = {
    "policy": _POLICY_SCHEMA,
    "scene": {"suite": "suite", "task_id": "task_id"},
    "control": _CONTROL_SCHEMA,
    "server": {"port": "port"},
    "output_dir": "output_dir",
}

EXPERIMENT_SCHEMA = {
    "experiment": {
        "n_trials": "n_trials",
        "seed": "seed",
        "task_order": "task_order",
        "first_occurrence": "first_occurrence",
        "output_dir": "output_dir",
        "trials": "trials",
        "held_out": "held_out",
        "demo_prompt": "demo_prompt",
    },
    "scene": {
        "suite": "suite",
        "task_ids": "task_ids",
        "environment": "environment",
        "shapes": "scene_shapes",
        "obstacles": "scene_obstacles",
        "contact": "scene_contact",
        "clearance": "scene_clearance",
        "fixtures": "scene_fixtures",
    },
    "prompt": "prompt",
    "operator": "operator",
    "policy_operator": _OPERATOR_SCHEMA,
    "policy": _POLICY_SCHEMA,
    "control": _CONTROL_SCHEMA,
    "server": {"port": "port", "headless": "headless"},
    "carry": "carry",  # a leaf: demonstrator.py's settings, checked there
    "demonstrator": "demonstrator",
}


# ---------------------------------------------------------------- YAML mechanics


def read_yaml(path: str | Path) -> dict:
    """Read a YAML mapping (empty file -> {})."""
    path = Path(path)
    with open(path) as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level, got {type(data).__name__}")
    return data


def read_matrix_spec(path: str | Path):
    """Read a matrix spec from a YAML file (for the REPL's live `corruption` / `adapter` commands)."""
    with open(path) as f:
        data = yaml.safe_load(f)
    if data is None:
        raise ValueError(f"{path}: empty file")
    return data


def deep_merge(base: dict, overlay: dict) -> dict:
    """Return base updated by overlay, recursing into nested mappings. Neither input is mutated."""
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_yaml_with_extends(path: str | Path, _seen: tuple = ()) -> dict:
    """Read a YAML file, overlaying it on the file named by its `extends` key (relative to it), or on the files
    of a list merged left to right."""
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"{path}: circular extends chain")
    data = read_yaml(path)
    parents = data.pop("extends", None)
    if parents is None:
        return data
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list) or not parents or not all(isinstance(p, str) for p in parents):
        raise ValueError(f"{path}: extends must be a file name or a list of them, got {parents!r}")
    base: dict = {}
    for parent in parents:
        base = deep_merge(base, load_yaml_with_extends(path.parent / parent, (*_seen, path)))
    return deep_merge(base, data)


def flatten(data: dict, schema: dict, where: str) -> dict:
    """Map a nested config dict onto flat setting names, rejecting unknown keys and skipping nulls."""
    flat = {}
    for key, value in data.items():
        if key not in schema:
            raise ValueError(f"{where}: unknown key '{key}' (expected one of {', '.join(schema)})")
        spec = schema[key]
        if isinstance(spec, dict):
            if not isinstance(value, dict):
                raise ValueError(f"{where}: '{key}' must be a mapping of {', '.join(spec)}")
            for sub, sub_value in value.items():
                if sub not in spec:
                    raise ValueError(
                        f"{where}: unknown key '{key}.{sub}' (expected one of {', '.join(spec)})"
                    )
                if sub_value is not None:
                    flat[spec[sub]] = sub_value
        elif value is not None:
            flat[spec] = value
    return flat


def matrix_list(matrix: np.ndarray | None) -> list | None:
    """A matrix as nested lists for YAML / JSON provenance, None when off."""
    return None if matrix is None else np.asarray(matrix).tolist()


def spec_label(spec) -> str | None:
    """Short display form of a matrix spec, e.g. 'rotation_z_deg=20' (None for no spec)."""
    if spec is None:
        return None
    if isinstance(spec, dict):
        parts = []
        for key, value in spec.items():
            parts.append(f"{key}=literal" if isinstance(value, list) else f"{key}={value}")
        return ", ".join(parts)
    return "literal"


# ---------------------------------------------------------------- validation


def _fail(where: str, message: str):
    raise ValueError(f"{where}: {message}")


def _fields_from_flat(cls, flat: dict, exclude: tuple[str, ...] = ()) -> dict:
    """The flat settings that are fields of dataclass `cls`, as constructor kwargs."""
    return {k: flat[k] for k in cls.__dataclass_fields__ if k in flat and k not in exclude}


def gain_that_cannot_clip(largest_gain: float) -> float:
    """The largest translation gain that keeps a corruption of at most `largest_gain` from clipping."""
    return 1.0 if largest_gain <= 1.0 else 1.0 / largest_gain


def largest_gain(control: ControlSettings) -> float:
    """The most the corruption in force can lengthen a command (1 without a corruption; a curl field
    never lengthens a push)."""
    if control.corruption_curl is not None or control.corruption_quantize:
        return 1.0
    if control.corruption_matrix is None:
        return 1.0
    return float(np.linalg.norm(control.corruption_matrix, 2))


def resolve_translation_gain(control: ControlSettings, where: str) -> float | None:
    """`control.translation_gain` as a number: `auto` is the largest gain the corruption can never clip."""
    spec = control.translation_gain
    if spec is None:
        return None
    largest = largest_gain(control)
    safe = gain_that_cannot_clip(largest)
    if spec == "auto":
        return safe
    try:
        gain = TranslationGain.check(spec)
    except (TypeError, ValueError) as e:
        _fail(where, f"control.translation_gain: {e} (or auto)")
    if gain > safe * (1 + 1e-9):
        _fail(
            where,
            f"control.translation_gain {gain:g} can clip: this corruption lengthens a command by up to "
            f"{largest:.3g}, so the largest gain that never clips is {safe:.3g} (or use auto)",
        )
    return gain


def build_control(flat: dict, where: str) -> ControlSettings:
    """ControlSettings from flat settings, with ranges checked and matrix specs resolved."""
    control = ControlSettings(**_fields_from_flat(ControlSettings, flat))
    if control.mode not in MODES:
        _fail(where, f"control.mode must be one of {', '.join(MODES)}, got {control.mode!r}")
    if control.tau is not None and (type(control.tau) is not int or control.tau < 1):
        _fail(
            where,
            "control.tau must be a positive integer (chunk steps the command is written into) or null (the whole chunk)",
        )
    if type(control.lam) is not int or control.lam < 0:
        _fail(
            where,
            "control.lambda must be a non-negative integer (Euler steps the command is written at; 1 = the initial condition)",
        )
    if control.ic_gain != "action" and (
        isinstance(control.ic_gain, bool)
        or not isinstance(control.ic_gain, int | float)
        or not control.ic_gain > 0
    ):
        _fail(
            where,
            "control.ic_gain must be a positive number (noise-prior units) or 'action' (the checkpoint's action units)",
        )
    if not isinstance(control.zeroed_dims, list) or any(
        d not in ("rotation", "gripper") for d in control.zeroed_dims
    ):
        _fail(
            where,
            "control.zeroed_dims must be a list from rotation, gripper (dims flow control sets to 0 in the steered steps)",
        )
    if control.n_reversal_steps is not None and (
        not isinstance(control.n_reversal_steps, int) or control.n_reversal_steps < 1
    ):
        _fail(
            where, "control.n_reversal_steps must be a positive integer or null (null = all the way to noise)"
        )
    if control.pinned_steps is not None and (
        type(control.pinned_steps) is not int or control.pinned_steps < 1
    ):
        _fail(
            where,
            "control.pinned_steps must be a positive integer or null (chunk steps the reference pins; null = the executed prefix)",
        )
    for key in ("translation_noise", "rotation_noise", "gripper_noise"):
        value = getattr(control, key)
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            _fail(where, f"control.{key} must be >= 0")
    if control.max_steps is not None and (not isinstance(control.max_steps, int) or control.max_steps < 1):
        _fail(where, "control.max_steps must be a positive integer or null")
    dims = control.operator_dims
    if not isinstance(dims, list) or not dims or any(d not in OPERATOR_DIM_GROUPS for d in dims):
        _fail(
            where,
            f"control.operator_dims must be a non-empty list drawn from {', '.join(OPERATOR_DIM_GROUPS)}, got {dims!r}",
        )
    control.corruption_quantize = readout.quantize_spec(control.corruption, f"{where}: control.corruption")
    if not control.corruption_quantize:
        control.corruption_curl = Curl.from_spec(control.corruption, f"{where}: control.corruption")
    if control.corruption_quantize:  # a keypad: no matrix to build a fixed adapter from
        basis = np.eye(3)
    elif control.corruption_curl is not None:  # a curl field: no matrix; its steady-state map stands in for M
        basis = control.corruption_curl.steady_state()
    else:
        control.corruption_matrix = ReadoutReader.matrix_from_spec(
            control.corruption, f"{where}: control.corruption"
        )
        basis = control.corruption_matrix
    # the spec is read for its adapter fields alone, so the config is a CPU one
    adapter = SteeringConfig.from_spec(
        control.reversal_adapter, basis, f"{where}: control.reversal_adapter", device="cpu"
    )
    control.reversal_adapter_matrix = adapter.fixed_matrix
    # Module checkpoints are loaded (and their existence checked) by the session, so a condition file
    # can be inspected (--dry-run, tests) before its modules are trained.
    control.reversal_adapter_user_path, control.reversal_adapter_task_path = (
        adapter.adapter_user,
        adapter.adapter_task,
    )
    control.resolved_translation_gain = resolve_translation_gain(control, where)
    return control


def _session_from_flat(flat: dict, where: str) -> SessionSettings:
    session = SessionSettings(
        **_fields_from_flat(
            SessionSettings, flat, exclude=("output_dir", "policy_operator", "carry", "control")
        ),
        output_dir=Path(flat.get("output_dir", SessionSettings.output_dir)),
        policy_operator=PolicyOperatorSettings(**_fields_from_flat(PolicyOperatorSettings, flat)),
        carry=CarrySettings.from_spec(flat.get("carry"), where),
        control=build_control(flat, where),
    )
    if not isinstance(session.n_action_steps, int) or session.n_action_steps < 1:
        _fail(where, "policy.n_action_steps must be a positive integer")
    for key, value in (("revision", session.policy_revision), ("action_expert", session.action_expert)):
        if value is not None and not isinstance(value, str):
            _fail(where, f"policy.{key} must be a string or null, got {value!r}")
    if session.operator not in OPERATORS:
        _fail(where, f"operator must be one of {', '.join(OPERATORS)}, got {session.operator!r}")
    if session.operator != "policy" and session.policy_operator != PolicyOperatorSettings():
        _fail(where, "policy_operator settings require operator=policy")
    if session.operator != "policy" and session.carry is not None:
        _fail(where, "carry: the route the synthetic operator pushes along requires operator=policy")
    if not isinstance(session.headless, bool):
        _fail(where, f"server.headless must be true or false, got {session.headless!r}")
    if session.headless and session.operator != "policy":
        _fail(where, "server.headless needs operator=policy: a human operator steers from the live view")
    return session


def _trials_file(value, where: str, key: str) -> Path | None:
    """`experiment.trials` or `experiment.held_out`: a trial list's file, as given or under configs/."""
    if value is None:
        return None
    if not isinstance(value, str):
        _fail(where, f"experiment.{key} must be a file name, got {value!r}")
    path = Path(value) if Path(value).exists() else CONFIG_DIR / value
    if not path.exists():
        _fail(where, f"experiment.{key}: {value} not found (as given, or under {CONFIG_DIR})")
    return path


def _scene(flat: dict, settings: "ExperimentSettings", where: str) -> dict | None:
    """The env's scene for an experiment: its obstacles (`scene.shapes`, `obstacles`, `contact`, `clearance`,
    `fixtures`) and, with `scene.environment`, the tasks whose goals that environment is asked for
    (`scene.task_ids`)."""
    environment = settings.session.environment
    if environment is not None:
        if type(environment) is not int or environment < 0:
            _fail(where, f"scene.environment must be a task id, got {environment!r}")
        if settings.task_ids is None:
            _fail(where, "scene.environment needs scene.task_ids: the tasks whose goals it is asked for")
    spec = {
        key: flat.get(f"scene_{key}") for key in ("shapes", "obstacles", "contact", "clearance", "fixtures")
    }
    spec["goals"] = None if environment is None else settings.task_ids
    return scene_spec({k: v for k, v in spec.items() if v is not None}, f"{where}: scene")


def load_interactive_settings(path: str | Path | None, overrides: dict) -> SessionSettings:
    """Settings for interactive.py: file (optional) then CLI overrides (flat names, None = unset)."""
    where = str(path) if path is not None else "command line"
    flat = flatten(load_yaml_with_extends(path), INTERACTIVE_SCHEMA, where) if path is not None else {}
    flat.update({k: v for k, v in overrides.items() if v is not None})
    return _session_from_flat(flat, where)


def parse_set(item: str) -> tuple[list[str], object]:
    """Parse a `--set KEY=VALUE` item: a dotted YAML path and a YAML-parsed value."""
    key, sep, raw = item.partition("=")
    key = key.strip()
    if not sep or not key or not all(part.isidentifier() for part in key.split(".")):
        raise ValueError(f"--set expects KEY=VALUE with a dotted key such as control.tau=25, got {item!r}")
    return key.split("."), yaml.safe_load(raw) if raw.strip() else None


def sets_to_tree(items: list[str]) -> dict:
    """Nested mapping from `--set` items, later items winning: ["control.tau=25"] -> {"control": {...}}."""
    tree: dict = {}
    for item in items:
        parts, value = parse_set(item)
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"--set {item}: '{part}' is not a section")
        node[parts[-1]] = value
    return tree


def set_label(items: list[str]) -> str:
    """Filesystem-safe suffix describing `--set` items: control.tau=25 -> tau-25."""
    parts = []
    for item in items:
        keys, value = parse_set(item)
        text = "null" if value is None else re.sub(r"[^A-Za-z0-9._=,+-]", "", str(value).replace(": ", "="))
        parts.append(f"{keys[-1]}-{text[:40]}")
    return "_".join(parts)


def load_experiment_settings(
    path: str | Path, overrides: dict, sets: list[str] | None = None
) -> ExperimentSettings:
    """Settings for experiment.py: the condition file (with extends), `--set` items, then flat CLI overrides."""
    path = Path(path)
    where = str(path)
    data = load_yaml_with_extends(path)
    if sets:
        data = deep_merge(data, sets_to_tree(sets))
    flat = flatten(data, EXPERIMENT_SCHEMA, where)
    flat.update({k: v for k, v in overrides.items() if v is not None})
    settings = ExperimentSettings(
        name=path.stem,
        session=_session_from_flat(flat, where),
        **_fields_from_flat(
            ExperimentSettings,
            flat,
            exclude=("name", "session", "output_dir", "trials", "held_out"),
        ),
        output_dir=Path(flat.get("output_dir", ExperimentSettings.output_dir)),
        trials=_trials_file(flat.get("trials"), where, "trials"),
        held_out=_trials_file(flat.get("held_out"), where, "held_out"),
    )
    if not isinstance(settings.demonstrator, bool):
        _fail(where, f"demonstrator must be true or false, got {settings.demonstrator!r}")
    if settings.demonstrator and settings.session.carry is None:
        _fail(where, "demonstrator: carries along the route of a `carry:` block, and there is none")
    if settings.demonstrator and (
        settings.session.control.mode != "policy" or settings.prompt != PROMPT_FROM_TASK
    ):
        _fail(
            where,
            "demonstrator: runs in control.mode policy with prompt `task` (both of its pi0.5 phases are told the "
            f"task), got mode {settings.session.control.mode!r} and prompt {settings.prompt!r}",
        )
    # A trial list runs whole: only a count given on the command line (--n-trials, --set) takes its first trials.
    # A file's own n_trials (base.yaml's default among them) would cut a fixed study short without a word.
    asked = overrides.get("n_trials") is not None or any(
        parse_set(item)[0] == ["experiment", "n_trials"] for item in sets or []
    )
    if settings.trials is not None and not asked:
        settings.n_trials = len(json.loads(settings.trials.read_text()))
    settings.session.scene = _scene(flat, settings, where)
    if not isinstance(settings.n_trials, int) or settings.n_trials < 1:
        _fail(where, f"experiment.n_trials must be a positive integer, got {settings.n_trials!r}")
    if type(settings.seed) is not int or settings.seed < 0:
        _fail(where, "experiment.seed must be a non-negative integer")
    if type(settings.first_occurrence) is not int or settings.first_occurrence < 0:
        _fail(where, "experiment.first_occurrence must be a non-negative integer")
    if settings.task_order not in TASK_ORDERS:
        _fail(
            where,
            f"experiment.task_order must be one of {', '.join(TASK_ORDERS)}, got {settings.task_order!r}",
        )
    for key, value in (("prompt", settings.prompt), ("experiment.demo_prompt", settings.demo_prompt)):
        if not isinstance(value, str) or not value.strip():
            _fail(
                where,
                f"{key} must be a non-empty string (`task` or `{{task}}` is the scene's own instruction)",
            )
    if settings.task_ids is not None and (
        not isinstance(settings.task_ids, list)
        or not settings.task_ids
        or not all(isinstance(t, int) for t in settings.task_ids)
    ):
        _fail(where, "scene.task_ids must be a non-empty list of task ids (or null for all of them)")
    return settings
