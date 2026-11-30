"""The operator interface as a value: the fields that set a command's magnitude, and their digest.

The 2026-11-30 tuning is the experiment's interface, not a comfort setting. ``[spacemouse]`` maps the
device onto the twist, ``[command]`` turns a full deflection into a twist and the twist into the
checkpoint's action units at ``q0``, and ``[readout]`` is the corruption and the noise the command is
served against. Together they set the command's magnitude in action units, and so its signal-to-noise
ratio: a states file collected under one mapping cannot be replayed under another, because the learned
user module's cues take their speeds from the recorded deflections through ``translation_gain`` and the
trainer replays the recorded readout. That is why the interface is recorded and digested, not just the
``[readout]``.

``fields`` is the semantic projection -- the keys whose value changes what the operator commands, in
the three sections that set it -- as JSON-able values, so a states file's ``meta``, a study's
``run.json`` and a fresh ``config`` compare field by field. ``digest`` is the canonical JSON's SHA-256:
``sort_keys=True`` with the separators' whitespace removed, so a JSON round trip of a recorded dict and
the dict a config produced are the same digest.

Pure stdlib (json and hashlib): importing this pulls neither torch nor c3po, so it stays on the states
file's and the study's path.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from config import Config

_FIELDS: dict[str, tuple[str, ...]] = {
    "spacemouse": ("source", "sign", "gain", "full_scale", "rotation_full_scale"),
    "command": ("translation_gain", "rotation_gain", "twist_length", "deadband", "gain", "q0"),
    "readout": ("corruption", "noise", "seed"),
}
"""The interface's semantic fields, section by section: what a mapping change can move.

``[spacemouse]`` is the channel map, the sign semantics and the device's scale; ``tare`` is a device
property, not a mapped field, so it is not recorded. ``[command]`` is what a full deflection commands,
the scale it is served at and where it is commanded from: ``gain`` belongs with the gains because a
pinned number scales the served command exactly as they do. ``[readout]`` is the corruption and the
noise the command is served against.
"""


def fields(config: Config) -> dict[str, dict[str, Any]]:
    """The interface's semantic fields, section by section, as JSON-able values (tuples as lists)."""
    return {
        section: {name: _jsonable(getattr(getattr(config, section), name)) for name in names}
        for section, names in _FIELDS.items()
    }


def digest(interface_fields: dict[str, Any]) -> str:
    """SHA-256 of ``fields(config)``' canonical JSON, hex: the same interface, the same digest."""
    canonical = json.dumps(interface_fields, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def digest_of(config: Config) -> str:
    """The config's interface digest: ``digest(fields(config))``."""
    return digest(fields(config))


def _jsonable(value: Any) -> Any:
    """A config field as JSON sees it: tuples become lists and dicts recurse, so a file's meta matches."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value
