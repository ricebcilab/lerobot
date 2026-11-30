"""The operator interface as a value: its semantic fields, their canonical digest, and the import
boundary (pure numpy and json, no torch).

The interface is what the operator tuned until teleop felt natural: the SpaceMouse's channel map and
sensitivity, the ``[command]`` gains that set the command's magnitude in action units, and the
``[readout]`` corruption and noise it is measured against. A states file records which interface
collected it, so its digest has to change with any field that changes the command.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import interface
import pytest
from config import Config, load_config

EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "pi05" / "mars" / "franka"
SHIPPED = EXAMPLE_DIR / "configs" / "franka.toml"

GROUPS = {
    "spacemouse": ["source", "sign", "gain", "full_scale", "rotation_full_scale"],
    "command": ["translation_gain", "rotation_gain", "twist_length", "deadband", "gain", "q0"],
    "readout": ["corruption", "noise", "seed"],
}


def _replaced(config: Config, section: str, key: str, value) -> Config:
    """A config with one interface field replaced, as a variant config would set it."""
    return dataclasses.replace(
        config, **{section: dataclasses.replace(getattr(config, section), **{key: value})}
    )


def _values(value):
    """Every leaf of a nested dict/list, for the JSON-value check."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _values(item)
    else:
        yield value


def test_the_fields_are_the_three_groups_that_set_the_command_scale():
    """Exactly the operator interface: the device map, the command gains and the readout they are
    measured against. Nothing else from the config belongs in a states file's interface record."""
    fields = interface.fields(load_config(SHIPPED))
    assert list(fields) == ["spacemouse", "command", "readout"]
    assert {group: list(names) for group, names in fields.items()} == GROUPS


def test_the_fields_carry_the_shipped_values_as_json():
    """The shipped tuning, JSON-able: tuples become lists, so a file's meta and a fresh config compare."""
    shipped = load_config(SHIPPED)
    fields = interface.fields(shipped)
    assert fields["command"] == {
        "translation_gain": 0.6,
        "rotation_gain": 1.0,
        "twist_length": 0.2,
        "deadband": 0.0,
        "gain": shipped.command.gain,
        "q0": list(shipped.command.q0),
    }
    assert fields["spacemouse"] == {
        "source": list(shipped.spacemouse.source),
        "sign": [-1.0 if value < 0 else 1.0 for value in shipped.spacemouse.sign],
        "gain": list(shipped.spacemouse.gain),
        "full_scale": shipped.spacemouse.full_scale,
        "rotation_full_scale": shipped.spacemouse.rotation_full_scale,
    }
    assert fields["readout"] == {"corruption": {"rotation_z_deg": 20}, "noise": 0.35, "seed": 0}
    assert not any(isinstance(value, tuple) for value in _values(fields))
    assert json.loads(json.dumps(fields)) == fields


def test_the_digest_is_the_canonical_json_and_ignores_order():
    """The digest is sha256 of ``sort_keys``/no-space JSON, so the key order a file's JSON happens to
    have, and whether a value was a tuple or a list, cannot change it."""
    fields = interface.fields(Config())
    reordered = {
        group: dict(reversed(list(names.items()))) for group, names in reversed(list(fields.items()))
    }
    assert interface.digest(reordered) == interface.digest(fields)
    assert interface.digest({"a": (1, 2)}) == interface.digest({"a": [1, 2]})
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    assert interface.digest(fields) == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert interface.digest_of(Config()) == interface.digest(fields)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("command", "translation_gain", 0.7),  # the gain that sets a full push's magnitude
        ("command", "rotation_gain", 1.2),
        ("command", "twist_length", 0.3),
        ("command", "deadband", 0.05),
        ("command", "gain", 0.5),  # a pinned gain, not ``auto``: it scales the served command too
        ("command", "q0", (0.1, -0.6, 0.0, -2.5, 0.0, 1.9, 0.0)),
        ("spacemouse", "sign", (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)),  # the sign map the first jog sets
        ("spacemouse", "gain", (1.0, 1.0, 1.0, 1.0, 1.0, 2.0)),
        ("spacemouse", "source", (1, 0, 2, 3, 4, 5)),
        ("spacemouse", "full_scale", 700.0),
        ("spacemouse", "rotation_full_scale", 200.0),
        ("readout", "noise", 0.5),
        ("readout", "corruption", {"rotation_z_deg": 30}),
        ("readout", "seed", 1),
    ],
)
def test_the_digest_changes_when_a_field_that_sets_the_command_changes(section, key, value):
    """A mapping change is a different experiment: the digest has to separate any field that moves a
    full-deflection command's magnitude or the noise it is measured against."""
    base = Config()
    tuned = _replaced(base, section, key, value)
    assert interface.fields(tuned)[section][key] != interface.fields(base)[section][key]
    assert interface.digest_of(tuned) != interface.digest_of(base)


def test_two_pinned_command_gains_are_two_interfaces():
    """``[command] gain`` is not always ``auto``: a pinned number scales the served command exactly as
    the other gains do, so 0.5 and 0.7 -- and either against ``auto`` -- must digest differently."""
    auto = Config()
    half = _replaced(auto, "command", "gain", 0.5)
    seven_tenths = _replaced(auto, "command", "gain", 0.7)
    assert interface.fields(half)["command"]["gain"] == 0.5
    assert interface.fields(seven_tenths)["command"]["gain"] == 0.7
    assert len({interface.digest_of(config) for config in (auto, half, seven_tenths)}) == 3


def test_importing_the_interface_needs_neither_torch_nor_c3po():
    """``interface`` is on the states file's and the study's path: pure numpy and json only."""
    code = (
        "import sys, interface; "
        "assert 'torch' not in sys.modules, 'interface imported torch'; "
        "assert 'c3po' not in sys.modules, 'interface imported c3po'; "
        "assert hasattr(interface, 'fields') and hasattr(interface, 'digest')"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(EXAMPLE_DIR)},
    )
