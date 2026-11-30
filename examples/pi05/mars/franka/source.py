"""The operator's device: the deflection port, the SpaceMouse adapter and the deterministic fake.

A :class:`DeflectionSource` is six deflection axes in [-1, 1] (device order ``[x, y, z, rx, ry, rz]``)
and a latched gripper button — position, not velocity: the loop multiplies the axes by the config's
translation/rotation gains to get a twist. :class:`SpaceMouseSource` wraps lerobot's six-channel
``SpaceMouseTwist`` and toggles the latch on the device's press edge; :class:`FakeSource` is the
deterministic stand-in the tests and ``--dry-run`` drive, with settable fields.

The sources are their own module (not part of ``loop.py``) because they are a port with two adapters:
a test can import and exercise them without the loop, c3po or torch. lerobot is imported inside
``SpaceMouseSource.__init__`` for that reason: its teleoperator package imports torch, and importing
this module must not.

**Which node carries the motion.** A 3Dconnexion SpaceMouse shows up as several hidraw nodes for one
device (the receiver exposes five under vendor 256F), and only one of them delivers translation
reports. The node numbering also changes across boots: on 2026-11-30 the motion node had moved from
``/dev/hidraw8`` to ``/dev/hidraw7`` and ``/dev/hidraw8`` was another device. So the source does not
take the first 3Dconnexion node it finds and does not trust a pinned one blindly: with no ``path`` it
opens every candidate from :func:`spacemouse_nodes`, keeps every reader, and uses the first node whose
``SpaceMouseReader.motion_reports`` is above zero — selecting lazily, because the device sends no
report while the stick is at rest, and returning with no selection rather than failing. With ``path``
the one candidate is checked first: its sysfs uevent must be a 3Dconnexion device, or the constructor
raises :class:`FileNotFoundError` naming the node's HID id and the 3Dconnexion nodes it found. The
selected node is ``SpaceMouseSource.path`` (``None`` until one reports) and the run header prints it.

**Tare.** A sensor has a rest offset: the session measured ``x = +0.154`` with the stick released, and
subtracting that offset is what makes "stick at rest" mean a zero command. With ``tare`` (the
``[spacemouse] tare`` default, ``True``) the source captures the six-vector once at start — after a
node has delivered a translation report and after the mapped reading has stayed unchanged for
``SETTLE_SECONDS`` (the stick is at rest; a stick that keeps moving is captured where it is at the
deadline) — and subtracts that six-vector from every later reading, clipped to [-1, 1]. A stick
already at rest may never report: the capture waits at most ``TARE_SECONDS`` and then assumes a zero
offset, because a reading that never arrives is the reading zero. ``describe()`` says which happened.
The offset is a property of the device, not of the session: the probe prints it (``rest six-vector``)
and it should be stable across sessions; ``tare = false`` reads the device untared.
"""

from __future__ import annotations

import importlib
import time
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from bridge import TWIST_DIMS
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Sequence

MOTION_SECONDS = 1.0
"""How long the constructor waits for a first translation report before it returns with no selection:
one second is far longer than the device's report period, and short enough that a resting stick is
not a visible start-up delay. Selection stays lazy after that; the source does not raise."""

SETTLE_SECONDS = 0.5
"""The tare capture: the mapped reading must stay unchanged this long before it is taken as the rest
offset (the operator releases the stick when the session header prints; half a second is enough)."""

TARE_SECONDS = 2.0
"""The whole tare capture's bound: a stick that never settles is captured at this deadline, where it is."""

POLL_SECONDS = 0.02
"""How often the node search and the tare capture re-read the reader's state."""

HIDRAW_SYSFS = Path("/sys/class/hidraw")
"""Where the hidraw uevents are (the same tree lerobot's ``find_spacemouse`` reads)."""


class DeflectionSource(Protocol):
    """The operator's device: six deflection axes in [-1, 1] and a latched gripper button.

    The axes are the device's, ``[x, y, z, rx, ry, rz]``; the loop scales the first three to m/s and
    the last three to rad/s. ``gripper()`` is a latch, not a momentary press: it returns True while
    the operator has the gripper closed. ``reset()`` is the per-episode latch reset the loop performs
    at every episode start; a stateless source implements it as a no-op.
    """

    def deflection(self) -> NDArray: ...

    def gripper(self) -> bool: ...

    def reset(self) -> None: ...

    def close(self) -> None: ...


def _vector(values: Sequence[float]) -> str:
    return "[" + " ".join(f"{float(value):+.3f}" for value in values) + "]"


def _uevent(node: str, sysfs: Path) -> str:
    """A hidraw node's uevent lines; "" when sysfs does not have the node (unplugged, not Linux)."""
    try:
        return (sysfs / Path(node).name / "device" / "uevent").read_text()
    except OSError:
        return ""


def _uevent_field(uevent: str, name: str) -> str | None:
    """One ``NAME=value`` line of a uevent, or None when it is absent."""
    prefix = f"{name}="
    for line in uevent.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return None


def spacemouse_nodes(
    hid_id: str | None = None,
    *,
    module: object | None = None,
    sysfs: Path | str | None = None,
) -> list[str]:
    """The ``/dev/hidraw*`` nodes of a 3Dconnexion device, in sysfs order.

    ``hid_id`` (e.g. ``"0000046D:0000C62B"``) keeps only the nodes whose uevent names that HID id;
    ``None`` keeps every 3Dconnexion device, using the same vendor test as lerobot's
    ``find_spacemouse`` (``_is_3dconnexion``: vendor 256F, or 046D with a C6xx product). ``module`` is
    lerobot's ``teleop_spacemouse`` module (imported here when None); ``sysfs`` is the hidraw class
    directory (the real one when None). It does not open the nodes: the caller decides which one
    carries motion.
    """
    if module is None:
        module = importlib.import_module("lerobot.teleoperators.spacemouse.teleop_spacemouse")
    root = HIDRAW_SYSFS if sysfs is None else Path(sysfs)
    nodes = []
    for sysdir in sorted(root.glob("hidraw*")):
        uevent = _uevent(f"/dev/{sysdir.name}", root)
        if not uevent:
            continue
        if (hid_id in uevent) if hid_id is not None else module._is_3dconnexion(uevent):  # noqa: SLF001
            nodes.append(f"/dev/{sysdir.name}")
    return nodes


def _pinned_node(node: str, module: object, sysfs: Path) -> None:
    """Refuse a pinned node whose uevent is not a 3Dconnexion device: a pin rots across boots."""
    uevent = _uevent(node, sysfs)
    if uevent and module._is_3dconnexion(uevent):  # noqa: SLF001
        return
    found = spacemouse_nodes(module=module, sysfs=sysfs)
    hid_id = _uevent_field(uevent, "HID_ID")
    kind = f"HID id {hid_id}" if hid_id else "no readable HID id"
    raise FileNotFoundError(
        f"[spacemouse] path {node!r} has {kind}, which is not a 3Dconnexion device; the 3Dconnexion "
        f"nodes are {', '.join(found) if found else 'none'}. The receiver's node numbering moves "
        'across boots: set [spacemouse] path = "" to search, or pin one of those nodes.'
    )


class SpaceMouseSource:
    """A 3Dconnexion SpaceMouse as a :class:`DeflectionSource`: the node that reports, tared.

    ``path`` pins the hidraw node (``[spacemouse] path``); the pin is checked against sysfs before it
    is opened, because the numbering moves across boots. Without it the nodes are opened in sysfs
    order and used lazily: the first whose reader delivers a translation report is selected, and until
    one does, ``deflection()`` is zeros. ``hid_id`` filters the search to one device
    (``SPACEMOUSE_HID_ID``'s form). The constructor raises :class:`FileNotFoundError` only when no
    candidate can be opened (or a pin is not a 3Dconnexion node); a resting stick is not an error.

    ``full_scale``/``rotation_full_scale``/``source``/``sign``/``gain`` map the six device channels:
    the source permutation, the sign flips and the per-channel gain. With ``tare`` the source captures
    the rest six-vector at start (``rest``) and subtracts it from every later reading, clipped to
    [-1, 1]; see the module docstring for the capture rule. ``describe()`` is the run header's line:
    the node it took (or the candidates still being watched) and whether and how it tared.

    ``nodes``/``motion_seconds``/``settle_seconds``/``tare_seconds``/``poll_seconds`` are the search
    and capture knobs (the defaults are the hardware's; a test shortens them).
    """

    def __init__(
        self,
        *,
        path: str | None = None,
        hid_id: str | None = None,
        full_scale: float | None = None,
        rotation_full_scale: float | None = None,
        source: Sequence[int] | None = None,
        sign: Sequence[float] | None = None,
        gain: Sequence[float] | None = None,
        tare: bool = True,
        nodes: Sequence[str] | None = None,
        motion_seconds: float = MOTION_SECONDS,
        settle_seconds: float = SETTLE_SECONDS,
        tare_seconds: float = TARE_SECONDS,
        poll_seconds: float = POLL_SECONDS,
    ) -> None:
        mouse = importlib.import_module("lerobot.teleoperators.spacemouse.teleop_spacemouse")

        self._module = mouse
        self._source = (0, 1, 2, 3, 4, 5) if source is None else tuple(source)
        self._sign = (1.0,) * TWIST_DIMS if sign is None else tuple(float(value) for value in sign)
        self._gain = (1.0,) * TWIST_DIMS if gain is None else tuple(float(value) for value in gain)
        self._full_scale = full_scale
        self._rotation_full_scale = rotation_full_scale
        self._tare = bool(tare)
        self._motion_seconds = float(motion_seconds)
        self._settle_seconds = float(settle_seconds)
        self._tare_seconds = float(tare_seconds)
        self._poll_seconds = float(poll_seconds)
        self._closed = False
        self._twists: dict[str, object] = {}
        self._candidates: list[str] = []
        self.path: str | None = None
        self.rest: NDArray | None = None
        self.rest_assumed_zero = False

        if path is not None:
            self._pin(str(path))
        else:
            self._search(hid_id, nodes)
        if self._tare:
            self.rest = self._capture_rest()

    # ---------------------------------------------------------------- the node search

    def _open(self, path: str):
        """One candidate as lerobot's six-channel twist, with this source's mapping and scales."""
        return self._module.SpaceMouseTwist(
            source=self._source,
            sign=self._sign,
            path=path,
            full_scale=self._full_scale,
            rotation_full_scale=self._rotation_full_scale,
        )

    def _pin(self, path: str) -> None:
        """One checked candidate, selected at once: a pinned node needs no report to be chosen."""
        _pinned_node(path, self._module, HIDRAW_SYSFS)
        self._candidates = [path]
        try:
            self._twists[path] = self._open(path)
        except OSError as error:
            raise FileNotFoundError(f"[spacemouse] path {path!r} cannot be opened: {error}") from error
        self.path = path

    def _search(self, hid_id: str | None, nodes: Sequence[str] | None) -> None:
        """Every candidate opened and kept; the constructor's bounded wait only selects early."""
        candidates = (
            [str(node) for node in nodes]
            if nodes is not None
            else spacemouse_nodes(hid_id or None, module=self._module)
        )
        if not candidates:
            wanted = f" (HID id {hid_id})" if hid_id else ""
            raise FileNotFoundError(
                f"No 3Dconnexion hidraw node found{wanted} under {HIDRAW_SYSFS}: is the SpaceMouse "
                "plugged in, and is the udev rule that makes its nodes readable installed?"
            )
        self._candidates = candidates
        unreadable = {}
        for candidate in candidates:
            try:
                self._twists[candidate] = self._open(candidate)
            except OSError as error:  # not readable by this user: say so, keep trying the others
                unreadable[candidate] = error
        if not self._twists:
            details = "; ".join(f"{node}: {error}" for node, error in unreadable.items())
            raise FileNotFoundError(f"No 3Dconnexion node could be opened ({details})")
        self._wait_for_reporting(self._motion_seconds)

    def _wait_for_reporting(self, seconds: float) -> bool:
        """Wait up to ``seconds`` for a node that has reported, and select it; False when none did."""
        deadline = time.monotonic() + seconds
        while True:
            node = self._first_reporting()
            if node is not None:
                self.path = self.path or node
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(self._poll_seconds)

    def _first_reporting(self) -> str | None:
        """The first opened candidate whose reader has delivered a translation report."""
        for node in self._candidates:
            twist = self._twists.get(node)
            if twist is not None and twist.reader.motion_reports > 0:
                return node
        return None

    def _selected(self):
        """The twist to read: the selected node, or the first that has reported by now."""
        if self.path is None:
            self.path = self._first_reporting()
        return None if self.path is None else self._twists[self.path]

    def _capture_rest(self) -> NDArray:
        """The rest six-vector: the mapped reading after reports arrive and the stick has settled.

        Waits up to ``tare_seconds`` for any node's first translation report (which also selects it),
        then requires the mapped six-vector to stay exactly unchanged for ``settle_seconds`` (a stick
        held still counts, but the operator is told to release it) and captures it; a reading that
        never settles is captured where it is at the deadline. A stick that never reports gets a zero
        offset: the device sends a translation report only when the stick changes, so a stick at rest
        is silent, and the reading that never arrived is the reading zero. The capture is after the
        device's zeroing reports have stopped: the rest offset is what the stick reads when released,
        not zeros.
        """
        deadline = time.monotonic() + self._tare_seconds
        if not self._wait_for_reporting(self._tare_seconds):
            self.rest_assumed_zero = True
            return np.zeros(TWIST_DIMS)
        rest = self._mapped()
        stable_since = time.monotonic()
        while time.monotonic() < deadline:
            time.sleep(self._poll_seconds)
            current = self._mapped()
            if np.array_equal(current, rest):
                if time.monotonic() - stable_since >= self._settle_seconds:
                    return rest
            else:
                rest = current
                stable_since = time.monotonic()
        return rest

    def _mapped(self) -> NDArray:
        """The selected reader's six channels in the twist's axes, after the sign and the gain.

        Before a node has reported there is no reading: the six channels are zeros.
        """
        twist = self._selected()
        if twist is None:
            return np.zeros(TWIST_DIMS)
        raw = np.asarray([*twist.reader.axes, *twist.reader.rotation], dtype=np.float64)
        return (
            raw[np.asarray(self._source, dtype=np.intp)]
            * np.asarray(self._sign, dtype=np.float64)
            * np.asarray(self._gain, dtype=np.float64)
        )

    # ---------------------------------------------------------------- the port

    def deflection(self) -> NDArray:
        """The six axes in [-1, 1]; with a captured rest offset, that offset is subtracted first."""
        six = self._mapped()
        if self.rest is not None:
            six = six - self.rest
        return np.clip(six, -1.0, 1.0)

    def gripper(self) -> bool:
        """True while the gripper is latched closed; a press on any opened node toggles the latch."""
        for twist in self._twists.values():
            if twist.reader.take_press():
                self._closed = not self._closed
                break
        return self._closed

    @property
    def tare(self) -> bool:
        """Whether the rest offset is captured and subtracted (the ``[spacemouse] tare`` flag)."""
        return self._tare

    def reset(self) -> None:
        """A new episode starts with the gripper open (the latch, not the device; the tare stays)."""
        self._closed = False

    def describe(self) -> str:
        """The run header's line: the node it took (or the candidates still watched), and the tare."""
        if self.path is None:
            count = len(self._candidates)
            detail = "no translation report yet, the first to report is used"
            if self._tare and self.rest_assumed_zero:
                detail += "; rest assumed zero: the node has not reported"
            return f"{', '.join(self._candidates)} ({count} candidate{'s' if count != 1 else ''}; {detail})"
        if not self._tare:
            return f"{self.path} (tare off)"
        if self.rest_assumed_zero:
            return f"{self.path} (tare on, rest assumed zero: the node has not reported)"
        return f"{self.path} (tare on, rest offset {_vector(self.rest)})"

    def close(self) -> None:
        """Close every opened node: the source may hold a reader it never selected."""
        for twist in self._twists.values():
            twist.close()


class FakeSource:
    """A deterministic :class:`DeflectionSource` for tests and ``--dry-run``: fields, not a device.

    ``deflection_vector`` and ``gripper_closed`` are settable between ticks (a test changes the stick
    mid-chunk); ``reset`` opens the gripper latch at each episode and is a no-op otherwise. ``reads``
    counts the deflection reads, which is how a test checks the command cadence.
    """

    def __init__(self, *, deflection: NDArray | None = None, gripper: bool = False) -> None:
        self.deflection_vector = np.zeros(TWIST_DIMS) if deflection is None else np.asarray(deflection)
        if self.deflection_vector.shape != (TWIST_DIMS,):
            raise ValueError(
                f"deflection must be ({TWIST_DIMS},) in [-1, 1], got shape {self.deflection_vector.shape}"
            )
        self.gripper_closed = bool(gripper)
        self.reads = 0

    def deflection(self) -> NDArray:
        self.reads += 1
        return np.asarray(self.deflection_vector, dtype=np.float64).copy()

    def gripper(self) -> bool:
        return self.gripper_closed

    def reset(self) -> None:
        self.gripper_closed = False

    def describe(self) -> str:
        """The run header's line for a dry run: there is no device to name."""
        return "fake (--dry-run: no device, no tare)"

    def close(self) -> None:
        """Nothing to release: a fake source is a field."""
