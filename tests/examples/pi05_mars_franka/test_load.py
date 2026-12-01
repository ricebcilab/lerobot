"""``load_bundle``'s phase report: the line's format, its split, and the one line a load prints.

The formatter and the split of a policy's load are pure and need no torch. The printing test patches
the three loading seams the way ``test_policy.py``'s ``_fake_loading`` does, so no checkpoint or
tokenizer is needed. ``test_policy.py`` owns what the loader composes; this file owns what it measures.
"""

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from policy import LOAD_PHASES, _model_and_weights, format_load_line, load_bundle

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = REPO_ROOT / "examples" / "pi05" / "mars" / "franka"
"""The worktree's own source tree and example directory: the subprocess must not see the main checkout."""

LOAD_LINE = re.compile(
    r"^load_bundle: \d+\.\d s \(config \d+\.\d, model \d+\.\d, weights \d+\.\d, "
    r"processors \d+\.\d, stats \d+\.\d\)$"
)
"""The line's shape: the numbers are wall clock, so only the shape can be pinned to a literal."""


def test_a_checkpoint_config_parses_in_a_fresh_interpreter(tmp_path):
    """``_policy_config`` registers the checkpoint's ``type`` before draccus decodes it.

    The session's first policy command never imports the steering package, so this subprocess
    deliberately imports nothing but ``policy``: before the fix, ``PreTrainedConfig.from_pretrained``
    raises ``DecodingError`` because ``pi05`` is not a registered choice yet.
    """
    checkpoint = tmp_path / "pi05ck"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"type": "pi05"}\n', encoding="utf-8")
    script = (
        "import policy\n"
        "from types import SimpleNamespace\n"
        "cfg = SimpleNamespace(policy=SimpleNamespace(\n"
        f"    path={str(checkpoint)!r}, device='cpu', dtype='bfloat16', n_action_steps=8))\n"
        "print(policy._policy_config(cfg, 'cpu').type)\n"
    )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(REPO_ROOT / "src"), str(EXAMPLE_DIR)]),
    )

    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "pi05"


def test_load_bundle_says_what_it_loads_before_the_phase_line(monkeypatch, capsys):
    """The one line an operator sees while the ~57 s load runs, then the phase timings after it."""
    cfg = _patch_loading(monkeypatch, _FakePolicy({"build": 1.0, "read": 2.0, "copy": 3.0}))

    load_bundle(cfg, device="cpu")

    lines = capsys.readouterr().out.splitlines()
    loading = next(index for index, line in enumerate(lines) if line.startswith("load_bundle: loading "))
    phases = next(index for index, line in enumerate(lines) if LOAD_LINE.match(line))
    assert loading < phases
    assert lines[loading] == ("load_bundle: loading lerobot/pi05_droid on cpu (the phase times follow)")


class _FakePolicy:
    """The loaded policy's two surfaces ``load_bundle`` touches: ``eval`` and its reported timings."""

    def __init__(self, timings):
        self.load_timings = timings
        self.evaluations = 0

    def eval(self):
        self.evaluations += 1
        return self


def test_the_line_is_the_total_and_the_five_phases():
    line = format_load_line(
        56.1,
        {"config": 0.1, "model": 12.4, "weights": 40.2, "processors": 2.9, "stats": 0.0},
    )
    assert line == ("load_bundle: 56.1 s (config 0.1, model 12.4, weights 40.2, processors 2.9, stats 0.0)")


def test_the_phases_print_in_the_reading_order_whatever_the_dicts_order():
    phases = {"stats": 0.4, "processors": 0.3, "weights": 0.2, "model": 0.1, "config": 0.0}
    assert format_load_line(1.0, phases) == (
        "load_bundle: 1.0 s (config 0.0, model 0.1, weights 0.2, processors 0.3, stats 0.4)"
    )
    assert list(LOAD_PHASES) == ["config", "model", "weights", "processors", "stats"]


def test_the_model_phase_is_the_build_and_the_weights_are_the_read_and_the_copy():
    policy = _FakePolicy({"build": 12.1, "read": 37.4, "copy": 5.2})
    assert _model_and_weights(policy, policy_seconds=54.7) == (12.1, 42.6)


def test_a_policy_that_reports_no_timings_puts_its_whole_load_on_the_model():
    assert _model_and_weights(_FakePolicy(None), policy_seconds=3.5) == (3.5, 0.0)


def _patch_loading(monkeypatch, policy):
    """Patch the seams ``load_bundle`` composes, as ``test_policy.py``'s ``_fake_loading`` does."""
    import lerobot.configs.policies as configs_policies
    import lerobot.policies as policies
    import lerobot.policies.factory as policy_factory

    checkpoint = SimpleNamespace(type="pi05")

    class _PolicyClass:
        @classmethod
        def from_pretrained(cls, path, config=None):
            return policy

    def identity(value):
        return value

    monkeypatch.setattr(
        configs_policies.PreTrainedConfig,
        "from_pretrained",
        classmethod(lambda cls, path: checkpoint),
    )
    monkeypatch.setattr(policy_factory, "get_policy_class", lambda kind: _PolicyClass)
    monkeypatch.setattr(policies, "make_pre_post_processors", lambda **kwargs: (identity, identity))
    return SimpleNamespace(
        policy=SimpleNamespace(
            path="lerobot/pi05_droid",
            device="cpu",
            dtype="bfloat16",
            n_action_steps=8,
            stats=None,
        ),
        command=SimpleNamespace(deadband=0.02),
    )


def test_load_bundle_prints_exactly_one_phase_line(monkeypatch, capsys):
    policy = _FakePolicy({"build": 1.0, "read": 2.0, "copy": 3.0})
    cfg = _patch_loading(monkeypatch, policy)

    bundle = load_bundle(cfg, device="cpu")

    lines = [line for line in capsys.readouterr().out.splitlines() if LOAD_LINE.match(line)]
    assert len(lines) == 1
    assert LOAD_LINE.match(lines[0]), lines[0]
    # the split is the loader's own report: construction, then the file read plus the state dict copy
    assert "model 1.0" in lines[0] and "weights 5.0" in lines[0]
    assert bundle.policy is policy
    assert policy.evaluations == 1
