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

import pytest
import torch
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
    load_kwargs = []

    class _PolicyClass:
        @classmethod
        def from_pretrained(cls, path, config=None, **kwargs):
            load_kwargs.append(kwargs)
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
    ctx = SimpleNamespace(
        policy=SimpleNamespace(
            path="lerobot/pi05_droid",
            device="cpu",
            dtype="bfloat16",
            n_action_steps=8,
            stats=None,
        ),
        command=SimpleNamespace(deadband=0.02),
    )
    ctx.load_kwargs = load_kwargs
    return ctx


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


# ---------------------------------------------------------------- the fast load's flag and primitives

PI05_LOAD_LINE = re.compile(r"^pi05 load: \d+\.\d s \(build \d+\.\d, read \d+\.\d, copy \d+\.\d\)$")
"""π0.5's own load line: the fast path prints the same shape with its own phase meanings."""

VISION_KEY = "model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.position_embedding.weight"
LANGUAGE_KEY = "model.paligemma_with_expert.paligemma.model.language_model.layers.0.self_attn.q_proj.weight"
EXPERT_KEY = "model.paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight"
OUTER_KEY = "model.action_in_proj.weight"


def test_load_bundle_passes_the_fast_load_flag_and_says_so(monkeypatch, capsys):
    cfg = _patch_loading(monkeypatch, _FakePolicy({"build": 1.0, "read": 2.0, "copy": 3.0}))
    cfg.policy.fast_load = True

    load_bundle(cfg, device="cpu")

    assert cfg.load_kwargs == [{"fast_load": True}]
    assert capsys.readouterr().out.splitlines()[0] == (
        "load_bundle: loading lerobot/pi05_droid on cpu (fast load; the phase times follow)"
    )


def test_load_bundle_keeps_the_standard_start_line_by_default(monkeypatch, capsys):
    cfg = _patch_loading(monkeypatch, _FakePolicy({"build": 1.0, "read": 2.0, "copy": 3.0}))

    load_bundle(cfg, device="cpu")

    assert cfg.load_kwargs == [{"fast_load": False}]
    assert capsys.readouterr().out.splitlines()[0] == (
        "load_bundle: loading lerobot/pi05_droid on cpu (the phase times follow)"
    )


def test_a_meta_module_is_allocated_and_loaded_by_assignment():
    """The three primitives the fast path relies on, on a tiny module: meta build, to_empty, assign."""

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Linear(4, 4)
            self.norm = torch.nn.LayerNorm(4)
            self.second = torch.nn.Linear(4, 2)

    reference = Tiny()
    state = {name: value.clone() for name, value in reference.state_dict().items()}

    with torch.device("meta"):
        model = Tiny()
    assert all(parameter.is_meta for parameter in model.parameters())

    model.to_empty(device="cpu")
    result = model.load_state_dict(state, strict=True, assign=True)

    assert result.missing_keys == [] and result.unexpected_keys == []
    for name, parameter in model.named_parameters():
        assert not parameter.is_meta
        assert parameter.device == torch.device("cpu")
        assert torch.equal(parameter, state[name])


def _tiny_layer():
    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.q_proj = torch.nn.Linear(4, 4)
    return layer


def _mini_tree():
    """PI05Policy's model tree in miniature: one small parameter per part the dtype mix and self-check name."""
    paligemma = torch.nn.Module()
    paligemma.model = torch.nn.Module()
    vision = torch.nn.Module()
    vision.vision_model = torch.nn.Module()
    vision.vision_model.embeddings = torch.nn.Module()
    vision.vision_model.embeddings.position_embedding = torch.nn.Linear(4, 4)
    paligemma.model.vision_tower = vision
    paligemma.model.language_model = torch.nn.Module()
    paligemma.model.language_model.layers = torch.nn.ModuleList([_tiny_layer()])
    expert = torch.nn.Module()
    expert.paligemma = paligemma
    expert.gemma_expert = torch.nn.Module()
    expert.gemma_expert.model = torch.nn.Module()
    expert.gemma_expert.model.layers = torch.nn.ModuleList([_tiny_layer()])
    tree = torch.nn.Module()
    tree.paligemma_with_expert = expert
    for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
        setattr(tree, name, torch.nn.Linear(4, 4))
    return tree


def _mini_policy_class():
    """A PI05Policy with that tree, so the load's helpers run without three billion parameters."""
    modeling = pytest.importorskip("lerobot.policies.pi05.modeling_pi05")

    class MiniPI05(modeling.PI05Policy):
        def __init__(self, config, **kwargs):
            torch.nn.Module.__init__(self)
            self.config = config
            self.model = _mini_tree()

        def _fix_pytorch_state_dict_keys(self, state_dict, model_config):
            return state_dict

    return modeling, MiniPI05


def _saved_model(mini_class, config, path):
    """A normally built mini policy's checkpoint: what the standard load reads and the fast one samples."""
    from safetensors.torch import save_file

    reference = mini_class(config)
    save_file({name: value.clone() for name, value in reference.state_dict().items()}, str(path))
    return reference


def test_the_assignment_applies_the_precision_mix_and_verifies_it():
    modeling, mini_policy = _mini_policy_class()
    config = SimpleNamespace(dtype="bfloat16")
    reference = mini_policy(config)
    checkpoint = {name: value.clone() for name, value in reference.state_dict().items()}
    with torch.device("meta"):
        model = mini_policy(config)
    model.to_empty(device="cpu")

    modeling._assign_checkpoint(model, checkpoint, torch.device("cpu"))

    parameters = dict(model.named_parameters())
    # the mix's float32 part keeps the checkpoint's tensor exactly, not a bfloat16 round trip
    assert parameters[VISION_KEY].dtype == torch.float32
    assert torch.equal(parameters[VISION_KEY], dict(reference.named_parameters())[VISION_KEY])
    assert parameters[LANGUAGE_KEY].dtype == torch.bfloat16
    assert parameters[EXPERT_KEY].dtype == torch.bfloat16
    assert parameters[OUTER_KEY].dtype == torch.float32
    assert not any(parameter.is_meta for parameter in model.parameters())
    assert checkpoint == {}  # the dict is consumed: its tensors are the parameters

    with pytest.raises(RuntimeError, match="language model"):
        modeling._check_assigned(
            model,
            [("language model", LANGUAGE_KEY, torch.zeros_like(parameters[LANGUAGE_KEY]))],
            torch.device("cpu"),
        )


def test_the_meta_buffer_restore_refuses_a_buffer_it_cannot_rebuild():
    """Fail closed: an unknown non-persistent buffer must send the load down the standard path."""
    modeling = pytest.importorskip("lerobot.policies.pi05.modeling_pi05")

    class Odd(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mystery", torch.zeros(2), persistent=False)

    with pytest.raises(RuntimeError, match="mystery"):
        modeling._restore_meta_buffers(Odd(), torch.device("cpu"))


def test_the_fast_load_helper_builds_reads_assigns_and_reports(monkeypatch, tmp_path, capsys):
    """The whole fast load on CPU: its phases, precision mix, self-check and eval, without a checkpoint."""
    modeling, mini_policy = _mini_policy_class()
    config = SimpleNamespace(device="cpu", dtype="bfloat16")
    reference = _saved_model(mini_policy, config, tmp_path / "model.safetensors")
    weights = str(tmp_path / "model.safetensors")
    monkeypatch.setattr(modeling, "_resolve_weights", lambda path, kwargs: weights)

    policy = mini_policy._from_pretrained_fast("tiny/checkpoint", config, {})

    lines = capsys.readouterr().out.splitlines()
    assert len([line for line in lines if PI05_LOAD_LINE.match(line)]) == 1
    assert policy.training is False  # eval() before it is returned
    assert set(policy.load_timings) == {"build", "read", "copy"}
    assert config.device == "cpu"  # the meta build restores it
    parameters = dict(policy.named_parameters())
    expected = dict(reference.named_parameters())
    assert parameters[VISION_KEY].dtype == torch.float32
    assert torch.equal(parameters[VISION_KEY], expected[VISION_KEY])
    assert torch.equal(parameters[LANGUAGE_KEY], expected[LANGUAGE_KEY].to(torch.bfloat16))
    assert parameters[OUTER_KEY].dtype == torch.float32


def test_a_fast_load_failure_prints_one_line_and_runs_the_standard_load(monkeypatch, tmp_path, capsys):
    modeling, mini_policy = _mini_policy_class()
    config = SimpleNamespace(device="cuda", dtype="bfloat16")
    reference = _saved_model(mini_policy, config, tmp_path / "model.safetensors")
    weights = str(tmp_path / "model.safetensors")

    def boom(cls, *args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(modeling, "_fast_load_reason", lambda config: None)
    monkeypatch.setattr(mini_policy, "_from_pretrained_fast", classmethod(boom))
    monkeypatch.setattr("transformers.utils.cached_file", lambda *args, **kwargs: weights)

    policy = mini_policy.from_pretrained("tiny/checkpoint", config=config, fast_load=True)

    output = capsys.readouterr().out
    assert "pi05 fast load failed (RuntimeError: boom); falling back to the standard load" in output
    assert len([line for line in output.splitlines() if PI05_LOAD_LINE.match(line)]) == 1
    expected = dict(reference.named_parameters())[LANGUAGE_KEY]
    assert torch.equal(dict(policy.named_parameters())[LANGUAGE_KEY], expected)
    assert set(policy.load_timings) == {"build", "read", "copy"}


def test_a_non_cuda_target_skips_the_fast_load_without_trying(monkeypatch, tmp_path, capsys):
    _modeling, mini_policy = _mini_policy_class()
    config = SimpleNamespace(device="cpu", dtype="bfloat16")
    reference = _saved_model(mini_policy, config, tmp_path / "model.safetensors")
    weights = str(tmp_path / "model.safetensors")

    def not_called(cls, *args, **kwargs):
        raise AssertionError("the fast load must not be tried off CUDA")

    monkeypatch.setattr(mini_policy, "_from_pretrained_fast", classmethod(not_called))
    monkeypatch.setattr("transformers.utils.cached_file", lambda *args, **kwargs: weights)

    policy = mini_policy.from_pretrained("tiny/checkpoint", config=config, fast_load=True)

    output = capsys.readouterr().out
    expected_reason = "pi05 fast load skipped (the target device 'cpu' is not an available CUDA device)"
    assert expected_reason in output
    expected = dict(reference.named_parameters())[LANGUAGE_KEY]
    assert torch.equal(dict(policy.named_parameters())[LANGUAGE_KEY], expected)
