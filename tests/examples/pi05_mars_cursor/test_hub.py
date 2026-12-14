"""hub.py's upload: the repo it creates and the files it sends (huggingface_hub is monkeypatched; nothing here talks
to the Hub)."""

from pathlib import Path

import hub

HUB = Path(hub.__file__)


def fake_hub_folder(local_dir, folder):
    """Write a manifest folder's loader files as snapshot_download would leave them."""
    d = Path(local_dir) / folder
    d.mkdir(parents=True, exist_ok=True)
    for f in hub.POLICY_REQUIRED if folder.startswith("policies/") else hub.ADAPTER_REQUIRED:
        (d / f).write_text("x")


def test_upload_creates_the_repo_and_sends_only_converted_files(tmp_path, monkeypatch, capsys):
    import torch

    root = tmp_path / "checkpoints"
    pol, ada = root / "policies" / "p", root / "adapters" / "a"
    for d, files in (
        (pol, [*hub.POLICY_FILES, "policy.pt.orig", "train.out"]),
        (ada, ["adapter.pt", "adapter.pt.orig", "train_log.json"]),
    ):
        d.mkdir(parents=True)
        for f in files:
            (d / f).write_text("x")
    calls = []

    class FakeApi:
        def create_repo(self, **kwargs):
            calls.append(("create_repo", kwargs))

        def upload_folder(self, **kwargs):
            calls.append(("upload_folder", kwargs))

    monkeypatch.setattr(hub, "CHECKPOINTS", root)
    monkeypatch.setattr(hub, "HfApi", FakeApi)
    monkeypatch.setattr(hub, "read_manifest", lambda: {"study": ["adapters/a"]})
    # the cursor project's adapter format (a config and a state dict, no kind or meta): refused before the Hub
    torch.save({"config": {"hidden": 8}, "state_dict": {}}, ada / "adapter.pt")
    assert hub.main(["upload"]) == 1 and calls == []
    assert "adapters/a: adapter.pt is unconverted" in capsys.readouterr().out
    monkeypatch.setattr(hub, "read_manifest", lambda: {"study": ["policies/p", "adapters/a"]})
    monkeypatch.setattr(hub, "adapter_converted", lambda path: True)
    assert hub.main(["upload"]) == 0
    (_, create), (_, upload) = calls
    assert create == {
        "repo_id": "ricebcilab/mars-cursor",
        "repo_type": "model",
        "private": False,
        "exist_ok": True,
    }
    assert upload["repo_id"] == "ricebcilab/mars-cursor" and Path(upload["folder_path"]) == root
    pipelines = (
        "policy_preprocessor.json",
        "policy_postprocessor.json",
        "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    )  # the policy's processor pipelines go with it: a downloaded base loads with its postprocessor
    assert set(pipelines) <= set(hub.POLICY_REQUIRED)
    assert sorted(upload["allow_patterns"]) == sorted(
        [f"policies/p/{f}" for f in ("config.json", "model.safetensors", *pipelines, "train_log.json")]
        + ["adapters/a/adapter.pt", "adapters/a/train_log.json"]
    )
    calls.clear()
    (pol / pipelines[2]).unlink()  # a folder converted before the pipelines: refused, naming the converter
    assert hub.main(["upload"]) == 1 and calls == []
    assert f"policies/p: missing ['{pipelines[2]}'] (run convert_checkpoints.py)" in capsys.readouterr().out
    (pol / pipelines[2]).write_text("x")
    (pol / "policy.pt").write_text("x")  # a trainer's unconverted policy: refuse before touching the Hub
    assert hub.main(["upload"]) == 1 and calls == []


def test_the_manifest_holds_the_grid_its_seeds_and_the_study_within_it():
    """hub.py manifest: the grid's checkpoints, every seeded one again for seeds 1-4 (its fine-tunes as well as its
    modules), and the study's, which plays the grid's cells, among the grid's."""
    folders = hub.manifest_folders()
    assert set(folders["study"]) < set(folders["grid"]) and "policies/goal_free/base_v2" in folders["study"]
    assert {"policies/goal_free/ft_disc_n300_s3", "adapters/goal_free/user_rot60_n100_s4"} <= set(
        folders["grid_seeds"]
    )
