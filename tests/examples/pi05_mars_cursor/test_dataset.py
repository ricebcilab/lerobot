"""The scene dataset (cursor_sa/dataset.py, `SceneDataset`): a layout's tokens encoded once and shared by every draw that
holds the layout, gathered bit for bit, and an append that crashes leaving the index consistent."""

import json

import numpy as np
import pytest
import torch
from _view_stub import TokenStub
from cursor_sa.dataset import SceneDataset, encoder_digest, layout_digests

from lerobot.envs.cursor import Layouts, TaskConfig, obstacle_spec, sample_layouts
from lerobot.policies.cursor_flow.processor_cursor_flow import render_scene_array

SIZE = 32
IMAGE = "{kind: disc, radius: 0.08, along: 0.5}"


def _layouts(seed, n=5):
    task = TaskConfig(obstacle=obstacle_spec({"kind": "disc", "radius": 0.08, "along": 0.5}))
    return sample_layouts(np.random.default_rng(seed), n, (4, 4), task)


def _store(tmp_path, digest=None):
    return SceneDataset(tmp_path / "store", "vlm_image", SIZE, digest or encoder_digest("lerobot/pi05_base"))


def test_gather_returns_the_stored_tokens_bit_for_bit_and_fills_a_pinned_buffer(tmp_path):
    a, stub = _layouts(0), TokenStub()
    store = _store(tmp_path)
    rows = store.rows_for(a, stub)
    tokens = torch.from_numpy(render_scene_array(a, "vlm_image", SIZE, TokenStub()))
    pick = rows[[4, 0, 0, 2]]
    got = store.gather(pick)
    assert (
        got.dtype == torch.float16 and got.shape == (4, 256, 2048) and torch.equal(got, tokens[[4, 0, 0, 2]])
    )
    buffer = torch.empty(6, 256, 2048, dtype=torch.float16, pin_memory=torch.cuda.is_available())
    into = store.gather(pick, buffer)
    assert into.data_ptr() == buffer.data_ptr() and torch.equal(into, tokens[[4, 0, 0, 2]])
    assert into.is_pinned() == torch.cuda.is_available()
    with pytest.raises(IndexError):
        store.gather(np.array([5]))
    sample = SceneDataset.sample_rows(rows[[0, 1, 2, 3, 4, 4]], 3, np.random.default_rng(0))
    assert len(sample) == 3 and set(sample) <= set(rows)
    np.testing.assert_array_equal(
        sample, SceneDataset.sample_rows(rows[[0, 1, 2, 3, 4, 4]], 3, np.random.default_rng(0))
    )
    assert (
        len(SceneDataset.sample_rows(rows, 2000, np.random.default_rng(0))) == 5
    )  # fewer rows than asked: all of them


def test_a_crashed_append_leaves_the_index_consistent(tmp_path, monkeypatch):
    a, b = _layouts(0), _layouts(1, 3)
    store = _store(tmp_path)
    store.rows_for(a, TokenStub())

    def crash(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(SceneDataset, "_write_index", crash)
    with pytest.raises(KeyboardInterrupt):  # the rows are written, the index is not
        store.rows_for(b, TokenStub())
    monkeypatch.undo()
    assert (store.path / "tokens.f16").stat().st_size == 8 * 256 * 2048 * 2
    reopened = _store(tmp_path)
    assert reopened.n_rows == 5 == len(json.loads((reopened.path / "index.json").read_text()))
    np.testing.assert_array_equal(reopened.rows_for(a, None), np.arange(5))
    assert reopened.rows_for(b, TokenStub()).tolist() == [5, 6, 7] and reopened.n_rows == 8
    assert (
        store.path / "tokens.f16"
    ).stat().st_size == 8 * 256 * 2048 * 2  # the orphan rows were overwritten
    want = torch.from_numpy(render_scene_array(Layouts.concat([a, b]), "vlm_image", SIZE, TokenStub()))
    assert torch.equal(reopened.gather(np.arange(8)), want)


def test_the_digests_are_the_recorded_ones():
    """The sweep's scene digests and the store's layout and encoder digests of a fixed layout set, as they were before
    their render spec and array hashing were shared: a changed digest would orphan every cached scene and stored row."""
    import run_sweep

    task = TaskConfig(
        min_reach=0.3, max_reach=0.5, obstacle=obstacle_spec({"kind": "disc", "radius": 0.08, "along": 0.5})
    )
    lay = sample_layouts(np.random.default_rng(0), 4, 4, task)
    scenes = [
        run_sweep.scene_digest(lay, s, n) for s, n in (("vlm_image", 224), ("vlm_prefix", 112), ("cnn", 64))
    ]
    assert scenes == ["bf728395f471", "1e1dd92064da", "358510a11b81"]
    assert run_sweep.scene_digest(lay, "vlm_image", 224, "elsewhere/pi05") == "b72f9b1bc293"
    assert layout_digests(lay, 224) == [
        "dfe9dd111708424e",
        "3257139bb0a78796",
        "455cbf929bd7574e",
        "c61ce13d202a9639",
    ]
    assert layout_digests(lay, 112) == [
        "03dcf5e0de438fce",
        "591e72f1ebe4b27b",
        "4a3a408d3d891fdb",
        "20604ccd63c87822",
    ]
    assert (encoder_digest("lerobot/pi05_base"), encoder_digest("elsewhere/pi05")) == (
        "bd8e8f283ae8",
        "bcc792092d7f",
    )


def test_store_keeps_a_row_per_layout_and_prompt(tmp_path):
    layouts, stub = _layouts(0, 3), TokenStub()
    store = SceneDataset(tmp_path / "store", "vlm_prefix", SIZE, encoder_digest("lerobot/pi05_base"))
    shown = store.rows_for(layouts, stub, prompts=["go to the red target"] * 3)
    hidden = store.rows_for(layouts, stub, prompts=["go to a target"] * 3)
    assert store.n_rows == 6 and not set(shown) & set(hidden) and stub.images == 6
    assert not torch.equal(store.gather(shown), store.gather(hidden))
    store.rows_for(layouts, stub, prompts=["go to a target"] * 3)
    assert store.encoded == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the device path")
def test_a_sampler_holding_its_tokens_on_the_device_samples_the_gathered_ones(tmp_path):
    """A split whose tokens fit on the device is loaded there once (`store_device`): every batch, the goal's prompt rows
    and the hidden ones, is bit for bit the batch the host path gathers and copies."""
    from cursor_sa.demos import DemoSampler

    layouts, stub = _layouts(0, 6), TokenStub()
    store = SceneDataset(tmp_path / "store", "vlm_prefix", SIZE, encoder_digest("lerobot/pi05_base"))
    rows = np.stack(
        [
            store.rows_for(layouts, stub, prompts=["go to the red target"] * 6),
            store.rows_for(layouts, stub, prompts=["go to a target"] * 6),
        ],
        1,
    )
    actions, lengths = np.full((6, 12, 2), 0.01), np.full(6, 12)
    host = DemoSampler(layouts, actions, lengths, 4, 4, "cuda", store=(store, rows, "vlm_prefix"))
    held = DemoSampler(
        layouts, actions, lengths, 4, 4, "cuda", store=(store, rows, "vlm_prefix"), store_device="cuda"
    )
    for seed in range(4):  # more batches than the host path has buffers
        batches = []
        for sampler in (host, held):
            torch.manual_seed(seed)
            obs, _, i, _ = sampler.sample(16, goal_dropout=0.5, indexed=True)
            batches.append((obs["scene"]["vlm_prefix"], sampler.hide(obs, i)["scene"]["vlm_prefix"]))
        assert all(torch.equal(a, b) for a, b in zip(*batches, strict=True))
