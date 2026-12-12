#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""pi0.5's vision tokens for the task module (``SceneEncoder``, loaded lazily): the image positions of the encoded
prefix, batching in view order, and a prompt per picture."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.envs.cursor import SCENE_SIZE, TaskConfig, obstacle_spec, sample_layouts
from lerobot.policies.cursor_flow.processor_cursor_flow import render_scene_array
from lerobot.policies.steering import (
    SceneEncoder,
)


class Stub:
    def __init__(self):
        self.calls = []

    def image_tokens(self, images):
        self.calls.append(images.shape)
        return np.zeros((len(images), 256, 2048), np.float16) + images.mean()

    def prefix_tokens(self, images):
        return self.image_tokens(images) + 1


def _layouts(n=4, seed=0, obstacle=None):
    return sample_layouts(
        np.random.default_rng(seed),
        n,
        4,
        TaskConfig(
            min_reach=0.3,
            max_reach=0.5,
            obstacle=obstacle_spec(obstacle or {"kind": "disc", "radius": 0.08, "along": 0.5}),
        ),
    )


def test_prefix_tokens_are_the_image_positions_of_pi05s_encoded_prefix():
    from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch

    class Model:  # PI05Pytorch's encode_prefix: records its arguments, returns a hidden state varying by position
        def __init__(self):
            self.calls, self.hidden = [], []

        def encode_prefix(self, images, img_masks, tokens, masks):
            self.calls.append((images, img_masks, tokens, masks))
            b, length = len(images[0]), 256 + tokens.shape[1]
            position = torch.arange(length * 2048, dtype=torch.float32).reshape(1, length, 2048) / 4096
            hidden = position + images[0].mean((1, 2, 3))[:, None, None]
            self.hidden.append(hidden)
            return hidden, torch.ones(b, length, dtype=torch.bool), object()

    enc, model = SceneEncoder(device="cpu"), Model()
    enc._policy = SimpleNamespace(model=model, config=SimpleNamespace(image_resolution=(224, 224)))
    tokens, masks = torch.arange(7)[None], torch.tensor([[True] * 5 + [False] * 2])
    enc._prompt_ids = (tokens, masks)
    images = np.arange(5, dtype=np.uint8)[:, None, None, None] * np.ones((1, 3, 224, 224), np.uint8)
    out = enc.prefix_tokens(images, batch=2)
    assert isinstance(out, np.ndarray) and out.dtype == np.float16 and out.shape == (5, 256, 2048)
    expected = torch.cat([hidden[:, :256].to(torch.float16) for hidden in model.hidden]).numpy()
    assert np.array_equal(out, expected)
    assert [len(pictures[0]) for pictures, *_ in model.calls] == [2, 2, 1]  # once per batch
    for (pictures, img_masks, call_tokens, call_masks), i in zip(model.calls, (0, 2, 4), strict=True):
        assert len(pictures) == 1 and torch.equal(pictures[0], enc._pixels(images[i : i + 2], (224, 224)))
        b = len(pictures[0])
        assert len(img_masks) == 1 and torch.equal(img_masks[0], torch.ones(b, dtype=torch.bool))
        assert torch.equal(call_tokens, tokens.expand(b, -1)) and torch.equal(call_masks, masks.expand(b, -1))
    # public, and no private alias left behind
    assert [name for name in dir(PI05Pytorch) if name.endswith("encode_prefix")] == ["encode_prefix"]


class _PatchEncoder:
    """Tokens that depend on the picture: token j's first three dims are patch j's mean colour / 255."""

    def encode(self, images, batch=256):
        x = torch.as_tensor(images).float() / 255
        pooled = torch.nn.functional.adaptive_avg_pool2d(x, 16).flatten(2).transpose(1, 2)
        return torch.nn.functional.pad(pooled, (0, 2045)).to(torch.float16)


def test_the_encoder_batches_and_keeps_the_view_order():
    images = np.zeros((2, 2, 3, 32, 32), np.uint8)
    images[:, 1] = 255
    tokens = SceneEncoder.view_tokens(images, _PatchEncoder())
    assert tokens.shape == (2, 512, 2048) and tokens.dtype == torch.float16
    assert float(tokens[:, :256, :3].max()) == 0.0 and float(tokens[:, 256:, :3].min()) == 1.0

    class Recording(SceneEncoder):  # image_tokens encodes batch by batch and frees each on the CPU
        def __init__(self):
            super().__init__(device="cpu")
            self.sizes = []

        def encode(self, images, batch=256):
            self.sizes.append(len(images))
            return torch.full((len(images), 256, 2048), float(images.mean()), dtype=torch.float16)

    enc = Recording()
    out = enc.image_tokens(
        np.arange(5, dtype=np.uint8)[:, None, None, None] * np.ones((1, 3, 4, 4), np.uint8), batch=2
    )
    assert enc.sizes == [2, 2, 1] and isinstance(out, np.ndarray) and out.dtype == np.float16
    np.testing.assert_array_equal(out[:, 0, 0], np.array([0.5, 0.5, 2.5, 2.5, 4.0], np.float16))


def test_prefix_tokens_take_a_prompt_per_picture(monkeypatch):
    """``prefix_tokens(images, prompts=...)`` runs the language model behind each picture with its own prompt,
    tokenized as the fixed prompt is; ``render_scene_array`` passes the prompts through for the prefix source only."""
    import transformers

    from lerobot.policies.steering.processor_steering import SCENE_PROMPT

    vocab: dict[str, int] = {}

    class Tokenizer:  # words to ids; padded to max_length when asked, else to the longest text
        def __call__(self, texts, **kw):
            texts = [texts] if isinstance(texts, str) else list(texts)
            rows = [[vocab.setdefault(w, len(vocab) + 1) for w in t.split()] for t in texts]
            n = kw["max_length"] if kw.get("padding") == "max_length" else max(map(len, rows))
            ids = torch.tensor([(r + [0] * n)[:n] for r in rows])
            return {"input_ids": ids, "attention_mask": (ids > 0).long()}

    seen = []

    def encode_prefix(images, img_masks, tokens, masks):
        seen.append(tokens.clone())
        hidden = torch.zeros(len(tokens), 256 + tokens.shape[1], 2048)
        hidden[:, :256, 0] = (
            (tokens * masks).sum(1, keepdim=True).float()
        )  # the prompt, at every image position
        hidden[:, :256, 1] = images[0].mean((1, 2, 3))[:, None]  # and the picture
        return hidden, None, None

    stub = SimpleNamespace(
        config=SimpleNamespace(image_resolution=(224, 224), tokenizer_max_length=12),
        model=SimpleNamespace(encode_prefix=encode_prefix),
    )
    monkeypatch.setattr(SceneEncoder, "_load", lambda self: stub)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda name: Tokenizer())
    enc = SceneEncoder(device="cpu")
    images = np.full((2, 3, 224, 224), 255, np.uint8)
    images[1] = 0
    per = enc.prefix_tokens(images, prompts=["go left", "go right now"])
    assert per.shape == (2, 256, 2048) and per.dtype == np.float16 and per[0, 0, 0] != per[1, 0, 0]
    assert seen[-1].shape[1] == 12  # padded to pi0.5's prompt length, as the fixed prompt is
    assert np.array_equal(enc.prefix_tokens(images), enc.prefix_tokens(images, prompts=[SCENE_PROMPT] * 2))
    with pytest.raises(ValueError, match="one per picture"):
        enc.prefix_tokens(images, prompts=["one"])
    arr = render_scene_array(_layouts(2), "vlm_prefix", SCENE_SIZE, enc, prompts=["a", "b"])
    assert arr.shape == (2, 256, 2048) and arr[0, 0, 0] != arr[1, 0, 0]
    with pytest.raises(ValueError, match="vlm_prefix"):
        render_scene_array(_layouts(2), "vlm_image", SCENE_SIZE, enc, prompts=["a", "b"])
