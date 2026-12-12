import pytest
import torch

from lerobot.policies.steering import (
    TOKEN_GEOMETRIES,
    AdapterModules,
    LearnedTaskModule,
)


def _xvt(b=3, h=16):
    return torch.randn(b, h, 2), torch.randn(b, h, 2), torch.rand(b)


def _scene(b=3):
    return {
        "pos": torch.rand(b, 2),
        "scene": {
            "vlm_image": torch.randn(b, 16, 32, dtype=torch.float16),
            "cnn": torch.randint(0, 256, (b, 3, 64, 64), dtype=torch.uint8),
        },
    }


def _module(src, geometry="absolute"):
    return LearnedTaskModule(
        horizon=16,
        token_source=src,
        token_geometry=geometry,
        scene_dim=32 if src.startswith("vlm") else None,
        scene_tokens=16 if src.startswith("vlm") else None,
        image_size=64 if src == "cnn" else None,
    )


@pytest.mark.parametrize("src", ["vlm_image", "vlm_prefix", "cnn"])
def test_image_sources_start_at_identity_round_trip_and_read_their_scene(src, tmp_path):
    torch.manual_seed(0)
    m = _module(src).eval()
    x, v, t = _xvt()
    obs = _scene()
    if src == "vlm_prefix":
        obs["scene"] = {"vlm_prefix": obs["scene"]["vlm_image"]}
    eye = torch.eye(2).expand(3, 16, 2, 2)
    a, b = m(x, t, v, obs)
    assert torch.equal(a, eye) and torch.equal(b, torch.zeros(3, 16, 2))
    assert torch.equal(m(x, t, v, None)[0], eye)  # the LIBERO call still runs
    keys = {"horizon", "d", "tdim", "heads", "layers", "scale", "n_dims"}
    assert set(LearnedTaskModule(horizon=16).config) == keys  # the discs' config as it was
    assert set(m.config) == keys | {"token_source", "scene_dim", "scene_tokens", "image_size"}  # no new keys
    assert m.config["token_source"] == src and m.config["scene_tokens"] == 16
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1 * torch.randn_like(p))
    m.requires_grad_(False)
    loaded, kind, _ = AdapterModules.load_module(
        AdapterModules.save_module(m, tmp_path / "t.pt", kind="task")
    )
    assert kind == "task" and loaded.token_source == src
    a0, b0 = m(x, t, v, obs)
    a1, b1 = loaded(x, t, v, obs)
    assert torch.equal(a0, a1) and torch.equal(b0, b1) and not torch.equal(a0, eye)
    other = {
        **obs,
        "scene": {k: torch.flip(s, [0]) for k, s in obs["scene"].items()},
    }  # another layout's scene
    assert not torch.equal(m(x, t, v, other)[0], a0)
    if src == "vlm_image":  # fp16 tokens give what fp32 ones do, to a tolerance
        a32, b32 = m(x, t, v, {**obs, "scene": {src: obs["scene"][src].float()}})
        torch.testing.assert_close(a0, a32, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(b0, b32, atol=1e-3, rtol=1e-3)
        assert a0.dtype == torch.float32


def _centres(g):  # token k = (row, col) = divmod(k, g); x right (col), y down (row)
    rows, cols = torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij")
    return torch.stack([(cols.flatten() + 0.5) / g, (rows.flatten() + 0.5) / g], -1)


@pytest.mark.parametrize("src", ["vlm_image", "cnn"])
def test_relative_tokens_are_the_projection_plus_the_cursor_relative_geometry(src, tmp_path):
    assert TOKEN_GEOMETRIES == ("absolute", "relative")
    m, ab, obs = _module(src, "relative"), _module(src), _scene()
    assert m.config["token_geometry"] == "relative" and "token_geometry" not in ab.config
    assert "scene_pos" not in m.state_dict() and "scene_pos" in ab.state_dict()
    assert LearnedTaskModule(**ab.config).token_geometry == "absolute"  # a round-1 config
    back, kind, _ = AdapterModules.load_module(AdapterModules.save_module(m, tmp_path / "rel.pt", "task"))
    x, v, t = _xvt()
    assert kind == "task" and back.token_geometry == "relative"
    assert all(torch.allclose(a, b) for a, b in zip(m(x, t, v, obs), back(x, t, v, obs), strict=True))
    rel = (_centres(4)[None] - obs["pos"][:, None]) / m.scale
    feats = torch.cat(
        [rel, torch.full_like(rel[..., :1], (0.5 / 4) / m.scale), rel.norm(dim=-1, keepdim=True)], -1
    )
    x = obs["scene"][src]
    content = (
        m.scene_in(x.float()) if src == "vlm_image" else m.cnn(x.float() / 255).flatten(2).transpose(1, 2)
    )
    tokens, pad = m.tokens(obs, 3)
    assert pad is None and tokens.shape == (3, 17, 128)
    assert torch.allclose(tokens[:, 1:], content + m.token_in(feats), atol=1e-6)
    assert torch.equal(m.token_centres, _centres(4)) and m.token_half == 0.5 / 4
    if src == "cnn":  # the CNN's zero-padded borders keep its content from being the same per token
        return
    # every token the same content: a cursor one column right, or one row down, sees the same offsets shifted by one
    # token (the centres buffer is shared, so this pins the row/col convention for both sources)
    obs["scene"][src] = x[:, :1].expand_as(x).clone()
    p = torch.tensor([[0.3, 0.4]]).expand(3, -1)
    tp, tx, ty = (
        m.tokens({**obs, "pos": p + d}, 3)[0][:, 1:].view(3, 4, 4, -1)  # [b, row, col, d]
        for d in (torch.zeros(2), torch.tensor([0.25, 0.0]), torch.tensor([0.0, 0.25]))
    )
    assert torch.allclose(tx[:, :, 1:], tp[:, :, :-1], atol=1e-5) and torch.allclose(
        ty[:, 1:, :], tp[:, :-1, :], atol=1e-5
    )


def _views(rank=None, **kw):
    return LearnedTaskModule(
        horizon=16,
        token_source="vlm_views",
        scene_dim=32,
        scene_tokens=8,
        wrist_span=0.5,
        scene_rank=rank,
        **kw,
    )


def _reduction(dim=32, rank=4):
    return torch.randn(dim), torch.linalg.qr(torch.randn(dim, rank))[0]


def test_the_modules_refuse_what_they_cannot_read():
    x, v, t = _xvt()
    m = _module("vlm_image")
    for scene in (
        {},
        {"cnn": torch.zeros(3, 3, 64, 64, dtype=torch.uint8)},
    ):  # an image module needs its scene
        with pytest.raises(ValueError, match="vlm_image"):
            m(x, t, v, {"pos": torch.rand(3, 2), **({"scene": scene} if scene else {})})
    obs = _scene()
    del obs["pos"]
    with pytest.raises(ValueError, match="pos"):
        _module("vlm_image", "relative").tokens(obs, 3)
    red = _views(rank=4)
    red.set_reduction(*_reduction())
    with pytest.raises(ValueError, match="width"):
        red.tokens({"pos": torch.rand(3, 2), "scene": {"vlm_views": torch.randn(3, 8, 5)}}, 3)
    with pytest.raises(ValueError):
        red.set_reduction(*_reduction(rank=3))
    for build, match in (
        (lambda: LearnedTaskModule(horizon=16, token_source="vlm_image"), "scene_dim"),  # no scene_dim
        (
            lambda: LearnedTaskModule(horizon=16, token_source="cnn", image_size=50),
            None,
        ),  # not a multiple of 16
        (lambda: LearnedTaskModule(horizon=16, token_source="nope"), None),
        (lambda: _module("discs", "relative"), "relative"),  # tokens without a screen position
        (
            lambda: LearnedTaskModule(
                token_source="vlm_image", token_geometry="relative", scene_dim=32, scene_tokens=15
            ),
            "square",
        ),
        (lambda: _module("vlm_image", "polar"), "token_geometry"),
        (lambda: _views(token_geometry="relative"), "relative"),
        (
            lambda: LearnedTaskModule(horizon=16, token_source="vlm_views", scene_dim=32, scene_tokens=8),
            "wrist_span",
        ),
        (lambda: LearnedTaskModule(horizon=16, token_source="discs", scene_rank=4), "scene_rank"),
        (
            lambda: LearnedTaskModule(horizon=16, token_source="cnn", image_size=64, scene_rank=4),
            "scene_rank",
        ),
        (lambda: LearnedTaskModule.spec("vlm_image", 224, wrist_span=0.5), None),
    ):
        with pytest.raises(ValueError, match=match):
            build()
    for bad in (
        {},
        {"wrist_span": 0.0},
        {"wrist_span": 0.5, "scene_rank": 2048},
        {"wrist_span": 0.5, "scene_rank": 0},
    ):
        with pytest.raises(ValueError):
            LearnedTaskModule.spec("vlm_views", 224, **bad)
