#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

"""The MARS cursor task's flow-matching policy.

`FlowPolicy` is the cursor example's transformer flow-matching policy, moved here verbatim
(``examples/pi05/mars/cursor/cursor_sa/policy.py`` re-exports it). `CursorFlowPolicy` is a thin
`PreTrainedPolicy` around it, so a trained cursor policy saves as ``config.json`` +
``model.safetensors`` and loads with ``from_pretrained``, and it offers pi0.5's sampler interface,
so the steering policy drives it as it drives pi0.5; the cursor code uses its ``.model``.

FlowPolicy's own description:

Tokens: one for the cursor (position and recent velocity), one per target
(position, offset from the cursor, goal flag), optionally one per obstacle
(center, offset from the cursor, radius; a policy built with obstacle_tokens),
and one per future step of the action chunk. Targets and obstacles carry no
order embedding and padded rows are masked out of attention, so the policy
takes any number of them in any order.
As in pi0, cursor and target tokens do not attend to the action tokens, so the
observation encoding does not depend on the noisy chunk being denoised.

The flow convention is the cursor's (see ``lerobot.policies.steering``): t=0 is
Gaussian noise, t=1 is the action chunk, and sampling Euler-integrates v_theta from 0
to 1. mode="regress" is the baseline: the same network predicts the chunk
directly with an MSE loss, so it averages over the variety in the demos.
"""

import math
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.steering import Flow
from lerobot.policies.utils import batched_trial
from lerobot.utils.constants import OBS_PREFIX

from .configuration_cursor_flow import CursorFlowConfig

PROMPT_GOAL = "go to the {color} target"  # the prompt when the goal is shown: its colour named
PROMPT_FREE = "go to a target"  # the prompt when it is hidden (every arm at test)


def prompt_texts(names):
    """A picture-only policy's prompts: one naming each colour, in `names`' order, then the generic one, last."""
    return [PROMPT_GOAL.format(color=name) for name in names] + [PROMPT_FREE]


def layout_prompts(texts, colors, goal, shown=None):
    """The prompt of each layout among `texts` (`prompt_texts`): the one naming its goal's colour (`colors` [B, N]
    colour indices, `goal` [B] the goal's index) where `shown` [B] is set (None: everywhere), the generic one (last)
    elsewhere."""
    colors, goal = np.asarray(colors), np.asarray(goal)
    named = colors[np.arange(len(goal)), goal]
    shown = np.ones(len(goal), bool) if shown is None else np.asarray(shown, bool)
    return [texts[int(c)] if s else texts[-1] for c, s in zip(named, shown, strict=True)]


def time_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    angles = 1000 * t[:, None] * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], -1)


def mlp(d_in, d):
    return nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))


class Block(nn.Module):
    """Pre-norm transformer block; `allow` is a boolean [B, 1, L, L] attention mask."""

    def __init__(self, d, heads, d_ff):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))

    def forward(self, x, allow):
        B, L, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, L, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        x = x + self.proj(att.transpose(1, 2).reshape(B, L, D))
        return x + self.ff(self.norm2(x))

    def attend(self, x, before, allow):
        """``forward`` for tokens ``x`` that read the keys and values ``before`` (a (k, v) pair of earlier tokens at
        this block, or None) ahead of their own; also gives their own (k, v)."""
        B, L, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, L, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        keys, values = (
            (k, v) if before is None else (torch.cat([before[0], k], 2), torch.cat([before[1], v], 2))
        )
        att = F.scaled_dot_product_attention(q, keys, values, attn_mask=allow)
        x = x + self.proj(att.transpose(1, 2).reshape(B, L, D))
        return x + self.ff(self.norm2(x)), (k, v)


class FlowPolicy(nn.Module):
    """Observations are dicts of tensors:
        pos      [B, 2]     cursor position, screen units in [0, 1]
        hist     [B, h, 2]  last h per-step cursor displacements, oldest first
        targets  [B, N, 2]  target centers
        mask     [B, N]     True for real targets (False rows are padding)
        goal     [B, N]     True for the goal target
        obstacles      [B, K, 3]  disc centers and radii   (read only with obstacle_tokens)
        obstacle_mask  [B, K]     True for real discs
        scene          {scene_source: [B, scene_tokens, scene_dim or scene_rank]}  a picture's tokens (read only with
                       a scene_source: the task module's vision tokens, see below)
    Action chunks are [B, horizon, 2] per-step displacements in screen units.

    With ``scene_source`` (e.g. ``"vlm_image"``) the policy reads the scene as the steering task module does
    (``LearnedTaskModule``): one token per image patch, its features reduced to ``scene_rank`` by a fixed linear map
    (``set_reduction``; full-width tokens are reduced here, reduced ones taken as they are) and placed at its patch's
    centre on the screen, given as the obstacle tokens' geometry (centre, offset from the cursor, half width).
    ``scene_geometry="relative"`` gives each patch the task module's relative token geometry instead
    (``LearnedTaskModule``, ``token_geometry="relative"``): its centre's offset from the cursor, its half width and the
    offset's length, in units of ``scene_scale`` screen units (the module's ``scale``), and no absolute centre.

    ``target_tokens=False`` (with a ``scene_source``) reads no target tokens: the targets are in the picture only. With
    ``prompt_tokens`` = L the policy reads a language prompt, ``prompts`` (P texts, the generic one last) as pi0.5's word
    embeddings (``prompt_embed`` [P, L, prompt_dim] and ``prompt_mask`` [P, L], buffers set by ``set_prompts``), one
    token per word through a linear layer and a learned position: the row naming the goal's colour where the goal is
    shown (``prompt_rows``: the goal flag and ``obs["colors"]`` [B, N], each target's colour index), the generic row
    where it is hidden. ``prompts`` without ``prompt_tokens`` only records them (saved in the config): a policy whose
    scene source carries the prompt itself (``vlm_prefix``, pi0.5's language model run over the picture behind the
    prompt) names the texts its scenes are encoded behind, the generic one last.

    ``goal_readout`` adds one context token, last, whose final state regresses the goal's offset from the cursor in
    units of ``scene_scale`` (``forward(..., readout=True)``); ``loss`` adds that regression on the rows where the goal
    is shown, an auxiliary that asks the context to locate the goal the prompt names. The action tokens read the token
    like any other context token.
    """

    def __init__(
        self,
        horizon=16,
        hist=4,
        d_model=128,
        layers=4,
        heads=4,
        d_ff=512,
        mode="flow",
        action_scale=0.01,
        obstacle_tokens=False,
        scene_source=None,
        scene_dim=2048,
        scene_rank=None,
        scene_tokens=256,
        image_size=224,
        scene_geometry=None,
        scene_scale=0.2,
        target_tokens=True,
        prompt_tokens=0,
        prompt_dim=2048,
        prompts=None,
        goal_readout=False,
    ):
        super().__init__()
        assert mode in ("flow", "regress")
        if not target_tokens and scene_source is None:
            raise ValueError("a policy without target tokens must read the scene (scene_source)")
        if prompt_tokens and (prompts is None or len(prompts) < 2):
            raise ValueError("prompt_tokens needs prompts: one per colour, then the generic prompt, last")
        if scene_geometry not in (None, "relative"):
            raise ValueError(f"scene_geometry must be None or 'relative', got {scene_geometry!r}")
        self.config = dict(
            horizon=horizon, hist=hist, d_model=d_model, layers=layers, heads=heads, d_ff=d_ff, mode=mode
        )
        if obstacle_tokens:  # only then, so a policy without them saves the config it always did
            self.config["obstacle_tokens"] = True
        if scene_source is not None:  # likewise
            grid = round(scene_tokens**0.5)
            if grid * grid != scene_tokens:
                raise ValueError(f"scene tokens are placed on a square patch grid, got {scene_tokens} tokens")
            self.config |= dict(
                scene_source=scene_source,
                scene_dim=scene_dim,
                scene_rank=scene_rank,
                scene_tokens=scene_tokens,
                image_size=image_size,
            )
            if scene_geometry is not None:  # only then, so a policy without it saves the config it always did
                self.config |= dict(scene_geometry=scene_geometry, scene_scale=scene_scale)
        if not target_tokens:  # only then, so a policy with them saves the config it always did
            self.config["target_tokens"] = False
        if prompt_tokens:  # likewise
            self.config |= dict(prompt_tokens=prompt_tokens, prompt_dim=prompt_dim, prompts=list(prompts))
        elif prompts is not None:  # the texts a scene source that carries the prompt was encoded behind
            self.config["prompts"] = list(prompts)
        if goal_readout:  # likewise
            self.config["goal_readout"] = True
        self.horizon, self.hist, self.mode, self.obstacle_tokens = horizon, hist, mode, obstacle_tokens
        self.target_tokens, self.prompt_tokens, self.prompt_dim = target_tokens, prompt_tokens, prompt_dim
        self.prompts = None if prompts is None else list(prompts)
        self.goal_readout = goal_readout
        self.scene_source, self.scene_dim, self.scene_rank = scene_source, scene_dim, scene_rank
        self.scene_tokens, self.image_size = scene_tokens, image_size
        self.scene_geometry, self.scene_scale = scene_geometry, scene_scale
        self.register_buffer("action_scale", torch.tensor(float(action_scale)))
        d = d_model
        self.cursor_in = mlp(2 + 2 * hist, d)
        if target_tokens:
            self.target_in = mlp(5, d)
        self.type_emb = nn.Parameter(0.02 * torch.randn(3, d))  # cursor, target, action
        self.step_emb = nn.Parameter(0.02 * torch.randn(horizon, d))
        self.action_in = nn.Linear(2, d)
        self.time_in = mlp(d, d)
        self.action_time = mlp(2 * d, d)
        self.blocks = nn.ModuleList(Block(d, heads, d_ff) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        if obstacle_tokens:  # their own input layer and type embedding: type_emb keeps its 3 rows
            self.obstacle_in = mlp(5, d)
            self.obstacle_emb = nn.Parameter(0.02 * torch.randn(d))
        # likewise, after everything above, so the other weights do not depend on it
        if scene_source is not None:
            self.scene_in = nn.Linear(scene_rank or scene_dim, d)
            self.scene_geom_in = mlp(4 if scene_geometry == "relative" else 5, d)
            self.scene_emb = nn.Parameter(0.02 * torch.randn(d))
            # patch k = (row, col) = divmod(k, grid): x to the right (col), y down (row), as the task module's
            rows, cols = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
            centres = torch.stack([(cols.flatten() + 0.5) / grid, (rows.flatten() + 0.5) / grid], -1)
            self.register_buffer("scene_centres", centres, persistent=False)
            self.scene_half = 0.5 / grid
            if scene_rank is not None:  # zeros until set_reduction; persistent, so a checkpoint carries them
                self.register_buffer("scene_mean", torch.zeros(scene_dim))
                self.register_buffer("scene_basis", torch.zeros(scene_dim, scene_rank))
        if prompt_tokens:  # after everything above, so the other weights do not depend on it
            self.prompt_in = nn.Linear(prompt_dim, d)
            self.prompt_pos = nn.Parameter(0.02 * torch.randn(prompt_tokens, d))
            self.prompt_emb = nn.Parameter(0.02 * torch.randn(d))
            # zeros until set_prompts; persistent, so a checkpoint carries them
            self.register_buffer(
                "prompt_embed", torch.zeros(len(prompts), prompt_tokens, prompt_dim, dtype=torch.float16)
            )
            self.register_buffer("prompt_mask", torch.zeros(len(prompts), prompt_tokens, dtype=torch.bool))
        if goal_readout:  # likewise
            self.readout_query = nn.Parameter(0.02 * torch.randn(d))
            self.readout_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))

    def set_prompts(self, embed, mask):
        """Set the prompts' word embeddings ``embed`` [P, L, prompt_dim] and their mask ``mask`` [P, L]
        (``SceneEncoder.word_embeddings`` of ``self.prompts``)."""
        if not self.prompt_tokens:
            raise ValueError("set_prompts needs a policy built with prompt_tokens")
        embed, mask = torch.as_tensor(embed), torch.as_tensor(mask, dtype=torch.bool)
        if embed.shape != self.prompt_embed.shape or mask.shape != self.prompt_mask.shape:
            raise ValueError(
                f"prompts of shape {tuple(self.prompt_embed.shape)} and {tuple(self.prompt_mask.shape)} expected, got "
                f"{tuple(embed.shape)} and {tuple(mask.shape)}"
            )
        with torch.no_grad():
            self.prompt_embed.copy_(embed.to(self.prompt_embed.dtype))
            self.prompt_mask.copy_(mask)

    def prompt_rows(self, obs):
        """[B] the prompt each row reads: where a goal flag is set, the row of that target's colour
        (``obs["colors"]``), elsewhere the generic prompt (the last row)."""
        colors = obs.get("colors")
        if colors is None:
            raise ValueError("a policy with prompts needs obs['colors'], each target's colour index")
        goal = obs["goal"]
        shown = goal.any(1)
        color = colors.gather(1, goal.float().argmax(1, keepdim=True)).squeeze(1).long()
        generic = len(self.prompt_embed) - 1
        if bool((shown & ((color < 0) | (color >= generic))).any()):
            raise ValueError(f"a goal flag on a target without one of the {generic} prompted colours")
        return torch.where(shown, color, torch.full_like(color, generic))

    def set_reduction(self, mean, basis):
        """Set the fixed linear token reduction, ``mean`` (scene_dim,) and ``basis`` (scene_dim, scene_rank): the task
        module's (``LearnedTaskModule.set_reduction``), so both read the same features."""
        if self.scene_rank is None:
            raise ValueError("set_reduction needs a policy built with scene_rank")
        with torch.no_grad():
            self.scene_mean.copy_(torch.as_tensor(mean).reshape(self.scene_mean.shape))
            self.scene_basis.copy_(torch.as_tensor(basis).reshape(self.scene_basis.shape))

    def scene_context(self, obs, pos):
        """The scene tokens [B, scene_tokens, d] (``pos`` the cursor in the policy's [-1, 1] units)."""
        x = (obs.get("scene") or {}).get(self.scene_source)
        if x is None:
            raise ValueError(
                f"a policy with scene_source {self.scene_source!r} needs obs['scene'][{self.scene_source!r}]"
            )
        if self.scene_rank is not None and x.shape[-1] == self.scene_dim:
            # LearnedTaskModule.reduce
            x = ((x.float() - self.scene_mean) @ self.scene_basis).to(torch.float16)
        elif x.shape[-1] != (self.scene_rank or self.scene_dim):
            raise ValueError(
                f"scene tokens of width {self.scene_dim} or {self.scene_rank} expected, got {x.shape[-1]}"
            )
        # LearnedTaskModule.tokens, relative geometry, in screen units / scale
        if self.scene_geometry == "relative":
            rel = (self.scene_centres[None] - (pos[:, None] + 1) / 2) / self.scene_scale
            half = torch.full_like(rel[..., :1], self.scene_half / self.scene_scale)
            geom = self.scene_geom_in(torch.cat([rel, half, rel.norm(dim=-1, keepdim=True)], -1))
            return self.scene_in(x.float()) + geom + self.scene_emb
        c = (2 * self.scene_centres - 1)[None].expand(len(pos), -1, -1)
        half = torch.full_like(c[..., :1], 2 * self.scene_half)
        geom = self.scene_geom_in(torch.cat([c, c - pos[:, None], half], -1))
        return self.scene_in(x.float()) + geom + self.scene_emb

    def context_tokens(self, obs):
        """(the cursor in [-1, 1] units [B, 2], the context tokens [B, n, d], their key mask [B, n]): the cursor, the
        targets, then the obstacles or the scene."""
        pos = 2 * obs["pos"] - 1
        cursor = self.cursor_in(torch.cat([pos, (obs["hist"] / self.action_scale).flatten(1)], -1))
        B = len(pos)
        ones = torch.ones(B, 1, dtype=torch.bool, device=pos.device)
        context, keys = [cursor[:, None] + self.type_emb[0]], [ones]
        if self.target_tokens:
            tgt = 2 * obs["targets"] - 1
            feats = torch.cat([tgt, tgt - pos[:, None], obs["goal"][..., None].float()], -1)
            context.append(self.target_in(feats) + self.type_emb[1])
            keys.append(obs["mask"])
        obstacles = obs.get("obstacles") if self.obstacle_tokens else None
        if obstacles is not None and obstacles.shape[1]:  # centers and radii in the targets' units
            c = 2 * obstacles[..., :2] - 1
            context.append(
                self.obstacle_in(torch.cat([c, c - pos[:, None], 2 * obstacles[..., 2:]], -1))
                + self.obstacle_emb
            )
            keys.append(obs["obstacle_mask"])
        if self.scene_source is not None:
            scene = self.scene_context(obs, pos)
            context.append(scene)
            keys.append(torch.ones(B, scene.shape[1], dtype=torch.bool, device=pos.device))
        if self.prompt_tokens:
            rows = self.prompt_rows(obs)
            context.append(
                self.prompt_in(self.prompt_embed[rows].float()) + self.prompt_pos + self.prompt_emb
            )
            keys.append(self.prompt_mask[rows])
        if self.goal_readout:
            context.append(self.readout_query.expand(B, 1, -1))
            keys.append(ones)
        return pos, torch.cat(context, 1), torch.cat(keys, 1)

    def action_tokens(self, x, t, batch, device):
        """The action tokens [batch, horizon, d]: the chunk x_t at flow time t (flow mode), or empty slots (regress)."""
        if self.mode == "flow":
            temb = self.time_in(time_embedding(t, self.step_emb.shape[1]))
            act = self.action_time(
                torch.cat([self.action_in(x), temb[:, None].expand(batch, self.horizon, -1)], -1)
            )
        else:
            act = torch.zeros(batch, self.horizon, self.step_emb.shape[1], device=device)
        return act + self.step_emb + self.type_emb[2]

    def forward(self, obs, x=None, t=None, context=None, readout=False):
        """Flow mode: velocity v_theta(x_t, t | obs) for a normalized chunk x at
        flow time t [B]. Regress mode: the normalized chunk (x and t unused). ``context`` (``self.context(obs)``) runs
        only the action tokens against the context's keys and values: the same velocity. ``readout`` (a policy with
        ``goal_readout``, without ``context``) also gives the readout token's goal offset [B, 2]."""
        if readout and (not self.goal_readout or context is not None):
            raise ValueError("readout needs a policy built with goal_readout, and no cached context")
        if context is not None:
            B, H = len(x), self.horizon
            keys = torch.cat([context["keys"], torch.ones(B, H, dtype=torch.bool, device=x.device)], 1)
            allow = keys[:, None, None, :].expand(B, 1, H, keys.shape[1])
            tokens = self.action_tokens(x, t, B, x.device)
            for block, before in zip(self.blocks, context["kv"], strict=True):
                tokens, _ = block.attend(tokens, before, allow)
            return self.out(tokens)
        pos, context, keys = self.context_tokens(obs)
        B, H = len(pos), self.horizon
        tokens = torch.cat([context, self.action_tokens(x, t, B, pos.device)], 1)

        L = tokens.shape[1]
        n_ctx = L - H
        keys = torch.cat([keys, torch.ones(B, H, dtype=torch.bool, device=pos.device)], 1)
        allow = keys[:, None, None, :].expand(B, 1, L, L).clone()
        allow[:, :, :n_ctx, n_ctx:] = False
        for block in self.blocks:
            tokens = block(tokens, allow)
        out = self.out(tokens[:, n_ctx:])
        return (out, self.readout_out(tokens[:, n_ctx - 1])) if readout else out

    @torch.no_grad()
    def context(self, obs):
        """The context's keys and values at every block, for ``forward(obs, x, t, context=...)``: the context tokens never
        read the action tokens, so the flow steps of one observation (``sample_chunk``, ``CursorFlowPolicy.velocity_field``)
        share them and run only the action tokens. Without gradient: a field's gradients reach x and t, not the weights."""
        pos, tokens, keys = self.context_tokens(obs)
        n = tokens.shape[1]
        allow = keys[:, None, None, :].expand(len(pos), 1, n, n)
        kv = []
        for block in self.blocks:
            tokens, pair = block.attend(tokens, None, allow)
            kv.append(pair)
        return dict(keys=keys, kv=kv)

    def loss(self, obs, chunk, readout_weight=1.0):
        """The flow-matching (or regression) loss of a batch; with ``goal_readout`` and ``readout_weight`` > 0, plus
        that weight times the readout's squared error on the goal's offset, averaged over the rows where the goal is
        shown (none shown: no term)."""
        a = chunk / self.action_scale
        readout = self.goal_readout and readout_weight > 0
        if self.mode == "regress":
            out, target = self(obs, readout=readout), a
        else:
            z = torch.randn_like(a)
            t = torch.rand(len(a), device=a.device)
            x = (1 - t[:, None, None]) * z + t[:, None, None] * a
            out, target = self(obs, x, t, readout=readout), a - z
        if not readout:
            return F.mse_loss(out, target)
        out, offset = out
        shown = obs["goal"].any(1)
        goal = (obs["targets"] * obs["goal"][..., None].float()).sum(1)
        err = ((offset.float() - (goal - obs["pos"]) / self.scene_scale) ** 2).mean(-1)
        return F.mse_loss(out, target) + readout_weight * (err * shown).sum() / shown.sum().clamp(min=1)

    @torch.no_grad()
    def integrate(self, obs, x, t0=0.0, t1=1.0, steps=10):
        """Euler-integrate the flow on normalized chunks x from time t0 to t1.
        0 -> 1 turns noise into a chunk (mu_theta in the steering README);
        1 -> 0 runs it backward, mapping a chunk to its latent noise."""
        return Flow(lambda x_t, t: self(obs, x_t, t), batch_time=True).integrate(
            x, t0, (t1 - t0) / steps, steps
        )

    @torch.no_grad()
    def sample(self, obs, steps=10, z=None):
        """Action chunk [B, horizon, 2] in screen units per step."""
        if self.mode == "regress":
            return self(obs) * self.action_scale
        return self.sample_chunk(obs, steps, noise=z) * self.action_scale

    @torch.no_grad()
    def sample_chunk(
        self,
        obs,
        steps=10,
        noise=None,
        noise_fn=None,
        flow_start_time=None,
        num_forward_steps=None,
        x_t_hook=None,
        velocity_hook=None,
    ):
        """A normalized chunk [B, horizon, 2] through pi0.5's sampler interface (``PI05Pytorch.sample_actions``),
        so the steering wrappers of ``lerobot.policies.steering`` drive this policy as they drive pi0.5, in
        the cursor's flow convention (t = 0 noise): noise drawn (or given), ``noise_fn(velocity, noise)`` may
        replace it, then ``num_forward_steps`` Euler steps (default ``steps``) from ``flow_start_time`` (default 0)
        to the action at t = 1, ``x_t_hook(step, t, x_t)`` before each step and ``velocity_hook(step, t, x_t, v)``
        on its velocity. ``velocity(x, t)`` takes a float or a (B,) time."""
        if noise is None:
            noise = torch.randn(len(obs["pos"]), self.horizon, 2, device=obs["pos"].device)
        context = self.context(obs)  # once for every step of the chunk

        def velocity(x, t):
            if not torch.is_tensor(t):
                t = torch.full((len(x),), float(t), device=x.device)
            return self(obs, x, t, context=context)

        if noise_fn is not None:
            noise = noise_fn(velocity, noise)
        start = 0.0 if flow_start_time is None else float(flow_start_time)
        n = steps if num_forward_steps is None else int(num_forward_steps)
        dt, x = (1.0 - start) / n, noise
        for step in range(n):
            t = start + step * dt
            if x_t_hook is not None:
                x = x_t_hook(step, t, x)
            v = velocity(x, t)
            if velocity_hook is not None:
                v = velocity_hook(step, t, x, v)
            x = x + dt * v
        return x


# ---------------------------------------------------------------- the lerobot policy wrapper


class CursorFlowPolicy(PreTrainedPolicy):
    """A `FlowPolicy` as a lerobot policy: saving, loading and the Hub through `PreTrainedPolicy`, and pi0.5's
    sampler interface, which the steering policy (``lerobot.policies.steering``) drives every base through.

    The batch is `FlowPolicy`'s dict observation (``pos``, ``hist``, ``targets``, ``mask``, ``goal`` and optionally
    ``obstacles`` / ``obstacle_mask``), plain or under ``observation.`` (``observation``), not dataset features.
    Chunks come out normalized, as pi0.5's do: the postprocessor (``processor_cursor_flow``) scales them to screen
    units per step. ``wrapping`` puts an existing `FlowPolicy` behind the interface without copying it.
    """

    config_class = CursorFlowConfig
    name = "cursor_flow"

    def __init__(self, config: CursorFlowConfig, model: FlowPolicy | None = None, **kwargs: Any):
        """``model``: an existing `FlowPolicy` to serve (shared, not copied; ``wrapping`` builds its config) instead
        of a fresh one built from ``config``."""
        super().__init__(config)
        if model is None:
            model = FlowPolicy(
                horizon=config.horizon,
                hist=config.hist,
                d_model=config.d_model,
                layers=config.layers,
                heads=config.heads,
                d_ff=config.d_ff,
                mode=config.mode,
                action_scale=config.action_scale,
                obstacle_tokens=config.obstacle_tokens,
                scene_source=config.scene_source,
                scene_dim=config.scene_dim,
                scene_rank=config.scene_rank,
                scene_tokens=config.scene_tokens,
                image_size=config.image_size,
                scene_geometry=config.scene_geometry,
                scene_scale=config.scene_scale,
                target_tokens=config.target_tokens,
                prompt_tokens=config.prompt_tokens,
                prompt_dim=config.prompt_dim,
                prompts=config.prompts,
                goal_readout=config.goal_readout,
            )
        self.model = model
        self._action_queue: deque = deque()

    @classmethod
    def wrapping(cls, model: FlowPolicy) -> "CursorFlowPolicy":
        """``model`` behind the sampler interface: its config read from its attributes (the architecture, its
        ``action_scale`` buffer, on its device), the module itself shared, not copied."""
        arch = model.config
        config = CursorFlowConfig(
            horizon=model.horizon,
            hist=model.hist,
            d_model=arch["d_model"],
            layers=arch["layers"],
            heads=arch["heads"],
            d_ff=arch["d_ff"],
            mode=model.mode,
            action_scale=float(model.action_scale),
            obstacle_tokens=model.obstacle_tokens,
            scene_source=model.scene_source,
            scene_dim=model.scene_dim,
            scene_rank=model.scene_rank,
            scene_tokens=model.scene_tokens,
            image_size=model.image_size,
            scene_geometry=model.scene_geometry,
            scene_scale=model.scene_scale,
            target_tokens=model.target_tokens,
            prompt_tokens=model.prompt_tokens,
            prompt_dim=model.prompt_dim,
            prompts=model.prompts,
            goal_readout=model.goal_readout,
            device=str(model.action_scale.device),
        )
        return cls(config, model=model)

    @property
    def horizon(self) -> int:
        return self.model.horizon

    @property
    def hist(self) -> int:
        return self.model.hist

    @property
    def action_scale(self) -> Tensor:
        """The model's ``action_scale`` buffer: screen units per normalized action unit."""
        return self.model.action_scale

    def get_optim_params(self) -> Iterator[nn.Parameter]:
        return self.parameters()

    def reset(self) -> None:
        """Clears the action queue."""
        self._action_queue.clear()

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        raise NotImplementedError("trained by examples/pi05/mars/cursor/train/train_policy.py")

    def observation(self, batch: dict) -> dict:
        """`FlowPolicy`'s observation in ``batch``: every key with its ``observation.`` prefix stripped (an
        ``observation.scene`` is read by a policy built with a scene_source), and a single unbatched
        trial (``pos`` of shape (2,)) given a batch of one, every tensor unsqueezed."""
        return batched_trial({k.removeprefix(OBS_PREFIX): v for k, v in batch.items()})

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **hooks: Any) -> Tensor:
        """A normalized action chunk (B, horizon, 2) through pi0.5's sampler interface: ``FlowPolicy.sample_chunk``
        in ``config.num_inference_steps`` Euler steps, the cursor's flow convention (t = 0 noise), ``hooks`` pi0.5's
        (``noise``, ``noise_fn``, ``x_t_hook``, ``velocity_hook``, ``flow_start_time``, ``num_forward_steps``).
        Regress mode: the predicted chunk (it has no flow to hook). The postprocessor scales it to screen units."""
        obs = self.observation(batch)
        if self.config.mode == "regress":
            if any(v is not None for v in hooks.values()):
                raise ValueError(f"a regress policy has no flow to hook, got {sorted(hooks)}")
            return self.model(obs)
        return self.model.sample_chunk(obs, self.config.num_inference_steps, **hooks)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        """One normalized action (B, 2) per call: the first ``config.n_action_steps`` steps of a fresh chunk, served
        one per call; ``reset`` empties the queue."""
        if not self._action_queue:
            chunk = self.predict_action_chunk(batch)
            self._action_queue.extend(chunk[:, : self.config.n_action_steps].transpose(0, 1))
        return self._action_queue.popleft()

    def velocity_field(self, batch: dict[str, Tensor]) -> Callable[[Tensor, Tensor | float], Tensor]:
        """The flow field for the batch's observation, ``velocity(x_t, t)`` on normalized chunks (B, H, 2) at a
        (B,) time or a float one (inversion and the adapter trainers'), in the caller's grad mode for x and t (the
        observation's context is computed once, at the first call, without gradient: ``FlowPolicy.context``)."""
        obs, made = self.observation(batch), {}

        def velocity(x: Tensor, t: Tensor | float) -> Tensor:
            if not torch.is_tensor(t):
                t = torch.full((len(x),), float(t), device=x.device)
            if "context" not in made:
                made["context"] = self.model.context(obs)
            return self.model(obs, x, t, context=made["context"])

        return velocity
