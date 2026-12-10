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

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.optim import AdamWConfig, LRSchedulerConfig, OptimizerConfig


@PreTrainedConfig.register_subclass("cursor_flow")
@dataclass
class CursorFlowConfig(PreTrainedConfig):
    """Configuration of the cursor task's flow-matching policy (`FlowPolicy`, MARS cursor example).

    The architecture fields mirror `FlowPolicy`'s constructor. The policy reads its own dict observation (cursor
    position, displacement history, targets, optional obstacles) rather than dataset features, so it has no
    input/output features and no delta indices; its processor pipeline (``processor_cursor_flow``) only unnormalizes
    its chunks to screen units. It is trained by the example's own trainer
    (``examples/pi05/mars/cursor/train/train_policy.py``), not by ``lerobot-train``.

    The sampler fields are pi0.5's sampler interface, which the steering policy drives every base through:
    ``chunk_size`` (``horizon``), ``num_inference_steps``, ``n_action_steps`` and ``max_action_dim`` (``PI05Config``'s
    names), and ``noise_time`` (pi0.5's is 1.0, the steering cores' default when a config has none).

    Args:
        horizon: Action chunk length, in control steps (``chunk_size``).
        hist: Number of past cursor displacements in the observation.
        d_model: Transformer width.
        layers: Number of transformer blocks.
        heads: Attention heads per block.
        d_ff: Feed-forward width.
        mode: ``"flow"`` (flow matching) or ``"regress"`` (direct regression baseline).
        action_scale: Screen units per normalized action unit (the RMS demo step): the postprocessor's action std.
            The trained value is also held in the weights as a buffer, which is what the model uses.
        obstacle_tokens: Whether the policy reads obstacles as tokens.
        scene_source: The scene array the policy reads (e.g. ``"vlm_image"``, a picture's vision tokens), or None.
        scene_dim: The width of those tokens.
        scene_rank: The width of their fixed linear reduction (None: none), held in the weights.
        scene_tokens: Their number, one per patch of a square grid.
        image_size: The side of the picture they are made of, in pixels.
        scene_geometry: None (each patch's centre, offset from the cursor and half width) or ``"relative"`` (the
            task module's relative token geometry: offset, half width and distance, in units of ``scene_scale``).
        scene_scale: With ``scene_geometry="relative"``, the screen units those features are measured in.
        target_tokens: Whether the policy reads one token per target (False: the targets are in the picture only;
            needs a ``scene_source``).
        prompt_tokens: The length of the language prompt the policy reads (0: none), pi0.5's word embeddings.
        prompt_dim: Their width.
        prompts: The prompts' texts, one naming each target colour, then the generic one, last: read as tokens with
            prompt_tokens; without, the texts a ``vlm_prefix`` scene source is encoded behind (only recorded).
        goal_readout: Whether the policy has the goal readout token (an auxiliary of its training, `FlowPolicy`).
        num_inference_steps: Euler steps of a chunk's flow (10, as the cursor example samples).
        n_action_steps: The chunk steps ``select_action`` serves before it plans the next chunk.
        noise_time: The flow time of pure noise: 0.0, the cursor's convention (t = 1 is the action).
        max_action_dim: The action dims of a chunk (the cursor's two, no padding).
    """

    horizon: int = 16
    hist: int = 4
    d_model: int = 128
    layers: int = 4
    heads: int = 4
    d_ff: int = 512
    mode: str = "flow"
    action_scale: float = 0.01
    obstacle_tokens: bool = False
    scene_source: str | None = None
    scene_dim: int = 2048
    scene_rank: int | None = None
    scene_tokens: int = 256
    image_size: int = 224
    scene_geometry: str | None = None
    scene_scale: float = 0.2
    target_tokens: bool = True
    prompt_tokens: int = 0
    prompt_dim: int = 2048
    prompts: list[str] | None = None
    goal_readout: bool = False
    num_inference_steps: int = 10
    n_action_steps: int = 8
    noise_time: float = 0.0
    max_action_dim: int = 2

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mode not in ("flow", "regress"):
            raise ValueError(f"mode must be 'flow' or 'regress', got {self.mode!r}")
        if not self.target_tokens and self.scene_source is None:
            raise ValueError("a policy without target tokens must read the scene (scene_source)")
        if self.prompt_tokens and (self.prompts is None or len(self.prompts) < 2):
            raise ValueError("prompt_tokens needs prompts: one per colour, then the generic prompt, last")

    @property
    def chunk_size(self) -> int:
        """The chunk length (``horizon``), under pi0.5's sampler-interface name."""
        return self.horizon

    def get_optimizer_preset(self) -> OptimizerConfig:
        return AdamWConfig()

    def get_scheduler_preset(self) -> LRSchedulerConfig | None:
        return None

    def validate_features(self) -> None:
        pass

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> None:
        return None

    @property
    def reward_delta_indices(self) -> None:
        return None
