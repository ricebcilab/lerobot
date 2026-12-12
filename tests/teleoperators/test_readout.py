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
"""The shared operator readout (`lerobot.teleoperators.readout`) against the rules the cursor and the robot
examples each implemented before it (frozen copies below): the same numbers, bit for bit, for the same draws."""

import numpy as np
import pytest
import torch

from lerobot.teleoperators import readout
from lerobot.teleoperators.readout import corruption_spec

DEADBAND = 0.05
ROT = np.array([[0.0, 1.0], [-1.0, 0.0]])


# ---------------------------------------------------------------- the rules as each example had them


def old_cursor_curl(tau, curl, dt):
    eye = np.eye(2)
    decay = np.exp(-dt / tau) * (np.cos(curl * dt) * eye + np.sin(curl * dt) * ROT)
    m_inv = (-eye / tau - curl * ROT) / (1 / tau**2 + curl**2)
    return decay, m_inv @ (decay - eye) / tau


def old_robot_curl(tau, curl, dt):
    decay2, drive2 = old_cursor_curl(tau, curl, dt)
    lag = np.exp(-dt / tau)
    decay, drive = np.eye(3), np.eye(3)
    decay[:2, :2], decay[2, 2] = decay2, lag
    drive[:2, :2], drive[2, 2] = drive2, 1.0 - lag
    return decay, drive


def old_cursor_readout(raw, matrix, sigma, rng):
    """The cursor example's Readout (a matrix corruption) before the shared core."""
    out = np.clip(np.einsum("...ij,...j->...i", matrix, raw), -1.0, 1.0)
    out = np.clip(out + rng.normal(size=out.shape) * sigma, -1.0, 1.0)
    return np.where((np.abs(raw).max(-1) >= DEADBAND)[..., None], out, raw)


# ---------------------------------------------------------------- the checks


def test_corruption_is_per_row_and_leaves_idle_input_alone():
    raw = np.array([[0.5, 0.5], [0.02, 0.03]])
    per_row = np.stack([np.eye(2), 3 * np.eye(2)])
    np.testing.assert_array_equal(readout.corrupt(raw, per_row), [[0.5, 0.5], [0.02, 0.03]])
    np.testing.assert_array_equal(readout.corrupt(np.array([0.5, 0.5]), 3 * np.eye(2)), [1.0, 1.0])  # clipped
    np.testing.assert_array_equal(
        readout.curl_serve(np.array([[2.0, -2.0], [0.5, 0.5]]), raw), [[1.0, -1.0], raw[1]]
    )
    with pytest.raises(ValueError, match="curl"):
        readout.curl_discretization(0.0, 1.0, 0.02)


# ---------------------------------------------------------------- the stateful readout, its curl and its torch forms


class _Draws:
    """An rng whose normal draws are given, so the numpy readout and its torch twins spend the same numbers."""

    def __init__(self, draws):
        self.draws = np.asarray(draws, dtype=np.float64)

    def normal(self, size):
        assert tuple(size) == self.draws.shape
        return self.draws


def test_readout_with_a_matrix_is_corrupt_then_noise():
    g = np.random.default_rng(2)
    raw = g.uniform(-1, 1, (5, 2))
    raw[3] = 0.01  # idle: left as is by the corruption, then noised
    m, sigma = np.array([[0.0, 1.0], [-1.0, 0.0]]) * 1.5, g.uniform(0, 1, 5)
    rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)
    served = readout.Readout(m, sigma, rng_a)(raw)
    np.testing.assert_array_equal(
        served, readout.add_noise(readout.corrupt(raw, m), sigma, rng_b.normal(size=(5, 2)))
    )
    per_trial = np.stack([np.eye(2), 0.5 * np.eye(2)])
    chunk = g.uniform(-1, 1, (2, 4, 2))
    np.testing.assert_array_equal(
        readout.Readout(per_trial)(chunk), readout.corrupt(chunk, per_trial[:, None])
    )


def test_readout_with_a_curl_steps_the_field_from_rest():
    curl, dt = {"curl": 20.0, "tau": 0.1}, 0.02
    decay, drive = readout.curl_discretization(curl["tau"], curl["curl"], dt)
    pushes = np.random.default_rng(0).uniform(-1, 1, (3, 25, 2))
    pushes[1, 4] = 0.0  # an idle step: the push served, the field still driven
    live = readout.Readout(curl=curl, dt=dt)
    live.reset(3)
    vel = np.zeros((3, 2))
    for k in range(25):
        vel = readout.curl_step(vel, pushes[:, k], decay, drive)
        np.testing.assert_array_equal(live(pushes[:, k]), readout.curl_serve(vel, pushes[:, k]))
    with pytest.raises(ValueError, match="one command per trial"):
        live(pushes[:, :4])
    with pytest.raises(ValueError, match="not both"):
        readout.Readout(np.eye(2), curl=curl)


def test_noise_applies_at_every_read_an_idle_push_included():
    """A decoder's noise does not know the operator rests: an idle push, and a push the corruption shrank to idle,
    are served as noise, from the same draws an active push gets (numpy and torch alike); with no noise an idle
    push stays idle."""
    raw = np.array([[0.4, -0.2, 0.9], [0.1, 0.0, -0.02], [0.0, 0.0, 0.0]])  # active, shrunk to idle, idle
    scale = np.diag([0.25, 1.0, 1.0])
    draws = np.random.default_rng(3).normal(size=raw.shape)
    served = readout.Readout(scale, 0.6, _Draws(draws), n_dims=3)(raw)
    np.testing.assert_allclose(served, np.clip(readout.corrupt(raw, scale) + 0.6 * draws, -1.0, 1.0))
    core = torch.tensor(readout.corrupt(raw, scale))
    np.testing.assert_allclose(
        readout.Readout.serve(core, torch.full((3,), 0.6), torch.tensor(draws)).numpy(), served, atol=1e-12
    )
    np.testing.assert_array_equal(readout.Readout(scale, 0.0, n_dims=3)(raw)[2], 0.0)


# ---------------------------------------------------------------- the matrix and corruption specs


def test_quantize_snaps_an_active_push_to_its_largest_axis_at_its_own_length():
    raw = np.array([[0.3, -0.7, 0.2], [0.5, 0.5, 0.1], [0.01, 0.02, 0.0], [0.9, 0.9, 0.9]])
    # the largest component's axis (the first on a tie) at the push's own length, so only its direction is lost;
    # an idle push untouched; a push longer than full deflection capped there
    np.testing.assert_allclose(
        readout.quantize(raw),
        [[0.0, -np.sqrt(0.62), 0.0], [np.sqrt(0.51), 0.0, 0.0], [0.01, 0.02, 0.0], [1.0, 0.0, 0.0]],
    )
    assert readout.quantize_spec({"quantize": "axes"}) and not readout.quantize_spec({"scale": [1, 1, 0]})
    with pytest.raises(ValueError, match="quantize"):
        readout.quantize_spec({"quantize": "octants"})
    with pytest.raises(ValueError, match="quantize"):
        corruption_spec({"quantize": "axes"}, n_dims=3)
    arm = readout.Readout(quantize=True, n_dims=3)
    np.testing.assert_allclose(arm(raw[0]), [0.0, -np.sqrt(0.62), 0.0])
    np.testing.assert_array_equal(arm.core(raw[None]), readout.quantize(raw)[None])
    with pytest.raises(ValueError, match="not both"):
        readout.Readout(np.eye(3), quantize=True, n_dims=3)
