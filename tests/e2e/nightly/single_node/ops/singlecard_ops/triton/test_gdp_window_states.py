# SPDX-License-Identifier: Apache-2.0
"""Compare every Mistral 5 Nano verification snapshot with a serial CPU update."""

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.kda.gdp import gdp_window_states


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.NANO_PACKED_GDP_STATE),
    reason="Nano uses the packed verification kernel on A2",
)
@pytest.mark.parametrize("batch,width", [(2, 2), (2, 3), (1, 4), (8, 4)])
def test_gdp_window_states(batch, width):
    # Nano TP4 has six local heads. One token performs three Householder updates.
    n, heads = batch * width, 6
    rng = torch.Generator(device="cpu").manual_seed(411)
    keys = F.normalize(torch.randn(n, heads, 3, 128, generator=rng), dim=-1)
    values = torch.randn(n, heads, 3, 64, generator=rng).bfloat16()
    decay = -torch.rand(n, heads, generator=rng)
    beta = torch.randn(n, heads, 3, generator=rng).sigmoid()
    initial = torch.randn(batch, heads, 64, 128, generator=rng)
    original = initial.to("npu")
    snapshots = gdp_window_states(keys.to("npu"), values.to("npu"), decay.to("npu"), beta.to("npu"), original, width)
    torch.testing.assert_close(original.cpu(), initial, rtol=0, atol=0)

    state = initial
    expected = []
    for token in range(width):
        state = state * decay[token::width].exp()[..., None, None]
        for step in range(3):
            key = keys[token::width, :, step, :]
            prediction = torch.einsum("bhvk,bhk->bhv", state, key)
            delta = (values[token::width, :, step].float() - prediction) * beta[token::width, :, step, None]
            state = state + torch.einsum("bhv,bhk->bhvk", delta, key)
        expected.append(state)
    torch.testing.assert_close(snapshots.cpu(), torch.stack(expected, 1).flatten(0, 1), rtol=1e-4, atol=1e-5)
