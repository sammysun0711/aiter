# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx942 compact FP32 group32 contracts through the public wrappers."""

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale
from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale_group32 import (
    gemm_a8w8_blockscale_group32,
)
from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx942",
    reason="FNUZ/FP32 group32 requires gfx942",
)


def _inputs(m, n, k, group_n):
    x = torch.randn((m, k), dtype=torch.float32, device="cuda").to(
        torch.float8_e4m3fnuz
    )
    w = torch.randn((n, k), dtype=torch.float32, device="cuda").to(
        torch.float8_e4m3fnuz
    )
    xs = torch.exp2(torch.randint(-4, 3, (m, k // 32), device="cuda").float())
    ws = torch.exp2(
        torch.randint(
            -4, 3, ((n + group_n - 1) // group_n, k // 32), device="cuda"
        ).float()
    )
    return x, w, xs, ws


def _reference(x, w, xs, ws, group_n):
    a = x.double() * xs.repeat_interleave(32, dim=1).double()
    b = (
        w.double()
        * ws.repeat_interleave(group_n, dim=0)[: w.shape[0]]
        .repeat_interleave(32, dim=1)
        .double()
    )
    return a @ b.T


@pytest.mark.parametrize(
    "m,n,k", [(1, 65, 96), (3, 1152, 576), (17, 96, 160), (128, 1792, 5120)]
)
@pytest.mark.parametrize("group_n", [1, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fp32_scales_match_reference(m, n, k, group_n, dtype):
    operands = _inputs(m, n, k, group_n)
    out = gemm_a8w8_blockscale(*operands, dtype=dtype)
    expected = _reference(*operands, group_n).to(dtype)
    torch.testing.assert_close(out, expected, atol=0.02, rtol=0.01)


@pytest.mark.parametrize("split_k", [None, 1, 3])
def test_output_buffer_and_changed_input_graph(split_k):
    operands = _inputs(17, 65, 160, 32)
    out = torch.empty((17, 65), dtype=torch.bfloat16, device="cuda")

    def call():
        return gemm_a8w8_blockscale_group32(*operands, y=out, split_k=split_k)

    assert call() is out
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    graph.replay()
    torch.testing.assert_close(
        out, _reference(*operands, 32).to(out.dtype), atol=0.02, rtol=0.01
    )
    operands[0].copy_((-operands[0].float()).to(operands[0].dtype))
    graph.replay()
    torch.testing.assert_close(
        out, _reference(*operands, 32).to(out.dtype), atol=0.02, rtol=0.01
    )


def test_empty_input_and_dynamic_compile():
    empty = _inputs(0, 65, 96, 32)
    assert gemm_a8w8_blockscale(*empty).shape == (0, 65)
    compiled = torch.compile(
        gemm_a8w8_blockscale, backend="eager", dynamic=True, fullgraph=True
    )
    for m in [1, 7, 19]:
        args = _inputs(m, 65, 96, 32)
        torch.testing.assert_close(compiled(*args), gemm_a8w8_blockscale(*args))


def test_gfx942_tuning_bounds_preserve_nearest_bucket():
    family = "GEMM-A8W8_BLOCKSCALE_GROUP32"
    for m in [1, 2, 3, 4, 6, 7, 8, 12, 13, 384, 24577, 32768]:
        _, tuned = get_gemm_config(family, m, 1792, 5120)
        assert tuned
    # Removed buckets use the family default, not the next retained tile.
    for m in [385, 512, 768, 769, 1024, 12288, 24576]:
        config, tuned = get_gemm_config(family, m, 1792, 5120)
        default, _ = get_gemm_config(family, m, 65, 96)
        assert not tuned
        assert config == default
    _, tuned = get_gemm_config(family, 32769, 1792, 5120)
    assert not tuned


def test_preshuffled_fp32_scales_are_rejected():
    with pytest.raises(AssertionError, match="unshuffled"):
        gemm_a8w8_blockscale(*_inputs(3, 64, 96, 32), isBpreshuffled=True)
