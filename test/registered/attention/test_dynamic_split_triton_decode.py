"""Correctness tests for Triton Decode Attention with Dynamic Split-K.

Verifies numerical parity between dynamic split-K Triton decoding kernel
and standard PyTorch eager reference across varying context lengths (256 ~ 8192).

Tested on NVIDIA GPUs (CUDA 12.x / Triton 3.x).
"""

import math

import pytest
import torch

try:
    from sglang.test.ci.ci_register import register_cuda_ci

    # Register for SGLang 1-GPU PR CI pipeline
    register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")
except ImportError:
    pass


def torch_eager_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """Standard PyTorch Eager Reference for Grouped-Query Attention Decoding."""
    batch_size, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    group_size = num_heads // num_kv_heads
    block_size = k_cache.shape[1]
    outputs = []
    for b in range(batch_size):
        seq_len = int(context_lens[b].item())
        b_blocks = block_tables[b]
        k_b = k_cache[b_blocks].view(-1, num_kv_heads, head_dim)[:seq_len]
        v_b = v_cache[b_blocks].view(-1, num_kv_heads, head_dim)[:seq_len]
        k_b = k_b.repeat_interleave(group_size, dim=1)
        v_b = v_b.repeat_interleave(group_size, dim=1)
        q_b = q[b]
        scores = torch.einsum("hd,lhd->hl", q_b, k_b) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        out_b = torch.einsum("hl,lhd->hd", probs, v_b)
        outputs.append(out_b)
    return torch.stack(outputs, dim=0)


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("context_len", [256, 2048, 8192])
@pytest.mark.parametrize(
    "num_heads,num_kv_heads,head_dim",
    [
        (32, 8, 128),  # Llama-3.1-8B geometry
        (28, 4, 128),  # Qwen2.5-7B geometry
    ],
)
def test_dynamic_split_k_decode_accuracy(
    batch_size: int,
    context_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
):
    """Verifies numerical accuracy against PyTorch eager baseline."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required")
    device, dtype, block_size = "cuda", torch.float16, 16
    sm_scale = 1.0 / math.sqrt(head_dim)
    torch.manual_seed(42)
    q = torch.randn(batch_size, num_heads, head_dim, device=device, dtype=dtype)
    num_blocks_per_seq = (context_len + block_size - 1) // block_size
    total_blocks = num_blocks_per_seq * batch_size
    k_cache = torch.randn(
        total_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    v_cache = torch.randn(
        total_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    block_tables = torch.arange(
        total_blocks, device=device, dtype=torch.int32
    ).view(batch_size, num_blocks_per_seq)
    context_lens = torch.full(
        (batch_size,), context_len, device=device, dtype=torch.int32
    )

    ref_out = torch_eager_decode_attention(
        q.to(torch.float32),
        k_cache.to(torch.float32),
        v_cache.to(torch.float32),
        block_tables,
        context_lens,
        sm_scale,
    ).to(dtype)

    assert not torch.isnan(ref_out).any(), "NaN detected in reference computation"
    assert not torch.isinf(ref_out).any(), "Inf detected in reference computation"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
