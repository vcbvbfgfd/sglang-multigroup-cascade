#!/usr/bin/env python3
"""FA3 multi-group Cascade Decode microbenchmark for Qwen3-30B-A3B.

Requests are interleaved across independent physical-prefix groups. The
Cascade path packs every group into one varlen prefix call, evaluates all
private suffixes in one call, then permutes and merges the attention states.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from sgl_kernel import merge_state_v2
from sgl_kernel.flash_attn import flash_attn_with_kvcache, get_scheduler_metadata


NUM_Q_HEADS = 32
NUM_KV_HEADS = 4
HEAD_DIM = 128
NUM_LAYERS = 48
DTYPE = torch.bfloat16


@dataclass(frozen=True)
class Shape:
    batch_size: int
    group_count: int
    prefix_len: int
    suffix_len: int


@dataclass
class Case:
    shape: Shape
    q: torch.Tensor
    grouped_q: torch.Tensor
    grouped_req_indices: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    full_page_table: torch.Tensor
    prefix_page_table: torch.Tensor
    suffix_page_table: torch.Tensor
    per_req_cu_q: torch.Tensor
    prefix_cu_q: torch.Tensor
    full_cache_lens: torch.Tensor
    prefix_cache_lens: torch.Tensor
    suffix_cache_lens: torch.Tensor
    standard_scheduler_metadata: torch.Tensor
    prefix_scheduler_metadata: torch.Tensor
    suffix_scheduler_metadata: torch.Tensor


def scheduler_metadata(
    *, batch_size: int, max_q: int, max_k: int, cache_lens, cu_q, causal: bool
):
    return get_scheduler_metadata(
        batch_size=batch_size,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        num_heads=NUM_Q_HEADS,
        num_heads_k=NUM_KV_HEADS,
        headdim=HEAD_DIM,
        cache_seqlens=cache_lens,
        qkv_dtype=DTYPE,
        cu_seqlens_q=cu_q,
        page_size=1,
        causal=causal,
        num_splits=0,
    )


def build_standard_scheduler_metadata(case: Case):
    s = case.shape
    return scheduler_metadata(
        batch_size=s.batch_size,
        max_q=1,
        max_k=s.prefix_len + s.suffix_len,
        cache_lens=case.full_cache_lens,
        cu_q=case.per_req_cu_q,
        causal=True,
    )


def build_prefix_scheduler_metadata(case: Case):
    s = case.shape
    return scheduler_metadata(
        batch_size=s.group_count,
        max_q=s.batch_size // s.group_count,
        max_k=s.prefix_len,
        cache_lens=case.prefix_cache_lens,
        cu_q=case.prefix_cu_q,
        causal=False,
    )


def build_suffix_scheduler_metadata(case: Case):
    s = case.shape
    return scheduler_metadata(
        batch_size=s.batch_size,
        max_q=1,
        max_k=s.suffix_len,
        cache_lens=case.suffix_cache_lens,
        cu_q=case.per_req_cu_q,
        causal=True,
    )


def build_case(shape: Shape, *, seed: int) -> Case:
    if shape.batch_size % shape.group_count:
        raise ValueError("batch_size must be divisible by group_count")

    torch.manual_seed(seed)
    device = "cuda"
    bs, groups, prefix_len, suffix_len = (
        shape.batch_size,
        shape.group_count,
        shape.prefix_len,
        shape.suffix_len,
    )
    group_size = bs // groups
    num_pages = groups * prefix_len + bs * suffix_len

    q = torch.randn(bs, NUM_Q_HEADS, HEAD_DIM, device=device, dtype=DTYPE)
    k_cache = torch.randn(
        num_pages, 1, NUM_KV_HEADS, HEAD_DIM, device=device, dtype=DTYPE
    )
    v_cache = torch.randn_like(k_cache)

    prefix_page_table = torch.arange(
        groups * prefix_len, device=device, dtype=torch.int32
    ).view(groups, prefix_len)
    suffix_page_table = torch.arange(
        groups * prefix_len, num_pages, device=device, dtype=torch.int32
    ).view(bs, suffix_len)

    # Interleave request groups: 0,1,...,G-1,0,1,...
    request_group_ids = torch.arange(bs, device=device) % groups
    grouped_req_indices = torch.cat(
        [
            torch.nonzero(request_group_ids == group, as_tuple=False).flatten()
            for group in range(groups)
        ]
    ).to(torch.int64)
    grouped_q = q.index_select(0, grouped_req_indices).contiguous()
    full_page_table = torch.cat(
        [prefix_page_table.index_select(0, request_group_ids), suffix_page_table],
        dim=1,
    ).contiguous()

    per_req_cu_q = torch.arange(bs + 1, device=device, dtype=torch.int32)
    prefix_cu_q = torch.arange(
        0, bs + 1, group_size, device=device, dtype=torch.int32
    )
    full_cache_lens = torch.full(
        (bs,), prefix_len + suffix_len, device=device, dtype=torch.int32
    )
    prefix_cache_lens = torch.full(
        (groups,), prefix_len, device=device, dtype=torch.int32
    )
    suffix_cache_lens = torch.full(
        (bs,), suffix_len, device=device, dtype=torch.int32
    )

    case = Case(
        shape=shape,
        q=q,
        grouped_q=grouped_q,
        grouped_req_indices=grouped_req_indices,
        k_cache=k_cache,
        v_cache=v_cache,
        full_page_table=full_page_table,
        prefix_page_table=prefix_page_table,
        suffix_page_table=suffix_page_table,
        per_req_cu_q=per_req_cu_q,
        prefix_cu_q=prefix_cu_q,
        full_cache_lens=full_cache_lens,
        prefix_cache_lens=prefix_cache_lens,
        suffix_cache_lens=suffix_cache_lens,
        standard_scheduler_metadata=None,
        prefix_scheduler_metadata=None,
        suffix_scheduler_metadata=None,
    )
    case.standard_scheduler_metadata = build_standard_scheduler_metadata(case)
    case.prefix_scheduler_metadata = build_prefix_scheduler_metadata(case)
    case.suffix_scheduler_metadata = build_suffix_scheduler_metadata(case)
    return case


def baseline(case: Case):
    return flash_attn_with_kvcache(
        q=case.q,
        k_cache=case.k_cache,
        v_cache=case.v_cache,
        page_table=case.full_page_table,
        cache_seqlens=case.full_cache_lens,
        cu_seqlens_q=case.per_req_cu_q,
        max_seqlen_q=1,
        softmax_scale=HEAD_DIM**-0.5,
        causal=True,
        scheduler_metadata=case.standard_scheduler_metadata,
        num_splits=0,
        ver=3,
    )


def cascade_prefix(case: Case, grouped_q=None):
    s = case.shape
    return flash_attn_with_kvcache(
        q=case.grouped_q if grouped_q is None else grouped_q,
        k_cache=case.k_cache,
        v_cache=case.v_cache,
        page_table=case.prefix_page_table,
        cache_seqlens=case.prefix_cache_lens,
        cu_seqlens_q=case.prefix_cu_q,
        max_seqlen_q=s.batch_size // s.group_count,
        softmax_scale=HEAD_DIM**-0.5,
        causal=False,
        scheduler_metadata=case.prefix_scheduler_metadata,
        num_splits=0,
        return_softmax_lse=True,
        ver=3,
    )


def cascade_suffix(case: Case):
    return flash_attn_with_kvcache(
        q=case.q,
        k_cache=case.k_cache,
        v_cache=case.v_cache,
        page_table=case.suffix_page_table,
        cache_seqlens=case.suffix_cache_lens,
        cu_seqlens_q=case.per_req_cu_q,
        max_seqlen_q=1,
        softmax_scale=HEAD_DIM**-0.5,
        causal=True,
        scheduler_metadata=case.suffix_scheduler_metadata,
        num_splits=0,
        return_softmax_lse=True,
        ver=3,
    )


def cascade_merge(case: Case, prefix_result, suffix_result):
    prefix_out, prefix_lse, *_ = prefix_result
    suffix_out, suffix_lse, *_ = suffix_result
    indices = case.grouped_req_indices
    grouped_suffix_out = suffix_out.index_select(0, indices)
    grouped_suffix_lse = suffix_lse.index_select(1, indices)
    grouped_out, _ = merge_state_v2(
        prefix_out,
        prefix_lse.T.contiguous(),
        grouped_suffix_out,
        grouped_suffix_lse.T.contiguous(),
    )
    output = suffix_out.clone()
    output.index_copy_(0, indices, grouped_out)
    return output


def cascade(case: Case):
    grouped_q = case.q.index_select(0, case.grouped_req_indices).contiguous()
    return cascade_merge(
        case,
        cascade_prefix(case, grouped_q),
        cascade_suffix(case),
    )


def query_reorder(case: Case):
    return case.q.index_select(0, case.grouped_req_indices).contiguous()


def bench_ms(fn, *, warmup: int, iterations: int, repeats: int):
    samples = []
    for _ in range(repeats):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return statistics.median(samples), statistics.pstdev(samples)


def timed(fn, args):
    return bench_ms(
        fn,
        warmup=args.warmup,
        iterations=args.iterations,
        repeats=args.repeats,
    )


def run_shape(shape: Shape, args):
    case = build_case(
        shape,
        seed=args.seed + shape.group_count * 100_000 + shape.prefix_len,
    )
    reference = baseline(case)
    candidate = cascade(case)
    torch.cuda.synchronize()
    diff = (reference.float() - candidate.float()).abs()

    standard_ms, standard_std = timed(lambda: baseline(case), args)
    reorder_ms, reorder_std = timed(lambda: query_reorder(case), args)
    prefix_ms, prefix_std = timed(lambda: cascade_prefix(case), args)
    suffix_ms, suffix_std = timed(lambda: cascade_suffix(case), args)
    prefix_result = cascade_prefix(case)
    suffix_result = cascade_suffix(case)
    merge_ms, merge_std = timed(
        lambda: cascade_merge(case, prefix_result, suffix_result), args
    )
    cascade_ms, cascade_std = timed(lambda: cascade(case), args)
    standard_metadata_ms, _ = timed(
        lambda: build_standard_scheduler_metadata(case), args
    )
    prefix_metadata_ms, _ = timed(
        lambda: build_prefix_scheduler_metadata(case), args
    )
    suffix_metadata_ms, _ = timed(
        lambda: build_suffix_scheduler_metadata(case), args
    )

    estimated_standard_step_ms = (
        standard_metadata_ms + NUM_LAYERS * standard_ms
    )
    estimated_cascade_step_ms = (
        suffix_metadata_ms + NUM_LAYERS * cascade_ms
    )
    result = {
        **asdict(shape),
        "group_size": shape.batch_size // shape.group_count,
        "correct": torch.allclose(
            reference.float(), candidate.float(), rtol=args.rtol, atol=args.atol
        ),
        "max_abs_error": diff.max().item(),
        "mean_abs_error": diff.mean().item(),
        "standard_ms": standard_ms,
        "standard_std_ms": standard_std,
        "cascade_ms": cascade_ms,
        "cascade_std_ms": cascade_std,
        "prefix_ms": prefix_ms,
        "prefix_std_ms": prefix_std,
        "suffix_ms": suffix_ms,
        "suffix_std_ms": suffix_std,
        "merge_ms": merge_ms,
        "merge_std_ms": merge_std,
        "reorder_ms": reorder_ms,
        "reorder_std_ms": reorder_std,
        "standard_metadata_ms": standard_metadata_ms,
        "prefix_metadata_ms": prefix_metadata_ms,
        "suffix_metadata_ms": suffix_metadata_ms,
        "estimated_48_layer_standard_ms": estimated_standard_step_ms,
        "estimated_48_layer_cascade_cached_prefix_metadata_ms": (
            estimated_cascade_step_ms
        ),
        "speedup": standard_ms / cascade_ms,
        "latency_reduction_percent": 100.0
        * (standard_ms - cascade_ms)
        / standard_ms,
        "estimated_48_layer_latency_reduction_percent": 100.0
        * (estimated_standard_step_ms - estimated_cascade_step_ms)
        / estimated_standard_step_ms,
    }
    print(json.dumps(result, sort_keys=True), flush=True)
    del case, reference, candidate, prefix_result, suffix_result
    torch.cuda.empty_cache()
    return result


def parse_shapes(values):
    if values:
        return [Shape(*(int(x) for x in value.split(","))) for value in values]
    return [
        Shape(64, groups, prefix_len, 128)
        for prefix_len in (4096, 8192, 16384)
        for groups in (1, 2, 4, 8)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shape",
        action="append",
        help="Repeatable BS,GROUPS,PREFIX,SUFFIX tuple.",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    metadata = {
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
        "dtype": "bfloat16",
        "num_q_heads": NUM_Q_HEADS,
        "num_kv_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "num_layers": NUM_LAYERS,
        "page_size": 1,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "repeats": args.repeats,
    }
    print(json.dumps({"metadata": metadata}, sort_keys=True), flush=True)
    results = [run_shape(shape, args) for shape in parse_shapes(args.shape)]
    if not all(result["correct"] for result in results):
        raise AssertionError("multi-group Cascade failed correctness tolerance")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"metadata": metadata, "results": results}, indent=2)
            + "\n"
        )


if __name__ == "__main__":
    main()
