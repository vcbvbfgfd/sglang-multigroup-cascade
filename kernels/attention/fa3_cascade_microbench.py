#!/usr/bin/env python3
"""Microbenchmark cross-request shared-prefix Cascade Decode with FA3.

This benchmark models one decode token per request for Qwen2.5-7B
(28 query heads, 4 KV heads, head_dim=128).  The baseline gives FA3 one
per-request page-table row containing [shared prefix | unique suffix].  The
cascade path evaluates the shared prefix as one varlen sequence, evaluates the
per-request suffixes separately, and merges the two attention states by LSE.

The benchmark intentionally measures only existing kernels.  It does not modify
SGLang or claim end-to-end serving speedup.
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


@dataclass(frozen=True)
class Shape:
    batch_size: int
    prefix_len: int
    suffix_len: int


@dataclass
class Case:
    shape: Shape
    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    full_page_table: torch.Tensor
    shared_page_table: torch.Tensor
    suffix_page_table: torch.Tensor
    per_req_cu_q: torch.Tensor
    shared_cu_q: torch.Tensor
    full_cache_lens: torch.Tensor
    shared_cache_lens: torch.Tensor
    suffix_cache_lens: torch.Tensor
    standard_scheduler_metadata: torch.Tensor
    prefix_scheduler_metadata: torch.Tensor
    suffix_scheduler_metadata: torch.Tensor


def build_case(shape: Shape, *, seed: int) -> Case:
    torch.manual_seed(seed)
    device = "cuda"
    dtype = torch.bfloat16
    page_size = 1
    num_q_heads = 28
    num_kv_heads = 4
    head_dim = 128

    bs, prefix_len, suffix_len = (
        shape.batch_size,
        shape.prefix_len,
        shape.suffix_len,
    )
    num_pages = prefix_len + bs * suffix_len

    q = torch.randn(bs, num_q_heads, head_dim, device=device, dtype=dtype)
    k_cache = torch.randn(
        num_pages,
        page_size,
        num_kv_heads,
        head_dim,
        device=device,
        dtype=dtype,
    )
    v_cache = torch.randn_like(k_cache)

    shared_ids = torch.arange(prefix_len, device=device, dtype=torch.int32)
    suffix_ids = torch.arange(
        prefix_len, num_pages, device=device, dtype=torch.int32
    ).view(bs, suffix_len)
    shared_page_table = shared_ids.unsqueeze(0)
    suffix_page_table = suffix_ids
    full_page_table = torch.cat(
        [shared_ids.unsqueeze(0).expand(bs, -1), suffix_ids], dim=1
    ).contiguous()

    per_req_cu_q = torch.arange(bs + 1, device=device, dtype=torch.int32)
    shared_cu_q = torch.tensor([0, bs], device=device, dtype=torch.int32)
    full_cache_lens = torch.full(
        (bs,), prefix_len + suffix_len, device=device, dtype=torch.int32
    )
    shared_cache_lens = torch.tensor(
        [prefix_len], device=device, dtype=torch.int32
    )
    suffix_cache_lens = torch.full(
        (bs,), suffix_len, device=device, dtype=torch.int32
    )

    case = Case(
        shape=shape,
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        full_page_table=full_page_table,
        shared_page_table=shared_page_table,
        suffix_page_table=suffix_page_table,
        per_req_cu_q=per_req_cu_q,
        shared_cu_q=shared_cu_q,
        full_cache_lens=full_cache_lens,
        shared_cache_lens=shared_cache_lens,
        suffix_cache_lens=suffix_cache_lens,
        standard_scheduler_metadata=None,
        prefix_scheduler_metadata=None,
        suffix_scheduler_metadata=None,
    )
    case.standard_scheduler_metadata = build_standard_scheduler_metadata(case)
    case.prefix_scheduler_metadata = build_prefix_scheduler_metadata(case)
    case.suffix_scheduler_metadata = build_suffix_scheduler_metadata(case)
    return case


def _scheduler_metadata(
    *, batch_size: int, max_q: int, max_k: int, cache_lens, cu_q, causal: bool
):
    return get_scheduler_metadata(
        batch_size=batch_size,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        num_heads=28,
        num_heads_k=4,
        headdim=128,
        cache_seqlens=cache_lens,
        qkv_dtype=torch.bfloat16,
        cu_seqlens_q=cu_q,
        page_size=1,
        causal=causal,
        num_splits=0,
    )


def build_standard_scheduler_metadata(case: Case):
    s = case.shape
    return _scheduler_metadata(
        batch_size=s.batch_size,
        max_q=1,
        max_k=s.prefix_len + s.suffix_len,
        cache_lens=case.full_cache_lens,
        cu_q=case.per_req_cu_q,
        causal=True,
    )


def build_prefix_scheduler_metadata(case: Case):
    s = case.shape
    return _scheduler_metadata(
        batch_size=1,
        max_q=s.batch_size,
        max_k=s.prefix_len,
        cache_lens=case.shared_cache_lens,
        cu_q=case.shared_cu_q,
        causal=False,
    )


def build_suffix_scheduler_metadata(case: Case):
    s = case.shape
    return _scheduler_metadata(
        batch_size=s.batch_size,
        max_q=1,
        max_k=s.suffix_len,
        cache_lens=case.suffix_cache_lens,
        cu_q=case.per_req_cu_q,
        causal=True,
    )


def baseline(case: Case) -> torch.Tensor:
    s = case.shape
    return flash_attn_with_kvcache(
        q=case.q,
        k_cache=case.k_cache,
        v_cache=case.v_cache,
        page_table=case.full_page_table,
        cache_seqlens=case.full_cache_lens,
        cu_seqlens_q=case.per_req_cu_q,
        max_seqlen_q=1,
        softmax_scale=128**-0.5,
        causal=True,
        scheduler_metadata=case.standard_scheduler_metadata,
        num_splits=0,
        ver=3,
    )


def cascade_prefix(case: Case):
    s = case.shape
    # SGLang's FA3 varlen Python wrapper does not currently forward page_table
    # to the kernel.  The kvcache wrapper does, and it also accepts a single
    # varlen-Q sequence via cu_seqlens_q=[0, batch_size].
    return flash_attn_with_kvcache(
        q=case.q,
        k_cache=case.k_cache,
        v_cache=case.v_cache,
        cu_seqlens_q=case.shared_cu_q,
        max_seqlen_q=s.batch_size,
        cache_seqlens=case.shared_cache_lens,
        page_table=case.shared_page_table,
        softmax_scale=128**-0.5,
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
        softmax_scale=128**-0.5,
        causal=True,
        scheduler_metadata=case.suffix_scheduler_metadata,
        num_splits=0,
        return_softmax_lse=True,
        ver=3,
    )


def cascade_merge(prefix_result, suffix_result):
    prefix_out, prefix_lse, *_ = prefix_result
    suffix_out, suffix_lse, *_ = suffix_result
    merged, _ = merge_state_v2(
        prefix_out,
        prefix_lse.T.contiguous(),
        suffix_out,
        suffix_lse.T.contiguous(),
    )
    return merged


def cascade(case: Case) -> torch.Tensor:
    return cascade_merge(cascade_prefix(case), cascade_suffix(case))


def bench_ms(fn, *, warmup: int, iterations: int, repeats: int) -> tuple[float, float]:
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


def run_shape(shape: Shape, args) -> dict:
    case = build_case(shape, seed=args.seed + shape.batch_size + shape.prefix_len)

    reference = baseline(case)
    candidate = cascade(case)
    torch.cuda.synchronize()
    diff = (reference.float() - candidate.float()).abs()
    max_abs_error = diff.max().item()
    mean_abs_error = diff.mean().item()
    max_ref = reference.float().abs().max().item()
    allclose = torch.allclose(
        reference.float(), candidate.float(), rtol=args.rtol, atol=args.atol
    )

    standard_ms, standard_std = bench_ms(
        lambda: baseline(case),
        warmup=args.warmup,
        iterations=args.iterations,
        repeats=args.repeats,
    )
    prefix_ms, prefix_std = bench_ms(
        lambda: cascade_prefix(case),
        warmup=args.warmup,
        iterations=args.iterations,
        repeats=args.repeats,
    )
    suffix_ms, suffix_std = bench_ms(
        lambda: cascade_suffix(case),
        warmup=args.warmup,
        iterations=args.iterations,
        repeats=args.repeats,
    )
    prefix_result = cascade_prefix(case)
    suffix_result = cascade_suffix(case)
    merge_ms, merge_std = bench_ms(
        lambda: cascade_merge(prefix_result, suffix_result),
        warmup=args.warmup,
        iterations=args.iterations,
        repeats=args.repeats,
    )
    cascade_ms, cascade_std = bench_ms(
        lambda: cascade(case),
        warmup=args.warmup,
        iterations=args.iterations,
        repeats=args.repeats,
    )
    standard_metadata_ms, standard_metadata_std = bench_ms(
        lambda: build_standard_scheduler_metadata(case),
        warmup=args.warmup,
        iterations=args.iterations,
        repeats=args.repeats,
    )
    cascade_metadata_ms, cascade_metadata_std = bench_ms(
        lambda: (
            build_prefix_scheduler_metadata(case),
            build_suffix_scheduler_metadata(case),
        ),
        warmup=args.warmup,
        iterations=args.iterations,
        repeats=args.repeats,
    )

    num_layers = 28
    estimated_standard_step_ms = standard_metadata_ms + num_layers * standard_ms
    estimated_cascade_step_ms = cascade_metadata_ms + num_layers * cascade_ms

    result = {
        **asdict(shape),
        "correct": allclose,
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
        "max_abs_reference": max_ref,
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
        "standard_metadata_ms": standard_metadata_ms,
        "standard_metadata_std_ms": standard_metadata_std,
        "cascade_metadata_ms": cascade_metadata_ms,
        "cascade_metadata_std_ms": cascade_metadata_std,
        "estimated_28_layer_standard_ms": estimated_standard_step_ms,
        "estimated_28_layer_cascade_ms": estimated_cascade_step_ms,
        "estimated_28_layer_latency_reduction_percent": 100.0
        * (estimated_standard_step_ms - estimated_cascade_step_ms)
        / estimated_standard_step_ms,
        "latency_reduction_percent": 100.0 * (standard_ms - cascade_ms) / standard_ms,
        "speedup": standard_ms / cascade_ms,
    }
    print(json.dumps(result, sort_keys=True), flush=True)
    del case, reference, candidate
    torch.cuda.empty_cache()
    return result


def parse_shapes(values: list[str] | None) -> list[Shape]:
    if values:
        shapes = []
        for value in values:
            bs, prefix, suffix = (int(x) for x in value.split(","))
            shapes.append(Shape(bs, prefix, suffix))
        return shapes
    return [
        Shape(8, 4096, 128),
        Shape(16, 4096, 128),
        Shape(32, 6000, 128),
        Shape(64, 8192, 128),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shape",
        action="append",
        help="Repeatable BS,PREFIX,SUFFIX tuple; defaults to four H20 target shapes.",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260818)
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
        "num_q_heads": 28,
        "num_kv_heads": 4,
        "head_dim": 128,
        "page_size": 1,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "repeats": args.repeats,
    }
    print(json.dumps({"metadata": metadata}, sort_keys=True), flush=True)

    results = [run_shape(shape, args) for shape in parse_shapes(args.shape)]
    if not all(result["correct"] for result in results):
        raise AssertionError("FA3 Cascade output failed correctness tolerance")

    payload = {"metadata": metadata, "results": results}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
