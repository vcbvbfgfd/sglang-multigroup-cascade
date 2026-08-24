#!/usr/bin/env python3
"""End-to-end offline workload with multiple independent shared-prefix groups."""

import argparse
import json
import random
import statistics
from pathlib import Path

try:
    from fa3_cascade_e2e import percentile, post_generate, post_generate_batch
except ModuleNotFoundError:
    from benchmark.fa3_cascade_e2e import (
        percentile,
        post_generate,
        post_generate_batch,
    )


def parse_positive_int_list(value):
    values = [int(item) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def interleave_group_indices(group_sizes):
    """Round-robin groups while preserving FCFS order inside every group."""
    remaining = list(group_sizes)
    group_indices = []
    while any(remaining):
        for group_index, count in enumerate(remaining):
            if count > 0:
                group_indices.append(group_index)
                remaining[group_index] -= 1
    return group_indices


def build_unique_suffix(request_index, suffix_len, workload_seed, batch_size):
    """Build a deterministic suffix that changes from one measured run to another.

    The first suffix token is unique for the practical benchmark range, so a
    prior run cannot make RadixCache match beyond the intended shared prefix.
    The remaining ordinary-vocabulary tokens are pseudo-random to avoid the
    pathological repeated-token prompts used by the original micro workload.
    """
    if suffix_len == 0:
        return []
    suffix_token_span = 8000
    first_token = 1000 + (
        (workload_seed * batch_size + request_index) % suffix_token_span
    )
    rng = random.Random((workload_seed + 1) * 1_000_003 + request_index)
    return [first_token] + [
        1000 + rng.randrange(suffix_token_span) for _ in range(suffix_len - 1)
    ]


def run_batch(
    url,
    prefixes,
    group_prefix_lens,
    request_groups,
    suffix_len,
    output_len,
    workload_seed,
    batch_size,
):
    input_ids_batch = []
    for request_index, group_index in enumerate(request_groups):
        suffix = build_unique_suffix(
            request_index, suffix_len, workload_seed, batch_size
        )
        input_ids_batch.append(prefixes[group_index] + suffix)

    results, wall_elapsed = post_generate_batch(url, input_ids_batch, output_len)
    completion_tokens = sum(item["completion_tokens"] for item in results)
    cache_mismatches = []
    new_input_tokens = 0
    for request_index, (result, group_index) in enumerate(zip(results, request_groups)):
        expected_cached_tokens = group_prefix_lens[group_index]
        cached_tokens = result["cached_tokens"]
        new_input_tokens += result["prompt_tokens"] - cached_tokens
        result["group_index"] = group_index
        result["expected_cached_tokens"] = expected_cached_tokens
        result["cache_overmatch_tokens"] = cached_tokens - expected_cached_tokens
        if cached_tokens != expected_cached_tokens:
            cache_mismatches.append(
                {
                    "request_index": request_index,
                    "group_index": group_index,
                    "expected": expected_cached_tokens,
                    "actual": cached_tokens,
                }
            )

    cached_tokens = [item["cached_tokens"] for item in results]
    return {
        "workload_seed": workload_seed,
        "wall_time_s": wall_elapsed,
        "output_throughput_tok_s": completion_tokens / wall_elapsed,
        "new_input_throughput_tok_s": new_input_tokens / wall_elapsed,
        "new_input_plus_output_throughput_tok_s": (new_input_tokens + completion_tokens)
        / wall_elapsed,
        "cached_tokens": {
            "min": min(cached_tokens),
            "max": max(cached_tokens),
        },
        "cache_validation": {
            "passed": not cache_mismatches,
            "mismatches": cache_mismatches,
        },
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:30001")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-groups", type=int, default=2)
    parser.add_argument("--prefix-len", type=int, default=8192)
    parser.add_argument(
        "--group-sizes",
        type=parse_positive_int_list,
        help="Per-group request counts, for example 24,16,16,8.",
    )
    parser.add_argument(
        "--group-prefix-lens",
        type=parse_positive_int_list,
        help="Per-group prefix lengths; defaults to --prefix-len for every group.",
    )
    parser.add_argument("--suffix-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument(
        "--workload-seed",
        type=int,
        default=0,
        help="Base seed. Baseline and Cascade must use the same value.",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Untimed batch warmups after the shared prefixes are cached.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=3,
        help="Number of measured unique-suffix runs.",
    )
    parser.add_argument(
        "--allow-cache-mismatch",
        action="store_true",
        help="Record rather than fail when a request caches beyond its group prefix.",
    )
    parser.add_argument("--output-json")
    args = parser.parse_args()

    if args.warmup_runs < 0:
        raise ValueError("warmup-runs must be non-negative")
    if args.num_runs <= 0:
        raise ValueError("num-runs must be positive")
    if args.suffix_len <= 0:
        raise ValueError("suffix-len must be positive for prefix-cache validation")

    if args.group_sizes is None:
        if args.batch_size % args.num_groups != 0:
            raise ValueError("batch-size must be divisible by num-groups")
        group_sizes = [args.batch_size // args.num_groups] * args.num_groups
    else:
        group_sizes = args.group_sizes
        if sum(group_sizes) != args.batch_size:
            raise ValueError("sum(group-sizes) must equal batch-size")
        args.num_groups = len(group_sizes)

    if args.group_prefix_lens is None:
        group_prefix_lens = [args.prefix_len] * args.num_groups
    else:
        group_prefix_lens = args.group_prefix_lens
        if len(group_prefix_lens) != args.num_groups:
            raise ValueError("group-prefix-lens must have one value per group")

    # Use a different ordinary vocabulary token for each group. Warm each
    # prefix into RadixCache first so requests in that group share physical KV.
    prefixes = [
        [9707 + group_index] * group_prefix_lens[group_index]
        for group_index in range(args.num_groups)
    ]
    warmups = [post_generate(args.url, prefix_ids, 1) for prefix_ids in prefixes]

    # Interleave groups deliberately. The backend must build a query permutation
    # rather than relying on requests from the same group being contiguous.
    request_groups = interleave_group_indices(group_sizes)
    warmup_batches = []
    for run_index in range(args.warmup_runs):
        warmup_batches.append(
            run_batch(
                args.url,
                prefixes,
                group_prefix_lens,
                request_groups,
                args.suffix_len,
                args.output_len,
                args.workload_seed + run_index,
                args.batch_size,
            )
        )

    runs = []
    for run_index in range(args.num_runs):
        run = run_batch(
            args.url,
            prefixes,
            group_prefix_lens,
            request_groups,
            args.suffix_len,
            args.output_len,
            args.workload_seed + args.warmup_runs + run_index,
            args.batch_size,
        )
        runs.append(run)

    cache_mismatches = [
        mismatch for run in runs for mismatch in run["cache_validation"]["mismatches"]
    ]
    if cache_mismatches and not args.allow_cache_mismatch:
        preview = cache_mismatches[:8]
        raise RuntimeError(
            "RadixCache matched beyond the intended group prefix; "
            f"first mismatches: {preview}"
        )

    output_throughputs = [run["output_throughput_tok_s"] for run in runs]
    new_input_throughputs = [run["new_input_throughput_tok_s"] for run in runs]
    combined_throughputs = [
        run["new_input_plus_output_throughput_tok_s"] for run in runs
    ]
    cached_tokens = [
        result["cached_tokens"] for run in runs for result in run["results"]
    ]

    summary = {
        "config": vars(args),
        "workload": {
            "group_sizes": group_sizes,
            "group_prefix_lens": group_prefix_lens,
            "aggregate_shared_prefix_work": sum(
                group_size * prefix_len
                for group_size, prefix_len in zip(group_sizes, group_prefix_lens)
            ),
            "distinct_shared_prefix_tokens": sum(group_prefix_lens),
        },
        "warmups": warmups,
        "warmup_batches": warmup_batches,
        "output_throughput_tok_s": statistics.median(output_throughputs),
        "output_throughput_runs_tok_s": output_throughputs,
        "new_input_throughput_tok_s": statistics.median(new_input_throughputs),
        "new_input_plus_output_throughput_tok_s": statistics.median(
            combined_throughputs
        ),
        "wall_time_s": {
            "median": statistics.median(run["wall_time_s"] for run in runs),
            "p95": percentile([run["wall_time_s"] for run in runs], 0.95),
        },
        "cached_tokens": {
            "min": min(cached_tokens),
            "max": max(cached_tokens),
        },
        "cache_validation": {
            "passed": not cache_mismatches,
            "mismatch_count": len(cache_mismatches),
        },
        "runs": runs,
    }
    rendered = json.dumps(summary, indent=2)
    print(rendered)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
