#!/usr/bin/env python3
"""End-to-end offline workload with multiple independent shared-prefix groups."""

import argparse
import json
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
    parser.add_argument("--output-json")
    args = parser.parse_args()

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
    input_ids_batch = []
    for request_index, group_index in enumerate(request_groups):
        input_ids_batch.append(
            prefixes[group_index] + [12000 + request_index] * args.suffix_len
        )

    results, wall_elapsed = post_generate_batch(
        args.url, input_ids_batch, args.output_len
    )
    completion_tokens = sum(item["completion_tokens"] for item in results)
    cached_tokens = [item["cached_tokens"] for item in results]
    latencies = [item["client_latency_s"] for item in results]
    for result, group_index in zip(results, request_groups):
        result["group_index"] = group_index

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
        "wall_time_s": wall_elapsed,
        "output_throughput_tok_s": completion_tokens / wall_elapsed,
        "latency_s": {
            "mean": statistics.mean(latencies),
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "max": max(latencies),
        },
        "cached_tokens": {
            "min": min(cached_tokens),
            "max": max(cached_tokens),
        },
        "results": results,
    }
    rendered = json.dumps(summary, indent=2)
    print(rendered)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
