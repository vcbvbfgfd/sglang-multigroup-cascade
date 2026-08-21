#!/usr/bin/env python3
"""End-to-end shared-prefix decode benchmark for the FA3 Cascade MVP."""

import argparse
import json
import statistics
import time
from pathlib import Path

import requests


def percentile(values, q):
    values = sorted(values)
    if not values:
        return 0.0
    index = (len(values) - 1) * q
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    weight = index - lo
    return values[lo] * (1.0 - weight) + values[hi] * weight


def post_generate(url, input_ids, output_len):
    started = time.perf_counter()
    response = requests.post(
        f"{url}/generate",
        json={
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": output_len,
                "ignore_eos": True,
            },
        },
        timeout=600,
    )
    response.raise_for_status()
    elapsed = time.perf_counter() - started
    payload = response.json()
    return {
        "client_latency_s": elapsed,
        "server_latency_s": payload["meta_info"].get("e2e_latency"),
        "prompt_tokens": payload["meta_info"]["prompt_tokens"],
        "completion_tokens": payload["meta_info"]["completion_tokens"],
        "cached_tokens": payload["meta_info"].get("cached_tokens", 0),
        "output_ids": payload["output_ids"],
    }


def post_generate_batch(url, input_ids_batch, output_len):
    started = time.perf_counter()
    response = requests.post(
        f"{url}/generate",
        json={
            "input_ids": input_ids_batch,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": output_len,
                "ignore_eos": True,
            },
        },
        timeout=600,
    )
    response.raise_for_status()
    elapsed = time.perf_counter() - started
    payloads = response.json()
    results = []
    for index, payload in enumerate(payloads):
        results.append(
            {
                "client_latency_s": elapsed,
                "server_latency_s": payload["meta_info"].get("e2e_latency"),
                "prompt_tokens": payload["meta_info"]["prompt_tokens"],
                "completion_tokens": payload["meta_info"]["completion_tokens"],
                "cached_tokens": payload["meta_info"].get("cached_tokens", 0),
                "output_ids": payload["output_ids"],
                "request_index": index,
            }
        )
    return results, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--prefix-len", type=int, default=6144)
    parser.add_argument("--suffix-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument("--output-json")
    args = parser.parse_args()

    # 9707 is an ordinary vocabulary token for this model.  The suffix starts
    # with a request-specific ordinary token, making the physical common prefix
    # boundary deterministic without depending on text tokenization.
    prefix_ids = [9707] * args.prefix_len
    warmup = post_generate(args.url, prefix_ids, 1)

    input_ids_batch = [
        prefix_ids + [1000 + index] * args.suffix_len
        for index in range(args.batch_size)
    ]
    results, wall_elapsed = post_generate_batch(
        args.url, input_ids_batch, args.output_len
    )

    latencies = [item["client_latency_s"] for item in results]
    completion_tokens = sum(item["completion_tokens"] for item in results)
    cached_tokens = [item["cached_tokens"] for item in results]
    summary = {
        "config": {
            "batch_size": args.batch_size,
            "prefix_len": args.prefix_len,
            "suffix_len": args.suffix_len,
            "output_len": args.output_len,
        },
        "warmup": warmup,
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
        "results": sorted(results, key=lambda item: item["request_index"]),
    }
    rendered = json.dumps(summary, indent=2)
    print(rendered)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
