#!/usr/bin/env python3
"""Capture and compare SGLang Top-k logprobs on identical decode histories.

Only positions whose preceding generated tokens are identical are compared.
The first differing position is valid (its input history is still identical),
while every later position is excluded because the model contexts have split.
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import requests


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    weight = pos - lo
    return values[lo] * (1.0 - weight) + values[hi] * weight


def interleave_groups(batch_size, num_groups):
    if batch_size % num_groups:
        raise ValueError("batch-size must be divisible by num-groups")
    group_size = batch_size // num_groups
    return [group for _ in range(group_size) for group in range(num_groups)]


def build_inputs(batch_size, num_groups, prefix_len, suffix_len, seed):
    groups = interleave_groups(batch_size, num_groups)
    prefixes = [[9707 + group] * prefix_len for group in range(num_groups)]
    inputs = []
    for request_index, group in enumerate(groups):
        rng = random.Random(seed * 1_000_003 + request_index)
        suffix = [1000 + ((seed * batch_size + request_index) % 8000)]
        suffix.extend(1000 + rng.randrange(8000) for _ in range(suffix_len - 1))
        inputs.append(prefixes[group] + suffix)
    return prefixes, groups, inputs


def post_json(url, path, payload, timeout=900):
    response = requests.post(f"{url}{path}", json=payload, timeout=timeout)
    response.raise_for_status()
    if not response.content.strip():
        return None
    return response.json()


def capture(args):
    try:
        response = requests.post(f"{args.url}/flush_cache", json={}, timeout=30)
        response.raise_for_status()
    except requests.RequestException as exc:
        # Some versions return a non-2xx response when there is nothing to flush.
        print(f"warning: flush_cache returned {exc}")

    prefixes, groups, inputs = build_inputs(
        args.batch_size,
        args.num_groups,
        args.prefix_len,
        args.suffix_len,
        args.seed,
    )

    warmups = []
    for prefix in prefixes:
        warmups.append(
            post_json(
                args.url,
                "/generate",
                {
                    "input_ids": prefix,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 1,
                        "ignore_eos": True,
                    },
                },
            )
        )

    started = time.perf_counter()
    payloads = post_json(
        args.url,
        "/generate",
        {
            "input_ids": inputs,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": args.output_len,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "top_logprobs_num": args.top_k,
            "return_text_in_logprobs": False,
        },
    )
    elapsed = time.perf_counter() - started
    if not isinstance(payloads, list) or len(payloads) != args.batch_size:
        raise RuntimeError(f"unexpected batch response: {type(payloads)}")

    records = []
    for index, payload in enumerate(payloads):
        meta = payload["meta_info"]
        output_ids = payload["output_ids"]
        output_logprobs = meta["output_token_logprobs"]
        output_top_logprobs = meta["output_top_logprobs"]
        if not (
            len(output_ids)
            == len(output_logprobs)
            == len(output_top_logprobs)
            == args.output_len
        ):
            raise RuntimeError(f"incomplete logprobs for request {index}")
        records.append(
            {
                "request_index": index,
                "group_index": groups[index],
                "cached_tokens": meta.get("cached_tokens", 0),
                "output_ids": output_ids,
                "output_token_logprobs": output_logprobs,
                "output_top_logprobs": output_top_logprobs,
            }
        )

    result = {
        "label": args.label,
        "config": {
            "batch_size": args.batch_size,
            "num_groups": args.num_groups,
            "prefix_len": args.prefix_len,
            "suffix_len": args.suffix_len,
            "output_len": args.output_len,
            "top_k": args.top_k,
            "seed": args.seed,
        },
        "elapsed_s": elapsed,
        "warmup_cached_tokens": [
            item["meta_info"].get("cached_tokens", 0) for item in warmups
        ],
        "records": records,
    }
    rendered = json.dumps(result, indent=2)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(rendered + "\n")
    print(
        json.dumps(
            {
                "label": args.label,
                "elapsed_s": elapsed,
                "requests": len(records),
                "cached_tokens_min": min(r["cached_tokens"] for r in records),
                "cached_tokens_max": max(r["cached_tokens"] for r in records),
                "output": args.output,
            },
            indent=2,
        )
    )


def top_dict(entries):
    return {int(entry[1]): float(entry[0]) for entry in entries}


def compare_pair(reference, candidate, name):
    if reference["config"] != candidate["config"]:
        raise ValueError(f"config mismatch for {name}")
    if len(reference["records"]) != len(candidate["records"]):
        raise ValueError(f"request count mismatch for {name}")

    same_context_positions = 0
    top1_matches = 0
    top5_contains = 0
    topk_contains = 0
    topk_overlaps = []
    common_token_logprob_deltas = []
    reference_top1_logprob_deltas = []
    first_divergence_positions = []
    divergent_margins = []
    exact_sequences = 0

    for ref_record, cand_record in zip(reference["records"], candidate["records"]):
        ref_ids = ref_record["output_ids"]
        cand_ids = cand_record["output_ids"]
        divergence = next(
            (i for i, (a, b) in enumerate(zip(ref_ids, cand_ids)) if a != b),
            None,
        )
        if divergence is None:
            exact_sequences += 1
            last_valid = len(ref_ids) - 1
            first_divergence_positions.append(len(ref_ids))
        else:
            last_valid = divergence
            first_divergence_positions.append(divergence)

        for position in range(last_valid + 1):
            same_context_positions += 1
            ref_top = top_dict(ref_record["output_top_logprobs"][position])
            cand_top = top_dict(cand_record["output_top_logprobs"][position])
            ref_ranked = [
                int(entry[1]) for entry in ref_record["output_top_logprobs"][position]
            ]
            cand_ranked = [
                int(entry[1]) for entry in cand_record["output_top_logprobs"][position]
            ]
            ref_top1 = ref_ranked[0]
            cand_top1 = cand_ranked[0]
            if ref_top1 == cand_top1:
                top1_matches += 1
            if ref_top1 in cand_ranked[:5]:
                top5_contains += 1
            if ref_top1 in cand_top:
                topk_contains += 1
                reference_top1_logprob_deltas.append(
                    abs(ref_top[ref_top1] - cand_top[ref_top1])
                )
            common = set(ref_top) & set(cand_top)
            union = set(ref_top) | set(cand_top)
            topk_overlaps.append(len(common) / len(union))
            common_token_logprob_deltas.extend(
                abs(ref_top[token] - cand_top[token]) for token in common
            )
            if ref_top1 != cand_top1 and len(ref_ranked) > 1:
                divergent_margins.append(
                    ref_top[ref_ranked[0]] - ref_top[ref_ranked[1]]
                )

    def delta_stats(values):
        return {
            "count": len(values),
            "mean": statistics.mean(values) if values else None,
            "p95": percentile(values, 0.95),
            "max": max(values) if values else None,
        }

    return {
        "comparison": name,
        "requests": len(reference["records"]),
        "exact_sequence_rate": exact_sequences / len(reference["records"]),
        "same_context_positions": same_context_positions,
        "top1_agreement": top1_matches / same_context_positions,
        "reference_top1_in_candidate_top5": top5_contains / same_context_positions,
        "reference_top1_in_candidate_topk": topk_contains / same_context_positions,
        "topk_jaccard": {
            "mean": statistics.mean(topk_overlaps),
            "p05": percentile(topk_overlaps, 0.05),
            "min": min(topk_overlaps),
        },
        "common_token_abs_logprob_delta": delta_stats(common_token_logprob_deltas),
        "reference_top1_abs_logprob_delta": delta_stats(reference_top1_logprob_deltas),
        "first_divergence_position": {
            "mean": statistics.mean(first_divergence_positions),
            "median": statistics.median(first_divergence_positions),
            "min": min(first_divergence_positions),
            "max": max(first_divergence_positions),
        },
        "reference_top1_margin_at_divergence": delta_stats(divergent_margins),
    }


def compare(args):
    reference = json.loads(Path(args.reference).read_text())
    outputs = []
    for item in args.candidate:
        label, path = item.split("=", 1)
        candidate = json.loads(Path(path).read_text())
        outputs.append(compare_pair(reference, candidate, label))
    result = {
        "reference": reference["label"],
        "config": reference["config"],
        "comparisons": outputs,
    }
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(rendered + "\n")


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture_parser = subparsers.add_parser("capture")
    capture_parser.add_argument("--url", default="http://127.0.0.1:30001")
    capture_parser.add_argument("--label", required=True)
    capture_parser.add_argument("--output", required=True)
    capture_parser.add_argument("--batch-size", type=int, default=64)
    capture_parser.add_argument("--num-groups", type=int, default=2)
    capture_parser.add_argument("--prefix-len", type=int, default=24576)
    capture_parser.add_argument("--suffix-len", type=int, default=128)
    capture_parser.add_argument("--output-len", type=int, default=32)
    capture_parser.add_argument("--top-k", type=int, default=20)
    capture_parser.add_argument("--seed", type=int, default=20260824)
    capture_parser.set_defaults(func=capture)

    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--reference", required=True)
    compare_parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="LABEL=PATH; may be repeated",
    )
    compare_parser.add_argument("--output")
    compare_parser.set_defaults(func=compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
