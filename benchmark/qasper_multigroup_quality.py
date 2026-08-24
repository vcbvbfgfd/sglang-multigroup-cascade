#!/usr/bin/env python3
"""Real long-document, multi-question quality benchmark for multi-group Cascade.

The benchmark builds two disjoint Qasper document packs.  Each pack is an exact
shared prefix followed by 32 different real questions, yielding a batch of 64
requests and two natural prefix-sharing groups.
"""

import argparse
import collections
import json
import re
import string
import time
from pathlib import Path

import requests

QASPER_VALIDATION_URL = (
    "https://huggingface.co/datasets/allenai/qasper/resolve/"
    "3065362e337ded696bbb0171b073c73e513c9410/qasper/"
    "qasper-validation.parquet"
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def paper_text(row):
    chunks = [f"TITLE: {row['title']}", f"ABSTRACT: {row['abstract']}"]
    sections = row["full_text"]["section_name"]
    paragraphs = row["full_text"]["paragraphs"]
    for section, section_paragraphs in zip(sections, paragraphs):
        chunks.append(f"SECTION: {section}")
        chunks.extend(section_paragraphs)
    return "\n".join(chunks).strip()


def answer_strings(answer_group):
    answers = []
    for annotation in answer_group["answer"]:
        if annotation["unanswerable"]:
            continue
        yes_no = annotation.get("yes_no")
        if yes_no is not None:
            answers.append("yes" if yes_no else "no")
        free_form = (annotation.get("free_form_answer") or "").strip()
        if free_form:
            answers.append(free_form)
        spans = [s.strip() for s in annotation.get("extractive_spans", []) if s.strip()]
        answers.extend(spans)
        if len(spans) > 1:
            answers.append(", ".join(spans))
    return list(dict.fromkeys(answers))


def questions_for_paper(row):
    result = []
    qas = row["qas"]
    for question, question_id, answers in zip(
        qas["question"], qas["question_id"], qas["answers"]
    ):
        golds = answer_strings(answers)
        if golds:
            result.append(
                {
                    "question_id": question_id,
                    "question": question.strip(),
                    "gold_answers": golds,
                }
            )
    return result


def select_target_papers(candidates, excluded, question_count, token_budget):
    available = [p for p in candidates if p["id"] not in excluded]
    # Prefer papers that provide many meaningful questions per context token.
    available.sort(
        key=lambda p: (
            -len(p["questions"]) / p["token_count"],
            -len(p["questions"]),
            p["id"],
        )
    )
    selected = []
    used_tokens = 0
    available_questions = 0
    for paper in available:
        if used_tokens + paper["token_count"] > token_budget:
            continue
        selected.append(paper)
        used_tokens += paper["token_count"]
        available_questions += len(paper["questions"])
        if available_questions >= question_count:
            return selected
    raise RuntimeError(
        f"cannot fit {question_count} answerable questions in {token_budget} tokens; "
        f"best fit has {available_questions}"
    )


def build_pack(
    tokenizer, candidates, selected, group_index, prefix_len, question_count, excluded
):
    # This is the exact Qwen3 chat-template shape for enable_thinking=False.
    # The assistant prefix at the end of each suffix closes an empty think block,
    # so generated text starts directly with the concise answer.
    header = (
        "<|im_start|>system\n"
        "You are a scientific question-answering assistant. Read the collection of "
        "papers below and answer the later question using only this collection. Give "
        "only a concise direct answer; do not explain your reasoning."
        "<|im_end|>\n<|im_start|>user\n"
        "\n"
        "BEGIN PAPER COLLECTION\n"
    )
    trailer = (
        "\nEND PAPER COLLECTION\n\n"
        "Answer the following question about one named paper. If several papers discuss "
        "similar topics, use the named paper only.\n"
    )
    header_ids = encode(tokenizer, header)
    trailer_ids = encode(tokenizer, trailer)
    body_budget = prefix_len - len(header_ids) - len(trailer_ids)
    if body_budget <= 0:
        raise ValueError("prefix length is too small for benchmark instructions")

    selected_ids = {p["id"] for p in selected}
    body = []
    complete_ids = []
    for paper in selected:
        doc = (
            f"\n[PAPER ID {paper['id']}]\n{paper['text']}\n[/PAPER ID {paper['id']}]\n"
        )
        doc_ids = encode(tokenizer, doc)
        if len(body) + len(doc_ids) > body_budget:
            raise RuntimeError("selected relevant papers do not fit in prefix")
        body.extend(doc_ids)
        complete_ids.append(paper["id"])

    distractors = [
        p for p in candidates if p["id"] not in excluded and p["id"] not in selected_ids
    ]
    distractors.sort(key=lambda p: p["id"])
    distractor_ids = []
    for paper in distractors:
        if len(body) >= body_budget:
            break
        doc = (
            f"\n[PAPER ID {paper['id']}]\n{paper['text']}\n[/PAPER ID {paper['id']}]\n"
        )
        doc_ids = encode(tokenizer, doc)
        take = min(len(doc_ids), body_budget - len(body))
        body.extend(doc_ids[:take])
        distractor_ids.append(paper["id"])
        if take == len(doc_ids):
            complete_ids.append(paper["id"])

    if len(body) != body_budget:
        raise RuntimeError(
            f"not enough Qasper text to fill prefix: {len(body)} / {body_budget}"
        )
    prefix_ids = header_ids + body + trailer_ids
    assert len(prefix_ids) == prefix_len

    questions = []
    for paper in selected:
        for question in paper["questions"]:
            questions.append(
                {
                    **question,
                    "paper_id": paper["id"],
                    "paper_title": paper["title"],
                }
            )
    questions.sort(key=lambda q: (q["paper_id"], q["question_id"]))
    questions = questions[:question_count]

    requests_for_group = []
    for question in questions:
        suffix = (
            f"\nPAPER TITLE: {question['paper_title']}\n"
            f"QUESTION: {question['question']}\n"
            "CONCISE ANSWER:"
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        suffix_ids = encode(tokenizer, suffix)
        requests_for_group.append(
            {
                **question,
                "group_index": group_index,
                "suffix_token_count": len(suffix_ids),
                "input_ids": prefix_ids + suffix_ids,
            }
        )
    return {
        "group_index": group_index,
        "prefix_ids": prefix_ids,
        "target_paper_ids": [p["id"] for p in selected],
        "complete_paper_ids": complete_ids,
        "distractor_paper_ids": distractor_ids,
        "requests": requests_for_group,
    }


def prepare(args):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    rows = load_dataset(
        "parquet",
        data_files={"validation": QASPER_VALIDATION_URL},
        split="validation",
    )
    candidates = []
    for row in rows:
        questions = questions_for_paper(row)
        if not questions:
            continue
        text = paper_text(row)
        candidates.append(
            {
                "id": row["id"],
                "title": row["title"],
                "text": text,
                "token_count": len(encode(tokenizer, text)),
                "questions": questions,
            }
        )

    excluded = set()
    groups = []
    for group_index in range(args.num_groups):
        selected = select_target_papers(
            candidates,
            excluded,
            args.questions_per_group,
            args.relevant_token_budget,
        )
        selected_ids = {p["id"] for p in selected}
        excluded.update(selected_ids)
        group = build_pack(
            tokenizer,
            candidates,
            selected,
            group_index,
            args.prefix_len,
            args.questions_per_group,
            excluded - selected_ids,
        )
        groups.append(group)

    # Interleave groups to avoid relying on contiguous group order in the scheduler.
    requests_batch = []
    for question_index in range(args.questions_per_group):
        for group in groups:
            record = dict(group["requests"][question_index])
            record["request_index"] = len(requests_batch)
            requests_batch.append(record)

    workload = {
        "dataset": "allenai/qasper validation",
        "dataset_revision": "3065362e337ded696bbb0171b073c73e513c9410",
        "model_path": args.model_path,
        "prefix_len": args.prefix_len,
        "num_groups": args.num_groups,
        "questions_per_group": args.questions_per_group,
        "batch_size": len(requests_batch),
        "groups": [
            {k: v for k, v in group.items() if k != "requests"} for group in groups
        ],
        "requests": requests_batch,
    }
    write_json(args.output, workload)
    print(
        json.dumps(
            {
                "output": args.output,
                "batch_size": workload["batch_size"],
                "prefix_len": args.prefix_len,
                "groups": [
                    {
                        "group": g["group_index"],
                        "target_papers": g["target_paper_ids"],
                        "complete_papers": len(g["complete_paper_ids"]),
                    }
                    for g in groups
                ],
                "suffix_tokens": {
                    "min": min(r["suffix_token_count"] for r in requests_batch),
                    "max": max(r["suffix_token_count"] for r in requests_batch),
                },
            },
            indent=2,
        )
    )


def post_json(url, path, payload, timeout=1200):
    response = requests.post(f"{url}{path}", json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json() if response.content.strip() else None


def capture(args):
    workload = read_json(args.workload)
    try:
        response = requests.post(f"{args.url}/flush_cache", json={}, timeout=60)
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"warning: flush_cache returned {exc}")

    warmups = []
    for group in workload["groups"]:
        warmups.append(
            post_json(
                args.url,
                "/generate",
                {
                    "input_ids": group["prefix_ids"],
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
            "input_ids": [r["input_ids"] for r in workload["requests"]],
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": args.max_new_tokens,
                "ignore_eos": False,
            },
        },
    )
    elapsed = time.perf_counter() - started
    if not isinstance(payloads, list) or len(payloads) != workload["batch_size"]:
        raise RuntimeError(f"unexpected response count: {type(payloads)}")

    records = []
    for source, payload in zip(workload["requests"], payloads):
        meta = payload["meta_info"]
        records.append(
            {
                "request_index": source["request_index"],
                "group_index": source["group_index"],
                "question_id": source["question_id"],
                "paper_id": source["paper_id"],
                "paper_title": source["paper_title"],
                "question": source["question"],
                "gold_answers": source["gold_answers"],
                "cached_tokens": meta.get("cached_tokens", 0),
                "prompt_tokens": meta.get("prompt_tokens", 0),
                "completion_tokens": meta.get(
                    "completion_tokens", len(payload["output_ids"])
                ),
                "output_ids": payload["output_ids"],
                "text": payload.get("text", ""),
            }
        )
    result = {
        "label": args.label,
        "workload": args.workload,
        "elapsed_s": elapsed,
        "total_completion_tokens": sum(r["completion_tokens"] for r in records),
        "output_tokens_per_second": sum(r["completion_tokens"] for r in records)
        / elapsed,
        "warmup_cached_tokens": [
            w["meta_info"].get("cached_tokens", 0) for w in warmups
        ],
        "records": records,
    }
    write_json(args.output, result)
    print(
        json.dumps(
            {
                "label": args.label,
                "elapsed_s": elapsed,
                "output_tokens_per_second": result["output_tokens_per_second"],
                "cached_tokens_min": min(r["cached_tokens"] for r in records),
                "cached_tokens_max": max(r["cached_tokens"] for r in records),
                "output": args.output,
            },
            indent=2,
        )
    )


def normalize_answer(text):
    text = text.lower()
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL)
    text = "".join(ch if ch not in string.punctuation else " " for ch in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction, gold):
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_gold_f1(record):
    return max(token_f1(record["text"], gold) for gold in record["gold_answers"])


def summarize_run(run, prefix_len):
    scores = [best_gold_f1(r) for r in run["records"]]
    cache_ok = [r["cached_tokens"] == prefix_len for r in run["records"]]
    return {
        "label": run["label"],
        "gold_token_f1": sum(scores) / len(scores),
        "elapsed_s": run["elapsed_s"],
        "output_tokens_per_second": run["output_tokens_per_second"],
        "cache_exact_rate": sum(cache_ok) / len(cache_ok),
        "cached_tokens_min": min(r["cached_tokens"] for r in run["records"]),
        "cached_tokens_max": max(r["cached_tokens"] for r in run["records"]),
    }


def compare_pair(reference, candidate, prefix_len):
    if len(reference["records"]) != len(candidate["records"]):
        raise ValueError("request count differs")
    wins = ties = losses = 0
    answer_f1 = []
    answer_exact = 0
    deltas = []
    details = []
    for ref, cand in zip(reference["records"], candidate["records"]):
        if ref["question_id"] != cand["question_id"]:
            raise ValueError("question ordering differs")
        ref_gold = best_gold_f1(ref)
        cand_gold = best_gold_f1(cand)
        delta = cand_gold - ref_gold
        deltas.append(delta)
        if delta > 1e-12:
            wins += 1
        elif delta < -1e-12:
            losses += 1
        else:
            ties += 1
        pair_f1 = token_f1(cand["text"], ref["text"])
        answer_f1.append(pair_f1)
        answer_exact += normalize_answer(cand["text"]) == normalize_answer(ref["text"])
        details.append(
            {
                "question_id": ref["question_id"],
                "question": ref["question"],
                "gold_answers": ref["gold_answers"],
                "reference_text": ref["text"],
                "candidate_text": cand["text"],
                "reference_gold_f1": ref_gold,
                "candidate_gold_f1": cand_gold,
                "gold_f1_delta": delta,
                "candidate_vs_reference_f1": pair_f1,
            }
        )
    n = len(deltas)
    return {
        "comparison": f"{candidate['label']} vs {reference['label']}",
        "candidate_gold_f1_delta": sum(deltas) / n,
        "win_tie_loss": {"win": wins, "tie": ties, "loss": losses},
        "candidate_vs_reference_answer_f1": sum(answer_f1) / n,
        "normalized_exact_answer_rate": answer_exact / n,
        "candidate_cache_exact_rate": sum(
            r["cached_tokens"] == prefix_len for r in candidate["records"]
        )
        / n,
        "details": details,
    }


def compare(args):
    workload = read_json(args.workload)
    reference = read_json(args.reference)
    candidates = [read_json(path) for path in args.candidates]
    result = {
        "workload": {
            "dataset": workload["dataset"],
            "prefix_len": workload["prefix_len"],
            "num_groups": workload["num_groups"],
            "batch_size": workload["batch_size"],
            "questions_per_group": workload["questions_per_group"],
            "target_paper_ids": [g["target_paper_ids"] for g in workload["groups"]],
        },
        "runs": [
            summarize_run(run, workload["prefix_len"])
            for run in [reference] + candidates
        ],
        "comparisons": [
            compare_pair(reference, candidate, workload["prefix_len"])
            for candidate in candidates
        ],
    }
    write_json(args.output, result)
    printable = dict(result)
    printable["comparisons"] = [
        {k: v for k, v in comparison.items() if k != "details"}
        for comparison in result["comparisons"]
    ]
    print(json.dumps(printable, indent=2, ensure_ascii=False))


def make_parser():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--model-path", default="/model")
    prepare_parser.add_argument("--prefix-len", type=int, default=24576)
    prepare_parser.add_argument("--num-groups", type=int, default=2)
    prepare_parser.add_argument("--questions-per-group", type=int, default=32)
    prepare_parser.add_argument("--relevant-token-budget", type=int, default=18000)
    prepare_parser.add_argument("--output", required=True)
    prepare_parser.set_defaults(func=prepare)

    capture_parser = subparsers.add_parser("capture")
    capture_parser.add_argument("--url", default="http://127.0.0.1:30001")
    capture_parser.add_argument("--workload", required=True)
    capture_parser.add_argument("--label", required=True)
    capture_parser.add_argument("--max-new-tokens", type=int, default=96)
    capture_parser.add_argument("--output", required=True)
    capture_parser.set_defaults(func=capture)

    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--workload", required=True)
    compare_parser.add_argument("--reference", required=True)
    compare_parser.add_argument("--candidates", nargs="+", required=True)
    compare_parser.add_argument("--output", required=True)
    compare_parser.set_defaults(func=compare)
    return parser


if __name__ == "__main__":
    parsed = make_parser().parse_args()
    parsed.func(parsed)
