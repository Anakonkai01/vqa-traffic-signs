import argparse
import gc
import json
import os
import re
import sys
import time
import random
from collections import defaultdict

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.model_b import VQAModelB
from train.config import ConfigB


def normalize_text(text):
    text = str(text or "").strip().lower()
    text = re.sub(r"[.。!?！？]+$", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def select_stratified_rows(rows, limit, seed):
    target = min(int(limit), len(rows))
    if target <= 0:
        return []

    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("question_type", "unknown")].append(row)
    for items in groups.values():
        rng.shuffle(items)

    selected = []
    keys = sorted(groups)
    while len(selected) < target and keys:
        next_keys = []
        for key in keys:
            if groups[key] and len(selected) < target:
                selected.append(groups[key].pop())
            if groups[key]:
                next_keys.append(key)
        keys = next_keys
    return selected


def build_prompt(row):
    choices_text = "\n".join(
        f"{choice['label']}. {choice['text']}"
        for choice in row["choices"]
    )
    labels = "/".join(choice["label"] for choice in row["choices"])
    return (
        f"{row['question']}\n\n"
        f"Các lựa chọn:\n{choices_text}\n\n"
        f"Chỉ trả lời đúng một chữ cái trong các lựa chọn: {labels}."
    )


def parse_choice(raw_output, choices):
    text = str(raw_output or "").strip()
    valid_labels = {choice["label"] for choice in choices}

    match = re.search(r"\b([A-Z])\b", text.upper())
    if match and match.group(1) in valid_labels:
        return match.group(1)

    compact = re.sub(r"[^A-Z]", "", text.upper())
    if compact and compact[0] in valid_labels:
        return compact[0]

    normalized_output = normalize_text(text)
    for choice in choices:
        if normalized_output == normalize_text(choice["text"]):
            return choice["label"]

    for choice in choices:
        choice_text = normalize_text(choice["text"])
        if choice_text and choice_text in normalized_output:
            return choice["label"]

    return None


def summarize(rows):
    total = len(rows)
    correct = sum(row["is_correct"] for row in rows)
    invalid = sum(row["selected_label"] is None for row in rows)

    by_qtype = defaultdict(lambda: [0, 0])
    by_atype = defaultdict(lambda: [0, 0])
    for row in rows:
        by_qtype[row.get("question_type")][0] += 1
        by_qtype[row.get("question_type")][1] += int(row["is_correct"])
        by_atype[row.get("answer_type")][0] += 1
        by_atype[row.get("answer_type")][1] += int(row["is_correct"])

    return {
        "accuracy": correct / total if total else 0.0,
        "total": total,
        "correct": correct,
        "invalid": invalid,
        "invalid_rate": invalid / total if total else 0.0,
        "by_question_type": {
            key: {
                "total": value[0],
                "correct": value[1],
                "accuracy": value[1] / value[0] if value[0] else 0.0,
            }
            for key, value in sorted(by_qtype.items())
        },
        "by_answer_type": {
            key: {
                "total": value[0],
                "correct": value[1],
                "accuracy": value[1] / value[0] if value[0] else 0.0,
            }
            for key, value in sorted(by_atype.items())
        },
    }


def resolve_default_lora(backend):
    if backend == "blip":
        return "checkpoints/model_b2/best_lora"
    if backend == "paligemma2":
        candidates = [
            "checkpoints_b2_paligemma2_10k/model_b2_paligemma2/best_lora",
            "checkpoints/model_b2_paligemma2/best_lora",
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return candidates[0]

    candidates = [
        "checkpoints_b2_qwen25_10k/model_b2_qwen25/best_lora",
        "checkpoints/model_b2_qwen25/best_lora",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mc-data", required=True)
    parser.add_argument("--model", choices=["b1", "b2"], required=True)
    parser.add_argument(
        "--backend", choices=["blip", "qwen25", "paligemma2"],
        default="qwen25",
    )
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--min-pixels", type=int, default=None)
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--stratified-limit", type=int, default=None)
    parser.add_argument("--stratified-seed", type=int, default=42)
    parser.add_argument("--output", default="results_mc.json")
    parser.add_argument("--predictions-output", default=None)
    args = parser.parse_args()

    config = ConfigB()
    lora_path = None
    if args.model == "b2":
        lora_path = args.lora_path or resolve_default_lora(args.backend)
    if args.model_name:
        model_name = args.model_name
    elif args.backend == "qwen25":
        model_name = config.model.qwen_model_name
    elif args.backend == "paligemma2":
        model_name = (
            config.model.paligemma_model_name
            if lora_path
            else config.model.paligemma_mix_model_name
        )
    else:
        model_name = config.model.model_name

    rows = read_jsonl(args.mc_data)
    if args.stratified_limit is not None:
        rows = select_stratified_rows(
            rows,
            args.stratified_limit,
            args.stratified_seed,
        )
    elif args.limit is not None:
        rows = rows[:args.limit]
    print(f"Loaded MC rows: {len(rows)}")

    model_b = VQAModelB(
        model_name=model_name,
        backend=args.backend,
        load_in_4bit=args.load_in_4bit,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    if lora_path:
        model_b.load_lora(lora_path)

    predictions = []
    total_time = 0.0
    batch_size = max(1, args.eval_batch_size)
    for start_idx in tqdm(range(0, len(rows), batch_size), desc="Evaluating MC"):
        batch = rows[start_idx:start_idx + batch_size]
        prompts = [build_prompt(row) for row in batch]
        images = [row["image"] for row in batch]

        start = time.time()
        raw_outputs = model_b.inference_batch(
            images,
            prompts,
            max_new_tokens=args.max_new_tokens,
        )
        total_time += time.time() - start

        for row, raw_output in zip(batch, raw_outputs):
            selected_label = parse_choice(raw_output, row["choices"])
            selected_text = None
            for choice in row["choices"]:
                if choice["label"] == selected_label:
                    selected_text = choice["text"]
                    break

            out = dict(row)
            out["raw_output"] = raw_output
            out["selected_label"] = selected_label
            out["selected_text"] = selected_text
            out["is_correct"] = selected_label == row["correct_label"]
            predictions.append(out)

    result_key = f"{args.model.upper()}_{args.backend}_MC"
    results = {
        result_key: summarize(predictions),
    }
    if predictions:
        results[result_key]["avg_inference_ms"] = (
            total_time / len(predictions)
        ) * 1000

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Results saved: {args.output}")

    if args.predictions_output:
        with open(args.predictions_output, "w", encoding="utf-8") as f:
            for row in predictions:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Predictions saved: {args.predictions_output}")

    del model_b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
