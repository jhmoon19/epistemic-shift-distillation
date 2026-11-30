"""Does a large teacher shift mean a useful training signal?

ESD weights each (original, variant) pair by w = 1 + gamma * JSD, assuming that a larger
teacher shift is more informative. This script checks that assumption on the training pairs
of a few-shot split. For every pair whose original the teacher classifies correctly, it asks
whether the teacher's top-1 on the variant matches the variant's reassigned label:

    label changed    teacher predicts the new label        -> successful adaptation
                     teacher does not                      -> failed adaptation
    label preserved  teacher still predicts the label      -> successful preservation
                     teacher moves to another label        -> failed preservation (unwanted shift)

If JSD only measured useful change, failed preservation would have low JSD. It does not.

    python -m src.analysis.jsd_direction --dataset banking77 --k_shot 1
    python -m src.analysis.jsd_direction --dataset sst5 --k_shot 8
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.student.data import label_lookup, load_or_create_split, load_source_dataset, load_teacher_cache


def training_pairs(split, cache, class_names):
    to_id = label_lookup(class_names)
    rows = []
    for text, label in zip(split["text"], split["label"]):
        entry = cache.get(text)
        if entry is None:
            continue
        p_original = np.asarray(entry["prob_original"], dtype=float)
        for configuration, items in entry["jsd_metrics"].items():
            for item, pseudo in zip(items, entry["pseudo_labels"][configuration]):
                variant_label = to_id(pseudo["label"])
                p_variant = np.asarray(item["prob_perturbed"], dtype=float)
                rows.append({
                    "configuration": configuration,
                    "label_changed": variant_label != label,
                    "jsd": float(item["jsd"]),
                    "source_correct": int(p_original.argmax()) == label,
                    "variant_correct": int(p_variant.argmax()) == variant_label,
                })
    return pd.DataFrame(rows)


def summarise(pairs):
    pairs = pairs[pairs["source_correct"]]
    rows = []
    for changed in (True, False):
        group = pairs[pairs["label_changed"] == changed]
        for correct in (True, False):
            cell = group[group["variant_correct"] == correct]
            rows.append({
                "label": "changed" if changed else "preserved",
                "teacher": "success" if correct else "failure",
                "n_pairs": len(cell),
                "share": len(cell) / len(group),
                "mean_jsd": cell["jsd"].mean(),
            })
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["banking77", "sst5"])
    p.add_argument("--k_shot", type=int, required=True)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--split_dir", default="splits")
    p.add_argument("--teacher_cache", default=None, help="defaults to data/teacher/<dataset>_train.jsonl")
    p.add_argument("--output_dir", default="results/analysis")
    args = p.parse_args()

    dataset, cfg = load_source_dataset(args.dataset)
    cache = load_teacher_cache(args.teacher_cache or f"data/teacher/{args.dataset}_train.jsonl")
    train_split, _ = load_or_create_split(dataset, cfg, args.dataset, cache, args.k_shot,
                                          args.split_seed, args.split_dir)

    pairs = training_pairs(train_split, cache, cfg["classes"])
    table = summarise(pairs)
    print(f"{args.dataset} k={args.k_shot}: {len(pairs)} training pairs, "
          f"{int(pairs['source_correct'].sum())} with a correctly classified original")
    print(table.to_string(index=False, float_format="%.3f"))

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.insert(0, "dataset", args.dataset)
    table.to_csv(out / f"jsd_direction_{args.dataset}_k{args.k_shot}.csv", index=False)


if __name__ == "__main__":
    main()
