"""Rule-based filtering of generated variants.

Drops variants that are malformed, identical to the seed, or missing an operator declared in
their tag. A missing "->" after a closed tag is repaired instead of dropped.

    python -m src.cda.filter_cda --dataset banking77 --split train

Kept: banking77 63,254 (train) / 4,764 (test), sst5 20,549 (train) / 4,120 (test).
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path


def declared_roots(tag):
    """'[NEG: not | EPI: maybe] ' -> ['not', 'maybe']"""
    if " | " in tag:
        return [p.split(":")[-1].strip() for p in tag.replace("[", "").replace("]", "").split("|")]
    return [r.strip() for r in re.findall(r"\[(?:NEG|CON|EPI):\s*([^\|\]]+)", tag)]


def filter_records(records):
    stats = Counter()
    filtered = []
    for item in records:
        seed = item["original_text"].strip().lower()
        kept_by_combo = {}
        for combo, variants in item["augmentations"].items():
            kept = []
            for v in variants:
                stats["generated"] += 1
                if "->" not in v:
                    if "]" not in v:
                        stats["malformed"] += 1
                        continue
                    v = re.sub(r"\]\s*", "] -> ", v, count=1)
                    stats["repaired"] += 1

                tag, sentence = v.split("->", 1)
                sentence = sentence.strip().lower()
                if sentence == seed:
                    stats["identical_to_seed"] += 1
                elif any(r.lower() not in sentence for r in declared_roots(tag)):
                    stats["missing_operator"] += 1
                else:
                    kept.append(v)
                    stats["kept"] += 1
            if kept:
                kept_by_combo[combo] = kept
        filtered.append({"id": item["id"], "intent_name": item["intent_name"],
                         "original_text": item["original_text"], "augmentations": kept_by_combo})
    return filtered, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["banking77", "sst5"], required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--in-dir", type=Path, default=Path("data/cda/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/cda/filtered"))
    args = parser.parse_args()

    name = f"{args.dataset}_{args.split}.json"
    filtered, stats = filter_records(json.loads((args.in_dir / name).read_text(encoding="utf-8")))
    for k in ["generated", "repaired", "malformed", "identical_to_seed", "missing_operator", "kept"]:
        print(f"{k:>18}: {stats[k]:,}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / name).write_text(json.dumps(filtered, indent=4, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
