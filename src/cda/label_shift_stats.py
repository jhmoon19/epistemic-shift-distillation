"""Label-shift statistics of the relabelled variants (overall, per level, per configuration).

    python -m src.cda.label_shift_stats --dataset sst5 --split train

Shift rate: banking77 27.20% (train) / 29.11% (test), sst5 58.57% (train) / 61.31% (test).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def load_pairs(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        for combo, preds in item["pseudo_labels"].items():
            rows += [{"combo": combo, "level": combo[:2], "original": item["intent_name"],
                      "reassigned": p["label"]} for p in preds]
    df = pd.DataFrame(rows)
    df["shifted"] = df["original"] != df["reassigned"]
    return df


def summarise(df, top_n=5):
    shifted = df[df["shifted"]]
    pct = lambda s: (s * 100).round(2).to_dict()
    return {
        "n_variants": len(df),
        "n_shifted": len(shifted),
        "shift_rate": round(df["shifted"].mean() * 100, 2),
        "by_level": pct(df.groupby("level")["shifted"].mean()),
        "by_combo": pct(df.groupby("combo")["shifted"].mean().sort_values(ascending=False)),
        "top_transitions": [
            {"from": a, "to": b, "count": n, "share": round(n / len(shifted) * 100, 2)}
            for (a, b), n in Counter(zip(shifted["original"], shifted["reassigned"])).most_common(top_n)
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["banking77", "sst5"], required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--in-dir", type=Path, default=Path("data/cda/relabelled"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/cda"))
    args = parser.parse_args()

    summary = summarise(load_pairs(args.in_dir / f"{args.dataset}_{args.split}.jsonl"))
    print(json.dumps(summary, indent=2))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"label_shift_{args.dataset}_{args.split}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
