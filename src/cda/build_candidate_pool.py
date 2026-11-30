"""Build the operator-free candidate pool that CDA seeds are sampled from.

A sentence is kept only if it contains no NEG / CON / EPI marker, so every seed starts as a
plain assertion and the inserted operator is the only change.

    python -m src.cda.build_candidate_pool --dataset banking77 --split train

Pool sizes: banking77 5,751 (train) / 1,886 (test), sst5 5,188 (train) / 1,361 (test).
"""
import argparse
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from src.cda.operators import OPERATOR_PATTERNS, find_operator_roots

HF_IDS = {"banking77": "PolyAI/banking77", "sst5": "SetFit/sst5"}
LABEL_COLS = {"banking77": "intent_name", "sst5": "label_text"}

# Test seeds are sampled at exactly 3 per intent, but the three "declined_*" intents describe
# an inherently negative event and have only 0, 1 and 2 operator-free test queries.
# They are topped up with these hand-picked queries (one NEG marker each).
MANUAL_TOPUP = {
    ("banking77", "test"): [
        "I want to know why I have been unable to withdrawn funds.",
        "Why did the ATM machine fail to give me a cash withdrawal?",
        "My ATM transaction was unsuccessful.",
        "My card was rejected at the store for some reason, can you look into this for me?",
        "I tried using my card and it kept getting declined, Why?",
        "I am getting continuous failure for all my transfers. I have cross checked each "
        "recipient detail again and again and everything is correct.",
    ],
}


def load_split(dataset, split, hf_id=None):
    ds = load_dataset(hf_id or HF_IDS[dataset])
    df = ds[split].to_pandas()
    if dataset == "banking77":
        names = ds[split].features["label"].names
        df["intent_name"] = df["label"].apply(lambda i: names[i])
    return df


def build_pool(df, topup=None):
    df = df.copy()
    for family in OPERATOR_PATTERNS:
        df[f"{family.lower()}_matches"] = df["text"].apply(lambda t, f=family: find_operator_roots(t, f))
    has_operator = df["neg_matches"].notna() | df["con_matches"].notna() | df["epi_matches"].notna()

    pool = df[~has_operator]
    if topup:
        pool = pd.concat([pool, df.set_index("text").loc[topup].reset_index()[df.columns]])
    pool = pool.copy()
    pool["char_len"] = pool["text"].str.len()
    pool["word_len"] = pool["text"].str.split().str.len()
    return pool, df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=HF_IDS, required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/candidate_pool"))
    args = parser.parse_args()

    df = load_split(args.dataset, args.split)
    pool, df = build_pool(df, MANUAL_TOPUP.get((args.dataset, args.split)))

    n = len(df)
    for family in OPERATOR_PATTERNS:
        k = df[f"{family.lower()}_matches"].notna().sum()
        print(f"{family}: {k:,}/{n:,} ({k / n:.1%})")
    print(f"pool: {len(pool):,}/{n:,} ({len(pool) / n:.1%}), "
          f"{pool[LABEL_COLS[args.dataset]].nunique()} classes")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pool.to_csv(args.out_dir / f"{args.dataset}_{args.split}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
