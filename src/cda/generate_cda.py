"""Generate factuality-operator variants of seed sentences with the OpenAI API.

Seven operator configurations x 3 variants = 21 candidates per seed. L1 uses GPT-5.4-mini,
L2/L3 use GPT-5.5. Each request covers 3 seeds and shows 10 randomly sampled roots per
operator family (prompts in `prompts/`). Train and test go through the same procedure;
only the number of seeds per class differs.

    python -m src.cda.generate_cda --dataset sst5 --split train

Output: one record per seed, variants formatted as "[NEG: <root> | CON: <root>] -> <sentence>".
"""
import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.cda.operators import OPERATOR_ROOTS

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"

COMBINATIONS = {
    "L1_NEG": (["NEG"], "[NEG: ...]"),
    "L1_CON": (["CON"], "[CON: ...]"),
    "L1_EPI": (["EPI"], "[EPI: ...]"),
    "L2_NEG_CON": (["NEG", "CON"], "[NEG: ... | CON: ...]"),
    "L2_CON_EPI": (["CON", "EPI"], "[CON: ... | EPI: ...]"),
    "L2_EPI_NEG": (["EPI", "NEG"], "[EPI: ... | NEG: ...]"),
    "L3_NEG_CON_EPI": (["NEG", "CON", "EPI"], "[NEG: ... | CON: ... | EPI: ...]"),
}
MODELS = {"L1": "gpt-5.4-mini", "L2": "gpt-5.5", "L3": "gpt-5.5"}
MAX_TOKENS = {"L1": 3000, "L2": 6000, "L3": 8000}  # headroom for reasoning tokens
N_ROOTS_SHOWN = 10
BATCH_SIZE = 3

SEEDS_PER_CLASS = {
    ("banking77", "train"): 45,  # capped -> 3,046 seeds
    ("banking77", "test"): 3,    # 231 seeds
    ("sst5", "train"): 200,      # 1,000 seeds
    ("sst5", "test"): 40,        # 200 seeds
}

DATASETS = {
    "banking77": {"label_col": "intent_name", "noun": "banking queries"},
    "sst5": {"label_col": "label_text", "noun": "reviews"},
}


def sample_seeds(pool, label_col, per_class, random_state=42):
    groups = [g.sample(n=min(len(g), per_class), random_state=random_state)
              for _, g in pool.groupby(label_col)]
    return pd.concat(groups).reset_index(drop=True)


def build_system_prompt(template, combo, rng):
    families, tag_format = COMBINATIONS[combo]
    operator_lists = ""
    for family in families:
        roots = OPERATOR_ROOTS[family]
        operator_lists += f"\n- {family} Allowed List: {rng.sample(roots, min(N_ROOTS_SHOWN, len(roots)))}"
    return (template.replace("<COMBO_NAME>", combo)
                    .replace("<OPERATOR_LISTS>", operator_lists)
                    .replace("<TAG_FORMAT>", tag_format))


def build_user_message(batch, noun):
    items = [{"id": int(i), "text": row["text"]} for i, row in batch.iterrows()]
    return f"Process the following batch of {len(batch)} {noun}:\n{json.dumps(items, indent=2)}"


def generate(client, combo, system_prompt, user_message, usage, lock):
    level = combo[:2]
    try:
        response = client.chat.completions.create(
            model=MODELS[level],
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": user_message}],
            response_format={"type": "json_object"},
            max_completion_tokens=MAX_TOKENS[level],
            temperature=1.0,
        )
        choice = response.choices[0]
        content = (choice.message.content or "").strip()
        if choice.finish_reason != "stop" or not content:
            print(f"[{combo}] skipped batch (finish_reason={choice.finish_reason})")
            return []
        results = json.loads(content).get("results", [])
        with lock:
            usage[combo]["prompt_tokens"] += response.usage.prompt_tokens
            usage[combo]["completion_tokens"] += response.usage.completion_tokens
        return [{"id": r["id"], "variations": [v.strip() for v in r.get("variations", [])]}
                for r in results]
    except Exception as e:  # failed batches stay empty and are dropped later
        print(f"[{combo}] {e}")
        return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--pool-dir", type=Path, default=Path("data/candidate_pool"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/cda/raw"))
    parser.add_argument("--seed", type=int, default=None, help="seed for the sampled root lists")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    from openai import OpenAI
    client = OpenAI()  # reads OPENAI_API_KEY

    cfg = DATASETS[args.dataset]
    template = (PROMPT_DIR / f"cda_generation_{args.dataset}.txt").read_text(encoding="utf-8").strip()
    rng = random.Random(args.seed)

    pool = pd.read_csv(args.pool_dir / f"{args.dataset}_{args.split}.csv")
    seeds = sample_seeds(pool, cfg["label_col"], SEEDS_PER_CLASS[(args.dataset, args.split)])
    batches = [seeds.iloc[i:i + BATCH_SIZE] for i in range(0, len(seeds), BATCH_SIZE)]
    print(f"{len(seeds):,} seeds, {len(batches):,} batches")

    # `intent_name` is used as the label key for both datasets so later steps can share code.
    records = {int(i): {"id": int(i), "original_text": row["text"],
                        "intent_name": row[cfg["label_col"]], "augmentations": {}}
               for i, row in seeds.iterrows()}
    usage = {c: {"prompt_tokens": 0, "completion_tokens": 0} for c in COMBINATIONS}
    lock = threading.Lock()

    for combo in COMBINATIONS:
        jobs = [(build_system_prompt(template, combo, rng), build_user_message(b, cfg["noun"]))
                for b in batches]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            outputs = list(tqdm(ex.map(lambda job: generate(client, combo, *job, usage, lock), jobs),
                                total=len(jobs), desc=combo))
        for out in outputs:
            for item in out:
                if item["id"] in records:
                    records[item["id"]]["augmentations"][combo] = item["variations"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset}_{args.split}"
    (args.out_dir / f"{stem}.json").write_text(
        json.dumps(list(records.values()), indent=4, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / f"{stem}_usage.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
