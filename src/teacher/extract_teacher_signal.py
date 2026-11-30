"""Teacher signal extraction with Llama-3.3-70B-Instruct (4-bit NF4).

For every original x and each of its CDA variants x~, the teacher's full class distribution is
read from the next-token logits of the class-index tokens (no decoding), and the predictive
shift between the two is measured with the Jensen-Shannon divergence (natural log, so
0 <= JSD <= ln 2). Distributions are computed once and cached for distillation.

    python -m src.teacher.extract_teacher_signal --dataset banking77

Requires access to meta-llama/Llama-3.3-70B-Instruct (HF_TOKEN or `huggingface-cli login`).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import jensenshannon
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.labels import BANKING77_INTENTS, SST5_LABELS

MODEL_ID = "meta-llama/Llama-3.3-70B-Instruct"

DATASETS = {
    "banking77": {
        # "Refund_not_showing_up" -> "refund_not_showing_up", "reverted_card_payment?" -> "reverted_card_payment"
        "classes": [c.lower().replace("?", "") for c in BANKING77_INTENTS],
        "task": "Classify the following banking user query",
        "prefix": "Query",
    },
    "sst5": {
        "classes": SST5_LABELS,
        "task": "Classify the sentiment of the following movie review",
        "prefix": "Review",
    },
}


def system_prompt(dataset):
    cfg = DATASETS[dataset]
    menu = "\n".join(f"{i}: {c}" for i, c in enumerate(cfg["classes"]))
    return (f"{cfg['task']} into exactly one of these index numbers:\n{menu}\n\n"
            "Output ONLY the exact corresponding integer index number and nothing else.")


class Teacher:
    def __init__(self, dataset):
        cfg = DATASETS[dataset]
        token = os.environ.get("HF_TOKEN")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=token)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            ),
            device_map="auto",
            token=token,
        )
        self.system_prompt = system_prompt(dataset)
        self.prefix = cfg["prefix"]

        # Every class index ("0" ... "76") must be a single token.
        self.class_token_ids = []
        for i in range(len(cfg["classes"])):
            ids = self.tokenizer.encode(str(i), add_special_tokens=False)
            assert len(ids) == 1, f"index {i} is not a single token"
            self.class_token_ids.append(ids[0])

    @torch.no_grad()
    def distribution(self, text):
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"{self.prefix}: {text}\nIndex:"}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        logits = self.model(**inputs).logits[0, -1, :]
        class_logits = torch.tensor([logits[t].item() for t in self.class_token_ids], dtype=torch.float32)
        return F.softmax(class_logits, dim=0).numpy()


def jsd(p, q):
    """Jensen-Shannon divergence (scipy returns the JS distance, i.e. its square root)."""
    d = jensenshannon(p, q)
    return 0.0 if np.isnan(d) else float(d ** 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--in-dir", type=Path, default=Path("data/cda/relabelled"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/teacher"))
    args = parser.parse_args()

    in_path = args.in_dir / f"{args.dataset}_train.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.dataset}_train.jsonl"

    # Resume: skip originals that are already in the output file.
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    records = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"{len(records):,} originals, {len(done):,} already done")

    teacher = Teacher(args.dataset)
    with out_path.open("a", encoding="utf-8") as out:
        for record in tqdm(records):
            if record["id"] in done:
                continue
            try:
                p = teacher.distribution(record["original_text"])
            except Exception as e:
                print(f"[{record['id']}] {e}")
                continue

            metrics = {}
            for combo, variants in record["augmentations"].items():
                metrics[combo] = []
                for raw in variants:
                    text = raw.split(" -> ", 1)[1] if " -> " in raw else raw
                    try:
                        q = teacher.distribution(text)
                    except Exception as e:
                        print(f"[{record['id']} {combo}] {e}")
                        continue
                    metrics[combo].append({"raw_text": raw, "clean_text": text,
                                           "jsd": jsd(p, q), "prob_perturbed": q.tolist()})

            record["prob_original"] = p.tolist()
            record["jsd_metrics"] = metrics
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
