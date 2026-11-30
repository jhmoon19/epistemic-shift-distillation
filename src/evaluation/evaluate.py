"""Evaluate a trained student on the three test sets.

- Original: the official test split.
- Natural Challenge: official test sentences that already contain a NEG / CON / EPI marker,
  grouped by how many operator families they contain (L1-L3). Detected with src/cda/operators.py.
- Generated CDA: operator-inserted variants of held-out test seeds with their reassigned labels.

    python -m src.evaluation.evaluate --dataset banking77 \
        --checkpoint outputs/esd_banking77_k1_seed104/best_model --out results/runs/esd_banking77_k1_seed104
    python -m src.evaluation.evaluate --dataset banking77 --teacher --out results/teacher/banking77

Writes per-example predictions and metrics.csv (accuracy, macro-F1 over all classes, and macro-F1
over the classes present in the slice, which is used for the smaller L1-L3 slices).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from src.cda.operators import OPERATOR_PATTERNS, find_operator_roots
from src.student.data import DATASETS, label_lookup, load_source_dataset


def challenge_level(text):
    """'L1'-'L3' = number of operator families in the sentence; None if it has no operator."""
    n = sum(find_operator_roots(text, family) is not None for family in OPERATOR_PATTERNS)
    return f"L{n}" if n else None


def load_cda_test(path, class_names):
    to_id = label_lookup(class_names)
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        for combo, preds in record["pseudo_labels"].items():
            for p in preds:
                rows.append({"text": p["text"].split("->", 1)[-1].strip(), "label": to_id(p["label"]),
                             "level": combo[:2], "configuration": combo, "source_text": record["original_text"]})
    return pd.DataFrame(rows)


@torch.inference_mode()
def predict(model, tokenizer, texts, device, batch_size=64, max_length=64):
    predictions = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], truncation=True, padding="max_length",
                        max_length=max_length, return_tensors="pt").to(device)
        predictions += model(**enc).logits.argmax(dim=-1).cpu().tolist()
    return np.array(predictions)


@torch.inference_mode()
def predict_teacher(teacher, texts):
    """Zero-shot teacher: argmax over the class-index logits, one sentence at a time."""
    return np.array([int(teacher.class_logits(teacher.forward(teacher.encode([t]))).argmax()) for t in texts])


def metrics(labels, predictions, num_labels):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    return {
        "n": len(labels),
        "accuracy": float((labels == predictions).mean()),
        "macro_f1": f1_score(labels, predictions, labels=np.arange(num_labels), average="macro", zero_division=0),
        "macro_f1_present": f1_score(labels, predictions, labels=np.unique(labels), average="macro", zero_division=0),
    }


def slice_metrics(test, cda, num_labels):
    """test: text/label/prediction/challenge_level; cda: text/label/prediction/level."""
    slices = {"original": test, "challenge_all": test[test.challenge_level.notna()], "cda_all": cda}
    for level in ("L1", "L2", "L3"):
        slices[f"challenge_{level.lower()}"] = test[test.challenge_level == level]
        slices[f"cda_{level.lower()}"] = cda[cda.level == level]
    rows = [{"slice": name, **metrics(df.label, df.prediction, num_labels)} for name, df in slices.items()]
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--checkpoint", help="best_model directory written by src.student.train")
    parser.add_argument("--teacher", action="store_true", help="evaluate the zero-shot Llama-3.3-70B teacher instead")
    parser.add_argument("--cda_test", default=None, help="defaults to data/cda/relabelled/<dataset>_test.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dataset, cfg = load_source_dataset(args.dataset)
    class_names = cfg["classes"]
    if args.teacher:
        from src.evaluation.benchmark import Teacher

        teacher = Teacher(args.dataset)
        run = lambda texts: predict_teacher(teacher, texts)
    else:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint, trust_remote_code=True,
                                                                   torch_dtype=torch.float32).to(device).eval()
        run = lambda texts: predict(model, tokenizer, texts, device)

    test = pd.DataFrame({"text": dataset["test"]["text"], "label": dataset["test"]["label"]})
    test["challenge_level"] = test.text.apply(challenge_level)
    cda = load_cda_test(args.cda_test or f"data/cda/relabelled/{args.dataset}_test.jsonl", class_names)
    test["prediction"] = run(test.text.tolist())
    cda["prediction"] = run(cda.text.tolist())

    args.out.mkdir(parents=True, exist_ok=True)
    test.to_csv(args.out / "predictions_test.csv", index=False)
    cda.to_csv(args.out / "predictions_cda.csv", index=False)
    result = slice_metrics(test, cda, len(class_names))
    result.to_csv(args.out / "metrics.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
