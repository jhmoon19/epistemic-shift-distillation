"""Data for student training: few-shot splits, the teacher cache and per-method training records.

Training records per method (all labels of originals come from the source dataset):

    ce           originals                                   gold label
    kd_original  originals                                   gold label + teacher P(y|x)
    cda_ce       originals and variants, as separate rows    gold / reassigned label
    cda_kd       originals and variants, as separate rows    gold / reassigned label + teacher P(y|x)
    esd          (original, variant) pairs                   gold label + both teacher distributions + JSD

An original without a teacher record is trained on with a one-hot teacher target. Under ESD,
an original without retained variants becomes an identity pair (x, x) with JSD 0.
"""
import json
import math
import random
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import Dataset

from src.labels import BANKING77_INTENTS, SST5_LABELS

DATASETS = {
    "banking77": {"hf_id": "PolyAI/banking77", "validation_split": None, "classes": BANKING77_INTENTS},
    "sst5": {"hf_id": "SetFit/sst5", "validation_split": "validation", "classes": SST5_LABELS},
}


def load_source_dataset(name):
    cfg = DATASETS[name]
    dataset = load_dataset(cfg["hf_id"])
    if name == "banking77":
        assert dataset["train"].features["label"].names == BANKING77_INTENTS
    return dataset, cfg


def load_teacher_cache(path):
    """One record per original text, as written by src.teacher.extract_teacher_signal."""
    cache = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                cache[record["original_text"]] = record
    return cache


def has_variants(record):
    return any(len(items) > 0 for items in record.get("jsd_metrics", {}).values())


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def few_shot_split(dataset, cfg, cda_texts, k, seed):
    """k training and k validation originals per class.

    Training originals with retained CDA variants are drawn first, so that the CDA-based
    methods see as many variants as the budget allows; any shortfall is filled from the
    remaining originals. All methods share the same split for a given (k, seed).
    """
    rng = random.Random(seed)
    train = dataset["train"]
    by_label = {c: [] for c in range(len(cfg["classes"]))}
    for i, label in enumerate(train["label"]):
        by_label[label].append(i)

    val_by_label = None
    if cfg["validation_split"]:
        val_by_label = {c: [] for c in by_label}
        for i, label in enumerate(dataset[cfg["validation_split"]]["label"]):
            val_by_label[label].append(i)

    texts = train["text"]
    train_idx, val_idx = [], []
    for c, indices in by_label.items():
        cda = [i for i in indices if texts[i] in cda_texts]
        rest = [i for i in indices if texts[i] not in cda_texts]
        rng.shuffle(cda)
        rng.shuffle(rest)
        n_cda = min(len(cda), k)
        train_idx += cda[:n_cda] + rest[:k - n_cda]

        if val_by_label is not None:
            candidates = list(val_by_label[c])
        else:  # Banking77 has no validation split: hold out from the unused training originals
            candidates = cda[n_cda:] + rest[k - n_cda:]
        rng.shuffle(candidates)
        val_idx += candidates[:k]
    return train_idx, val_idx


def full_data_split(dataset, cfg, seed, val_ratio):
    """All training data. Banking77 holds out a stratified `val_ratio` of train for validation."""
    if cfg["validation_split"]:
        return list(range(len(dataset["train"]))), list(range(len(dataset[cfg["validation_split"]])))

    rng = random.Random(seed)
    by_label = {c: [] for c in range(len(cfg["classes"]))}
    for i, label in enumerate(dataset["train"]["label"]):
        by_label[label].append(i)
    train_idx, val_idx = [], []
    for indices in by_label.values():
        indices = list(indices)
        rng.shuffle(indices)
        n_val = max(1, int(round(len(indices) * val_ratio)))
        val_idx += indices[:n_val]
        train_idx += indices[n_val:]
    return train_idx, val_idx


def load_or_create_split(dataset, cfg, name, cache, k, seed, split_dir, val_ratio=0.1):
    """Splits are saved once and reused, so every method is trained on identical data."""
    path = Path(split_dir) / f"{name}_{'full' if k == 0 else f'k{k}'}_seed{seed}.json"
    if path.exists():
        split = json.loads(path.read_text())
        train_idx, val_idx = split["train_indices"], split["validation_indices"]
    else:
        if k > 0:
            cda_texts = {text for text, record in cache.items() if has_variants(record)}
            train_idx, val_idx = few_shot_split(dataset, cfg, cda_texts, k, seed)
        else:
            train_idx, val_idx = full_data_split(dataset, cfg, seed, val_ratio)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"train_indices": train_idx, "validation_indices": val_idx}))

    val_source = dataset[cfg["validation_split"] or "train"]
    return dataset["train"].select(train_idx), val_source.select(val_idx)


# ---------------------------------------------------------------------------
# Training records
# ---------------------------------------------------------------------------
def probabilities(values):
    p = torch.as_tensor(values, dtype=torch.float32)
    return p / p.sum()


def one_hot(label, num_labels):
    p = torch.zeros(num_labels, dtype=torch.float32)
    p[label] = 1.0
    return p


def clipped_jsd(value):
    return min(max(float(value), 0.0), math.log(2.0))


def label_lookup(class_names):
    """Map reassigned label names to class ids (exact match, then case/punctuation-insensitive)."""
    canonical = lambda s: "".join(ch for ch in str(s).strip().casefold() if ch.isalnum())
    exact = {name: i for i, name in enumerate(class_names)}
    loose = {canonical(name): i for i, name in enumerate(class_names)}
    return lambda name: exact[name] if name in exact else loose[canonical(name)]


def original_records(split, cache, num_labels, use_teacher):
    records = []
    for text, label in zip(split["text"], split["label"]):
        record = {"text": text, "label": label}
        if use_teacher:
            entry = cache.get(text)
            record["teacher"] = probabilities(entry["prob_original"]) if entry else one_hot(label, num_labels)
        records.append(record)
    return records


def pointwise_records(split, cache, class_names, use_teacher):
    """Originals and their variants as independent rows; variants use the reassigned label."""
    to_id = label_lookup(class_names)
    records = []
    for text, label in zip(split["text"], split["label"]):
        entry = cache.get(text)
        original = {"text": text, "label": label}
        if use_teacher:
            original["teacher"] = probabilities(entry["prob_original"]) if entry else one_hot(label, len(class_names))
        records.append(original)
        if entry is None:
            continue
        for combo, items in entry["jsd_metrics"].items():
            for item, pseudo in zip(items, entry["pseudo_labels"][combo]):
                variant = {"text": item["clean_text"], "label": to_id(pseudo["label"])}
                if use_teacher:
                    variant["teacher"] = probabilities(item["prob_perturbed"])
                records.append(variant)
    return records


def pair_records(split, cache, num_labels):
    """(original, variant) pairs for ESD; both endpoints are supervised by the teacher."""
    records = []
    for text, label in zip(split["text"], split["label"]):
        entry = cache.get(text)
        pairs = []
        if entry is not None:
            p_original = probabilities(entry["prob_original"])
            for items in entry["jsd_metrics"].values():
                for item in items:
                    pairs.append({"text": text, "variant_text": item["clean_text"], "label": label,
                                  "teacher": p_original, "teacher_variant": probabilities(item["prob_perturbed"]),
                                  "jsd": clipped_jsd(item["jsd"])})
        if not pairs:  # identity pair: the original is still trained on, with its gold label as target
            target = one_hot(label, num_labels)
            pairs.append({"text": text, "variant_text": text, "label": label,
                          "teacher": target, "teacher_variant": target, "jsd": 0.0})
        records += pairs
    return records


def build_training_records(method, split, cache, class_names):
    num_labels = len(class_names)
    if method == "ce":
        return original_records(split, cache, num_labels, use_teacher=False)
    if method == "kd_original":
        return original_records(split, cache, num_labels, use_teacher=True)
    if method == "cda_ce":
        return pointwise_records(split, cache, class_names, use_teacher=False)
    if method == "cda_kd":
        return pointwise_records(split, cache, class_names, use_teacher=True)
    if method == "esd":
        return pair_records(split, cache, num_labels)
    raise ValueError(method)


class EncodedDataset(Dataset):
    """Tokenises `text` (and `variant_text` for ESD pairs) once and stores everything as tensors."""

    def __init__(self, records, tokenizer, max_length):
        encode = lambda texts: tokenizer(texts, truncation=True, padding="max_length",
                                         max_length=max_length, return_tensors="pt")
        enc = encode([r["text"] for r in records])
        self.tensors = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                        "labels": torch.tensor([r["label"] for r in records], dtype=torch.long)}
        if "teacher" in records[0]:
            self.tensors["teacher"] = torch.stack([r["teacher"] for r in records])
        if "variant_text" in records[0]:
            enc = encode([r["variant_text"] for r in records])
            self.tensors["variant_input_ids"] = enc["input_ids"]
            self.tensors["variant_attention_mask"] = enc["attention_mask"]
            self.tensors["teacher_variant"] = torch.stack([r["teacher_variant"] for r in records])
            self.tensors["jsd"] = torch.tensor([r["jsd"] for r in records], dtype=torch.float32)

    def __len__(self):
        return len(self.tensors["labels"])

    def __getitem__(self, i):
        return {key: value[i] for key, value in self.tensors.items()}
