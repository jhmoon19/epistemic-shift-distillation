"""Fine-tune a NeoBERT student with one of the five compared objectives.

    python -m src.student.train --method esd --dataset banking77 --k_shot 1 --seed 104 --preset
    python -m src.student.train --method esd --dataset banking77 --k_shot 1 --seed 104 --preset --gamma 0

--preset fills unspecified hyperparameters from configs/final.json (dissertation Table B.1).
--k_shot 0 trains on the full training set. The checkpoint with the best validation macro-F1 is kept.
"""
import argparse
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.student import losses
from src.student.data import (EncodedDataset, build_training_records, load_or_create_split,
                              load_source_dataset, load_teacher_cache)

MODEL_NAME = "chandar-lab/NeoBERT"
MODEL_REVISION = "5424c8efeea6491b151d62dee55a752165407430"
METHODS = ["ce", "kd_original", "cda_ce", "cda_kd", "esd"]
DISTILLATION_METHODS = {"kd_original", "cda_kd", "esd"}
PRESETS = Path(__file__).resolve().parents[2] / "configs" / "final.json"
DEFAULTS = {"alpha_init": 0.0, "temperature_init": 1.0, "gamma": 0.0, "patience": 10}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def training_loss(method, model, batch, autocast, alpha, temperature, gamma):
    with autocast():  # forward passes in bf16; losses are computed in fp32
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        if method == "esd":
            variant_logits = model(input_ids=batch["variant_input_ids"],
                                   attention_mask=batch["variant_attention_mask"]).logits
    if method == "ce":
        return losses.ce_loss(logits, batch["labels"])
    if method == "cda_ce":
        return losses.cda_ce_loss(logits, batch["labels"])
    if method == "kd_original":
        return losses.kd_original_loss(logits, batch["labels"], batch["teacher"], alpha, temperature)
    if method == "cda_kd":
        return losses.cda_kd_loss(logits, batch["labels"], batch["teacher"], alpha, temperature)
    return losses.esd_loss(logits, variant_logits, batch["labels"], batch["teacher"],
                           batch["teacher_variant"], batch["jsd"], alpha, temperature, gamma)


@torch.inference_mode()
def evaluate(model, loader, device, autocast, num_labels):
    model.eval()
    predictions, labels = [], []
    for batch in loader:
        with autocast():
            logits = model(input_ids=batch["input_ids"].to(device),
                           attention_mask=batch["attention_mask"].to(device)).logits
        predictions += logits.argmax(dim=-1).cpu().tolist()
        labels += batch["labels"].tolist()
    macro_f1 = f1_score(labels, predictions, labels=np.arange(num_labels), average="macro", zero_division=0)
    return accuracy_score(labels, predictions), macro_f1


def train(args):
    set_seed(args.seed)
    split_seed = args.split_seed
    dataset, cfg = load_source_dataset(args.dataset)
    class_names = cfg["classes"]
    cache = load_teacher_cache(args.teacher_cache or f"data/teacher/{args.dataset}_train.jsonl")
    train_split, val_split = load_or_create_split(dataset, cfg, args.dataset, cache, args.k_shot,
                                                  split_seed, args.split_dir, args.val_ratio)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if args.precision == "bf16":
        autocast = lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    else:
        autocast = nullcontext

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, revision=args.model_revision,
                                              trust_remote_code=True)
    set_seed(args.seed)  # identical classification-head initialisation across methods
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, revision=args.model_revision, trust_remote_code=True, torch_dtype=torch.float32,
        num_labels=len(class_names), id2label=dict(enumerate(class_names)),
        label2id={name: i for i, name in enumerate(class_names)},
    ).to(device)

    records = build_training_records(args.method, train_split, cache, class_names)
    train_data = EncodedDataset(records, tokenizer, args.max_length)
    val_data = EncodedDataset([{"text": t, "label": y} for t, y in zip(val_split["text"], val_split["label"])],
                              tokenizer, args.max_length)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=generator,
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_data, batch_size=args.eval_batch_size, pin_memory=device.type == "cuda")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.98), eps=1e-6)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)

    budget = "full" if args.k_shot == 0 else f"k{args.k_shot}"
    name = args.method
    if args.method == "esd" and args.gamma == 0:
        name += "_gamma0"
    if args.method in DISTILLATION_METHODS and args.alpha_init == 0:
        name += "_alpha0"
    out_dir = Path(args.output_dir) / f"{name}_{args.dataset}_{budget}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.method} | {args.dataset} {budget} | {len(train_split):,} originals -> "
          f"{len(train_data):,} training records | {len(val_split):,} validation")

    best_f1, best_epoch, best_state, stale, history = -math.inf, -1, None, 0, []
    for epoch in range(args.epochs):
        alpha, temperature = 0.0, 1.0
        if args.method in DISTILLATION_METHODS:
            alpha, temperature = losses.distillation_schedule(epoch, args.epochs, args.alpha_init,
                                                              args.temperature_init)
        model.train()
        loss_sum, n_seen = 0.0, 0
        for batch in tqdm(train_loader, desc=f"epoch {epoch + 1}", leave=False):
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(args.method, model, batch, autocast, alpha, temperature, args.gamma)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(batch["labels"])
            n_seen += len(batch["labels"])

        val_acc, val_f1 = evaluate(model, val_loader, device, autocast, len(class_names))
        history.append({"epoch": epoch + 1, "alpha": alpha, "temperature": temperature,
                        "train_loss": loss_sum / n_seen, "val_accuracy": val_acc, "val_macro_f1": val_f1})
        print(f"epoch {epoch + 1:3d} | loss {loss_sum / n_seen:.4f} | val acc {val_acc:.4f} | val F1 {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, best_epoch, stale = val_f1, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stopping: no improvement for {args.patience} epochs")
                break

    model.to("cpu").load_state_dict(best_state)
    model.save_pretrained(out_dir / "best_model")
    tokenizer.save_pretrained(out_dir / "best_model")
    summary = {"config": vars(args), "best_epoch": best_epoch, "best_val_macro_f1": best_f1, "history": history}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"best epoch {best_epoch}, val macro-F1 {best_f1:.4f} -> {out_dir}")


def main():
    p = argparse.ArgumentParser(description="Train a NeoBERT student.")
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--dataset", choices=["banking77", "sst5"], required=True)
    p.add_argument("--k_shot", type=int, required=True, help="originals per class; 0 = full data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split_seed", type=int, default=42, help="seed of the data split (shared by all training seeds)")
    p.add_argument("--preset", action="store_true", help="use the final hyperparameters in configs/final.json")
    p.add_argument("--learning_rate", type=float)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--alpha_init", type=float)
    p.add_argument("--temperature_init", type=float)
    p.add_argument("--gamma", type=float, help="ESD pair-weight slope; 0 = unweighted")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--max_length", type=int, default=64)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--val_ratio", type=float, default=0.1, help="Banking77 full-data validation holdout")
    p.add_argument("--teacher_cache", default=None, help="defaults to data/teacher/<dataset>_train.jsonl")
    p.add_argument("--split_dir", default="splits")
    p.add_argument("--output_dir", default="outputs")
    p.add_argument("--model_name", default=MODEL_NAME)
    p.add_argument("--model_revision", default=MODEL_REVISION)
    args = p.parse_args()

    # Explicit flags take precedence over the preset, the preset over the defaults.
    preset = {}
    if args.preset:
        family = "ce" if args.method == "ce" else "esd"
        preset = json.loads(PRESETS.read_text())[family][args.dataset]["full" if args.k_shot == 0 else "few"]
    for key, value in {**DEFAULTS, **preset}.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.learning_rate is None or args.batch_size is None:
        p.error("--learning_rate and --batch_size are required (or use --preset)")
    train(args)


if __name__ == "__main__":
    main()
