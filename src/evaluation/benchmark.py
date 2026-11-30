"""Inference efficiency: zero-shot Llama-3.3-70B teacher vs. the distilled NeoBERT student.

Both models are timed on the same 300 official-test sentences (seeded label round robin),
on one L40S GPU, in separate jobs. Only the model forward pass is timed, with CUDA
synchronisation before and after; tokenisation, host-to-device transfer and reading the
class logits are excluded.

- latency:    batch size 1, 10 untimed warm-up calls, 5 passes over the 300 sentences (median)
- memory:     peak allocated CUDA memory during the latency passes (torch.cuda.max_memory_allocated)
- throughput: batch sizes 1, 2, 4, ..., 256, 3 passes each (median), stopped at the first OOM

Serving precision: teacher 4-bit NF4 with BF16 compute (as for teacher-signal extraction),
student FP32 with TF32 disabled.

    python -m src.evaluation.benchmark --model teacher --dataset banking77 --out results/efficiency/teacher_banking77.json
    python -m src.evaluation.benchmark --model student --dataset banking77 \
        --checkpoint outputs/esd_banking77_k1_seed104/best_model --out results/efficiency/student_banking77.json
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.student.data import DATASETS, load_source_dataset

TEACHER_ID = "meta-llama/Llama-3.3-70B-Instruct"
TEACHER_REVISION = "6f6073b423013f6a7d4d9f39144961bfbfbc386b"
PROMPTS = {
    "banking77": ("Classify the following banking user query", "Query"),
    "sst5": ("Classify the sentiment of the following movie review", "Review"),
}


def benchmark_subset(test_labels, n=300, seed=42):
    """Label round robin: shuffle each class once, then take one sentence per class in turn."""
    rng = random.Random(seed)
    buckets = {}
    for label in sorted(set(test_labels)):
        indices = [i for i, y in enumerate(test_labels) if y == label]
        rng.shuffle(indices)
        buckets[label] = indices
    selected, offset = [], 0
    while len(selected) < n:
        for label in sorted(buckets):
            if offset < len(buckets[label]):
                selected.append(buckets[label][offset])
                if len(selected) == n:
                    break
        offset += 1
    return selected


class Teacher:
    def __init__(self, dataset):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        token = os.environ.get("HF_TOKEN")
        self.tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID, revision=TEACHER_REVISION, token=token)
        self.tokenizer.padding_side = "left"
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            TEACHER_ID, revision=TEACHER_REVISION, token=token, device_map="auto",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.bfloat16,
                                                   bnb_4bit_use_double_quant=True),
        ).eval()
        self.device = self.model.get_input_embeddings().weight.device

        task, self.prefix = PROMPTS[dataset]
        menu = "\n".join(f"{i}: {c}" for i, c in enumerate(DATASETS[dataset]["classes"]))
        self.system = (f"{task} into exactly one of these index numbers:\n{menu}\n\n"
                       "Output ONLY the exact corresponding integer index number and nothing else.")
        self.class_token_ids = torch.tensor(
            [self.tokenizer.encode(str(i), add_special_tokens=False)[0] for i in range(len(DATASETS[dataset]["classes"]))],
            device=self.device)

    def encode(self, texts):
        prompts = [self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.system}, {"role": "user", "content": f"{self.prefix}: {t}\nIndex:"}],
            tokenize=False, add_generation_prompt=True) for t in texts]
        return self.tokenizer(prompts, padding=len(prompts) > 1, return_tensors="pt").to(self.device)

    def forward(self, inputs):
        # Only the last position is needed; no KV cache since nothing is generated.
        return self.model(**inputs, use_cache=False, num_logits_to_keep=1)

    def class_logits(self, outputs):
        return outputs.logits[:, -1, :].index_select(1, self.class_token_ids)


class Student:
    def __init__(self, checkpoint, max_length=64):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, trust_remote_code=True, torch_dtype=torch.float32).to(self.device).eval()

    def encode(self, texts):
        return self.tokenizer(texts, truncation=True, max_length=self.max_length,
                              padding=len(texts) > 1, return_tensors="pt").to(self.device)

    def forward(self, inputs):
        return self.model(**inputs)

    def class_logits(self, outputs):
        return outputs.logits


@torch.inference_mode()
def timed_forward(model, inputs):
    torch.cuda.synchronize()
    start = time.perf_counter()
    outputs = model.forward(inputs)
    torch.cuda.synchronize()
    return time.perf_counter() - start, outputs


@torch.inference_mode()
def latency_and_memory(model, texts, warmup=10, repeats=5):
    for i in range(warmup):
        model.class_logits(model.forward(model.encode([texts[i % len(texts)]])))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    latencies_ms = []
    for _ in range(repeats):
        for text in texts:
            seconds, outputs = timed_forward(model, model.encode([text]))
            model.class_logits(outputs)
            latencies_ms.append(seconds * 1000)
    return {"median_latency_ms": float(np.median(latencies_ms)),
            "mean_latency_ms": float(np.mean(latencies_ms)),
            "peak_memory_bytes": int(torch.cuda.max_memory_allocated())}


@torch.inference_mode()
def throughput(model, texts, batch_sizes=(1, 2, 4, 8, 16, 32, 64, 128, 256), repeats=3):
    results = {}
    for batch_size in batch_sizes:
        try:
            model.class_logits(model.forward(model.encode(texts[:batch_size])))  # warm-up
            rates = []
            for _ in range(repeats):
                elapsed = 0.0
                for i in range(0, len(texts), batch_size):
                    seconds, outputs = timed_forward(model, model.encode(texts[i:i + batch_size]))
                    model.class_logits(outputs)
                    elapsed += seconds
                rates.append(len(texts) / elapsed)
            results[batch_size] = float(np.median(rates))
        except torch.cuda.OutOfMemoryError:
            results[batch_size] = "oom"
            torch.cuda.empty_cache()
            break
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["teacher", "student"], required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--checkpoint", help="student best_model directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dataset, _ = load_source_dataset(args.dataset)
    test = dataset["test"]
    texts = [test[i]["text"] for i in benchmark_subset(test["label"])]

    model = Teacher(args.dataset) if args.model == "teacher" else Student(args.checkpoint)
    result = {"model": args.model, "dataset": args.dataset,
              "parameters": model.model.num_parameters(),
              **latency_and_memory(model, texts),
              "throughput_examples_per_s": throughput(model, texts)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
