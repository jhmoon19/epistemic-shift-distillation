"""Reassign labels to filtered variants with GPT-5.4-mini (temperature 0).

An inserted operator can change the label (pending_transfer -> failed_transfer), so every
variant is relabelled, following the SBERT-assisted relabelling of PromptMix (Sahu et al., 2023).

- Banking77: candidates are the 9 intents whose SBERT prototype (mean all-MiniLM-L6-v2 embedding
  of the seed sentences) is closest to the variant, plus the seed intent if missing (not marked
  as such). Answers outside the candidates are mapped to the nearest prototype.
- SST-5: all five labels are offered; an invalid answer keeps the seed label.

Results are appended to a JSONL file, so an interrupted run resumes where it stopped.

    python -m src.cda.relabel_cda --dataset banking77 --split train
"""
import argparse
import json
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

MODEL = "gpt-5.4-mini"
SST5_LABELS = ["very negative", "negative", "neutral", "positive", "very positive"]


class Banking77Labeller:
    system_prompt = "You are a highly accurate intent classifier for a banking domain."
    max_tokens = 20

    def __init__(self, records, top_k=9):
        import torch
        from sentence_transformers import SentenceTransformer, util

        self.torch, self.util, self.top_k = torch, util, top_k
        self.sbert = SentenceTransformer("all-MiniLM-L6-v2")
        seed_texts = defaultdict(list)
        for r in records:
            seed_texts[r["intent_name"]].append(r["original_text"])
        self.classes = list(seed_texts)
        self.prototypes = torch.stack([self.sbert.encode(t, convert_to_tensor=True).mean(dim=0)
                                       for t in seed_texts.values()])

    def _similarity(self, text):
        return self.util.cos_sim(self.sbert.encode(text, convert_to_tensor=True), self.prototypes)[0]

    def candidates(self, sentence, seed_label):
        top = self.torch.topk(self._similarity(sentence), k=self.top_k).indices.tolist()
        cands = list(dict.fromkeys(self.classes[i] for i in top))
        return cands if seed_label in cands else cands + [seed_label]

    def user_prompt(self, sentence, seed_label):
        options = "\n".join(f"- {c} (Meaning: {c.replace('_', ' ')})"
                            for c in self.candidates(sentence, seed_label))
        return (f'Sentence: "{sentence}"\n\nCandidate Classes:\n{options}\n\n'
                "Task: Classify the sentence into EXACTLY ONE of the Candidate Classes above. "
                "CRITICAL: You MUST output the exact snake_case class name. Do NOT output the Meaning.")

    def parse(self, answer, seed_label):
        answer = answer.strip()
        if answer in self.classes:
            return answer
        return self.classes[self.torch.argmax(self._similarity(answer)).item()]


class SST5Labeller:
    system_prompt = "You are a highly accurate sentiment classifier for movie reviews."
    max_tokens = 10

    def __init__(self, records):
        pass

    def user_prompt(self, sentence, seed_label):
        options = "\n".join(f"- {c}" for c in SST5_LABELS)
        return (f'Sentence: "{sentence}"\n\nCandidate Sentiments:\n{options}\n\n'
                "Task: Classify the sentiment into EXACTLY ONE of the Candidate Sentiments. "
                "CRITICAL: Output ONLY the exact sentiment class name.")

    def parse(self, answer, seed_label):
        answer = answer.strip().lower()
        return answer if answer in SST5_LABELS else seed_label


LABELLERS = {"banking77": Banking77Labeller, "sst5": SST5Labeller}


def relabel(client, labeller, sentence, seed_label, attempts=3):
    for attempt in range(attempts):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": labeller.system_prompt},
                          {"role": "user", "content": labeller.user_prompt(sentence, seed_label)}],
                max_completion_tokens=labeller.max_tokens,
                temperature=0.0,
            )
            return labeller.parse(response.choices[0].message.content, seed_label)
        except Exception as e:
            msg = str(e).lower()
            if "429" in msg or "rate limit" in msg or "timeout" in msg:
                time.sleep(5 * (attempt + 1))
                continue
            break
    return seed_label  # keep the seed label if the call keeps failing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=LABELLERS, required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--in-dir", type=Path, default=Path("data/cda/filtered"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/cda/relabelled"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    from openai import OpenAI
    client = OpenAI()  # reads OPENAI_API_KEY

    records = json.loads((args.in_dir / f"{args.dataset}_{args.split}.json").read_text(encoding="utf-8"))
    labeller = LABELLERS[args.dataset](records)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.dataset}_{args.split}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        print(f"resuming, {len(done):,} seeds already done")
    remaining = [r for r in records if r["id"] not in done]
    lock = threading.Lock()

    def process(item):
        seed_label = item["intent_name"]
        item["pseudo_labels"] = {
            combo: [{"text": v, "label": relabel(client, labeller, v.split("->", 1)[-1].strip(), seed_label)}
                    for v in variants]
            for combo, variants in item["augmentations"].items()
        }
        with lock, out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(tqdm(ex.map(process, remaining), total=len(remaining)))


if __name__ == "__main__":
    main()
