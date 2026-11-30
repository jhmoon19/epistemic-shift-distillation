# Epistemic Shift Distillation

Code for my MSc dissertation at the University of Edinburgh (Speech and Language Processing, 2026):
*Epistemic Shift Distillation: Factuality-Guided Counterfactual Data Augmentation with Pairwise
Knowledge Transfer from LLMs for Low-Resource Text Classification.*

The idea is to make a small encoder classifier robust to sentences whose meaning is qualified by
**negation (NEG)**, **conditionals (CON)** or **epistemic modality (EPI)**. Seed sentences are
minimally edited by inserting one to three of these factuality operators, an LLM teacher scores
both versions, and the student (NeoBERT) is distilled on the resulting pairs.

| Seed | Variant | Label |
|---|---|---|
| Why is a transfer I did recently still processing? | Why is a transfer I did recently *unable to* finish processing? (NEG) | pending_transfer → failed_transfer |
| the movie is ingenious fun . | The movie *appears to* be ingenious fun. (EPI) | very positive → positive |

Datasets: Banking77 (77 intents) and SST-5 (5 sentiment classes).

## Pipeline

**1. Counterfactual data augmentation** (`src/cda/`)

| Step | Script | Output |
|---|---|---|
| Operator-free candidate pool | `build_candidate_pool.py` | Banking77 5,751 / SST-5 5,188 train sentences |
| Operator insertion (L1–L3, 7 configurations) | `generate_cda.py` | 21 candidates per seed |
| Rule-based filtering | `filter_cda.py` | 63,254 / 20,549 train variants |
| Relabelling | `relabel_cda.py` | label-shift rate 27.2% / 58.6% |
| Label-shift statistics | `label_shift_stats.py` | per level / configuration |

- Operator lexicon: `src/cda/operators.py` (NEG 46, CON 22, EPI 32 roots). The same regexes are
  used to exclude sentences that already contain an operator and as the vocabulary for generation.
- Generation prompts: `prompts/`. L1 is generated with GPT-5.4-mini and L2/L3 with GPT-5.5;
  each request shows 10 randomly sampled roots per operator family.
- Relabelling follows PromptMix (Sahu et al., 2023): for Banking77, GPT-5.4-mini chooses among
  the 9 nearest intents by SBERT prototype similarity.
- 420 variants (15 per dataset × split × configuration) were checked by hand: 96.4% were
  grammatical and kept the non-target content; label agreement with the pipeline was
  68.1% (κ = 0.67) for Banking77 and 72.9% (κ = 0.61) for SST-5.

**2. Teacher signal** (`src/teacher/`)

- `extract_teacher_signal.py` runs Llama-3.3-70B-Instruct (4-bit NF4, double quantisation,
  bf16 compute) as a zero-shot classifier. Instead of decoding, the next-token logits of the
  class-index tokens are softmax-normalised to give the full class distribution for each
  original and each variant.
- The predictive shift of a pair is the Jensen–Shannon divergence between the two
  distributions (natural log, 0 ≤ JSD ≤ ln 2). Distributions are extracted once and cached.
- Median pair-level JSD: 0.0042 for Banking77 (63,254 pairs), 0.0126 for SST-5 (20,549 pairs).
- Run on the Edinburgh Eddie cluster with NVIDIA L40S GPUs (`jobs/eddie/extract_teacher_signal.sh`).

**3. Pairwise distillation**: in progress.

## Usage

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...   # generation and relabelling
export HF_TOKEN=...         # Llama-3.3-70B-Instruct (gated)

python -m src.cda.build_candidate_pool --dataset banking77 --split train
python -m src.cda.generate_cda        --dataset banking77 --split train
python -m src.cda.filter_cda          --dataset banking77 --split train
python -m src.cda.relabel_cda         --dataset banking77 --split train
python -m src.cda.label_shift_stats   --dataset banking77 --split train

python -m src.teacher.extract_teacher_signal --dataset banking77
# or on Eddie: qsub jobs/eddie/extract_teacher_signal.sh banking77
```

Seeds per class: Banking77 ≤45 (train) / 3 (test), SST-5 200 (train) / 40 (test).
