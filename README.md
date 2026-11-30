# Epistemic Shift Distillation

Code for my MSc dissertation at the University of Edinburgh (Speech and Language Processing, 2026):
*Epistemic Shift Distillation: Factuality-Guided Counterfactual Data Augmentation with Pairwise
Knowledge Transfer from LLMs for Low-Resource Text Classification.*

[Dissertation (PDF)](docs/dissertation.pdf) · [Data on Hugging Face](https://huggingface.co/datasets/jhmoon19/epistemic-shift-distillation)

The idea is to make a small encoder classifier robust to sentences whose meaning is qualified by
**negation (NEG)**, **conditionals (CON)** or **epistemic modality (EPI)**. Seed sentences are
minimally edited by inserting one to three of these factuality operators, an LLM teacher scores
both versions, and the student (NeoBERT) is distilled on the resulting pairs.

| Seed | Variant | Label |
|---|---|---|
| Why is a transfer I did recently still processing? | Why is a transfer I did recently *unable to* finish processing? (NEG) | pending_transfer → failed_transfer |
| the movie is ingenious fun . | The movie *appears to* be ingenious fun. (EPI) | very positive → positive |

Datasets: Banking77 (77 intents) and SST-5 (5 sentiment classes).

**Highlights** (details and confidence intervals under [Results](#results))

- With few labels, ESD beats standard fine-tuning by a wide margin on SST-5 (8 examples per
  class: macro-F1 22.3 → 40.9) and modestly on Banking77 (up to 4 examples per class).
- On test sentences that already contain these operators, the 1-shot Banking77 student keeps
  90.9% of its accuracy, against 77.7% for standard fine-tuning.
- The 222M student runs about 100× faster than the 70B teacher with 1/45 of the GPU memory,
  at 60–77% of the teacher's few-shot macro-F1.
- Weighting pairs by the teacher's shift (JSD) adds nothing measurable; an analysis of why
  is included.

## Pipeline

**1. Counterfactual data augmentation** (`src/cda/`)

| Step | Script | Output |
|---|---|---|
| Operator-free candidate pool | `build_candidate_pool.py` | Banking77 5,751 / SST-5 5,188 train sentences |
| Operator insertion (L1–L3, 7 configurations) | `generate_cda.py` | 21 candidates per seed |
| Rule-based filtering | `filter_cda.py` | 63,254 / 20,549 train variants |
| Relabelling | `relabel_cda.py` | label-shift rate 27.2% / 58.6% |
| Label-shift statistics | `label_shift_stats.py` | per level / configuration (`results/cda/`) |

Seeds are sampled per class: Banking77 up to 45 (train) / 3 (test), SST-5 200 (train) / 40 (test),
i.e. 3,046 / 1,000 training seeds and 231 / 200 test seeds.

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
- Run on the Edinburgh Eddie cluster with NVIDIA L40S GPUs (`jobs/extract_teacher_signal.sh`).

**3. Student training** (`src/student/`)

NeoBERT (222M, `chandar-lab/NeoBERT`) is fine-tuned with one of five objectives, all on the same
few-shot splits (CDA-covered originals are sampled first). KD terms use
KL(teacher_T ‖ student_T)·T², and α and T decay from (α_init, T_init) to (0, 1) on a cosine schedule.

| `--method` | Training data | Objective |
|---|---|---|
| `ce` | originals | CE |
| `kd_original` | originals | CE + α·KD |
| `cda_ce` | originals and variants as separate examples | CE (variants use reassigned labels) |
| `cda_kd` | originals and variants as separate examples | CE + α·KD |
| `esd` | (original, variant) pairs | CE(x) + α·mean[ w · ½(KD(x) + KD(x̃)) ],  w = 1 + γ·JSD |

`losses.py` holds all five objectives; `data.py` builds the splits and the training records;
`train.py` runs training with early stopping on validation macro-F1. The final hyperparameters
(dissertation, Table B.1) are in `configs/final.json` and are applied with `--preset`.
Ablations: `--method esd --gamma 0` (no JSD weighting) and `--method esd --alpha_init 0`
(no distillation).

The 13 data splits used in the dissertation are in `splits/` and are read automatically
(`--split_seed 42`); `src/student/data.py` regenerates them identically from the teacher cache.
All 180 reported runs are listed in `jobs/runs/` (training seeds 104–108 on one fixed data split,
split seed 42): CE and ESD at every label budget (Banking77 k = 1, 2, 4, 8, 16; SST-5 k = 4–128;
full data), and the five comparison conditions at the validation-selected budgets
(Banking77 k = 1, SST-5 k = 8).

**4. Evaluation** (`src/evaluation/`, `src/analysis/`)

Every model is tested on three sets:

- **Original**: the official test split (Banking77 3,080, SST-5 2,210).
- **Natural Challenge (NC)**: official test sentences that already contain an operator
  (1,200 / 849), split into L1–L3 by the number of operator families, using the same lexicon.
- **Generated CDA**: relabelled variants of held-out test seeds (4,764 / 4,120).

`evaluate.py` writes per-example predictions and accuracy / macro-F1 per slice for one checkpoint
(or, with `--teacher`, for the zero-shot Llama teacher). `aggregate.py` averages the 180 runs over
seeds and compares methods: differences are paired by training seed, with a 95% t-interval
(df = 4) and an exact two-sided sign-flip test (with five seeds the smallest possible p is 0.0625).
`benchmark.py` measures teacher and student latency, peak GPU memory and throughput on the same
300 test sentences, and `src/analysis/jsd_direction.py` checks what the JSD weight actually
rewards (see below).

## Data

The generated data and the teacher signals are on the Hugging Face Hub:
[jhmoon19/epistemic-shift-distillation](https://huggingface.co/datasets/jhmoon19/epistemic-shift-distillation)
(CDA variants with reassigned labels, Llama-3.3-70B class distributions and JSD for every
training pair, and the Generated CDA test sets). With it, training and evaluation can start
without running stages 1 and 2:

```bash
hf download jhmoon19/epistemic-shift-distillation --repo-type dataset --local-dir data
```

`data/samples/` shows all 21 variants of one seed per dataset with their labels, the teacher's
predictions and the JSD.

## Repository layout

```
src/cda/          operator lexicon, candidate pool, generation, filtering, relabelling
src/teacher/      Llama-3.3-70B class distributions and JSD
src/student/      splits, training records, the five objectives, training loop
src/evaluation/   evaluation on the three test sets, aggregation, efficiency benchmark
src/analysis/     what the JSD weight rewards
prompts/          generation prompts
configs/          final hyperparameters
splits/           the 13 data splits used in all runs
jobs/             Eddie (SGE) job scripts and the run lists of all 180 runs
results/          per-run metrics, aggregated tables, teacher metrics, efficiency, analysis
data/samples/     a small sample of the released data
docs/             the dissertation
```

## Usage

```bash
pip install -r requirements-cda.txt   # stage 1, in its own environment
pip install -r requirements.txt       # stages 2-4
export OPENAI_API_KEY=...   # generation and relabelling
export HF_TOKEN=...         # Llama-3.3-70B-Instruct (gated)

python -m src.cda.build_candidate_pool --dataset banking77 --split train
python -m src.cda.generate_cda        --dataset banking77 --split train
python -m src.cda.filter_cda          --dataset banking77 --split train
python -m src.cda.relabel_cda         --dataset banking77 --split train
python -m src.cda.label_shift_stats   --dataset banking77 --split train

python -m src.teacher.extract_teacher_signal --dataset banking77
# or on Eddie: qsub jobs/extract_teacher_signal.sh banking77

python -m src.student.train --method esd --dataset banking77 --k_shot 1 --seed 104 --preset
# or on Eddie, one array task per line of a run list:
qsub -t 1-65 jobs/train_student.sh jobs/runs/esd.txt

python -m src.evaluation.evaluate --dataset banking77 \
    --checkpoint outputs/esd_banking77_k1_seed104/best_model --out results/runs/esd_banking77_k1_seed104
python -m src.evaluation.aggregate
python -m src.evaluation.benchmark --model teacher --dataset banking77 --out results/efficiency/teacher_banking77.json
python -m src.analysis.jsd_direction --dataset banking77 --k_shot 1
```

Stages 2–4 were run on the Edinburgh Eddie cluster (NVIDIA L40S 48GB) with Python 3.11,
PyTorch 2.5.1 (CUDA 12.1), Transformers 4.46.3 and Datasets 3.1.0 (`requirements.txt`).
Stage 1 only calls the OpenAI API and SBERT and was run locally with Python 3.13
(`requirements-cda.txt`).

## Results

All numbers are in `results/`: per-run metrics in `results/runs/`, and `summary.csv`,
`retention.csv`, `composition.csv` and `paired.csv` produced from them by `aggregate.py`.
Macro-F1 (%) on the Original test set, mean ± SD over five training seeds. NC retention is
accuracy on Natural Challenge relative to accuracy on Original (%).

**Comparison conditions** at the selected budgets (Banking77 k = 1, SST-5 k = 8 per class)

| Method | Banking77 | NC retention | SST-5 | NC retention |
|---|---|---|---|---|
| Standard fine-tuning (`ce`) | 36.1 ± 1.2 | 77.7 | 22.3 ± 1.4 | 86.5 |
| KD on originals (`kd_original`) | 24.6 ± 1.4 | 73.8 | 28.7 ± 1.4 | 87.6 |
| CDA + CE (`cda_ce`) | 46.5 ± 0.9 | 86.5 | 42.3 ± 1.8 | 99.8 |
| CDA + KD (`cda_kd`) | 46.7 ± 2.2 | 89.5 | 38.0 ± 2.6 | 101.7 |
| ESD without JSD weighting (γ = 0) | 38.7 ± 2.1 | 90.1 | 41.0 ± 3.4 | 100.8 |
| ESD without distillation (α = 0) | 28.7 ± 1.4 | 78.5 | 25.5 ± 2.8 | 89.1 |
| **ESD** | 38.9 ± 3.1 | **90.9** | 40.9 ± 1.5 | **101.8** |

With one example per class, distilling the originals alone is worse than plain fine-tuning on
Banking77 (24.6 vs. 36.1); distilling the CDA pairs is what makes the teacher useful (NC retention
73.8 → 90.9). Removing the JSD weight changes nothing measurable (+0.2 / −0.1 points on Original,
sign-flip p ≥ 0.875 on all three test sets).

**ESD vs. standard fine-tuning across label budgets** (k = labelled originals per class;
Δ = ESD − CE with 95% CI)

| Banking77 | 1 | 2 | 4 | 8 | 16 | full |
|---|---|---|---|---|---|---|
| CE | 36.1 | 54.3 | 65.0 | 78.0 | 83.0 | 92.9 |
| ESD | 38.9 | 59.3 | 67.1 | 76.3 | 79.7 | 92.3 |
| Δ | +2.8 [−1.8, 7.4] | +4.9 [2.8, 7.0] | +2.1 [0.4, 3.9] | −1.7 [−2.9, −0.6] | −3.3 [−4.2, −2.3] | −0.6 [−1.2, −0.1] |

| SST-5 | 4 | 8 | 16 | 32 | 64 | 128 | full |
|---|---|---|---|---|---|---|---|
| CE | 13.4 | 22.3 | 27.9 | 35.0 | 41.8 | 48.4 | 54.7 |
| ESD | 36.0 | 40.9 | 44.3 | 48.9 | 50.5 | 50.5 | 55.7 |
| Δ | +22.6 [16.6, 28.6] | +18.5 [17.6, 19.4] | +16.4 [14.0, 18.8] | +13.9 [11.3, 16.5] | +8.7 [5.4, 12.0] | +2.1 [−1.5, 5.6] | +1.0 [−2.1, 4.0] |

ESD helps most when labels are scarce and the gain shrinks as the budget grows; on Banking77
it falls behind standard fine-tuning from k = 8.

**Teacher vs. student** (`results/teacher/`, `results/efficiency/`)

| Original test, macro-F1 | Banking77 | SST-5 |
|---|---|---|
| Llama-3.3-70B, zero-shot | 64.4 | 53.0 |
| ESD NeoBERT, k = 1 / k = 8 | 38.9 | 40.9 |
| ESD NeoBERT, full data | 92.3 | 55.7 |

The few-shot student keeps 60% (Banking77) and 77% (SST-5) of the teacher's macro-F1. It overtakes
the teacher with 4 labelled examples per class on Banking77 (67.1), but only with the full
training set on SST-5.

Efficiency, Llama-3.3-70B (4-bit NF4) → NeoBERT (FP32), on one L40S and the same 300 test sentences:

| | Banking77 | SST-5 |
|---|---|---|
| Parameters | 70.55B → 222M (×317) | 70.55B → 222M (×317) |
| Median latency, batch 1 | 1,237.3 → 10.07 ms (×123) | 924.7 → 10.14 ms (×91) |
| Peak GPU memory | 40.60 → 0.91 GB (×45) | 40.51 → 0.91 GB (×45) |
| Throughput, batch 32 | 1.68 → 1,623 /s (×968) | 7.46 → 1,228 /s (×165) |

The student is the ESD model at k = 1 / k = 8 (seed 104). The teacher is slower on Banking77
because its prompt lists all 77 intents.

**Why JSD weighting does not help** (`results/analysis/`)

Training pairs whose original the teacher gets right, by whether the variant's label changed and
whether the teacher's top-1 on the variant matches its reassigned label (mean JSD, share in brackets):

| | Banking77 (k = 1) | SST-5 (k = 8) |
|---|---|---|
| Label changed, teacher follows | 0.585 (24%) | 0.650 (61%) |
| Label changed, teacher does not follow | 0.194 (76%) | 0.160 (39%) |
| Label preserved, teacher keeps it | 0.013 (90%) | 0.006 (89%) |
| Label preserved, teacher moves away | 0.533 (10%) | 0.615 (11%) |

JSD is high both for correct adaptations and for unwanted shifts, so w = 1 + γ·JSD up-weights
both. A weight that uses the direction of the shift, not only its size, is the natural next step.

## Citation

```bibtex
@mastersthesis{moon2026esd,
  author = {Jinhyun Moon},
  title  = {Epistemic Shift Distillation: Factuality-Guided Counterfactual Data Augmentation with
            Pairwise Knowledge Transfer from {LLMs} for Low-Resource Text Classification},
  school = {University of Edinburgh},
  year   = {2026},
  type   = {{MSc} dissertation}
}
```

Code is released under the MIT License. The released data carries its own terms (see the
dataset card).
