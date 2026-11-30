"""Aggregate per-run metrics over training seeds (104-108) and compare methods.

Reads results/runs/<method>_<dataset>_<k1|full>_seed<seed>/metrics.csv (from src.evaluation.evaluate)
and writes to results/:

    summary.csv         mean and sample SD per method / dataset / budget / slice
    retention.csv       Natural Challenge retention = mean NC accuracy / mean Original accuracy
    composition.csv     macro-F1 (present classes) on Generated CDA L1-L3, relative to L1
    paired.csv          seed-matched differences: ESD vs CE at every budget, and the component
                        contrasts at the selected budgets. 95% t-interval (df = n - 1) and an exact
                        two-sided sign-flip permutation test over the seeds.

    python -m src.evaluation.aggregate --runs results/runs --out results
"""
import argparse
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RUN_NAME = re.compile(r"(?P<method>.+)_(?P<dataset>banking77|sst5)_(?P<budget>k\d+|full)_seed(?P<seed>\d+)$")
MAIN_SLICES = {"original": "Original", "challenge_all": "Natural Challenge", "cda_all": "Generated CDA"}

# lhs - rhs, as in the component analysis
CONTRASTS = [
    ("kd_original", "ce"), ("cda_ce", "ce"), ("cda_kd", "kd_original"), ("cda_kd", "cda_ce"),
    ("esd", "cda_kd"), ("esd", "esd_gamma0"), ("esd", "esd_alpha0"), ("esd_alpha0", "ce"), ("esd", "ce"),
]


def load_runs(runs_dir):
    frames = []
    for path in sorted(Path(runs_dir).glob("*/metrics.csv")):
        match = RUN_NAME.match(path.parent.name)
        if match:
            frames.append(pd.read_csv(path).assign(**match.groupdict()))
    df = pd.concat(frames, ignore_index=True)
    df["seed"] = df["seed"].astype(int)
    return df


def sign_flip_p(deltas):
    """Exact two-sided sign-flip test: share of the 2^n sign patterns with |mean| >= observed."""
    observed = abs(deltas.mean())
    means = [abs((deltas * signs).mean()) for signs in itertools.product([1, -1], repeat=len(deltas))]
    return float(np.mean(np.array(means) >= observed - 1e-12))


def paired(df, lhs, rhs, metric):
    keys = ["dataset", "budget", "slice"]
    a = df[df.method == lhs].set_index(keys + ["seed"])[metric]
    b = df[df.method == rhs].set_index(keys + ["seed"])[metric]
    joined = pd.concat([a.rename("lhs"), b.rename("rhs")], axis=1, join="inner").reset_index()
    rows = []
    for key, group in joined.groupby(keys):
        delta = (group.lhs - group.rhs).to_numpy()
        n, sd = len(delta), delta.std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        rows.append({**dict(zip(keys, key)), "contrast": f"{lhs} - {rhs}", "metric": metric, "n_seeds": n,
                     "lhs_mean": group.lhs.mean(), "rhs_mean": group.rhs.mean(), "mean_delta": delta.mean(),
                     "sd_delta": sd, "ci95_low": delta.mean() - half, "ci95_high": delta.mean() + half,
                     "lhs_wins": int((delta > 0).sum()), "p_sign_flip": sign_flip_p(delta)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    df = load_runs(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    group = ["method", "dataset", "budget", "slice"]

    summary = df.groupby(group)[["accuracy", "macro_f1", "macro_f1_present"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat.replace('std', 'sd')}" for metric, stat in summary.columns]
    summary = summary.join(df.groupby(group)["n"].first()).reset_index()
    summary.to_csv(args.out / "summary.csv", index=False)

    acc = summary.pivot_table(index=["method", "dataset", "budget"], columns="slice", values="accuracy_mean")
    retention = (acc["challenge_all"] / acc["original"]).rename("nc_retention").reset_index()
    retention.to_csv(args.out / "retention.csv", index=False)

    f1 = summary.pivot_table(index=["method", "dataset", "budget"], columns="slice", values="macro_f1_present_mean")
    composition = f1[["cda_l1", "cda_l2", "cda_l3"]].copy()
    for level in ("l2", "l3"):
        composition[f"{level}_relative_to_l1"] = composition[f"cda_{level}"] / composition["cda_l1"]
    composition.reset_index().to_csv(args.out / "composition.csv", index=False)

    main_slices = df[df["slice"].isin(MAIN_SLICES)]
    rows = []
    for lhs, rhs in CONTRASTS:
        for metric in ("accuracy", "macro_f1"):
            rows += paired(main_slices, lhs, rhs, metric)
    pd.DataFrame(rows).to_csv(args.out / "paired.csv", index=False)

    main_table = summary[summary["slice"] == "original"].merge(retention, on=["method", "dataset", "budget"])
    print(main_table[["method", "dataset", "budget", "macro_f1_mean", "macro_f1_sd", "nc_retention"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
