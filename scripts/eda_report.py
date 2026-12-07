#!/usr/bin/env python3
"""Run the full statistical report on the churn dataset.

    python3 scripts/eda_report.py

Writes results/report.md, results/summary.json and the figures in results/.
Nothing in the report is hand-written: every number is computed here.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from statistical_engine import (benjamini_hochberg, bootstrap_ci, chi_square,
                                compute_summary_statistics, mann_whitney,
                                welch_ttest)

DATA = "data/telecom_churn.csv"
OUT = "results"
NUMERIC_TESTS = ["total day minutes", "total eve minutes", "customer service calls",
                 "total intl minutes", "number vmail messages"]


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(DATA)
    df["churn_flag"] = df["churn"].astype(str).str.upper().eq("TRUE").astype(int)

    lines = ["# Statistical analysis report", "",
             f"Dataset: `{DATA}` — {len(df)} rows, {df.shape[1] - 2} features, "
             f"{df['churn_flag'].mean() * 100:.2f}% churn.", ""]

    # 1. Descriptive statistics -------------------------------------------------
    lines += ["## 1. Descriptive statistics", "",
              "| Variable | n | Mean | Median | SD | IQR | Skew | Kurtosis | Shapiro p |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    summaries = {}
    for column in ["total day minutes", "total eve minutes", "total night minutes",
                   "total intl minutes", "customer service calls", "account length"]:
        s = compute_summary_statistics(df[column])
        summaries[column] = s.as_dict()
        lines.append(
            f"| {column} | {s.n} | {s.mean:.2f} | {s.median:.2f} | {s.std_dev:.2f} | "
            f"{s.iqr:.2f} | {s.skewness:.2f} | {s.kurtosis:.2f} | {s.shapiro_p:.2e} |"
        )

    non_normal = [c for c, s in summaries.items() if s["shapiro_p"] is not None and s["shapiro_p"] < 0.05]
    lines += ["", f"Shapiro-Wilk rejects normality (p < 0.05) for {len(non_normal)} of "
                  f"{len(summaries)} variables: {', '.join(non_normal)}. That is why every "
                  "test below is reported with a non-parametric counterpart.", ""]

    # 2. Group comparison: churners vs stayers ---------------------------------
    lines += ["## 2. Churners vs non-churners", "",
              "| Variable | Mean (churn) | Mean (no churn) | Welch p | Cohen's d | Mann-Whitney p |",
              "|---|---:|---:|---:|---:|---:|"]
    test_results = {}
    raw_p = []
    for column in NUMERIC_TESTS:
        a = df.loc[df.churn_flag == 1, column].to_numpy()
        b = df.loc[df.churn_flag == 0, column].to_numpy()
        w = welch_ttest(a, b)
        m = mann_whitney(a, b)
        test_results[column] = {"welch": w, "mann_whitney": m}
        raw_p.append(w["p"])
        lines.append(f"| {column} | {a.mean():.2f} | {b.mean():.2f} | {w['p']:.2e} | "
                     f"{w['cohens_d']:.2f} | {m['p']:.2e} |")

    adjusted = benjamini_hochberg(raw_p)
    lines += ["", "Benjamini-Hochberg adjusted p-values (5 tests): "
              + ", ".join(f"{c} = {p:.2e}" for c, p in zip(NUMERIC_TESTS, adjusted)) + ".", ""]

    # 3. Categorical association -------------------------------------------------
    lines += ["## 3. Categorical association with churn", ""]
    for column in ["international plan", "voice mail plan"]:
        table = pd.crosstab(df[column], df.churn_flag)
        res = chi_square(table)
        rates = df.groupby(column).churn_flag.mean()
        lines += [f"**{column}** — chi2 = {res['chi2']:.2f}, dof = {res['dof']}, "
                  f"p = {res['p']:.2e}, smallest expected count = {res['min_expected']:.1f}. "
                  "Churn rate by group: "
                  + ", ".join(f"{idx} {rate * 100:.1f}%" for idx, rate in rates.items()) + ".", ""]

    # 4. Bootstrap confidence interval on the churn rate ------------------------
    low, high = bootstrap_ci(df.churn_flag.to_numpy(), n_boot=2000)
    lines += ["## 4. Bootstrap confidence interval", "",
              f"Churn rate {df.churn_flag.mean() * 100:.2f}% with a 95% percentile bootstrap CI "
              f"of [{low * 100:.2f}%, {high * 100:.2f}%] (2000 resamples).", ""]

    # 5. Strongest linear relationships -----------------------------------------
    numeric = df.select_dtypes(include=[np.number]).drop(columns=["area code"])
    corr = numeric.corr()
    churn_corr = corr["churn_flag"].drop("churn_flag").sort_values(key=np.abs, ascending=False)
    lines += ["## 5. Correlation with churn", "", "| Feature | Pearson r |", "|---|---:|"]
    for feature, value in churn_corr.head(8).items():
        lines.append(f"| {feature} | {value:+.3f} |")
    lines += ["", "The `charge` columns are a linear function of the `minutes` columns "
              "(rate × minutes), so they carry the same information; that is a "
              "multicollinearity trap for any linear model built on this data.", ""]

    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump({"summaries": summaries, "tests": test_results,
                   "churn_rate": float(df.churn_flag.mean()),
                   "churn_rate_ci": [low, high]}, f, indent=2)
    print("\n".join(lines))

    # 6. Figures -----------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("matplotlib/seaborn missing: skipping figures")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, column in zip(axes, ["total day minutes", "customer service calls",
                                 "total intl minutes"]):
        sns.kdeplot(data=df, x=column, hue="churn", common_norm=False, ax=ax, fill=True)
        ax.set_title(column)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "distributions_by_churn.png"), dpi=140)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title("Correlation matrix (numeric features)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "correlation_matrix.png"), dpi=140)


if __name__ == "__main__":
    main()
