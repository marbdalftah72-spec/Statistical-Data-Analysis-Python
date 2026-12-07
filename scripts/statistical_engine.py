"""Statistical primitives used by the EDA report.

Every function returns plain Python types so the results can be serialised to
JSON or Markdown without surprises.
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class Summary:
    n: int
    mean: float
    median: float
    std_dev: float
    variance: float
    iqr: float
    skewness: float
    kurtosis: float
    shapiro_p: float | None

    def as_dict(self) -> dict:
        return asdict(self)


def compute_summary_statistics(series: pd.Series) -> Summary:
    """Descriptive statistics plus a Shapiro-Wilk normality p-value."""
    clean = series.dropna()
    return Summary(
        n=int(len(clean)),
        mean=float(np.mean(clean)),
        median=float(np.median(clean)),
        std_dev=float(np.std(clean, ddof=1)),
        variance=float(np.var(clean, ddof=1)),
        iqr=float(stats.iqr(clean)),
        skewness=float(stats.skew(clean)),
        kurtosis=float(stats.kurtosis(clean)),
        shapiro_p=float(stats.shapiro(clean[:5000])[1]) if len(clean) >= 3 else None,
    )


def cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """Standardised mean difference, pooled standard deviation."""
    a, b = np.asarray(group_a, float), np.asarray(group_b, float)
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                     / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled else 0.0


def welch_ttest(group_a: np.ndarray, group_b: np.ndarray) -> dict:
    """Welch's t-test (unequal variances) with a 95% confidence interval.

    The interval is built by hand from the Welch-Satterthwaite degrees of
    freedom because scipy's ttest_ind does not return one on every version.
    """
    a, b = np.asarray(group_a, float), np.asarray(group_b, float)
    result = stats.ttest_ind(a, b, equal_var=False)
    var_a, var_b = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(var_a / len(a) + var_b / len(b))
    dof = (var_a / len(a) + var_b / len(b)) ** 2 / (
        (var_a / len(a)) ** 2 / (len(a) - 1) + (var_b / len(b)) ** 2 / (len(b) - 1)
    )
    diff = a.mean() - b.mean()
    margin = stats.t.ppf(0.975, dof) * se
    return {
        "test": "Welch t-test",
        "t": float(result.statistic),
        "p": float(result.pvalue),
        "diff": float(diff),
        "ci_low": float(diff - margin),
        "ci_high": float(diff + margin),
        "dof": float(dof),
        "cohens_d": cohens_d(a, b),
        "n_a": int(len(a)),
        "n_b": int(len(b)),
    }


def mann_whitney(group_a: np.ndarray, group_b: np.ndarray) -> dict:
    """Non-parametric alternative, used when normality is rejected."""
    a, b = np.asarray(group_a, float), np.asarray(group_b, float)
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"test": "Mann-Whitney U", "u": float(res.statistic), "p": float(res.pvalue)}


def chi_square(table: pd.DataFrame) -> dict:
    """Chi-square test of independence on a contingency table."""
    chi2, p, dof, expected = stats.chi2_contingency(table)
    return {
        "test": "Chi-square",
        "chi2": float(chi2),
        "dof": int(dof),
        "p": float(p),
        "min_expected": float(np.min(expected)),
    }


def bootstrap_ci(values: np.ndarray, statistic=np.mean, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for any statistic."""
    rng = np.random.default_rng(seed)
    data = np.asarray(values, float)
    stats_boot = [statistic(rng.choice(data, size=len(data), replace=True))
                  for _ in range(n_boot)]
    return (float(np.quantile(stats_boot, alpha / 2)),
            float(np.quantile(stats_boot, 1 - alpha / 2)))


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """False-discovery-rate adjusted p-values."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 1.0
    for rank, idx in enumerate(reversed(order), start=1):
        i = m - rank + 1
        running = min(running, p[idx] * m / i)
        adjusted[idx] = running
    return [float(x) for x in adjusted]
