# 📊 Statistical Data Analysis & Hypothesis Testing in Python

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-14%20passing-brightgreen.svg)](#tests)
[![Report](https://img.shields.io/badge/report-generated%20by%20a%20run-brightgreen.svg)](#run-it-yourself)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reproducible statistical report on the telecom churn dataset: descriptive statistics,
normality checks, Welch t-tests with confidence intervals and effect sizes, non-parametric
counterparts, chi-square tests of association, a bootstrap interval, multiple-comparison
correction and a correlation analysis.

Every number in this README was produced by `python3 scripts/eda_report.py` on the dataset
in `data/`; `results/report.md` is the generated file, not something typed by hand.

Author: **Ammar Abdelfattah** — Faculty of Engineering, New Ismailia National University
(NINU).

---

## Run it yourself

```bash
git clone https://github.com/marbdalftah72-spec/Statistical-Data-Analysis-Python.git
cd Statistical-Data-Analysis-Python
pip install -r requirements.txt

python3 scripts/eda_report.py     # writes results/report.md, results/summary.json, figures
python3 -m unittest discover -s tests -v   # 14 tests
```

## The data

`data/telecom_churn.csv`: 3333 customers, 20 features (usage minutes and charges per time of
day, plan flags, customer-service calls, account length) and a boolean `churn` label.
**Churn rate 14.49%**, 95% bootstrap CI [13.35%, 15.72%] over 2000 resamples — an imbalanced
target, which is why the tests below compare group means rather than trusting accuracy.

## What the analysis found

### Descriptive statistics

| Variable | Mean | Median | SD | IQR | Skew | Kurtosis | Shapiro p |
|---|---:|---:|---:|---:|---:|---:|---:|
| total day minutes | 179.78 | 179.40 | 54.47 | 72.70 | −0.03 | −0.02 | 0.64 |
| total eve minutes | 200.98 | 201.40 | 50.71 | 68.70 | −0.02 | 0.02 | 0.71 |
| total night minutes | 200.87 | 201.20 | 50.57 | 68.30 | 0.01 | 0.08 | 0.63 |
| total intl minutes | 10.24 | 10.30 | 2.79 | 3.60 | −0.25 | 0.61 | 8.0e−11 |
| customer service calls | 1.56 | 1.00 | 1.32 | 1.00 | 1.09 | 1.73 | 1.7e−45 |
| account length | 101.06 | 101.00 | 39.82 | 53.00 | 0.10 | −0.11 | 1.2e−03 |

Shapiro-Wilk rejects normality for 3 of the 6 variables, so every comparison is reported
with a Mann-Whitney U test next to the t-test. Reporting only the parametric result would
have been a mistake here.

### Churners vs non-churners

| Variable | Mean (churn) | Mean (no churn) | Welch p | Cohen's d | Mann-Whitney p |
|---|---:|---:|---:|---:|---:|
| total day minutes | 206.91 | 175.18 | 1.2e−20 | 0.60 | 6.7e−23 |
| total eve minutes | 212.41 | 199.04 | 1.8e−07 | 0.26 | 3.2e−07 |
| customer service calls | 2.23 | 1.45 | 5.3e−18 | 0.61 | 3.1e−15 |
| total intl minutes | 10.70 | 10.16 | 9.1e−05 | 0.19 | 4.4e−04 |
| number vmail messages | 5.12 | 8.60 | 8.8e−09 | −0.26 | 3.7e−08 |

With Benjamini-Hochberg correction across the five tests, all of them stay significant
(largest adjusted p = 9.1e−05). The two largest effects are **daytime usage** and
**customer-service calls**, both around d = 0.6 — moderate effects, not overwhelming ones.

### Categorical association

| Feature | Chi-square | p | Churn rate by group |
|---|---:|---:|---|
| international plan | 222.57 | 2.5e−50 | no 11.5%, yes 42.4% |
| voice mail plan | 34.13 | 5.2e−09 | no 16.7%, yes 8.7% |

An international plan nearly quadruples the churn rate; having voice mail roughly halves
it. Both tables have expected counts well above 5, so the chi-square approximation holds.

### Correlation with churn

`customer service calls` +0.209, `total day minutes` +0.205, `number vmail messages` −0.090.

![distributions](results/distributions_by_churn.png)

![correlation](results/correlation_matrix.png)

## Two honest caveats

- **The charge columns are a linear function of the minutes columns** (rate × minutes), so
  they duplicate the same information. The correlation table shows the pairs at identical
  values (day minutes and day charge both +0.205). Any linear model built on this data
  should drop one of each pair.
- **Shapiro-Wilk on 3333 rows is very sensitive.** A tiny deviation from normality produces
  a vanishing p-value, which is why the report pairs every parametric test with a
  non-parametric one instead of relying on the normality verdict alone.

## Tests

```bash
python3 -m unittest discover -s tests -v
# Ran 14 tests ... OK
```

`tests/test_statistics.py` checks the primitives against known values rather than against
themselves: summary statistics on a hand-computable series, Cohen's d sign and zero-point,
a t-test of a sample against itself (p ≈ 1, interval straddling zero), detection of a large
shift, Mann-Whitney on a clean separation, chi-square on independent and strongly associated
2x2 tables, a bootstrap interval that must bracket the mean, and Benjamini-Hochberg against
the textbook example (0.01, 0.02, 0.03, 0.04 -> 0.04 each).

## Repository layout

```
Statistical-Data-Analysis-Python/
├── data/telecom_churn.csv        # 3333-row dataset
├── scripts/
│   ├── statistical_engine.py     # summary stats, Welch, Mann-Whitney, chi-square, bootstrap, BH
│   └── eda_report.py             # builds results/report.md, summary.json and the figures
├── results/                      # generated report, JSON and PNG figures
├── tests/test_statistics.py      # 14 unittest tests
└── requirements.txt
```

## License

MIT.


---

## 📸 Project Snapshot

<p align="center">
  <a href="https://marbdalftah72-spec.github.io/portfolio/">
    <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:1e3a8a,100:2563eb&height=180&section=header&text=Statistical%20Data%20Analysis&fontSize=38&fontColor=ffffff&fontAlignY=38&desc=Python%20%7C%20Pandas%20%7C%20EDA%20%7C%20Statistics&descAlignY=58&descSize=16" alt="Statistical Data Analysis project cover" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/marbdalftah72-spec/Statistical-Data-Analysis-Python">
    <img src="https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=Statistical-Data-Analysis-Python&theme=tokyonight&hide_border=true" alt="Statistical Data Analysis repository card" />
  </a>
</p>

<p align="center">
  <a href="https://marbdalftah72-spec.github.io/portfolio/">🌐 Portfolio</a> ·
  <a href="https://github.com/marbdalftah72-spec">🐙 GitHub Profile</a>
</p>
