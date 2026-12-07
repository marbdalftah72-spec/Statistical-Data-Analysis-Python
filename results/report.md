# Statistical analysis report

Dataset: `data/telecom_churn.csv` — 3333 rows, 20 features, 14.49% churn.

## 1. Descriptive statistics

| Variable | n | Mean | Median | SD | IQR | Skew | Kurtosis | Shapiro p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| total day minutes | 3333 | 179.78 | 179.40 | 54.47 | 72.70 | -0.03 | -0.02 | 6.40e-01 |
| total eve minutes | 3333 | 200.98 | 201.40 | 50.71 | 68.70 | -0.02 | 0.02 | 7.12e-01 |
| total night minutes | 3333 | 200.87 | 201.20 | 50.57 | 68.30 | 0.01 | 0.08 | 6.27e-01 |
| total intl minutes | 3333 | 10.24 | 10.30 | 2.79 | 3.60 | -0.25 | 0.61 | 8.00e-11 |
| customer service calls | 3333 | 1.56 | 1.00 | 1.32 | 1.00 | 1.09 | 1.73 | 1.69e-45 |
| account length | 3333 | 101.06 | 101.00 | 39.82 | 53.00 | 0.10 | -0.11 | 1.16e-03 |

Shapiro-Wilk rejects normality (p < 0.05) for 3 of 6 variables: total intl minutes, customer service calls, account length. That is why every test below is reported with a non-parametric counterpart.

## 2. Churners vs non-churners

| Variable | Mean (churn) | Mean (no churn) | Welch p | Cohen's d | Mann-Whitney p |
|---|---:|---:|---:|---:|---:|
| total day minutes | 206.91 | 175.18 | 1.22e-20 | 0.60 | 6.72e-23 |
| total eve minutes | 212.41 | 199.04 | 1.84e-07 | 0.26 | 3.16e-07 |
| customer service calls | 2.23 | 1.45 | 5.27e-18 | 0.61 | 3.06e-15 |
| total intl minutes | 10.70 | 10.16 | 9.07e-05 | 0.19 | 4.44e-04 |
| number vmail messages | 5.12 | 8.60 | 8.76e-09 | -0.26 | 3.70e-08 |

Benjamini-Hochberg adjusted p-values (5 tests): total day minutes = 6.09e-20, total eve minutes = 2.30e-07, customer service calls = 1.32e-17, total intl minutes = 9.07e-05, number vmail messages = 1.46e-08.

## 3. Categorical association with churn

**international plan** — chi2 = 222.57, dof = 1, p = 2.49e-50, smallest expected count = 46.8. Churn rate by group: no 11.5%, yes 42.4%.

**voice mail plan** — chi2 = 34.13, dof = 1, p = 5.15e-09, smallest expected count = 133.6. Churn rate by group: no 16.7%, yes 8.7%.

## 4. Bootstrap confidence interval

Churn rate 14.49% with a 95% percentile bootstrap CI of [13.35%, 15.72%] (2000 resamples).

## 5. Correlation with churn

| Feature | Pearson r |
|---|---:|
| customer service calls | +0.209 |
| total day minutes | +0.205 |
| total day charge | +0.205 |
| total eve minutes | +0.093 |
| total eve charge | +0.093 |
| number vmail messages | -0.090 |
| total intl charge | +0.068 |
| total intl minutes | +0.068 |

The `charge` columns are a linear function of the `minutes` columns (rate × minutes), so they carry the same information; that is a multicollinearity trap for any linear model built on this data.

