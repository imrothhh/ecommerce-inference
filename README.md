# E-commerce Customer Purchasing Behavior

A statistics course project examining purchasing behavior across 12,330 online shopping sessions.

## Data

- Dataset: [UCI Online Shoppers Purchasing Intention](https://doi.org/10.24432/C5F88Q).
- Raw file: [online_shoppers_intention.csv](data/raw/online_shoppers_intention.csv).
- Cleaned file: [shoppers_clean.csv](data/processed/shoppers_clean.csv).

Sakar & Kastro (2018), UCI. License: CC BY 4.0. All sessions are retained; the cleaned file includes binary encodings and derived variables.

## Statistical Methods

| Comparison | Method |
| --- | --- |
| Purchase rates: new vs returning visitors | Two-proportion Z-test |
| Mean browsing time: buyers vs non-buyers | Welch t-test |
| Weekend visits and purchasing | Chi-square test |
| Mean browsing time across months | Welch ANOVA |
| Product pages and browsing time | OLS regression, HC3 errors |
| Adjusted purchasing associations | Logistic regression, joint HC0 Wald test |

Tests use a 5% significance level with Holm correction. Confidence intervals are pointwise 95% intervals. Results describe associations, not causal effects.

## Project Files

- `notebooks/ecommerce_analysis.ipynb`: short, executed analysis with results and interpretation.
- `reports/`: formal report and presentation slides.
- `outputs/`: statistical tables, figures, and verification results.
- `src/`: analysis and document generation scripts.

## Run the Analysis

Requires Python 3.11 or later. From PowerShell in the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\build_project.py
```

Run notebook cells in order using the same environment. The first build downloads the data; later builds use the cached file. Builds replace generated files.
