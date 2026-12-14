# Repeated Measures Utilization in Horticulture

A Streamlit app that helps horticulture researchers **plan the sample size** of an experiment, see
**which design choices drive that sample size**, and learn from two real basil experiments.

**App:** https://cmse-830-midterm-sbzmpkxlgt6ldnskdbcatx.streamlit.app/
**Author:** Rose Elbert, Michigan State University · CMSE 830 Final Project, Fall 2026

**Intended user:** horticulture graduate students and faculty who know basic statistics and are
designing experiments where units are measured repeatedly or arranged in blocks.

**Main question:** How do effect size, correlation between measurements, number of treatments,
time points, subsampling and blocking change the number of experimental units an experiment needs,
and what do real horticulture data say about those inputs?

## What is new since the midterm
The app now covers two designs: **repeated measures** and **randomized complete block (RCBD)**.

| Addition | Where in the app | Method | Validation |
|---|---|---|---|
| Design regression | ③ Compare designs | log *n* ~ log f + ρ + log k + m over 2,700 designs | 75/25 train/test split; effect-size coefficient vs. theory (−2) |
| Freshness score | ④ Postharvest example | PCA on standardized unit × day means of six measures | scree plot; leave-one-unit-out stability |
| RCBD analysis of a UV propagation experiment | ⑤ RCBD example | `y ~ treatment + rep`, emmeans, Tukey letters | reproduces the original R output (78/93 tables) |
| Blocking efficiency | ⑤ RCBD example | relative efficiency, RCBD vs. CRD | 70 cultivar × response cases |
| Data preparation and EDA | `Elbert_Final.ipynb` | checks, reshaping, distributions, correlations | |

## Repository structure
```
├── app.py                     # Streamlit app
├── rcbd.py                    # RCBD model, emmeans, Tukey, letters, relative efficiency
├── freshness.py               # PCA freshness score
├── design_regression.py       # design regression helpers
├── design_reg.py              # generates data/design_grid.csv
├── Elbert_Final.ipynb         # full analysis notebook (data prep, EDA, all analyses)
├── requirements.txt
├── AI_DISCLOSURE.md
├── report/                    # final report (PDF) and slides
├── notebooks/Elbert_Midterm.ipynb
└── data/
    ├── ph_combined.txt        # postharvest basil (long format)
    ├── uv_seedling.csv        # UV propagation, seedling stage
    ├── uv_finished.csv        # UV propagation, finished stage
    ├── design_grid.csv        # required n for 2,700 designs
    ├── rm_power_validation.csv
    └── raw/
        ├── uv_prop_data.xlsx      # original UV data + original R results
        └── uv_rcbd_original.R     # original R analysis
```

## How to run
```bash
pip install -r requirements.txt
streamlit run app.py
```
To reproduce everything: run `python design_reg.py` (about 1 minute), then run `Elbert_Final.ipynb` top to bottom.

## Data
- **Postharvest basil (`ph_combined.txt`)** — author's M.S. data. 'Genovese' basil stored at 5 °C,
  measured on days 1–13 (every other day). TOH (time of harvest: 7 = 0700 h, 3 = 1500 h) × si
  (silicon: 0, 25, 50, 75), 2 reps per combination. One row = one plant on one day (4,032 rows).
  Reps are the experimental units; plants are subsamples. Each of the six measures was taken on a
  separate set of plants. No missing values or duplicates.
- **UV propagation (`uv_seedling.csv`, `uv_finished.csv`)** — author's M.S. data. 5 cultivars ×
  5 lighting treatments (LD control; night interruption with 385, 365, 330, 280 nm) × 2 replicate
  runs (blocks) × 10 plants. One row = one plant. Some 280 nm plants died (missing cells).
- **Design grid and power validation** — generated from the noncentral F power formula
  (as in G\*Power) and checked against Monte Carlo simulation for 144 designs.

## Limitations
- Power formulas assume balanced designs, normal residuals, and one correlation for all pairs of time points.
- Effect size must be estimated in advance.
- Both example datasets have only 2 reps per treatment, so they illustrate methods rather than
  support conclusions about silicon or UV.
- The RCBD analysis follows the original R model (plants as replicates, rep as a fixed block).
- The design regression summarizes the power formula and is least accurate where n reaches its minimum (2).
- The freshness score mixes ordinal (1–9) and continuous measures after standardizing.

## AI use
See [AI_DISCLOSURE.md](AI_DISCLOSURE.md).

## References
- Faul, F., Erdfelder, E., Lang, A.-G., & Buchner, A. (2007). G\*Power 3. *Behavior Research Methods*, 39, 175–191.
- Lenth, R. (2024). *emmeans: Estimated Marginal Means*. R package.
- Piepho, H.-P. (2004). An algorithm for a letter-based representation of all-pairwise comparisons. *J. Comput. Graph. Stat.*, 13, 456–466.
- Python libraries: Streamlit, NumPy, pandas, SciPy, statsmodels, scikit-learn, Matplotlib.
