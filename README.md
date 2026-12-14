# Repeated Measures Utilization in Horticulture

A Streamlit app that enables horticultural researchers to complete their own power calculations,
see which design choices drive the required sample size, and better plan repeated-measures and
randomized complete block (RCBD) experiments to discern intended effects.

final link:
midterm link: https://cmse-830-midterm-sbzmpkxlgt6ldnskdbcatx.streamlit.app/

**Author:** Rose Elbert, Michigan State University · CMSE 830 Final Project, Fall 2026

**Question:** How many experimental units does an experiment need, which design choices
(effect size, number of treatments, time points, correlation between measurements, subsampling,
blocking) drive that number, and what do real horticulture data say about the inputs?

## What is new since the midterm

| Addition | Where in the app | Method | Validation |
|---|---|---|---|
| Design regression | ③ Compare designs | log *n* ~ log f + ρ + log k + m over 2,700 designs | 75/25 train/test split; effect-size coefficient vs. theory (−2) |
| Freshness score | ④ Postharvest example | PCA on standardized rep × day means of six measures | Scree plot; leave-one-unit-out stability |
| RCBD analysis of UV herb propagation | ⑤ RCBD example | treatment + block model, estimated marginal means, Tukey letters | Reproduces the original R output for 78 of 93 tables |
| Blocking efficiency | ⑤ RCBD example | Relative efficiency, RCBD vs. no blocks | 70 cultivar × response cases |
| Data checks and EDA | Elbert_Final.ipynb | Missing values, duplicates, reshaping, distributions, correlations | — |

## Repository structure

```
CMSE-830-Midterm/
├── README.md
├── app.py                     # Streamlit app
├── rcbd.py                    # RCBD model, means, Tukey letters, relative efficiency
├── freshness.py               # PCA freshness score
├── design_regression.py       # design regression
├── design_reg.py              # makes design_grid.csv
├── requirements.txt           # Python packages
├── AI_DISCLOSURE.md           # full AI-use disclosure
├── Elbert_Final.ipynb         # final analysis notebook
├── ph_combined.txt            # postharvest basil data
├── uv_seedling.csv            # UV propagation data, seedling stage
├── uv_finished.csv            # UV propagation data, finished stage
├── uv_prop_data.xlsx          # original UV data + original R results
├── uv_rcbd_original.R         # original R analysis
├── design_grid.csv            # n needed for 80% power, 2,700 designs
├── rm_power_validation.csv    # analytic vs. simulated power
└── notebooks/
    └── Elbert_Midterm.ipynb   # midterm notebook
```

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

To reproduce the analysis, run `Elbert_Final.ipynb` top to bottom (`python design_reg.py`
remakes `design_grid.csv` if needed).

## Data

- **Postharvest basil (ph_combined.txt):** Some of my M.S. data. 'Genovese' basil stored
  at 5 °C, measured on 7 days over 13 days; TOH (time of harvest) (0700 or 1500 hr) × si (0, 25, 50, 75), 2 reps.
  One row = one plant on one day (4,032 rows). Reps are the experimental units;
  plants are subsamples, and each of the six measures was taken on its own plants. No missing values or duplicates.
- **UV herb propagation (uv_seedling.csv, uv_finished.csv):** More of my M.S. data. 5 basil cultivars ×
  5 lighting treatments (long-day control; night interruption with 385, 365, 330 or 280 nm) × 2 blocks × 10 plants,
  at the seedling and finished stage. One row = one plant (963 plants). Some 280 nm plants died, so those cells are
  smaller or empty. Exported from uv_prop_data.xlsx, which also holds the original R results.
- **Design grid (design_grid.csv):** n needed for 80% power for 2,700 designs (3 hypotheses × 6 effect sizes ×
  5 ρ × 5 treatment counts × 6 time-point counts), computed with the same formula as the app.
- **Power validation (rm_power_validation.csv):** power computed with the noncentral F distribution (as in
  G\*Power), checked against simulated datasets for each of 144 designs (mean difference 0.006, max 0.027).

## Limitations

- This app assumes balanced designs, normal residuals, and one correlation for all time points
- Effect size must be estimated in advance, as well as whether the researcher is seeking a treatment effect,
  time effect, or interaction effect.
- Example datasets are small (2 reps per treatment), so they illustrate methods rather than support conclusions
- The design regression is least accurate where the required n reaches its minimum of 2
- The freshness score combines 1–9 quality scores with continuous measures after standardizing
- The RCBD analysis treats plants as replicates with block as a fixed effect, matching the original R analysis

## AI use

Claude (Anthropic) helped write the Python/Streamlit code, translate my R RCBD analysis into Python,
write the PCA and design-regression code, and with the formatting for this readme and the slides.
I checked the power calculations against simulation and in R, checked the Python RCBD results against
my original R output, and read the SciPy, statsmodels and scikit-learn documentation for unfamiliar functions.
The project question, data, analysis decisions, interpretation, report and presentation narration are my own.
Full details: `AI_DISCLOSURE.md`.
