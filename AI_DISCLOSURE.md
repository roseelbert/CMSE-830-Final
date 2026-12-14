# AI-use disclosure — CMSE 830 Final Project (Rose Elbert)

**Tool:** Claude (Anthropic), Claude Opus model, via claude.ai.

## Where AI was used (code and implementation only)
| Task | Representative prompt / purpose |
|---|---|
| Streamlit app layout, the RCBD tab, the design regression and PCA sections | "Add an RCBD tab with emmeans and Tukey letters"; "put the PCA into repeated measures"; "simplify the analysis" |
| Translating the R RCBD workflow (`lm`, `emmeans`, `cld`) into Python (`rcbd.py`) | "Can you recreate this R script in Python?" |
| PCA and design-regression helper code (`freshness.py`, `design_regression.py`, `design_reg.py`) | implementing the instructor's suggestions from midterm feedback |
| Notebook code cells, README structure, requirements.txt | organizing the repository |

## How the output was checked
- **RCBD:** Python results compared row by row with the original R output stored in
  `data/raw/uv_prop_data.xlsx`: 78 of 93 tables match exactly (means, CIs, df, letters). Each of the
  15 mismatches was traced to a spreadsheet error or a later data edit.
- **Power formula:** checked against Monte Carlo simulation (144 designs) and in R (midterm).
- **Design regression:** log f coefficient checked against the theoretical value (−2); performance
  checked on held-out designs.
- **PCA:** checked loadings for stability (leave one unit out).
- Ran every tab and widget combination of the app to check for errors.

## What I changed, corrected or decided
[Fill in: e.g., chose which analyses to include, the decision to average to experimental units
because each measure used different plants, which treatments/levels to compare, wording in the app,
anything you rejected or fixed.]

## My own contribution
[Fill in: the project question and audience, collection of both datasets, original R analysis,
design and interpretation decisions, the written report and presentation.]

The written report, presentation and demo narration were written by me without generative AI.
