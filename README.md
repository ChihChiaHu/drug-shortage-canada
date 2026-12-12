# Predicting the Duration of Drug Shortages in Canada

ALY6630 final project, Group 1 (Northeastern University, Toronto).
Team: Justin Hu, Junyin Zhang, Shradha Ganesh, Zijuan Song, Ruhanshi Rajesh Gohar.

We use every drug shortage report filed with Health Canada since mandatory reporting
began in 2017, linked to the Drug Product Database (DPD) and CIHI public formulary
coverage, to answer four questions:

| RQ | Question | Method | Notebook | Owner |
|---|---|---|---|---|
| RQ1 | How long will a shortage last, and which factors are associated with longer shortages? | Cox model with delayed entry, stratified Cox, Weibull AFT | `notebooks/rq1_survival.ipynb` | Junyin |
| RQ2 | On the report date, will the drug be in shortage 90 days later? | Logistic regression baselines, gradient boosting | `notebooks/rq2_classification.ipynb` | Shradha |
| RQ3 | Which companies and drug classes form high-risk groups? | k-means and Ward clustering on rates per product-year | `notebooks/rq3_clustering.ipynb` | Justin |
| RQ4 | Can comments reclassify shortages reported as "Other"? | TF-IDF classifier, manual annotation, Cohen's kappa | `notebooks/rq4_text.ipynb` | Zijuan |

Ruhanshi presents the time trends and missing-value analysis (`notebooks/revised_analysis.ipynb`)
and was the second annotator for RQ4.

## Pipeline

```
step 1  src/pipeline/step1_pull_shortages_api.py   download all reports from the API (optional, --pull)
step 2  src/pipeline/step2_dpd_match.py            join reports to the DPD by DIN (all four extract sets)
step 3  src/pipeline/step3_clean_and_eda.py        clean, build point-in-time features, EDA figures
step 4  src/pipeline/step4_build_model_data.py     modelling table: features known on the report date + labels
then    src/analysis/*.py                          EDA for the feedback, RQ1, RQ2, RQ3, RQ4
last    src/dashboard/build_dashboard_data.py      refit RQ1/RQ2 models on all data, score open shortages
```

Run everything with one command:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                  # uses the files in data/raw (see data/README.md)
python run_all.py --only rq1       # run one step
python -m pytest                   # run the tests
```

Every script runs inside `data/work` (not tracked). Processed tables are copied to
`data/processed` and result summaries to `results/`.

## Dashboard

`app.py` is a Streamlit dashboard with four views: an overview of open and new shortages, a
filterable watchlist of open shortages (available alternatives, public coverage, RQ1 chance of
still being open in 90 days, RQ2 day-90 risk for recent reports), company and drug class risk
clusters from RQ3, and a short explanation of each score. It only reads the small tables in
`data/dashboard/`, so it needs no credentials and no model fitting.

```bash
streamlit run app.py
```

## Design choices that prevent data leakage

- The prediction point is the report creation date. Every feature is measured on or before it
  (earlier reports, alternatives from the DPD status history, coverage from CIHI dates).
- The RQ2 target uses one origin for every report: in shortage on day 90 after the report date.
- Models are trained on reports created up to 2023 and tested on reports from 2024 onward.
  Survival training outcomes are censored at the cutoff (administrative censoring).
- Cross-validation folds are grouped by DIN (and by company for text), so repeated shortages and
  company comment templates never appear on both sides of a split.
- Fields that companies can edit after the report date (reason, comment, Tier 3 flag) are kept out of
  the main RQ2 model and reported separately as an upper bound.

## Security

API credentials are read from the environment variables `HPS_EMAIL` and `HPS_PASSWORD`, or typed
at a prompt. They are never written to code or files. The data has no personal information.

## Repository layout

```
run_all.py            runs the pipeline in order
requirements.txt      pinned package versions
src/pipeline/         data steps 1 to 4
src/analysis/         analysis scripts (same code as the notebooks)
notebooks/            executed notebooks with results
tests/                unit, integration and end-to-end tests (pytest)
data/raw/             raw inputs (not in git, see data/README.md)
data/processed/       cleaned tables and annotation files
data/dashboard/       precomputed tables read by the dashboard
src/dashboard/        builds the dashboard tables
app.py                Streamlit dashboard
results/              text summaries of each RQ
```
