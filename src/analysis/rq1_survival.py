# ======================================================================
# RQ1: How long will a drug shortage last, and which factors are associated
#      with longer shortages?   [Owner: Junyin]
#
# Input : model_data.csv (built by build_model_data.py; every feature is known
#         on the report date)
# Output: rq1_results.txt, rq1_hazard_ratios.csv, rq1_forest_plot.png,
#         rq1_calibration.png
#
# Design (answers Vivian's draft feedback #1, #5 and #6)
#   - Time is measured from the actual start of the shortage.
#   - Delayed entry: a shortage only enters our data on its report date, so it is
#     "at risk" from max(0, reporting delay) days (lifelines entry_col).
#   - Right censoring: active shortages are censored at the snapshot date, and the
#     540 questionable long reports (cancelled or not updated for a year) are
#     censored at their last update instead of being treated as still active.
#   - Time split: train on reports created up to Dec 31, 2023; test on reports
#     created in 2024 or later. Training outcomes are cut at the cutoff
#     (administrative censoring), so the model never sees resolutions that
#     happened in the test period.
#   - Standard errors are clustered by DIN, because the same drug has repeated
#     shortages.
#   - Models: (1) baseline Cox with the reason only, (2) multivariable Cox,
#     (3) Cox stratified by reason if the proportional hazards test fails,
#     (4) Weibull accelerated failure time (AFT) model.
#   - Evaluation on the test set: concordance index (C-index) and calibration
#     of the predicted share still in shortage at 90 and 180 days, with paired
#     bootstrap confidence intervals that resample DINs.
#
# Setup: pip install lifelines pandas numpy matplotlib scikit-learn
# ======================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, WeibullAFTFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
from sklearn.model_selection import GroupKFold

SNAPSHOT = pd.Timestamp("2026-11-01")
CUTOFF = pd.Timestamp("2023-12-31")
RNG = np.random.default_rng(42)
lines = []


def note(label, value):
    # print a result and keep it for rq1_results.txt
    print(f"{label}: {value}")
    lines.append(f"{label}: {value}")


BLUE, ORANGE, GRAY, INK2 = "#2a78d6", "#eb6834", "#8f8e89", "#52514e"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.edgecolor": "#c9c8c2",
    "axes.labelcolor": INK2, "axes.titlelocation": "left", "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": "#ecebe7",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})

# ---------- 1. load data ----------
df = pd.read_csv("model_data.csv", dtype={"din8": str},
                 parse_dates=["created_date", "actual_start_date", "actual_end_date", "updated_date"])
note("Reports", f"{len(df):,}")


# ---------- 2. durations, delayed entry and censoring ----------
def survival_frame(d, cutoff=None, questionable="censor"):
    """Build duration, event and entry for one data split.

    cutoff: if given, outcomes after this date are not used (administrative censoring).
    questionable: "censor" (at last update), "keep" (as reported) or "drop".
    """
    d = d.copy()
    end = d["actual_end_date"].where(d["event"] == 1, SNAPSHOT)
    event = d["event"].copy()
    q = d["questionable_long"] == 1
    if questionable == "censor":
        end = end.where(~q, d["updated_date"])
        event = event.where(~q, 0)
    elif questionable == "drop":
        d, end, event = d[~q], end[~q], event[~q]
    if cutoff is not None:
        after = end > cutoff
        end = end.where(~after, cutoff)
        event = event.where(~after, 0)
    d["T"] = (end - d["actual_start_date"]).dt.days
    d["E"] = event.astype(int)
    d["entry"] = d["reporting_delay"]
    return d[d["T"] > d["entry"]]


train_raw = df[df["created_date"] <= CUTOFF]
test_raw = df[df["created_date"] > CUTOFF]
train = survival_frame(train_raw, cutoff=CUTOFF)
test = survival_frame(test_raw)
note("Train / test reports used", f"{len(train):,} / {len(test):,}")
note("Train events / test events", f"{train['E'].sum():,} / {test['E'].sum():,}")

# ---------- 3. features (categories fixed on the training data only) ----------
TOP_ATC = train["atc1"].value_counts().head(8).index
TOP_CO = train["company_name"].value_counts().head(10).index


def features(d):
    """One-hot features known on the report date. Reference levels are dropped."""
    X = pd.DataFrame(index=d.index)
    X["reason"] = d["reason"]
    X["atc"] = d["atc1"].where(d["atc1"].isin(TOP_ATC), "Other")
    X["alt_available"] = pd.cut(d["alt_available"].fillna(0), [-1, 0, 2, 1000], labels=["0", "1-2", "3+"])
    X["coverage"] = pd.cut(d["public_plans"], [-1, 0, 5, 11], labels=["none", "1-5", "6-11"]) \
        .cat.add_categories("not linked").fillna("not linked")
    X["company"] = d["company_name"].where(d["company_name"].isin(TOP_CO), "Other company")
    X = pd.get_dummies(X, dtype=float)
    X = X.drop(columns=["reason_Manufacturing", "atc_N", "alt_available_0", "coverage_6-11",
                        "company_Other company"], errors="ignore")
    X["log_prior_reports_din"] = np.log1p(d["prior_reports_din"])
    X["oral"] = d["oral"]
    X["pre_start"] = d["pre_start"]
    return X


def model_frame(d, cols=None):
    X = features(d)
    if cols is not None:
        X = X.reindex(columns=cols, fill_value=0.0)
    X = X.loc[:, X.std() > 0] if cols is None else X
    return pd.concat([X, d[["T", "E", "entry", "din8"]]], axis=1)


tr = model_frame(train)
COLS = [c for c in tr.columns if c not in ["T", "E", "entry", "din8"]]
te = model_frame(test, COLS)
REASON_COLS = [c for c in COLS if c.startswith("reason_")]

# ---------- 4. choose the penalizer with cross-validation on the training data ----------
# GroupKFold keeps all reports of a DIN in the same fold. The test set is not used here.
# Try other values in PENALIZERS to see how the C-index changes.
PENALIZERS = [0.001, 0.01, 0.1, 1.0]


def fit_cox(d, cols, penalizer, strata=None, robust=True):
    """Cox model with delayed entry. robust=True clusters standard errors by DIN
    (slower; not needed when we only compare predictions in cross-validation)."""
    m = CoxPHFitter(penalizer=penalizer)
    use = cols + ["T", "E", "entry"] + (["din8"] if robust else []) + ([] if strata is None else [strata])
    m.fit(d[use], "T", "E", entry_col="entry", cluster_col="din8" if robust else None,
          robust=robust, strata=None if strata is None else [strata])
    return m


def s_at(m, d, t):
    """Predicted probability of still being in shortage at day t (higher = longer)."""
    sf = m.predict_survival_function(d, times=[t]).T
    return sf.reindex(d.index).iloc[:, 0].values  # stratified models return rows grouped by stratum


cv_rows = []
for pen in PENALIZERS:
    scores = []
    for a, b in GroupKFold(5).split(tr, groups=tr["din8"]):
        m = fit_cox(tr.iloc[a], COLS, pen, robust=False)
        b_ = tr.iloc[b]
        scores.append(concordance_index(b_["T"], s_at(m, b_, 90), b_["E"]))
    cv_rows.append((pen, np.mean(scores), np.std(scores)))
    note(f"CV C-index, penalizer {pen}", f"{np.mean(scores):.4f} (sd {np.std(scores):.4f})")
BEST_PEN = max(cv_rows, key=lambda r: r[1])[0]
note("Chosen penalizer", BEST_PEN)

# ---------- 5. fit the models on the full training set ----------
base = fit_cox(tr, REASON_COLS, BEST_PEN)
cox = fit_cox(tr, COLS, BEST_PEN)
aft = WeibullAFTFitter(penalizer=BEST_PEN)
aft.fit(tr[COLS + ["T", "E", "entry"]], "T", "E", entry_col="entry")

hr = cox.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].copy()
hr.columns = ["HR", "low", "high", "p"]
hr.round(3).to_csv("rq1_hazard_ratios.csv")
print(hr.round(2).to_string())

# ---------- 6. proportional hazards test (Schoenfeld residuals, rank time) ----------
# lifelines cannot compute Schoenfeld residuals with delayed entry, so the test is run on the
# same model refitted without the entry column. Half of the reports are filed within one day
# of the start, so this is a close approximation; we state this limitation in the report.
cox_noentry = CoxPHFitter(penalizer=BEST_PEN).fit(tr[COLS + ["T", "E"]], "T", "E")
ph = proportional_hazard_test(cox_noentry, tr[COLS + ["T", "E"]], time_transform="rank")
ph_tab = ph.summary.sort_values("p")
bad = ph_tab[ph_tab["p"] < 0.01]
note("Variables failing the PH test (p < .01)", f"{len(bad)} of {len(ph_tab)}: " +
     ", ".join(bad.index.astype(str)[:10]))
reason_fails = any(i.startswith("reason_") for i in bad.index)
strat = None
if reason_fails:
    # stratify by reason: each reason gets its own baseline hazard
    tr["reason_stratum"] = train.loc[tr.index, "reason"].values
    te["reason_stratum"] = test.loc[te.index, "reason"].values
    strat = fit_cox(tr, [c for c in COLS if c not in REASON_COLS], BEST_PEN, strata="reason_stratum")
    note("Stratified Cox fitted", "reason used as strata because it failed the PH test")

# ---------- 7. test-set evaluation ----------
models = {"Cox, reason only (baseline)": base, "Cox, multivariable": cox, "Weibull AFT": aft}
if strat is not None:
    models["Cox, stratified by reason"] = strat
pred = {}
for name, m in models.items():
    pred[name] = s_at(m, te, 90)
    note(f"Test C-index, {name}", f"{concordance_index(te['T'], pred[name], te['E']):.4f}")

# paired bootstrap by DIN for the C-index difference against the baseline
ud = te["din8"].unique()
idx = pd.Series(np.arange(len(te))).groupby(te["din8"].values).apply(list).to_dict()
for name in [n for n in models if n != "Cox, reason only (baseline)"]:
    diffs = []
    for _ in range(300):
        ii = np.concatenate([idx[d] for d in RNG.choice(ud, len(ud), replace=True)])
        t_, e_ = te["T"].values[ii], te["E"].values[ii]
        diffs.append(concordance_index(t_, pred[name][ii], e_)
                     - concordance_index(t_, pred["Cox, reason only (baseline)"][ii], e_))
    note(f"C-index gain over baseline, {name} (paired DIN bootstrap)",
         f"{np.mean(diffs):+.4f} (95% CI {np.percentile(diffs, 2.5):+.4f} to {np.percentile(diffs, 97.5):+.4f})")

# calibration: predicted vs observed share still in shortage at 90 and 180 days,
# by fifths of predicted risk (observed uses Kaplan-Meier with delayed entry)
main_name = "Cox, stratified by reason" if strat is not None else "Cox, multivariable"
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, t in zip(axes, [90, 180]):
    p = s_at(models[main_name], te, t)
    grp = pd.qcut(p, 5, labels=False, duplicates="drop")
    obs, prd = [], []
    for g in np.unique(grp):
        sel = grp == g
        k = KaplanMeierFitter().fit(te["T"][sel], te["E"][sel], entry=te["entry"][sel])
        obs.append(float(k.predict(t)))
        prd.append(p[sel].mean())
    ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
    ax.plot(prd, obs, "o-", color=BLUE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"Predicted share still in shortage at day {t}")
    ax.set_ylabel("Observed share (Kaplan-Meier)")
    ax.set_title(f"Calibration at {t} days")
    note(f"Calibration at {t} days (predicted vs observed, by fifth)",
         ", ".join(f"{a:.2f}/{b:.2f}" for a, b in zip(prd, obs)))
fig.tight_layout()
fig.savefig("rq1_calibration.png")
plt.show()

# ---------- 8. forest plot of the multivariable hazard ratios ----------
h = hr.sort_values("HR")
fig, ax = plt.subplots(figsize=(7, 0.28 * len(h) + 1))
y = np.arange(len(h))
ax.errorbar(h["HR"], y, xerr=[h["HR"] - h["low"], h["high"] - h["HR"]], fmt="o", color=BLUE,
            ecolor=INK2, ms=4, capsize=2)
ax.axvline(1, color=GRAY, ls="--", lw=1)
ax.set_yticks(y)
ax.set_yticklabels(h.index, fontsize=7)
ax.set_xscale("log")
ax.set_xlabel("Hazard ratio of resolution (log scale; < 1 means longer shortages)")
ax.set_title("Multivariable Cox model: hazard ratios with 95% CI")
fig.savefig("rq1_forest_plot.png")
plt.show()

# ---------- 9. sensitivity: three ways to handle the questionable long reports ----------
for how in ["censor", "keep", "drop"]:
    tr_s = model_frame(survival_frame(train_raw, cutoff=CUTOFF, questionable=how), COLS)
    m = fit_cox(tr_s, COLS, BEST_PEN)
    r = m.summary.loc[["alt_available_3+", "reason_ActiveIngredient", "reason_Shipping"], "exp(coef)"]
    note(f"Sensitivity ({how} questionable): HR 3+ available alternatives / active ingredient / shipping",
         " / ".join(f"{v:.2f}" for v in r))

# AFT: time ratios are easier to explain (above 1 = longer shortages)
tr_ratio = np.exp(aft.params_["lambda_"]).drop("Intercept")
note("AFT time ratios (top 5 longer)", ", ".join(f"{k} {v:.2f}" for k, v in tr_ratio.sort_values().tail(5).items()))
note("AFT time ratios (top 5 shorter)", ", ".join(f"{k} {v:.2f}" for k, v in tr_ratio.sort_values().head(5).items()))

with open("rq1_results.txt", "w") as f:
    f.write("\n".join(lines))
