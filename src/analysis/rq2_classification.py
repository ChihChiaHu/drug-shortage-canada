# ======================================================================
# RQ2: On the day a shortage is reported, will the drug be in shortage
#      90 days later?   [Owner: Shradha]
#
# Input : model_data.csv (built by build_model_data.py)
# Output: rq2_results.txt, rq2_calibration.png, rq2_importance.png
#
# Design (answers Vivian's draft feedback #3, #4, #5, #6 and #9)
#   - Target y90: 1 if the shortage has started and not ended on day 90 after
#     the report date (one origin for every report).
#   - Time split: train on reports created up to Dec 31, 2023 whose day 90 is also
#     before the cutoff (so every training label was known at the cutoff); test on
#     reports created in 2024 or later.
#   - Two feature sets:
#       SAFE      fields that cannot be edited after the report date
#       EDITABLE  reason, comment, Tier 3 flag and reporting delay, which companies
#                 can change later (possible leakage); used only for an upper bound
#   - Models, each wrapped in a scikit-learn Pipeline so preprocessing is learned
#     on the training folds only:
#       (1) logistic regression on the reason only (simple baseline)
#       (2) logistic regression on SAFE features
#       (3) gradient boosting on SAFE features (main model), tuned with
#           cross-validation grouped by DIN on the training data
#       (4) gradient boosting on SAFE + EDITABLE features (upper bound)
#   - Metrics on the test set: PR AUC (main, because 37% are positive), ROC AUC,
#     Brier score, calibration. Model comparisons use the paired difference on the
#     same test reports with a 95% CI from a bootstrap that resamples DINs.
#
# Setup: pip install scikit-learn pandas numpy matplotlib
# ======================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

CUTOFF = pd.Timestamp("2023-12-31")
SEED = 42
RNG = np.random.default_rng(SEED)
lines = []


def note(label, value):
    # print a result and keep it for rq2_results.txt
    print(f"{label}: {value}")
    lines.append(f"{label}: {value}")


BLUE, ORANGE, AQUA, GRAY, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#8f8e89", "#52514e"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.edgecolor": "#c9c8c2",
    "axes.labelcolor": INK2, "axes.titlelocation": "left", "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": "#ecebe7",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})

# ---------- 1. load data and split by time ----------
df = pd.read_csv("model_data.csv", dtype={"din8": str}, parse_dates=["created_date"])
df = df[df["y90"].notna()].copy()
known_by_cutoff = df["created_date"] + pd.Timedelta(days=90) <= CUTOFF
train = df[(df["created_date"] <= CUTOFF) & known_by_cutoff].copy()
test = df[df["created_date"] > CUTOFF].copy()
note("Train / test", f"{len(train):,} ({train['y90'].mean():.1%} positive) / "
     f"{len(test):,} ({test['y90'].mean():.1%} positive)")

# company groups are fixed on the training data only
TOP_CO = train["company_name"].value_counts().head(15).index
for d in (train, test):
    d["company"] = d["company_name"].where(d["company_name"].isin(TOP_CO), "Other company")
    d["log_prior_reports_din"] = np.log1p(d["prior_reports_din"])
    d["log_prior_reports_company"] = np.log1p(d["prior_reports_company"])

# ---------- 2. feature sets ----------
SAFE_NUM = ["alt_marketed", "alt_available", "alt_in_shortage", "public_plans", "plans_missing",
            "log_prior_reports_din", "log_prior_reports_company", "oral", "pre_start",
            "days_to_anticipated_start"]
SAFE_CAT = ["atc1", "company"]
EDIT_NUM = ["has_comment", "tier3", "reporting_delay"]
EDIT_CAT = ["reason"]
y_tr, y_te = train["y90"].astype(int).values, test["y90"].astype(int).values
groups = train["din8"].values


def make_pipeline(num, cat, model, scale=False):
    """Preprocessing + model in one Pipeline (fitted on training folds only)."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    pre = ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False), cat),
    ])
    return Pipeline([("pre", pre), ("model", model)])


# ---------- 3. baselines: logistic regression ----------
logit = lambda: LogisticRegression(max_iter=3000, class_weight="balanced")
m_reason = make_pipeline([], ["reason"], logit()).fit(train, y_tr)
m_logit_safe = make_pipeline(SAFE_NUM, SAFE_CAT, logit(), scale=True).fit(train, y_tr)

# ---------- 4. gradient boosting, tuned with DIN-grouped cross-validation ----------
# The search only uses the training data. Try changing PARAM_GRID or N_ITER.
PARAM_GRID = {
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__max_leaf_nodes": [15, 31, 63],
    "model__min_samples_leaf": [20, 50, 100],
    "model__l2_regularization": [0.0, 1.0, 5.0],
}
N_ITER = 15


def tuned_gb(num, cat):
    pipe = make_pipeline(num, cat, HistGradientBoostingClassifier(
        max_iter=300, early_stopping=True, random_state=SEED))
    search = RandomizedSearchCV(pipe, PARAM_GRID, n_iter=N_ITER, scoring="average_precision",
                                cv=GroupKFold(5), random_state=SEED, n_jobs=1)
    search.fit(train, y_tr, groups=groups)
    return search


s_safe = tuned_gb(SAFE_NUM, SAFE_CAT)
note("Best parameters, gradient boosting (safe)", s_safe.best_params_)
note("CV PR AUC, gradient boosting (safe)", f"{s_safe.best_score_:.3f}")
s_edit = tuned_gb(SAFE_NUM + EDIT_NUM, SAFE_CAT + EDIT_CAT)
note("CV PR AUC, gradient boosting (safe + editable)", f"{s_edit.best_score_:.3f}")

# ---------- 5. test-set evaluation ----------
models = {
    "Logistic, reason only (baseline)": m_reason,
    "Logistic, safe features": m_logit_safe,
    "Gradient boosting, safe features (main)": s_safe.best_estimator_,
    "Gradient boosting, safe + editable (upper bound)": s_edit.best_estimator_,
}
P = {k: m.predict_proba(test)[:, 1] for k, m in models.items()}
note("Test prevalence (PR AUC of a random model)", f"{y_te.mean():.3f}")
for k, p in P.items():
    note(f"Test PR AUC / ROC AUC / Brier, {k}",
         f"{average_precision_score(y_te, p):.3f} / {roc_auc_score(y_te, p):.3f} / {brier_score_loss(y_te, p):.3f}")

# paired bootstrap by DIN: resample DINs, compare two models on the same reports
ud = test["din8"].unique()
idx = pd.Series(np.arange(len(test))).groupby(test["din8"].values).apply(list).to_dict()
COMPARE = [
    ("Gradient boosting, safe features (main)", "Logistic, reason only (baseline)"),
    ("Gradient boosting, safe features (main)", "Logistic, safe features"),
    ("Gradient boosting, safe + editable (upper bound)", "Gradient boosting, safe features (main)"),
]
for a, b in COMPARE:
    diffs = []
    for _ in range(500):
        ii = np.concatenate([idx[d] for d in RNG.choice(ud, len(ud), replace=True)])
        diffs.append(average_precision_score(y_te[ii], P[a][ii]) - average_precision_score(y_te[ii], P[b][ii]))
    note(f"PR AUC difference: {a} minus {b}",
         f"{np.mean(diffs):+.3f} (95% CI {np.percentile(diffs, 2.5):+.3f} to {np.percentile(diffs, 97.5):+.3f})")

# ---------- 6. calibration ----------
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
for (k, col) in zip(list(P)[1:], [GRAY, BLUE, ORANGE]):
    frac, mean_pred = calibration_curve(y_te, P[k], n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac, "o-", ms=3, color=col, label=k.replace(" (main)", "").replace(" (upper bound)", ""))
ax.set_xlabel("Predicted probability")
ax.set_ylabel("Observed share in shortage on day 90")
ax.set_title("Calibration on the 2024+ test set")
ax.legend(frameon=False, fontsize=7)
fig.savefig("rq2_calibration.png")
plt.show()
# class_weight="balanced" shifts logistic probabilities upward; the boosting model is unweighted

# ---------- 7. which features matter (permutation importance on the test set) ----------
main = models["Gradient boosting, safe features (main)"]
X_te = test[SAFE_NUM + SAFE_CAT]
imp = permutation_importance(main, X_te, y_te, scoring="average_precision", n_repeats=5, random_state=SEED)
imp = pd.Series(imp.importances_mean, index=X_te.columns).sort_values()
note("Permutation importance (drop in PR AUC)", ", ".join(f"{k} {v:.3f}" for k, v in imp[::-1].items()))
fig, ax = plt.subplots(figsize=(6, 4))
ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
ax.set_xlabel("Drop in test PR AUC when the feature is shuffled")
ax.set_title("Feature importance, main model")
fig.savefig("rq2_importance.png")
plt.show()

with open("rq2_results.txt", "w") as f:
    f.write("\n".join(lines))
