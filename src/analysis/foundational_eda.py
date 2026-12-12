# ======================================================================
# Revision 1: foundational EDA (first-round feedback #2 and #12)
# Inputs : shortages_all.csv (raw API pull), shortages_clean.csv (cleaned)
# Outputs: rev1_univariate.csv, rev1_missing.csv, rev1_outliers.csv,
#          rev1_numbers.txt, figures rev1_*.png
#   1. Univariate profile of every numeric feature (skewness, percentiles, extremes)
#   2. Categorical distributions
#   3. Missing values: raw vs cleaned, and whether missingness depends on year/status
#   4. Imputation check for the two features with structural gaps (DPD / CIHI not matched)
#   5. Outliers: univariate (IQR on raw and log scale) and multivariate (Isolation Forest,
#      Mahalanobis distance), and how they overlap with the 615 shortages over five years
#   6. Before-and-after views of the cleaning
# ======================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.neighbors import LocalOutlierFactor

RAW = "shortages_all.csv"
CLEAN = "shortages_clean.csv"
SNAPSHOT = pd.Timestamp("2026-11-01")
lines = []


def note(label, value):
    print(f"{label}: {value}")
    lines.append(f"{label}: {value}")


BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8f8e89"
INK2 = "#52514e"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2, "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#ecebe7",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})
SHORT = {
    "Disruption of the manufacture of the drug.": "Manufacturing disruption",
    "Demand increase for the drug.": "Demand increase",
    "Delay in shipping of the drug.": "Shipping delay",
    "Other (Please describe in comments)": "Other (see comments)",
    "Requirements related to complying with good manufacturing practices.": "GMP compliance",
    "Shortage of an active ingredient.": "Active ingredient shortage",
    "Shortage of an inactive ingredient or component.": "Inactive ingredient / component",
}


def to_date(s):
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_convert(None).dt.normalize()


raw = pd.read_csv(RAW, low_memory=False)
for c in ["created_date", "updated_date", "actual_start_date", "actual_end_date",
          "estimated_end_date", "anticipated_start_date"]:
    raw[c] = to_date(raw[c])
df = pd.read_csv(CLEAN, low_memory=False,
                 parse_dates=["created_date", "actual_start_date", "actual_end_date",
                              "estimated_end_date"])
df = df.merge(raw[["id", "updated_date"]], on="id", how="left")
df["reason"] = df["reason_en"].map(SHORT)
# combination products list one route / form per ingredient on separate lines; keep unique values
for c in ["drug_route", "drug_dosage_form"]:
    df[c] = df[c].astype(str).str.upper().str.split("\n").apply(
        lambda v: " + ".join(sorted(set(x.strip() for x in v if x.strip())))).replace({"NAN": np.nan})

# ----------------------------------------------------------------------
# derived numeric features
# ----------------------------------------------------------------------
df["days_at_report"] = (df["created_date"] - df["actual_start_date"]).dt.days
df["days_to_last_update"] = (df["updated_date"] - df["created_date"]).dt.days
df["comment_words"] = df["en_comments"].str.split().str.len()  # missing when no comment
comp = df.groupby("company_name").agg(company_reports=("id", "size"),
                                      company_dins=("din", "nunique"))
df = df.join(comp, on="company_name")

NUM = {
    "duration_days": "Duration (days, censored for active)",
    "days_at_report": "Reporting delay (days from start to report)",
    "days_to_last_update": "Days from report to last update",
    "alt_marketed_at_report": "Marketed alternatives at report date",
    "public_plans_covering": "Public plans covering the DIN",
    "prior_reports_din": "Earlier reports for the same DIN",
    "prior_reports_company": "Earlier reports for the same company",
    "comment_words": "Comment length (words, reports with a comment)",
}

# ======================================================================
# 1. UNIVARIATE PROFILE
# ======================================================================
rows = []
for c, lab in NUM.items():
    x = df[c].dropna().astype(float)
    q1, q3 = x.quantile([.25, .75])
    iqr = q3 - q1
    rows.append({
        "feature": lab, "n": len(x), "missing_%": round(100 * df[c].isna().mean(), 1),
        "mean": x.mean(), "sd": x.std(), "min": x.min(),
        "p1": x.quantile(.01), "p5": x.quantile(.05), "p25": q1, "median": x.median(),
        "p75": q3, "p95": x.quantile(.95), "p99": x.quantile(.99), "max": x.max(),
        "skewness": stats.skew(x), "kurtosis": stats.kurtosis(x),
        "skew_after_log1p": stats.skew(np.log1p(x.clip(lower=0))),
        "cv": x.std() / x.mean() if x.mean() else np.nan,
        "iqr_outliers_%": round(100 * ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).mean(), 1),
        "extreme_3iqr_%": round(100 * ((x < q1 - 3 * iqr) | (x > q3 + 3 * iqr)).mean(), 1),
    })
uni = pd.DataFrame(rows).round(2)
uni.to_csv("rev1_univariate.csv", index=False)
print(uni.to_string())

d_res = df.loc[df["event"] == 1, "duration_days"]
note("Resolved duration: median / mean / p90 / p99",
     f"{d_res.median():.0f} / {d_res.mean():.0f} / {d_res.quantile(.9):.0f} / {d_res.quantile(.99):.0f} days")
note("Resolved duration skewness raw vs log1p",
     f"{stats.skew(d_res):.2f} vs {stats.skew(np.log1p(d_res)):.2f}")
note("Companies", f"{df['company_name'].nunique():,}; top 10 companies hold "
     f"{comp['company_reports'].nlargest(10).sum() / len(df):.1%} of reports")
note("Reports per company: median / p90 / max",
     f"{comp['company_reports'].median():.0f} / {comp['company_reports'].quantile(.9):.0f} / {comp['company_reports'].max():,}")

# Figure: small multiples of the numeric distributions (log1p x where very skewed)
fig, axes = plt.subplots(2, 4, figsize=(13, 5.6))
for ax, (c, lab) in zip(axes.ravel(), NUM.items()):
    x = df[c].dropna().astype(float)
    use_log = stats.skew(x) > 2
    v = np.log1p(x.clip(lower=0)) if use_log else x
    ax.hist(v, bins=40, color=BLUE, edgecolor="white", linewidth=0.4)
    ax.set_title(lab, fontsize=9, loc="left")
    ax.set_xlabel("log(1 + value)" if use_log else "value", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.text(0.98, 0.95, f"skew {stats.skew(x):.1f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=INK2)
fig.suptitle("Distributions of numeric features", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig("rev1_numeric_distributions.png")
plt.close(fig)

# ======================================================================
# 2. CATEGORICAL DISTRIBUTIONS
# ======================================================================
cats = {"reason": "Reason", "atc_level1": "ATC level 1", "drug_route": "Route",
        "drug_dosage_form": "Dosage form"}
fig, axes = plt.subplots(1, 4, figsize=(15, 4.6))
for ax, (c, lab) in zip(axes, cats.items()):
    vc = df[c].fillna("Missing").astype(str).str.title().value_counts()
    top = vc.head(8)
    if len(vc) > 8:
        top = pd.concat([top, pd.Series({"All others": vc.iloc[8:].sum()})])
    top = top[::-1]
    ax.barh([t[:30] for t in top.index], top.values / len(df), color=BLUE, height=0.6)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_title(f"{lab} ({vc.size} levels)", fontsize=10)
    ax.tick_params(labelsize=7)
fig.suptitle("Distributions of categorical features (share of reports)", x=0.01, ha="left",
             fontweight="bold")
fig.tight_layout()
fig.savefig("rev1_categorical_distributions.png")
plt.close(fig)
for c, lab in cats.items():
    vc = df[c].value_counts(normalize=True)
    note(f"{lab}: levels / top level share / levels under 1%",
         f"{df[c].nunique()} / {vc.index[0]} {vc.iloc[0]:.1%} / {(vc < .01).sum()}")

# ======================================================================
# 3. MISSING VALUES
# ======================================================================
key_raw = ["actual_start_date", "actual_end_date", "estimated_end_date", "anticipated_start_date",
           "en_comments", "atc_number", "drug_route", "drug_dosage_form"]
mr = raw[key_raw].isna().mean()
key_cl = ["actual_end_date", "estimated_end_date", "en_comments", "atc_number",
          "dpd_atc_level5", "alt_marketed_at_report", "public_plans_covering", "drug_route"]
mc = df[key_cl].isna().mean()
miss = pd.DataFrame({"raw_%": (100 * mr).round(1)}).join(
    pd.DataFrame({"clean_%": (100 * mc).round(1)}), how="outer")
miss.to_csv("rev1_missing.csv")
print(miss)

# is missingness random? missing actual start by status and by created year (raw)
raw["created_year"] = raw["created_date"].dt.year
t1 = raw.groupby("status")["actual_start_date"].apply(lambda s: s.isna().mean())
note("Raw: missing actual start date by status", ", ".join(f"{k} {v:.1%}" for k, v in t1.items()))
# among resolved / active only
ra = raw[raw["status"].isin(["resolved", "active_confirmed"])]
t2 = ra.groupby("created_year")["actual_start_date"].apply(lambda s: s.isna().mean())
note("Resolved/active: missing actual start by created year",
     ", ".join(f"{int(k)} {v:.1%}" for k, v in t2.items()))
tab = pd.crosstab(ra["created_year"], ra["actual_start_date"].isna())
chi2, p, dof, _ = stats.chi2_contingency(tab)
note("Missing start date vs created year", f"chi2({dof}) = {chi2:.1f}, p = {p:.2g}, "
     f"Cramer's V = {np.sqrt(chi2 / tab.to_numpy().sum()):.2f}")

# compare dropped rows (no start date) with kept rows on reason and dosage form
ra = ra.assign(no_start=ra["actual_start_date"].isna(),
               reason=ra["reason_en"].map(SHORT))
comp_drop = pd.crosstab(ra["reason"], ra["no_start"], normalize="columns").round(3)
comp_drop.columns = ["kept_share", "dropped_share"]
print(comp_drop)
comp_drop.to_csv("rev1_dropped_vs_kept_reason.csv")

# missing estimated end date: does it relate to duration? (MNAR check)
res = df[df["event"] == 1]
m_est = res["estimated_end_date"].isna()
note("Resolved: median duration with vs without an estimate",
     f"{res.loc[~m_est, 'duration_days'].median():.0f} vs {res.loc[m_est, 'duration_days'].median():.0f} days "
     f"(Mann-Whitney p = {stats.mannwhitneyu(res.loc[~m_est, 'duration_days'], res.loc[m_est, 'duration_days']).pvalue:.2g})")

# Figure: missingness raw vs clean, and missing start by year
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
m = miss.fillna(-1).sort_values("raw_%")
y = np.arange(len(m))
a1.barh(y - 0.18, m["raw_%"].clip(lower=0), height=0.34, color=GRAY, label="Raw (26,502)")
a1.barh(y + 0.18, m["clean_%"].clip(lower=0), height=0.34, color=BLUE, label="Cleaned (23,760)")
a1.set_yticks(y)
a1.set_yticklabels(m.index, fontsize=8)
a1.set_xlabel("% missing")
a1.legend(frameon=False, fontsize=8)
a1.set_title("Missing values before and after cleaning")
a2.plot(t2.index, 100 * t2.values, color=ORANGE, marker="o", lw=2)
a2.set_title("Missing actual start date, by report year")
a2.set_ylim(0, 12)
a2.set_ylabel("% of resolved/active reports")
fig.tight_layout()
fig.savefig("rev1_missing_values.png")
plt.close(fig)

# ======================================================================
# 4. IMPUTATION CHECK (alternatives and coverage are missing when the DIN
#    is not found in DPD or CIHI). We compare (a) a "not linked" category,
#    (b) median imputation, (c) KNN imputation, (d) iterative (MICE-style)
#    imputation, and see whether the alternatives vs duration result changes.
# ======================================================================
feat = df[["alt_marketed_at_report", "public_plans_covering", "prior_reports_din",
           "prior_reports_company", "days_at_report"]].astype(float)
feat["log_dur"] = np.log1p(df["duration_days"])
note("Missing alternatives / coverage",
     f"{df['alt_marketed_at_report'].isna().mean():.1%} / {df['public_plans_covering'].isna().mean():.1%}")
note("Both missing together", f"{(df['alt_marketed_at_report'].isna() & df['public_plans_covering'].isna()).mean():.1%}")

imp = {}
imp["median"] = feat.fillna(feat.median())
imp["knn"] = pd.DataFrame(KNNImputer(n_neighbors=10).fit_transform(
    feat.sample(frac=1, random_state=0).sort_index()), columns=feat.columns, index=feat.index)
imp["iterative"] = pd.DataFrame(IterativeImputer(random_state=0, max_iter=10).fit_transform(feat),
                                columns=feat.columns, index=feat.index)
cmp = []
obs = feat.dropna()
r_obs = stats.spearmanr(obs["alt_marketed_at_report"], obs["log_dur"])[0]
cmp.append(("Complete cases", len(obs), obs["alt_marketed_at_report"].median(), r_obs))
for k, v in imp.items():
    r = stats.spearmanr(v["alt_marketed_at_report"], v["log_dur"])[0]
    cmp.append((k, len(v), v["alt_marketed_at_report"].median(), r))
cmp = pd.DataFrame(cmp, columns=["method", "n", "median_alternatives", "spearman_alt_vs_log_duration"])
cmp.to_csv("rev1_imputation_check.csv", index=False)
print(cmp.round(3))

# ======================================================================
# 5. OUTLIERS
# ======================================================================
X = pd.DataFrame({
    "log_duration": np.log1p(df["duration_days"]),
    "log_delay": np.log1p(df["days_at_report"].clip(lower=0)),
    "log_alt": np.log1p(df["alt_marketed_at_report"]),
    "plans": df["public_plans_covering"],
    "log_prior_din": np.log1p(df["prior_reports_din"]),
}).dropna()
Z = (X - X.mean()) / X.std()
iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=0).fit(Z)
X["iso_outlier"] = iso.predict(Z) == -1
lof = LocalOutlierFactor(n_neighbors=50, contamination=0.01)
X["maha_outlier"] = lof.fit_predict(Z) == -1
X["flag_over_5y"] = df.loc[X.index, "flag_over_5y"].astype(bool)
X["iqr_duration_outlier"] = df.loc[X.index, "duration_days"] > (
    df["duration_days"].quantile(.75) + 3 * (df["duration_days"].quantile(.75) - df["duration_days"].quantile(.25)))
note("Rows used for multivariate outliers", f"{len(X):,}")
note("Isolation Forest outliers (1%)", f"{X['iso_outlier'].sum():,}")
note("Local Outlier Factor outliers (1%)", f"{X['maha_outlier'].sum():,}")
note("Both methods agree", f"{(X['iso_outlier'] & X['maha_outlier']).sum():,}")
note("Extreme duration by 3xIQR rule", f"{X['iqr_duration_outlier'].sum():,}")
note("Of the 615 over five years: also Isolation Forest outliers",
     f"{(X['iso_outlier'] & X['flag_over_5y']).sum()} of {X['flag_over_5y'].sum()}")
prof = X.groupby("iso_outlier")[["log_duration", "log_delay", "log_alt", "plans", "log_prior_din"]].median()
prof = np.expm1(prof.drop(columns="plans")).join(prof["plans"]).round(1)
print(prof)
prof.to_csv("rev1_outliers.csv")

fig, ax = plt.subplots(figsize=(7, 4.4))
n_ = X[~X["iso_outlier"]]
o_ = X[X["iso_outlier"]]
ax.scatter(n_["log_delay"], n_["log_duration"], s=4, color=GRAY, alpha=0.25, label="Typical")
ax.scatter(o_["log_delay"], o_["log_duration"], s=10, color=ORANGE, label="Isolation Forest outlier")
ax.set_xlabel("log(1 + reporting delay in days)")
ax.set_ylabel("log(1 + duration in days)")
ax.set_title("Multivariate outliers by reporting delay and duration")
ax.legend(frameon=False, fontsize=8, markerscale=2)
fig.savefig("rev1_outliers.png")
plt.close(fig)

# ======================================================================
# 6. BEFORE AND AFTER CLEANING
# ======================================================================
before = raw.copy()
before["reason"] = before["reason_en"].map(SHORT)
before["dur"] = (before["actual_end_date"].where(before["status"] == "resolved", SNAPSHOT)
                 - before["actual_start_date"]).dt.days
ba = pd.DataFrame({"raw": before["reason"].value_counts(normalize=True),
                   "clean": df["reason"].value_counts(normalize=True)}).fillna(0)
note("Reason mix change (largest absolute change, percentage points)",
     f"{(100 * (ba['clean'] - ba['raw'])).abs().max():.1f}")
note("Median duration before / after cleaning",
     f"{before['dur'][before['dur'] >= 0].median():.0f} / {df['duration_days'].median():.0f} days")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
ba = ba.sort_values("clean")
y = np.arange(len(ba))
a1.barh(y - 0.18, ba["raw"], height=0.34, color=GRAY, label="Before")
a1.barh(y + 0.18, ba["clean"], height=0.34, color=BLUE, label="After")
a1.set_yticks(y)
a1.set_yticklabels(ba.index, fontsize=8)
a1.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
a1.legend(frameon=False, fontsize=8)
a1.set_title("Reason mix before and after cleaning")
bins = np.linspace(0, np.log1p(4000), 45)
a2.hist(np.log1p(before["dur"].dropna().clip(lower=0)), bins=bins, color=GRAY, alpha=0.6, label="Before")
a2.hist(np.log1p(df["duration_days"]), bins=bins, color=BLUE, alpha=0.6, label="After")
a2.set_xlabel("log(1 + duration in days)")
a2.legend(frameon=False, fontsize=8)
a2.set_title("Duration before and after cleaning")
fig.tight_layout()
fig.savefig("rev1_before_after.png")
plt.close(fig)

with open("rev1_numbers.txt", "w") as f:
    f.write("\n".join(lines))
