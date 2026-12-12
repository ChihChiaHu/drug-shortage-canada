# ======================================================================
# Build the small tables the Streamlit dashboard reads (data/dashboard/).
#
# The dashboard never fits a model. This script refits the two report-date
# models on ALL labelled data (same features and settings as RQ1 and RQ2) and
# scores the shortages that are still open at the snapshot:
#   - RQ1 stratified Cox model: probability that an open shortage is still open
#     90 days after the snapshot, given how long it has already lasted
#     (conditional survival S(t + 90) / S(t)).
#   - RQ2 gradient boosting (safe features, tuned settings from RQ2): risk of
#     still being in shortage on day 90, shown only for reports filed in the last
#     90 days, because for older reports day 90 has already passed.
#
# Inputs (run from data/work): model_data.csv, shortages_all.csv,
#   rq3_company_clusters.csv, rq3_atc4_clusters.csv, rq1/rq2/rq3/rq4_results.txt
# Output: watchlist.csv, trends_monthly.csv, company_clusters.csv,
#   atc4_clusters.csv, kpis.json (written to ../dashboard)
# ======================================================================
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("dashboard")

SNAPSHOT = pd.Timestamp("2026-11-01")
HORIZON = 90
SEED = 42
OUT = Path("../dashboard")


# ---------- 1. load ----------
def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read model data and the descriptive fields of each report (names, strength)."""
    md = pd.read_csv("model_data.csv", dtype={"din8": str},
                     parse_dates=["created_date", "actual_start_date", "actual_end_date", "updated_date"])
    raw = pd.read_csv("shortages_all.csv", dtype=str,
                      usecols=["id", "en_drug_brand_name", "en_ingredients", "drug_strength",
                               "drug_dosage_form", "atc_number", "atc_description", "status"])
    raw["id"] = raw["id"].astype(int)
    assert md["id"].is_unique, "model_data.csv must have one row per report"
    missing = (~md["id"].isin(raw["id"])).sum()
    if missing:
        log.warning("%d reports in model_data.csv have no descriptive fields", missing)
    return md, raw


# ---------- 2. RQ1 model refit on all data ----------
def survival_frame(d: pd.DataFrame) -> pd.DataFrame:
    """Duration from actual start, censored at the snapshot; questionable long reports
    are censored at their last update (same rule as RQ1)."""
    d = d.copy()
    end = d["actual_end_date"].where(d["event"] == 1, SNAPSHOT)
    event = d["event"].copy()
    q = d["questionable_long"] == 1
    end = end.where(~q, d["updated_date"])
    event = event.where(~q, 0)
    d["T"] = (end - d["actual_start_date"]).dt.days
    d["E"] = event.astype(int)
    d["entry"] = d["reporting_delay"]
    return d[d["T"] > d["entry"]]


def cox_features(d: pd.DataFrame, top_atc, top_co) -> pd.DataFrame:
    """Same one-hot features as RQ1 (reason is the stratum, not a covariate)."""
    X = pd.DataFrame(index=d.index)
    X["atc"] = d["atc1"].where(d["atc1"].isin(top_atc), "Other")
    X["alt_available"] = pd.cut(d["alt_available"].fillna(0), [-1, 0, 2, 1000], labels=["0", "1-2", "3+"])
    X["coverage"] = pd.cut(d["public_plans"], [-1, 0, 5, 11], labels=["none", "1-5", "6-11"]) \
        .cat.add_categories("not linked").fillna("not linked")
    X["company"] = d["company_name"].where(d["company_name"].isin(top_co), "Other company")
    X = pd.get_dummies(X, dtype=float).drop(
        columns=["atc_N", "alt_available_0", "coverage_6-11", "company_Other company"], errors="ignore")
    X["log_prior_reports_din"] = np.log1p(d["prior_reports_din"])
    X["oral"] = d["oral"]
    X["pre_start"] = d["pre_start"]
    return X


def still_open_in_90(md: pd.DataFrame, open_: pd.DataFrame) -> pd.Series:
    """P(still in shortage 90 days after the snapshot | open for t days so far)."""
    fit_d = survival_frame(md)
    top_atc = fit_d["atc1"].value_counts().head(8).index
    top_co = fit_d["company_name"].value_counts().head(10).index
    X = cox_features(fit_d, top_atc, top_co)
    cols = list(X.columns[X.std() > 0])
    train = pd.concat([X[cols], fit_d[["T", "E", "entry", "reason"]]], axis=1)
    cox = CoxPHFitter(penalizer=0.01).fit(train, "T", "E", entry_col="entry", strata=["reason"])
    log.info("Cox refit on %d reports (%d events)", len(train), train["E"].sum())

    Xo = cox_features(open_, top_atc, top_co).reindex(columns=cols, fill_value=0.0)
    Xo["reason"] = open_["reason"].values
    t_now = (SNAPSHOT - open_["actual_start_date"]).dt.days.clip(lower=0)
    grid = np.arange(0, int(t_now.max()) + HORIZON + 1)
    sf = cox.predict_survival_function(Xo, times=grid)  # columns are the rows of Xo
    sf = sf[Xo.index]  # stratified models group columns by stratum; restore order
    s_now = sf.values[t_now.values, np.arange(len(Xo))]
    s_later = sf.values[t_now.values + HORIZON, np.arange(len(Xo))]
    return pd.Series(np.where(s_now > 0, s_later / s_now, np.nan), index=open_.index)


# ---------- 3. RQ2 model refit on all labelled data ----------
SAFE_NUM = ["alt_marketed", "alt_available", "alt_in_shortage", "public_plans", "plans_missing",
            "log_prior_reports_din", "log_prior_reports_company", "oral", "pre_start",
            "days_to_anticipated_start"]
SAFE_CAT = ["atc1", "company"]


def day90_risk(md: pd.DataFrame, new: pd.DataFrame) -> pd.Series:
    """Probability of still being in shortage on day 90 after the report date."""
    lab = md[md["y90"].notna()].copy()
    top_co = lab["company_name"].value_counts().head(15).index
    for d in (lab, new):
        d["company"] = d["company_name"].where(d["company_name"].isin(top_co), "Other company")
        d["log_prior_reports_din"] = np.log1p(d["prior_reports_din"])
        d["log_prior_reports_company"] = np.log1p(d["prior_reports_company"])
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), SAFE_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False), SAFE_CAT),
    ])
    model = Pipeline([("pre", pre), ("model", HistGradientBoostingClassifier(
        learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=1.0,
        max_iter=300, early_stopping=True, random_state=SEED))])
    model.fit(lab, lab["y90"].astype(int))
    log.info("Gradient boosting refit on %d labelled reports", len(lab))
    return pd.Series(model.predict_proba(new)[:, 1], index=new.index)


# ---------- 4. tables ----------
def risk_band(p: float) -> str:
    if pd.isna(p):
        return "Not scored"
    return "High" if p >= 0.7 else ("Medium" if p >= 0.4 else "Low")


def build_watchlist(md: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    open_ = md[(md["event"] == 0) & (md["actual_start_date"] <= SNAPSHOT)].copy()
    open_["p_open_90d"] = still_open_in_90(md, open_)
    new = open_[open_["y90"].isna() & (open_["created_date"] > SNAPSHOT - pd.Timedelta(days=HORIZON))].copy()
    open_["p_day90_at_report"] = day90_risk(md, new) if len(new) else np.nan

    w = open_.merge(raw, on="id", how="left")
    w["days_open"] = (SNAPSHOT - w["actual_start_date"]).dt.days
    w["atc4"] = w["atc_number"].str[:5]
    w["risk_band"] = w["p_open_90d"].map(risk_band)
    w["likely_stale"] = w["questionable_long"].astype(bool)
    keep = ["id", "din8", "en_drug_brand_name", "en_ingredients", "drug_strength", "drug_dosage_form",
            "company_name", "atc1", "atc4", "atc_description", "reason", "created_date",
            "actual_start_date", "days_open", "alt_marketed", "alt_available", "alt_in_shortage",
            "public_plans", "p_open_90d", "risk_band", "p_day90_at_report", "likely_stale"]
    w = w[keep].rename(columns={"en_drug_brand_name": "brand", "en_ingredients": "ingredients",
                                "drug_strength": "strength", "drug_dosage_form": "dosage_form",
                                "company_name": "company"})
    for c in ["created_date", "actual_start_date"]:
        w[c] = w[c].dt.date
    return w.sort_values("p_open_90d", ascending=False)


def build_trends(md: pd.DataFrame) -> pd.DataFrame:
    """New reports per month by reason, and shortages open at the end of each month."""
    months = pd.period_range("2017-03", SNAPSHOT - pd.Timedelta(days=1), freq="M")
    new = (md.assign(month=md["created_date"].dt.to_period("M"))
           .groupby(["month", "reason"]).size().unstack(fill_value=0).reindex(months, fill_value=0))
    end = md["actual_end_date"].where(md["event"] == 1, SNAPSHOT)
    start = md["actual_start_date"]
    month_end = months.to_timestamp(how="end").normalize()
    open_n = [int(((start <= m) & (end > m) & (md["questionable_long"] == 0)).sum()) for m in month_end]
    new.columns = [f"new_{c}" for c in new.columns]
    out = new.assign(open_at_month_end=open_n)
    out.index = out.index.to_timestamp().date
    out.index.name = "month"
    return out.reset_index()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    md, raw = load()
    w = build_watchlist(md, raw)
    w.to_csv(OUT / "watchlist.csv", index=False)
    trends = build_trends(md)
    trends.to_csv(OUT / "trends_monthly.csv", index=False)
    for name in ["company", "atc4"]:
        pd.read_csv(f"rq3_{name}_clusters.csv").to_csv(OUT / f"{name}_clusters.csv", index=False)

    cur = w[~w["likely_stale"]]
    kpis = {
        "snapshot": str(SNAPSHOT.date()),
        "open_shortages": int(len(cur)),
        "open_likely_stale": int(w["likely_stale"].sum()),
        "open_no_alternative": int((cur["alt_available"].fillna(0) == 0).sum()),
        "open_high_risk": int((cur["risk_band"] == "High").sum()),
        "new_reports_last_90d": int((md["created_date"] > SNAPSHOT - pd.Timedelta(days=HORIZON)).sum()),
        "reports_total": int(len(md)),
    }
    (OUT / "kpis.json").write_text(json.dumps(kpis, indent=2))
    results = {}
    for rq in ["rq1", "rq2", "rq3", "rq4"]:
        p = Path(f"{rq}_results.txt")
        results[rq] = p.read_text() if p.exists() else ""
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    log.info("Dashboard data written: %s", kpis)


if __name__ == "__main__":
    main()
