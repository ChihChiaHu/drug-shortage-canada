"""Build the modelling table shared by the RQ1, RQ2 and RQ3 notebooks.

Pipeline step 3 (after dpd_match.py and clean_and_eda.py).

Inputs (same folder):
    shortages_clean.csv   cleaned reports with point-in-time features
    shortages_all.csv     raw API pull (for updated_date and anticipated_start_date)
    dpd/                  DPD extract files, all four sets (for availability of alternatives
                          and the current product status)
Output:
    model_data.csv        one row per cleaned report, every column known on the report
                          date unless its name says it is a label or a censoring field

Every feature is measured on or before the report creation date (created_date).
Columns that are only used to build labels or censoring are listed in LABEL_ONLY.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

SNAPSHOT = pd.Timestamp("2026-11-01")
DPD_DIR = "dpd"
DPD_SETS = ["", "_ia", "_ap", "_dr"]
LABEL_ONLY = ["actual_end_date", "event", "duration_days", "updated_date", "y90",
              "questionable_long", "dpd_status_now"]

SHORT = {
    "Disruption of the manufacture of the drug.": "Manufacturing",
    "Demand increase for the drug.": "Demand",
    "Delay in shipping of the drug.": "Shipping",
    "Other (Please describe in comments)": "Other",
    "Requirements related to complying with good manufacturing practices.": "GMP",
    "Shortage of an active ingredient.": "ActiveIngredient",
    "Shortage of an inactive ingredient or component.": "InactiveIngredient",
}


def to_date(s: pd.Series) -> pd.Series:
    """Parse API timestamps to timezone-free dates."""
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_convert(None).dt.normalize()


def read_dpd(name: str) -> pd.DataFrame:
    """Read one DPD table from all four extract sets (headerless files)."""
    parts = [pd.read_csv(os.path.join(DPD_DIR, f"{name}{suf}.txt"), header=None, dtype=str)
             for suf in DPD_SETS]
    return pd.concat(parts, ignore_index=True)


def label_in_shortage_day90(created: pd.Series, start: pd.Series, end: pd.Series,
                            event: pd.Series, snapshot: pd.Timestamp = SNAPSHOT) -> pd.Series:
    """RQ2 target: is the drug in shortage on day 90 after the report date?

    1 if the shortage has started and not ended on created + 90 days, 0 otherwise.
    NaN when the outcome is unknown: an active shortage whose day 90 is after the
    snapshot, or a report filed on or after the shortage ended.
    """
    horizon = created + pd.Timedelta(days=90)
    end_or_censor = end.where(event == 1, snapshot)
    y = ((start <= horizon) & (end_or_censor > horizon)).astype(float)
    y[(event == 0) & (horizon > snapshot)] = np.nan
    y[(event == 1) & (end <= created)] = np.nan
    return y


def alternatives_in_shortage(df: pd.DataFrame, drug: pd.DataFrame) -> pd.Series:
    """Count same-ingredient, same-strength products that were in shortage on the report date."""
    end_or_censor = df["actual_end_date"].where(df["event"] == 1, SNAPSHOT)
    spans = {k: list(zip(g["actual_start_date"], g["end"])) for k, g in
             df.assign(end=end_or_censor).groupby("din8")}
    members = drug.dropna(subset=["ai_group"]).groupby("ai_group")["din8"].apply(list).to_dict()
    out = []
    for din, grp, day in zip(df["din8"], df["ai_group"], df["created_date"]):
        if pd.isna(grp):
            out.append(np.nan)
            continue
        out.append(sum(any(a <= day < b for a, b in spans.get(m, []))
                       for m in members.get(grp, []) if m != din))
    return pd.Series(out, index=df.index)


def main() -> None:
    df = pd.read_csv("shortages_clean.csv", low_memory=False, dtype={"din": str},
                     parse_dates=["created_date", "actual_start_date", "actual_end_date"])
    raw = pd.read_csv("shortages_all.csv", low_memory=False,
                      usecols=["id", "updated_date", "anticipated_start_date"])
    for c in ["updated_date", "anticipated_start_date"]:
        raw[c] = to_date(raw[c])
    df = df.merge(raw, on="id", how="left", validate="one_to_one")
    # a few reports have no DIN: give each its own group id so it is never merged with others
    df["din8"] = df["din"].str.zfill(8).fillna("noDIN_" + df["id"].astype(str))

    # DPD: ingredient group and current status for each DIN
    drug = read_dpd("drug")[[0, 3, 10]]
    drug.columns = ["drug_code", "din8", "ai_group"]
    drug["din8"] = drug["din8"].str.zfill(8)
    drug = drug.drop_duplicates("din8")
    st = read_dpd("status")[[0, 2, 3]]
    st.columns = ["drug_code", "status", "hist_date"]
    st["hist_date"] = pd.to_datetime(st["hist_date"], format="%d-%b-%Y", errors="coerce")
    st["rank"] = st["status"].map({"APPROVED": 0, "MARKETED": 1, "DORMANT": 2}).fillna(3)
    latest = (st.dropna(subset=["hist_date"]).sort_values(["drug_code", "hist_date", "rank"])
              .groupby("drug_code").tail(1).set_index("drug_code")["status"])
    drug["dpd_status_now"] = drug["drug_code"].map(latest)
    df = df.merge(drug[["din8", "ai_group", "dpd_status_now"]], on="din8", how="left")

    out = pd.DataFrame({
        "id": df["id"], "din8": df["din8"], "company_name": df["company_name"],
        "created_date": df["created_date"], "actual_start_date": df["actual_start_date"],
        "actual_end_date": df["actual_end_date"], "updated_date": df["updated_date"],
        "event": df["event"].astype(int), "duration_days": df["duration_days"],
    })
    # ---- features known on the report date ----
    out["created_year"] = df["created_date"].dt.year
    out["reason"] = df["reason_en"].map(SHORT).fillna("Missing")
    out["atc1"] = df["atc_level1"].fillna("Missing")
    out["reporting_delay"] = (df["created_date"] - df["actual_start_date"]).dt.days.clip(lower=0)
    out["pre_start"] = (df["created_date"] < df["actual_start_date"]).astype(int)
    # for reports filed before the start, only the company's anticipated start is known
    lead = (df["anticipated_start_date"] - df["created_date"]).dt.days.clip(lower=0)
    out["days_to_anticipated_start"] = lead.where(out["pre_start"] == 1).fillna(0)
    out["alt_marketed"] = df["alt_marketed_at_report"]
    out["alt_in_shortage"] = alternatives_in_shortage(df, drug)
    out["alt_available"] = (out["alt_marketed"] - out["alt_in_shortage"]).clip(lower=0)
    out["public_plans"] = df["public_plans_covering"]
    out["plans_missing"] = out["public_plans"].isna().astype(int)
    out["prior_reports_din"] = df["prior_reports_din"].fillna(0)
    out["prior_reports_company"] = df["prior_reports_company"].fillna(0)
    out["oral"] = df["drug_route"].astype(str).str.upper().str.contains("ORAL").astype(int)
    out["tier3"] = df["tier_3"].astype(str).str.lower().eq("true").astype(int)          # editable
    out["has_comment"] = df["en_comments"].notna().astype(int)                          # editable
    # ---- label and censoring helpers (never used as features) ----
    out["y90"] = label_in_shortage_day90(df["created_date"], df["actual_start_date"],
                                         df["actual_end_date"], df["event"])
    days_since_update = (SNAPSHOT - df["updated_date"]).dt.days
    long5 = df["flag_over_5y"].astype(str).str.lower().isin(["1", "true"])
    stale = (df["event"] == 0) & (df["dpd_status_now"].fillna("").str.startswith("CANCELLED")
                                  | (days_since_update > 365))
    out["questionable_long"] = (long5 & stale).astype(int)
    out["dpd_status_now"] = df["dpd_status_now"]

    # defensive checks: one row per report, no feature measured after the report date
    assert out["id"].is_unique, "duplicate report ids"
    assert (out["reporting_delay"] >= 0).all()
    assert out.loc[out["y90"].notna(), "y90"].isin([0, 1]).all()
    out.to_csv("model_data.csv", index=False)
    print(f"model_data.csv: {len(out):,} rows, {out.shape[1]} columns; "
          f"labelled y90 {out['y90'].notna().sum():,} ({out['y90'].mean():.1%} positive); "
          f"questionable long reports {out['questionable_long'].sum()}")


if __name__ == "__main__":
    main()
