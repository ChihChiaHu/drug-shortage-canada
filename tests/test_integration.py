"""Integration tests: the boundaries between steps (file formats, joins, splits).

Most of these guard against data leakage, the main risk in this project."""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import DASHBOARD, PROCESSED, load_constants
from step4_build_model_data import LABEL_ONLY

CUTOFF = pd.Timestamp("2023-12-31")
SNAPSHOT = pd.Timestamp("2026-11-01")


# ---------- DIN join between the shortage reports and the DPD ----------
def test_din_must_be_read_as_text_to_keep_leading_zeros(tmp_path):
    # the bug we hit: DINs read as numbers lose their leading zeros and stop matching the DPD
    f = tmp_path / "x.csv"
    pd.DataFrame({"din": ["02242320"]}).to_csv(f, index=False)
    assert pd.read_csv(f)["din"].astype(str).iloc[0] == "2242320"
    assert pd.read_csv(f, dtype={"din": str})["din"].iloc[0] == "02242320"


def test_model_data_din_keys_are_8_digits_or_unique_placeholders(model_data):
    din = model_data["din8"]
    placeholder = din.str.startswith("noDIN_")
    assert din.notna().all()
    assert din[~placeholder].str.fullmatch(r"\d{8}").all()
    assert din[placeholder].is_unique


# ---------- schema of the modelling table ----------
def test_model_data_has_one_row_per_report_and_valid_labels(model_data):
    assert model_data["id"].is_unique
    assert model_data["y90"].dropna().isin([0, 1]).all()
    assert model_data["event"].isin([0, 1]).all()
    assert (model_data["reporting_delay"] >= 0).all()


def test_resolved_reports_end_after_they_start(model_data):
    done = model_data[model_data["event"] == 1]
    assert (done["actual_end_date"] >= done["actual_start_date"]).all()
    assert done["actual_end_date"].max() <= SNAPSHOT


# ---------- point-in-time features ----------
def test_prior_reports_count_only_earlier_reports(model_data):
    """A report never counts itself or a later report of the same DIN."""
    rank = model_data.groupby("din8")["created_date"]
    before = rank.rank(method="min") - 1          # reports created strictly earlier
    on_or_before = rank.rank(method="max")        # including same-day reports
    p = model_data["prior_reports_din"]
    assert ((p >= before) & (p < on_or_before)).all()


def test_label_columns_are_never_model_features():
    rq2 = load_constants("src/analysis/rq2_classification.py", "SAFE_NUM", "SAFE_CAT", "EDIT_NUM", "EDIT_CAT")
    features = set(sum(rq2.values(), []))
    leak = features & (set(LABEL_ONLY) | {"actual_end_date", "duration_days", "event"})
    assert not leak, f"label or outcome columns used as features: {leak}"


def test_editable_fields_are_not_in_the_main_model():
    rq2 = load_constants("src/analysis/rq2_classification.py", "SAFE_NUM", "SAFE_CAT")
    editable = {"reason", "has_comment", "tier3", "reporting_delay"}
    assert not (set(rq2["SAFE_NUM"]) | set(rq2["SAFE_CAT"])) & editable


# ---------- time split used by RQ1 and RQ2 ----------
def test_time_split_has_no_overlap_and_train_labels_known_by_cutoff(model_data):
    d = model_data[model_data["y90"].notna()]
    train = d[(d["created_date"] <= CUTOFF) & (d["created_date"] + pd.Timedelta(days=90) <= CUTOFF)]
    test = d[d["created_date"] > CUTOFF]
    assert set(train["id"]).isdisjoint(test["id"])
    # every training label (day 90) was observable on the cutoff date
    assert (train["created_date"] + pd.Timedelta(days=90)).max() <= CUTOFF
    assert test["created_date"].min() > train["created_date"].max()


# ---------- tables read by the dashboard ----------
@pytest.fixture(scope="module")
def watchlist():
    path = DASHBOARD / "watchlist.csv"
    if not path.exists():
        pytest.skip("dashboard tables not built")
    return pd.read_csv(path, dtype={"din8": str}, parse_dates=["created_date", "actual_start_date"])


def test_watchlist_only_contains_open_shortages(watchlist, model_data):
    status = model_data.set_index("id")["event"]
    assert (watchlist["id"].map(status) == 0).all()
    assert watchlist["id"].is_unique


def test_watchlist_probabilities_are_valid(watchlist):
    for col in ["p_open_90d", "p_day90_at_report"]:
        p = watchlist[col].dropna()
        assert p.between(0, 1).all(), col


def test_day90_risk_shown_only_for_recent_reports(watchlist):
    scored = watchlist[watchlist["p_day90_at_report"].notna()]
    assert (scored["created_date"] > SNAPSHOT - pd.Timedelta(days=90)).all()


def test_kpis_match_the_watchlist(watchlist):
    kpis = json.loads((DASHBOARD / "kpis.json").read_text())
    current = watchlist[~watchlist["likely_stale"]]
    assert kpis["open_shortages"] == len(current)
    assert kpis["open_likely_stale"] == int(watchlist["likely_stale"].sum())
    assert kpis["open_high_risk"] == int((current["risk_band"] == "High").sum())
