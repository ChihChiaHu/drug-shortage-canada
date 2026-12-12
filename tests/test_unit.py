"""Unit tests: single functions on small hand-made inputs with known answers."""
import numpy as np
import pandas as pd
import pytest

from conftest import load_functions
from step1_pull_shortages_api import filled, flatten
from step4_build_model_data import SNAPSHOT, alternatives_in_shortage, label_in_shortage_day90, to_date
from build_dashboard_data import risk_band

D = pd.Timestamp


# ---------- RQ2 target: in shortage on day 90 after the report ----------
def label(created, start, end, event, snapshot=SNAPSHOT):
    s = lambda v: pd.Series([pd.NaT if v is None else D(v)])
    return label_in_shortage_day90(s(created), s(start), s(end), pd.Series([event]), snapshot).iloc[0]


def test_day90_still_in_shortage_is_1():
    assert label("2024-01-01", "2024-01-01", "2024-06-01", 1) == 1


def test_day90_resolved_before_day90_is_0():
    assert label("2024-01-01", "2024-01-01", "2024-02-15", 1) == 0


def test_day90_end_exactly_on_day90_is_0():
    # the shortage is over on the day it ends
    assert label("2024-01-01", "2024-01-01", "2024-03-31", 1) == 0


def test_day90_anticipated_not_started_by_day90_is_0():
    assert label("2024-01-01", "2024-05-01", "2024-08-01", 1) == 0


def test_day90_active_after_snapshot_is_unknown():
    assert np.isnan(label("2026-10-01", "2026-10-01", None, 0))


def test_day90_active_known_before_snapshot_is_1():
    assert label("2026-01-01", "2026-01-01", None, 0) == 1


def test_day90_report_filed_after_end_is_unknown():
    assert np.isnan(label("2024-03-01", "2024-01-01", "2024-02-01", 1))


# ---------- point-in-time feature: alternatives in shortage on the report date ----------
def test_alternatives_counted_only_if_in_shortage_on_report_day():
    df = pd.DataFrame({
        "din8": ["A", "B", "C", "D"],
        "ai_group": ["g1", "g1", "g1", "g1"],
        "created_date": [D("2024-03-01"), D("2024-01-01"), D("2024-05-01"), D("2023-01-01")],
        "actual_start_date": [D("2024-03-01"), D("2024-01-01"), D("2024-05-01"), D("2023-01-01")],
        "actual_end_date": [D("2024-04-01"), D("2024-06-01"), D("2024-07-01"), D("2023-02-01")],
        "event": [1, 1, 1, 1],
    })
    drug = pd.DataFrame({"din8": ["A", "B", "C", "D"], "ai_group": ["g1"] * 4})
    out = alternatives_in_shortage(df, drug)
    # on 2024-03-01, A sees only B (C starts later, D ended earlier, A itself excluded)
    assert out.iloc[0] == 1


def test_alternatives_missing_group_is_nan():
    df = pd.DataFrame({"din8": ["A"], "ai_group": [np.nan], "created_date": [D("2024-01-01")],
                       "actual_start_date": [D("2024-01-01")], "actual_end_date": [pd.NaT], "event": [0]})
    assert np.isnan(alternatives_in_shortage(df, df[["din8", "ai_group"]]).iloc[0])


# ---------- parsing and API helpers ----------
def test_to_date_removes_timezone_and_time():
    out = to_date(pd.Series(["2017-03-10T13:22:37-05:00", "2017-03-23T00:00:00-04:00", "not a date"]))
    assert out.iloc[0] == D("2017-03-10")
    assert out.iloc[1] == D("2017-03-23")
    assert pd.isna(out.iloc[2])
    assert out.dt.tz is None


def test_flatten_keeps_reason_and_serializes_nested_fields():
    rec = {"id": 2, "drug": {"din": "02242320"}, "shortage_reason": {"en_reason": "Delay in shipping of the drug."}}
    row = flatten(rec)
    assert row["reason_en"] == "Delay in shipping of the drug."
    assert row["drug"] == '{"din": "02242320"}'


def test_flatten_handles_missing_reason():
    assert flatten({"id": 3, "shortage_reason": None})["reason_en"] is None


@pytest.mark.parametrize("value, expected", [(None, False), ("", False), ([], False), ({}, False),
                                             ("x", True), (0, True), (False, True)])
def test_filled(value, expected):
    assert filled(value) is expected


# ---------- survival helpers from step 3 ----------
def test_kaplan_meier_without_censoring_matches_empirical_survival():
    f = load_functions("src/pipeline/step3_clean_and_eda.py", "kaplan_meier", "km_median")
    times, s = f["kaplan_meier"]([1, 2, 3, 4], [1, 1, 1, 1])
    assert np.allclose(s, [1, 0.75, 0.5, 0.25, 0])
    assert f["km_median"](times, s) == 2  # first time S(t) <= 0.5


def test_kaplan_meier_with_censoring():
    f = load_functions("src/pipeline/step3_clean_and_eda.py", "kaplan_meier")
    # 4 at risk at t=1 (1 event), the t=2 case is censored, 2 at risk at t=3 (1 event)
    times, s = f["kaplan_meier"]([1, 2, 3, 4], [1, 0, 1, 0])
    assert np.allclose(times, [0, 1, 3])
    assert np.allclose(s, [1, 0.75, 0.375])


# ---------- RQ4 helpers ----------
def test_clean_text_removes_excel_line_breaks_and_spaces():
    f = load_functions("src/analysis/rq4_text.py", "clean_text")
    out = f["clean_text"](pd.Series(["Delay_x000D_in   SHIPPING ", "  a\nb  "]))
    assert out.tolist() == ["delay in shipping", "a b"]


def test_wilson_interval_matches_reported_h4a_result():
    f = load_functions("src/analysis/rq4_text.py", "wilson")
    lo, hi = f["wilson"](47, 100)
    assert round(lo, 3) == 0.375 and round(hi, 3) == 0.567


# ---------- dashboard ----------
@pytest.mark.parametrize("p, band", [(0.95, "High"), (0.7, "High"), (0.69, "Medium"),
                                     (0.4, "Medium"), (0.1, "Low"), (np.nan, "Not scored")])
def test_risk_band_thresholds(p, band):
    assert risk_band(p) == band
