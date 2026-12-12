"""End-to-end tests: run whole steps as they run in the pipeline.

test_step4_on_synthetic_data builds model_data.csv from a tiny hand-made set of
input files, so it runs anywhere in a second. test_full_pipeline runs
run_all.py on the real raw data; it is skipped when data/raw is empty and takes
about 10 minutes (run it with: python -m pytest -m slow)."""
import subprocess
import sys

import pandas as pd
import pytest

import step4_build_model_data as step4
from conftest import ROOT


def write_dpd(folder):
    """Four DPD extract sets; the other three each hold one unrelated product."""
    folder.mkdir()
    drug_rows = [
        # drug_code, ..., DIN at column 3, ..., ingredient group at column 10
        ["1", "", "", "00000001", "", "", "", "", "", "", "G1"],
        ["2", "", "", "00000002", "", "", "", "", "", "", "G1"],
        ["3", "", "", "00000003", "", "", "", "", "", "", "G2"],
    ]
    status_rows = [["1", "", "MARKETED", "01-JAN-2010"], ["2", "", "MARKETED", "01-JAN-2010"],
                   ["3", "", "MARKETED", "01-JAN-2010"], ["3", "", "CANCELLED POST MARKET", "01-JUN-2020"]]
    for i, suf in enumerate(step4.DPD_SETS):
        other_drug = [[f"9{i}", "", "", f"0000009{i}", "", "", "", "", "", "", "G9"]]
        other_status = [[f"9{i}", "", "DORMANT", "01-JAN-2015"]]
        pd.DataFrame(drug_rows if suf == "" else other_drug).to_csv(
            folder / f"drug{suf}.txt", header=False, index=False)
        pd.DataFrame(status_rows if suf == "" else other_status).to_csv(
            folder / f"status{suf}.txt", header=False, index=False)


def test_step4_on_synthetic_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_dpd(tmp_path / "dpd")
    clean = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "din": ["00000001", "00000002", "00000003", None],
        "company_name": ["Co A", "Co A", "Co B", "Co C"],
        "created_date": ["2024-01-01", "2024-02-01", "2019-01-01", "2024-03-01"],
        "actual_start_date": ["2024-01-01", "2024-02-01", "2019-01-01", "2024-03-01"],
        "actual_end_date": ["2024-06-01", "2024-02-20", None, "2024-03-10"],
        "event": [1, 1, 0, 1],
        "duration_days": [152, 19, 2861, 9],
        "reason_en": ["Delay in shipping of the drug.", "Demand increase for the drug.", None,
                      "Shortage of an active ingredient."],
        "atc_level1": ["C", "C", "N", None],
        "alt_marketed_at_report": [1, 1, 0, None],
        "public_plans_covering": [11, 11, None, 3],
        "prior_reports_din": [0, 0, 0, 0],
        "prior_reports_company": [0, 1, 0, 0],
        "drug_route": ["ORAL", "ORAL", "INTRAVENOUS", "ORAL"],
        "tier_3": ["False", "True", "False", "False"],
        "en_comments": [None, "backorder", None, None],
        "flag_over_5y": ["False", "False", "True", "False"],
    })
    clean.to_csv("shortages_clean.csv", index=False)
    pd.DataFrame({"id": [1, 2, 3, 4],
                  "updated_date": ["2024-06-02T10:00:00-04:00", "2024-02-21T10:00:00-05:00",
                                   "2019-03-01T10:00:00-05:00", "2024-03-11T10:00:00-04:00"],
                  "anticipated_start_date": [None] * 4}).to_csv("shortages_all.csv", index=False)

    step4.main()
    out = pd.read_csv("model_data.csv", dtype={"din8": str}).set_index("id")

    assert len(out) == 4
    assert out.loc[4, "din8"] == "noDIN_4"                     # missing DIN gets its own key
    assert out.loc[1, "reason"] == "Shipping" and out.loc[3, "reason"] == "Missing"
    assert out.loc[1, "y90"] == 1 and out.loc[2, "y90"] == 0  # open on day 90 / resolved before
    # report 1 (2024-01-01): its alternative (report 2) starts later, so it is not counted
    assert out.loc[1, "alt_in_shortage"] == 0
    # report 2 (2024-02-01): its alternative (report 1) is in shortage that day
    assert out.loc[2, "alt_in_shortage"] == 1 and out.loc[2, "alt_available"] == 0
    # open over 5 years, cancelled in the DPD, no recent update: flagged as questionable
    assert out.loc[3, "questionable_long"] == 1 and out.loc[1, "questionable_long"] == 0
    assert out.loc[2, "tier3"] == 1 and out.loc[2, "has_comment"] == 1
    assert out.loc[3, "plans_missing"] == 1


@pytest.mark.slow
def test_full_pipeline():
    raw = ROOT / "data" / "raw"
    if not (raw / "shortages_all.csv").exists():
        pytest.skip("raw data not available (see data/README.md)")
    result = subprocess.run([sys.executable, "run_all.py"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    md = pd.read_csv(ROOT / "data/processed/model_data.csv")
    assert len(md) > 20000 and md["id"].is_unique
    for rq in ["rq1", "rq2", "rq3", "rq4"]:
        assert (ROOT / "results" / f"{rq}_results.txt").stat().st_size > 0
