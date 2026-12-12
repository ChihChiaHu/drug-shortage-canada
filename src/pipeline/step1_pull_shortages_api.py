"""
Pull all drug shortage reports from the Health Product Shortages Canada API
and check how often the text fields are filled in, year by year.

What it does:
  1. Logs in with your healthproductshortages.ca account (password is typed, not saved).
  2. Pulls every shortage report for each status (resolved, active, anticipated, avoided),
     100 reports per request, with a short pause between requests.
  3. Prints, for each year (by report creation date), how many reports have
     company comments, Health Canada comments and mitigation text.
  4. Saves everything next to this script:
       - shortages_all.csv        all reports, one row per report
       - text_fill_by_year.csv    the year-by-year fill rates

This takes a few minutes (around 250 to 300 requests). The API allows 1,000 per hour.
Run:  python pull_shortages_api.py   (or the Run button in VS Code)
Needs only the Python standard library.
"""

import csv
import getpass
import os
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

API = "https://healthproductshortages.ca/api/v1"
STATUSES = ["resolved", "active_confirmed", "anticipated_shortage", "avoided_shortage"]
TEXT_FIELDS = ["en_comments", "hc_en_comments", "en_supply_disruption_mitigation"]
PAGE_SIZE = 100
DELAY = 0.5
OUT_DIR = Path.cwd()  # save files in the working folder (run_all.py uses data/work)


def request(method, path, token=None, params=None, form=None):
    url = f"{API}/{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = urllib.parse.urlencode(form).encode() if form else None
    headers = {"Accept": "application/json", "User-Agent": "student-project/1.0"}
    if token:
        headers["auth-token"] = token
    for attempt in range(1, 6):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, resp.headers, json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                wait = 30 * attempt
                print(f"  HTTP {e.code}, waiting {wait}s and trying again...")
                time.sleep(wait)
                continue
            try:
                body = json.load(e)
            except Exception:
                body = None
            return e.code, e.headers, body
        except (urllib.error.URLError, TimeoutError) as e:
            wait = 10 * attempt
            print(f"  Network error ({e}), waiting {wait}s and trying again...")
            time.sleep(wait)
    raise SystemExit(f"Gave up on {path} after 5 attempts.")


def filled(value):
    return value not in (None, "", [], {})


def flatten(rec):
    """One flat row per report. Nested values become JSON text; the reason gets its own column."""
    row = {}
    for k, v in rec.items():
        row[k] = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
    row["reason_en"] = (rec.get("shortage_reason") or {}).get("en_reason")
    return row


def pull_status(token, status):
    reports, offset = {}, 0
    while True:
        code, _, body = request("GET", "search", token, params={
            "filter_status": status, "orderby": "id", "order": "asc",
            "limit": PAGE_SIZE, "offset": offset,
        })
        if code != 200:
            print(f"  Could not pull '{status}' at offset {offset} (HTTP {code}): {body}")
            break
        rows = body.get("data") or []
        for rec in rows:
            reports[rec["id"]] = rec
        print(f"  {status}: {len(reports)} / {body.get('total')}", end="\r")
        if not rows or body.get("remaining", 0) <= 0:
            break
        offset += PAGE_SIZE
        time.sleep(DELAY)
    print()
    return list(reports.values())


def main():
    # credentials come from environment variables (never hardcoded); if they are
    # not set, the script asks for them and the password is not shown or saved
    email = os.environ.get("HPS_EMAIL") or input("Email: ").strip()
    password = os.environ.get("HPS_PASSWORD") or getpass.getpass("Password: ")

    status, headers, body = request("POST", "login", form={"email": email, "password": password})
    if status != 200:
        print(f"Login failed (HTTP {status}): {body}")
        return
    token = headers.get("auth-token")
    print("Login OK. Pulling reports...\n")

    all_reports = {}
    for s in STATUSES:
        for rec in pull_status(token, s):
            all_reports[rec["id"]] = rec
    reports = list(all_reports.values())
    print(f"\nTotal shortage reports pulled: {len(reports)}\n")

    # Fill rates by year of the report's creation date
    counts = defaultdict(lambda: {"total": 0, **{f: 0 for f in TEXT_FIELDS}})
    for rec in reports:
        year = (rec.get("created_date") or "")[:4] or "unknown"
        counts[year]["total"] += 1
        for f in TEXT_FIELDS:
            if filled(rec.get(f)):
                counts[year][f] += 1

    summary = []
    print(f"{'Year':<8}{'Reports':>8}{'Company %':>11}{'HC %':>8}{'Mitig. %':>10}")
    for year in sorted(counts):
        c = counts[year]
        pct = {f: round(100 * c[f] / c["total"], 1) for f in TEXT_FIELDS}
        print(f"{year:<8}{c['total']:>8}{pct['en_comments']:>11}"
              f"{pct['hc_en_comments']:>8}{pct['en_supply_disruption_mitigation']:>10}")
        summary.append({"year": year, "reports": c["total"],
                        **{f"{f}_count": c[f] for f in TEXT_FIELDS},
                        **{f"{f}_pct": pct[f] for f in TEXT_FIELDS}})

    # Save files next to this script
    rows = [flatten(r) for r in reports]
    keys = sorted({k for r in rows for k in r})
    all_path = OUT_DIR / "shortages_all.csv"
    with open(all_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    sum_path = OUT_DIR / "text_fill_by_year.csv"
    with open(sum_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"\nSaved:\n  {all_path}\n  {sum_path}")


if __name__ == "__main__":
    main()
