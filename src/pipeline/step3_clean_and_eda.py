"""Data cleaning and exploratory analysis for the EDA report (ALY6630, Group 1).

Inputs (paths set below):
    shortages_with_dpd.csv          shortage reports joined to the DPD
    DPD extract files               drug, status, ther for all four sets (_ia, _ap, _dr) (headerless CSV)
    CIHI formulary coverage file    formulary-coverage-data-tool-data-table-en.xlsx

Outputs (in the working folder):
    shortages_clean.csv             cleaned analysis file with point-in-time features
    cleaning_log.csv                each cleaning step and the rows left after it
    key_numbers.txt                 every number quoted in the report, in one place
    stat_tests.csv                  log-rank, chi-square and Kruskal-Wallis results
    fig*.png                        figures for the Results section

Prediction point: the date the shortage report was created (created_date).
Every predictor below uses only information dated on or before that day.
"""
import os
import sys
from bisect import bisect_right

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import stats

DATA = sys.argv[1] if len(sys.argv) > 1 else "shortages_with_dpd.csv"
DPD_DIR = sys.argv[2] if len(sys.argv) > 2 else "dpd"
FORMULARY = sys.argv[3] if len(sys.argv) > 3 else "formulary-coverage-data-tool-data-table-en.xlsx"
# DPD extract sets: marketed (no suffix), cancelled (_ia), approved (_ap), dormant (_dr)
DPD_SETS = ["", "_ia", "_ap", "_dr"]
OUT = "."  # write outputs into the working folder (run_all.py uses data/work)
os.makedirs(OUT, exist_ok=True)
THRESHOLD = 90  # days, for the new RQ2 target

# ---------- plot style (same as make_figures.py) ----------
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8f8e89"
INK, INK2 = "#0b0b0b", "#52514e"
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
KEY = []  # (label, value) pairs written to key_numbers.txt


def note(label, value):
    KEY.append((label, value))
    print(f"{label}: {value}")


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.png"))
    plt.close(fig)
    print("saved", name)


def kaplan_meier(t, e):
    t, e = np.asarray(t), np.asarray(e)
    times = np.unique(t[e == 1])
    at_risk = np.array([(t >= u).sum() for u in times])
    events = np.array([((t == u) & (e == 1)).sum() for u in times])
    s = np.cumprod(1 - events / at_risk)
    return np.r_[0, times], np.r_[1, s]


def km_median(times, s):
    idx = np.argmax(s <= 0.5)
    return times[idx] if s[idx] <= 0.5 else np.nan


def logrank(t, e, g):
    """Multi-group log-rank test. Returns chi-square, df, p."""
    t, e, g = np.asarray(t), np.asarray(e), np.asarray(g)
    groups = np.unique(g)
    k = len(groups)
    O, E = np.zeros(k), np.zeros(k)
    V = np.zeros((k, k))
    for u in np.unique(t[e == 1]):
        at = t >= u
        n = at.sum()
        d = ((t == u) & (e == 1)).sum()
        nj = np.array([(at & (g == gr)).sum() for gr in groups])
        dj = np.array([((t == u) & (e == 1) & (g == gr)).sum() for gr in groups])
        O += dj
        E += d * nj / n
        if n > 1:
            f = d * (n - d) / (n - 1) / n
            V += f * (np.diag(nj) - np.outer(nj, nj) / n)
    diff = (O - E)[:-1]
    chi2 = float(diff @ np.linalg.pinv(V[:-1, :-1]) @ diff)
    return chi2, k - 1, stats.chi2.sf(chi2, k - 1)


def to_date(s):
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_convert(None).dt.normalize()


# ======================================================================
# 1. CLEANING
# ======================================================================
df = pd.read_csv(DATA, dtype=str, low_memory=False)
for c in ["actual_start_date", "actual_end_date", "estimated_end_date",
          "anticipated_start_date", "created_date", "updated_date"]:
    df[c] = to_date(df[c])
SNAPSHOT = df["updated_date"].max()
log = [("Raw shortage reports from the API", len(df))]

df = df[~df["dpd_class"].isin(["Veterinary", "Radiopharmaceutical"])]
log.append(("Remove veterinary and radiopharmaceutical products", len(df)))

df = df[df["status"].isin(["resolved", "active_confirmed"])]
log.append(("Keep actual shortages (drop avoided and anticipated)", len(df)))

df = df[df["actual_start_date"].notna()]
log.append(("Drop reports with no actual start date", len(df)))

df = df[~((df["status"] == "resolved") & df["actual_end_date"].isna())]
log.append(("Drop resolved reports with no actual end date", len(df)))

df["event"] = (df["status"] == "resolved").astype(int)
df["end_or_censor"] = df["actual_end_date"].where(df["event"] == 1, SNAPSHOT)
df["duration_days"] = (df["end_or_censor"] - df["actual_start_date"]).dt.days
df = df[df["duration_days"] >= 0].copy()
log.append(("Drop negative durations", len(df)))

df["flag_over_5y"] = (df["duration_days"] > 5 * 365).astype(int)
pd.DataFrame(log, columns=["step", "rows_left"]).to_csv(f"{OUT}/cleaning_log.csv", index=False)
note("Snapshot (censoring) date", SNAPSHOT.date())
note("Rows after cleaning", len(df))
note("Resolved (events)", int(df["event"].sum()))
note("Active (censored)", int((df["event"] == 0).sum()))
note("Flagged as over 5 years (kept)", int(df["flag_over_5y"].sum()))

# ======================================================================
# 2. POINT-IN-TIME FEATURES (known at report creation)
# ======================================================================
df["pred_date"] = df["created_date"]
df["start_year"] = df["actual_start_date"].dt.year
df["start_month"] = df["actual_start_date"].dt.month
df["atc_level1"] = df["atc_number"].str[0]
df["reported_late"] = (df["created_date"] > df["actual_start_date"]).astype(int)

# earlier reports for the same DIN and the same company, created before this one
df = df.sort_values("created_date").reset_index(drop=True)
df["prior_reports_din"] = df.groupby("din").cumcount()
df["prior_reports_company"] = df.groupby("company_name").cumcount()

# marketed alternatives (same active ingredients and strength) on the prediction date,
# rebuilt from the DPD status history instead of today's status
read = lambda f: pd.read_csv(os.path.join(DPD_DIR, f), header=None, dtype=str)
read_all = lambda name: pd.concat([read(f"{name}{suf}.txt") for suf in DPD_SETS])
drug = read_all("drug")[[0, 2, 10]]
drug.columns = ["drug_code", "drug_class", "ai_group"]
drug = drug.drop_duplicates("drug_code")
st = read_all("status")[[0, 2, 3]]
st.columns = ["drug_code", "status", "hist_date"]
st["hist_date"] = pd.to_datetime(st["hist_date"], format="%d-%b-%Y", errors="coerce")
st = st.dropna(subset=["hist_date"])
rank = {"APPROVED": 0, "MARKETED": 1, "DORMANT": 2}
st["rank"] = st["status"].map(rank).fillna(3)  # any cancellation ranks last on a tie
st = st.sort_values(["drug_code", "hist_date", "rank"])
timeline = {k: (list(g["hist_date"]), list(g["status"])) for k, g in st.groupby("drug_code")}


def status_on(code, day):
    if code not in timeline:
        return None
    dates, sts = timeline[code]
    i = bisect_right(dates, day) - 1
    return sts[i] if i >= 0 else None


members = drug.groupby("ai_group")["drug_code"].apply(list).to_dict()
alt = []
for code, grp, day in zip(df["dpd_drug_code"], df["dpd_ai_group"], df["pred_date"]):
    if pd.isna(grp) or pd.isna(day):
        alt.append(np.nan)
        continue
    alt.append(sum(status_on(m, day) == "MARKETED" for m in members.get(grp, []) if m != code))
df["alt_marketed_at_report"] = alt
m = df["alt_marketed_at_report"].notna()
note("Reports with a point-in-time alternatives count", int(m.sum()))
note("Share with 0 marketed alternatives at report date",
     f"{(df.loc[m, 'alt_marketed_at_report'] == 0).mean():.1%}")
today_alt = pd.to_numeric(df["dpd_alt_same_ingredient_strength"], errors="coerce")
note("Share with 0 alternatives using today's DPD (old method)", f"{(today_alt[m] == 0).mean():.1%}")
note("Reports where point-in-time count differs from today's count",
     f"{(df.loc[m, 'alt_marketed_at_report'] != today_alt[m]).mean():.1%}")
df["alt_group"] = pd.cut(df["alt_marketed_at_report"], [-1, 0, 2, np.inf], labels=["0", "1-2", "3+"])

# public drug plan coverage on the prediction date (CIHI formulary data, linked by DIN)
fm = pd.read_excel(FORMULARY, sheet_name="Table 1", header=1, dtype=str)
fm = fm[fm["Jurisdiction"].notna() & (fm["Jurisdiction"] != "End of worksheet")]
fm["cov_start"] = pd.to_datetime(fm["Coverage start date"], errors="coerce")
fm["cov_end"] = pd.to_datetime(fm["Coverage end date"], errors="coerce")
fm["din"] = fm["DIN"].str.zfill(8)
df["din"] = df["din"].str.zfill(8)
note("Formulary rows (CIHI)", len(fm))
note("Latest coverage start date in CIHI file", fm["cov_start"].max().date())
x = df[["id", "din", "pred_date"]].merge(fm[["din", "Jurisdiction", "cov_start", "cov_end"]], on="din")
active = (x["cov_start"] <= x["pred_date"]) & (x["cov_end"].isna() | (x["cov_end"] >= x["pred_date"]))
cov = x[active].groupby("id")["Jurisdiction"].nunique()
in_fm = df["din"].isin(set(fm["din"]))
df["public_plans_covering"] = df["id"].map(cov).fillna(0).where(in_fm)  # NaN = DIN not in CIHI file
df["drug_type_cihi"] = df["din"].map(fm.drop_duplicates("din").set_index("din")["Drug type"])
df["coverage_group"] = pd.cut(df["public_plans_covering"], [-1, 0, 5, 11],
                              labels=["Not covered", "1-5 plans", "6-11 plans"])
note("Shortages whose DIN is in the CIHI formulary file", f"{in_fm.mean():.1%}")
note("Of those, covered by at least one public plan at report date",
     f"{(df.loc[in_fm, 'public_plans_covering'] > 0).mean():.1%}")
note("Median public plans covering at report date (of 11)",
     f"{df.loc[in_fm, 'public_plans_covering'].median():.0f}")

# shortage rate by drug class (RQ3): products with a shortage / products on the market.
# Denominator = human products marketed at any point in the study window, from the DPD
# status history. Both sides use the DPD ATC code so the classes line up.
ATC1 = {"A": "Alimentary tract & metabolism", "B": "Blood", "C": "Cardiovascular",
        "D": "Dermatologicals", "G": "Genito-urinary & sex hormones",
        "H": "Systemic hormones", "J": "Anti-infectives (systemic)",
        "L": "Antineoplastic & immunomodulating", "M": "Musculo-skeletal",
        "N": "Nervous system", "P": "Antiparasitic", "R": "Respiratory",
        "S": "Sensory organs", "V": "Various"}
WINDOW_START = pd.Timestamp("2017-01-01")
ther = read_all("ther")[[0, 1]]
ther.columns = ["drug_code", "atc5"]
ther = ther.dropna().drop_duplicates("drug_code")
human = drug[drug["drug_class"] == "Human"].merge(ther, on="drug_code")
human["atc1"] = human["atc5"].str[0]


def marketed_in_window(code):
    if code not in timeline:
        return False
    if status_on(code, WINDOW_START) == "MARKETED":
        return True
    dates, sts = timeline[code]
    return any(WINDOW_START <= d <= SNAPSHOT and s == "MARKETED" for d, s in zip(dates, sts))


human = human[human["drug_code"].map(marketed_in_window) & human["atc1"].isin(list(ATC1))]
short_codes = set(df["dpd_drug_code"].dropna())
human["had_shortage"] = human["drug_code"].isin(short_codes).astype(int)
reports = df.dropna(subset=["dpd_drug_code"]).merge(ther, left_on="dpd_drug_code", right_on="drug_code")
reports["atc1"] = reports["atc5"].str[0]
by_class = human.groupby("atc1").agg(products=("drug_code", "size"), with_shortage=("had_shortage", "sum"))
by_class["reports"] = reports.groupby("atc1").size()
by_class = by_class.fillna(0)
by_class["share_with_shortage"] = by_class["with_shortage"] / by_class["products"]
by_class["reports_per_100_products"] = 100 * by_class["reports"] / by_class["products"]
by_class["class_name"] = by_class.index.map(ATC1)
by_class.to_csv(f"{OUT}/shortage_rate_by_atc.csv")
note("Human products marketed during the study window (DPD)", len(human))
note("Share of those products with at least one shortage", f"{human['had_shortage'].mean():.1%}")
top_cls = by_class.sort_values("share_with_shortage").iloc[-1]
low_cls = by_class.sort_values("share_with_shortage").iloc[0]
note("Highest shortage share by class", f"{top_cls['class_name']} {top_cls['share_with_shortage']:.1%}")
note("Lowest shortage share by class", f"{low_cls['class_name']} {low_cls['share_with_shortage']:.1%}")

# ======================================================================
# 3. TARGETS
# ======================================================================
# new RQ2 target: will the shortage last more than THRESHOLD days?
over = df["duration_days"] > THRESHOLD
df[f"over_{THRESHOLD}d"] = np.where(over, 1, np.where(df["event"] == 1, 0, np.nan))
for th in [30, 60, 90, 180]:
    o = df["duration_days"] > th
    lab = np.where(o, 1, np.where(df["event"] == 1, 0, np.nan))
    note(f"Share lasting over {th} days (labelled rows only)", f"{np.nanmean(lab):.1%}")

# original RQ2 target, kept only to show the estimate problem
r = df[(df["event"] == 1) & df["estimated_end_date"].notna()].copy()
r["est_minus_actual"] = (r["estimated_end_date"] - r["actual_end_date"]).dt.days
note("Resolved reports with an estimated end date", len(r))
note("Estimate equals actual end date exactly", f"{(r['est_minus_actual'] == 0).mean():.1%}")
note("Estimate within 3 days of actual end date", f"{(r['est_minus_actual'].abs() <= 3).mean():.1%}")
note("Ended after the estimate (old RQ2 'late')", f"{(r['est_minus_actual'] < 0).mean():.1%}")

# ======================================================================
# 4. COMMENTS (text mining preparation)
# ======================================================================
c = df["en_comments"].fillna("").str.strip()
has = c != ""
norm = c[has].str.lower().str.replace(r"\s+", " ", regex=True)
counts = norm.value_counts()
note("Reports with a company comment", int(has.sum()))
note("Unique comments (after lowercasing and spacing)", len(counts))
note("Comments that appear more than once", f"{norm.map(counts).gt(1).mean():.1%}")
other = df["reason_en"].str.startswith("Other", na=False)
note("'Other' reason reports with a comment", f"{int((other & has).sum())} of {int(other.sum())}")
df["comment_repeated"] = (has & c.str.lower().str.replace(r"\s+", " ", regex=True).map(counts).gt(1)).astype(int)

# ======================================================================
# 5. STATISTICAL TESTS
# ======================================================================
tests = []
tab = human.groupby("atc1")["had_shortage"].agg(["sum", "size"])
tab = np.c_[tab["sum"], tab["size"] - tab["sum"]]
chi, p, dof, _ = stats.chi2_contingency(tab)
tests.append(("Chi-square", "Products with a shortage by ATC level 1 class", chi, dof, p))
main = df[df["reason_en"].isin(list(SHORT))]
chi, dof, p = logrank(main["duration_days"], main["event"], main["reason_en"])
tests.append(("Log-rank", "Duration by reason", chi, dof, p))
a = df[df["alt_group"].notna()]
chi, dof, p = logrank(a["duration_days"], a["event"], a["alt_group"].astype(str))
tests.append(("Log-rank", "Duration by alternatives at report (0 / 1-2 / 3+)", chi, dof, p))
lab = df[df[f"over_{THRESHOLD}d"].notna()]
for col, name in [("reason_en", "reason"), ("atc_level1", "ATC level 1")]:
    tab = pd.crosstab(lab[col], lab[f"over_{THRESHOLD}d"])
    chi, p, dof, _ = stats.chi2_contingency(tab)
    tests.append(("Chi-square", f"Over {THRESHOLD} days by {name}", chi, dof, p))
cg = df[df["coverage_group"].notna()]
chi, dof, p = logrank(cg["duration_days"], cg["event"], cg["coverage_group"].astype(str))
tests.append(("Log-rank", "Duration by public plan coverage at report", chi, dof, p))
res = df[df["event"] == 1]
forms = res["drug_dosage_form"].str.upper().str.strip()
top = forms.value_counts().head(6).index
h, p = stats.kruskal(*[res.loc[forms == f, "duration_days"] for f in top])
tests.append(("Kruskal-Wallis", "Resolved duration by top 6 dosage forms", h, len(top) - 1, p))
pd.DataFrame(tests, columns=["test", "comparison", "statistic", "df", "p_value"]) \
    .to_csv(f"{OUT}/stat_tests.csv", index=False)
for t in tests:
    note(f"{t[0]}: {t[1]}", f"stat={t[2]:.1f}, df={t[3]}, p={t[4]:.2g}")

# ======================================================================
# 6. FIGURES
# ======================================================================
three = [("Disruption of the manufacture of the drug.", BLUE),
         ("Demand increase for the drug.", ORANGE),
         ("Delay in shipping of the drug.", AQUA)]

# Fig A: Kaplan-Meier by reason
fig, ax = plt.subplots(figsize=(7, 3.8))
for reason, col in three:
    g = df[df["reason_en"] == reason]
    tt, ss = kaplan_meier(g["duration_days"], g["event"])
    ax.step(tt, ss, where="post", color=col, lw=2, label=SHORT[reason])
    note(f"KM median, {SHORT[reason]}", f"{km_median(tt, ss):.0f} days")
tt, ss = kaplan_meier(df["duration_days"], df["event"])
note("KM median, all shortages", f"{km_median(tt, ss):.0f} days")
ax.step(tt, ss, where="post", color=GRAY, lw=1.5, ls="--", label="All shortages")
ax.set_xlim(0, 730)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
ax.set_title("Share of shortages still unresolved, by reason")
ax.set_xlabel("Days since shortage start")
ax.set_ylabel("Still in shortage")
ax.legend(frameon=False)
save(fig, "figA_km_by_reason")

# Fig B: log(-log S) vs log(t), graphical check of proportional hazards
fig, ax = plt.subplots(figsize=(7, 3.8))
for reason, col in three:
    g = df[df["reason_en"] == reason]
    tt, ss = kaplan_meier(g["duration_days"], g["event"])
    ok = (tt > 0) & (ss > 0) & (ss < 1)
    ax.plot(np.log(tt[ok]), np.log(-np.log(ss[ok])), color=col, lw=2, label=SHORT[reason])
ax.set_title("Proportional hazards check: log(-log S) by reason")
ax.set_xlabel("log(days since start)")
ax.set_ylabel("log(-log survival)")
ax.legend(frameon=False)
save(fig, "figB_ph_check_by_reason")

# Fig C: Kaplan-Meier by alternatives at report date
fig, ax = plt.subplots(figsize=(7, 3.8))
for grp, col in [("0", ORANGE), ("1-2", BLUE), ("3+", AQUA)]:
    g = a[a["alt_group"].astype(str) == grp]
    tt, ss = kaplan_meier(g["duration_days"], g["event"])
    ax.step(tt, ss, where="post", color=col, lw=2, label=f"{grp} alternatives (n={len(g):,})")
    note(f"KM median, {grp} alternatives", f"{km_median(tt, ss):.0f} days")
ax.set_xlim(0, 730)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
ax.set_title("Share still unresolved, by marketed alternatives at report date")
ax.set_xlabel("Days since shortage start")
ax.set_ylabel("Still in shortage")
ax.legend(frameon=False)
save(fig, "figC_km_by_alternatives")

# Fig H: Kaplan-Meier by public plan coverage at report date
fig, ax = plt.subplots(figsize=(7, 3.8))
for grp, col in [("Not covered", ORANGE), ("1-5 plans", BLUE), ("6-11 plans", AQUA)]:
    g = cg[cg["coverage_group"].astype(str) == grp]
    tt, ss = kaplan_meier(g["duration_days"], g["event"])
    ax.step(tt, ss, where="post", color=col, lw=2, label=f"{grp} (n={len(g):,})")
    note(f"KM median, coverage {grp}", f"{km_median(tt, ss):.0f} days")
ax.set_xlim(0, 730)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
ax.set_title("Share still unresolved, by public drug plan coverage at report date")
ax.set_xlabel("Days since shortage start")
ax.set_ylabel("Still in shortage")
ax.legend(frameon=False)
save(fig, "figH_km_by_public_coverage")

# Fig I: share of marketed products with at least one shortage, by drug class (RQ3)
b = by_class.sort_values("share_with_shortage")
overall_share = human["had_shortage"].mean()
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.barh(b["class_name"], b["share_with_shortage"], color=BLUE, height=0.65)
ax.axvline(overall_share, color=INK, lw=1, ls="--")
ax.text(overall_share + 0.006, len(b) - 0.45, f"all classes {overall_share:.0%}", fontsize=9, color=INK)
for i, (sh, n) in enumerate(zip(b["share_with_shortage"], b["products"])):
    ax.text(max(sh, overall_share) + 0.008, i, f"{sh:.0%}  ({int(n):,} products)",
            va="center", fontsize=8.5, color=INK2)
ax.set_xlim(0, b["share_with_shortage"].max() * 1.45)
ax.set_ylim(-0.6, len(b) - 0.1)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
ax.set_title("Share of marketed products with at least one shortage, by drug class")
ax.set_xlabel("Products with 1+ shortage, 2017 to present (DPD denominator)")
ax.grid(axis="y", visible=False)
save(fig, "figI_shortage_rate_by_atc")

# Fig D: estimated minus actual end date (evidence the estimate is revised)
d = r["est_minus_actual"].clip(-60, 60)
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.hist(d, bins=np.arange(-60.5, 61.5, 1), color=BLUE)
ax.set_title("Company estimate minus actual end date (resolved shortages)")
ax.set_xlabel("Days (negative = ended after the estimate; clipped at ±60)")
ax.set_ylabel("Reports")
ax.annotate(f"{(r['est_minus_actual'] == 0).mean():.0%} exactly on the estimate",
            (0, (d == 0).sum()), xytext=(15, (d == 0).sum() * 0.8), fontsize=9, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.grid(axis="x", visible=False)
save(fig, "figD_estimate_vs_actual")

# Fig E: share lasting over the threshold, by reason
s = lab.groupby("reason_en")[f"over_{THRESHOLD}d"].agg(["mean", "size"]).sort_values("mean")
overall = lab[f"over_{THRESHOLD}d"].mean()
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh([SHORT[x] for x in s.index], s["mean"], color=BLUE, height=0.65)
ax.axvline(overall, color=INK, lw=1, ls="--")
ax.text(overall + 0.008, len(s) - 0.45, f"overall {overall:.0%}", fontsize=9, color=INK, ha="left")
for i, (mm, n) in enumerate(zip(s["mean"], s["size"])):
    ax.text(max(mm, overall) + 0.012, i, f"{mm:.0%}  (n={n:,})", va="center", fontsize=8.5, color=INK2)
ax.set_xlim(0, s["mean"].max() * 1.3)
ax.set_ylim(-0.6, len(s) - 0.1)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
ax.set_title(f"Share of shortages lasting more than {THRESHOLD} days, by reason")
ax.grid(axis="y", visible=False)
save(fig, "figE_over_threshold_by_reason")

# Fig F: most repeated company comments
top_c = counts.head(10).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.8))
labels = [x if len(x) <= 45 else x[:42] + "..." for x in top_c.index]
ax.barh(labels, top_c.values, color=GRAY, height=0.65)
for i, v in enumerate(top_c.values):
    ax.text(v + 2, i, f"{v}", va="center", fontsize=8.5, color=INK2)
ax.set_title("Most repeated company comments")
ax.set_xlabel("Reports")
ax.grid(axis="y", visible=False)
save(fig, "figF_repeated_comments")

# Fig G: actual shortages by start year
yr = df.groupby("start_year").size()
yr = yr[(yr.index >= 2017) & (yr.index <= SNAPSHOT.year)]
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(yr.index, yr.values, color=BLUE, lw=2, marker="o", ms=5)
ax.set_ylim(0, yr.max() * 1.15)
ax.set_xticks(yr.index)
ax.set_title("Actual shortages by start year")
ax.set_ylabel("Shortages")
ax.annotate(f"{SNAPSHOT.year}: partial year", (SNAPSHOT.year, yr.iloc[-1]),
            xytext=(SNAPSHOT.year - 2.7, yr.iloc[-1] * 0.55), fontsize=8, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
save(fig, "figG_by_start_year")

# ======================================================================
# 7. SAVE
# ======================================================================
keep = ["id", "din", "company_name", "status", "reason_en", "atc_number", "atc_level1",
        "dpd_atc_level5", "drug_dosage_form", "drug_route", "tier_3", "late_submission",
        "created_date", "actual_start_date", "actual_end_date", "estimated_end_date",
        "unknown_estimated_end_date", "event", "duration_days", "flag_over_5y",
        "start_year", "start_month", "reported_late", "prior_reports_din",
        "prior_reports_company", "alt_marketed_at_report", "alt_group",
        "public_plans_covering", "coverage_group", "drug_type_cihi",
        f"over_{THRESHOLD}d", "en_comments", "comment_repeated"]
df[keep].to_csv(f"{OUT}/shortages_clean.csv", index=False)
with open(f"{OUT}/key_numbers.txt", "w", encoding="utf-8") as fh:
    for k, v in KEY:
        fh.write(f"{k}: {v}\n")
print("done")
