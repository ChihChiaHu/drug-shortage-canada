# ======================================================================
# Final Project Draft: extra numbers for the draft report
# Input : shortages_clean.csv (output of clean_and_eda.py / the EDA notebook)
# Output: draft_numbers.txt, draft_effect_sizes.csv, and two updated figures
#   1. Feedback #4: reporting delay, new RQ2 target measured from the report date,
#      and Kaplan-Meier with delayed entry (left truncation)
#   2. Feedback #8: effect sizes and 95% confidence intervals,
#      Cox hazard ratios with standard errors clustered by DIN
#   3. Feedback #6: fair 2026 comparison using January to October of every year
#   4. Feedback #3: quick profile of the 615 shortages over five years
# Needs: pandas, numpy, scipy, matplotlib, lifelines (pip install lifelines)
# ======================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import stats
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.utils import median_survival_times

DATA = "shortages_clean.csv"
SNAPSHOT = pd.Timestamp("2026-11-01")
lines = []


def note(label, value):
    # print a result and keep it for draft_numbers.txt
    print(f"{label}: {value}")
    lines.append(f"{label}: {value}")


# ---------- plot style (same as the EDA notebook) ----------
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

df = pd.read_csv(DATA, low_memory=False,
                 parse_dates=["created_date", "actual_start_date", "actual_end_date"])
df["reason"] = df["reason_en"].map(SHORT)
df["coverage_group"] = df["coverage_group"].replace(
    {"1-5 provinces": "1-5 plans", "6-11 provinces": "6-11 plans"})
df["end_or_censor"] = df["actual_end_date"].where(df["event"] == 1, SNAPSHOT)

# ======================================================================
# 1. FEEDBACK #4: REPORTING DELAY AND THE NEW RQ2 TARGET
# ======================================================================
# reporting delay = days from actual start to report creation
# negative values = the report was created before the shortage started
df["days_at_report"] = (df["created_date"] - df["actual_start_date"]).dt.days
q = df["days_at_report"].quantile([.10, .25, .50, .75, .90])
note("Reporting delay percentiles (days, 10/25/50/75/90)", ", ".join(f"{v:.0f}" for v in q))
note("Created after the actual start", f"{(df['days_at_report'] > 0).mean():.1%}")
note("Created more than 7 days after start", f"{(df['days_at_report'] > 7).mean():.1%}")
note("Created more than 90 days after start", f"{(df['days_at_report'] > 90).mean():.1%} "
     f"({(df['days_at_report'] > 90).sum():,} reports)")
after_end = (df["event"] == 1) & (df["created_date"] >= df["actual_end_date"])
note("Created on or after the actual end date", f"{after_end.sum():,} reports")

# old target: total duration > 90 days (already known for reports created after day 90)
old = df["over_90d"].dropna()
note("OLD target (total duration > 90 days), positive rate", f"{old.mean():.1%} of {len(old):,}")
known_at_report = df["over_90d"].notna() & (df["days_at_report"] > 90)
note("OLD target already decided on the report date", f"{known_at_report.sum():,} reports")

# NEW target: still in shortage 90 days after the prediction origin
# origin = the later of the report date and the actual start date
# (a report created before the start is scored from the start date)
df["origin"] = df[["created_date", "actual_start_date"]].max(axis=1)
df["remaining_days"] = (df["end_or_censor"] - df["origin"]).dt.days
ok = ~after_end
df["remaining_over_90d"] = np.where(
    df["remaining_days"] > 90, 1.0,
    np.where(df["event"] == 1, 0.0, np.nan))          # active and < 90 days left = unknown
df.loc[~ok, "remaining_over_90d"] = np.nan
new = df["remaining_over_90d"].dropna()
note("NEW target (still in shortage 90 days after the report), positive rate",
     f"{new.mean():.1%} of {len(new):,} labelled reports")

# ======================================================================
# 2. DELAYED ENTRY KAPLAN-MEIER (left truncation at the report date)
# ======================================================================
# a shortage only enters the data once it is reported, so it is not "at risk"
# in our data before max(0, days_at_report)
s = df[ok].copy()
s["entry"] = s["days_at_report"].clip(lower=0)
s = s[s["entry"] < s["duration_days"]]
km = KaplanMeierFitter().fit(s["duration_days"], s["event"])
kd = KaplanMeierFitter().fit(s["duration_days"], s["event"], entry=s["entry"])
note("KM median, all shortages (no delayed entry)", f"{km.median_survival_time_:.0f} days")
note("KM median, all shortages (delayed entry)", f"{kd.median_survival_time_:.0f} days")

rows = []
for r in ["Manufacturing disruption", "Demand increase", "Shipping delay"]:
    g = s[s["reason"] == r]
    k = KaplanMeierFitter().fit(g["duration_days"], g["event"], entry=g["entry"])
    ci = median_survival_times(k.confidence_interval_)
    note(f"KM median with delayed entry, {r}",
         f"{k.median_survival_time_:.0f} days (95% CI {ci.iloc[0, 0]:.0f} to {ci.iloc[0, 1]:.0f})")

# ======================================================================
# 3. FEEDBACK #8: EFFECT SIZES AND 95% CONFIDENCE INTERVALS
# ======================================================================
def cramers_v(table):
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return chi2, dof, p, v


def wilson(k, n, z=1.96):
    # 95% Wilson confidence interval for a proportion
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def cox_hr(col, ref):
    # univariate Cox model with delayed entry and standard errors clustered by DIN,
    # because the same DIN can have several shortages (feedback #8)
    d = s[[col, "duration_days", "event", "entry", "din"]].dropna()
    X = pd.get_dummies(d[col], prefix="", prefix_sep="").drop(columns=ref).astype(float)
    X.columns = [c.replace(" ", "_").replace("/", "") for c in X.columns]
    X[["duration_days", "event", "entry", "din"]] = d[["duration_days", "event", "entry", "din"]]
    m = CoxPHFitter().fit(X, "duration_days", "event", entry_col="entry",
                          cluster_col="din", robust=True)
    out = m.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
    out.columns = ["HR", "HR_low", "HR_high", "p"]
    return out


effects = []
for col, ref in [("reason", "Manufacturing disruption"), ("alt_group", "0"),
                 ("coverage_group", "6-11 plans")]:
    res = cox_hr(col, ref)
    for name, r in res.iterrows():
        effects.append(("Cox hazard ratio (clustered by DIN)", f"{col}: {name} vs {ref}",
                        r.HR, r.HR_low, r.HR_high, r.p))
        note(f"HR {col} {name} vs {ref}",
             f"{r.HR:.2f} (95% CI {r.HR_low:.2f} to {r.HR_high:.2f})")

# new target by reason: proportions with Wilson CIs, chi-square and Cramer's V
lab = df[df["remaining_over_90d"].notna()]
tab = pd.crosstab(lab["reason"], lab["remaining_over_90d"])
chi2, dof, p, v = cramers_v(tab)
note("NEW target by reason", f"chi2({dof}) = {chi2:.1f}, p = {p:.2g}, Cramer's V = {v:.2f}")
effects.append(("Chi-square", "New 90-day target by reason", chi2, dof, v, p))
by_reason = lab.groupby("reason")["remaining_over_90d"].agg(["sum", "count"])
by_reason["rate"] = by_reason["sum"] / by_reason["count"]
by_reason[["low", "high"]] = [wilson(k, n) for k, n in zip(by_reason["sum"], by_reason["count"])]
by_reason = by_reason.sort_values("rate")
for name, r in by_reason.iterrows():
    note(f"NEW target rate, {name}",
         f"{r.rate:.1%} (95% CI {r.low:.1%} to {r.high:.1%}, n = {int(r['count']):,})")

tab = pd.crosstab(lab["atc_level1"], lab["remaining_over_90d"])
tab = tab[tab.sum(axis=1) >= 30]
chi2, dof, p, v = cramers_v(tab)
note("NEW target by ATC level 1", f"chi2({dof}) = {chi2:.1f}, p = {p:.2g}, Cramer's V = {v:.2f}")
effects.append(("Chi-square", "New 90-day target by ATC level 1", chi2, dof, v, p))

# products with at least one shortage by drug class (Figure 8)
atc = pd.read_csv("shortage_rate_by_atc.csv")
tab = pd.DataFrame({"yes": atc["with_shortage"], "no": atc["products"] - atc["with_shortage"]})
chi2, dof, p, v = cramers_v(tab)
note("Products with a shortage by ATC level 1",
     f"chi2({dof}) = {chi2:.1f}, p = {p:.2g}, Cramer's V = {v:.2f}")
effects.append(("Chi-square", "Products with a shortage by ATC level 1", chi2, dof, v, p))

# dosage forms: Kruskal-Wallis with epsilon squared
res = df[df["event"] == 1]
forms = res["drug_dosage_form"].str.upper().str.strip()
top = forms.value_counts().head(6).index
h, p = stats.kruskal(*[res.loc[forms == f, "duration_days"] for f in top])
n = forms.isin(top).sum()
eps2 = h / (n - 1)
note("Kruskal-Wallis dosage forms", f"H(5) = {h:.1f}, p = {p:.2g}, epsilon squared = {eps2:.3f}")
effects.append(("Kruskal-Wallis", "Resolved duration by top 6 dosage forms", h, 5, eps2, p))

pd.DataFrame(effects, columns=["test", "comparison", "estimate_or_stat", "low_or_df",
                               "high_or_effect", "p"]).to_csv("draft_effect_sizes.csv", index=False)

# ======================================================================
# 4. FEEDBACK #6: FAIR 2026 COMPARISON (JANUARY TO OCTOBER ONLY)
# ======================================================================
jo = df[df["start_month"].between(1, 10) & df["start_year"].between(2017, 2026)]
yr = jo.groupby("start_year").size()
note("Shortages starting January to October, by year", ", ".join(f"{y}: {c:,}" for y, c in yr.items()))
avg = yr.loc[2017:2025].mean()
note("2026 vs 2017-2025 average (Jan-Oct)", f"{yr[2026]:,} vs {avg:,.0f} ({yr[2026] / avg - 1:+.1%})")
note("2026 vs 2025 (Jan-Oct)", f"{yr[2026]:,} vs {yr[2025]:,} ({yr[2026] / yr[2025] - 1:+.1%})")

fig, ax = plt.subplots(figsize=(7, 3.6))
cols = [BLUE] * (len(yr) - 1) + [ORANGE]
ax.bar(yr.index, yr.values, color=cols, width=0.7)
ax.axhline(avg, color=GRAY, ls="--", lw=1)
ax.text(2026.45, avg, f" 2017-2025\n average\n {avg:,.0f}", color=INK2, fontsize=8, va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.set_xlim(2016.4, 2027.4)
ax.set_xticks(yr.index)
ax.set_title("Shortages starting January to October, by year")
ax.set_ylabel("Shortages")
fig.savefig("figG2_jan_oct_by_year.png")
plt.show()

# ======================================================================
# 5. FIGURE 7 WITH THE NEW TARGET
# ======================================================================
fig, ax = plt.subplots(figsize=(7, 3.8))
y = np.arange(len(by_reason))
ax.barh(y, by_reason["rate"], color=BLUE, height=0.6)
ax.errorbar(by_reason["rate"], y,
            xerr=[by_reason["rate"] - by_reason["low"], by_reason["high"] - by_reason["rate"]],
            fmt="none", ecolor=INK2, lw=1, capsize=3)
overall = new.mean()
ax.axvline(overall, color=GRAY, ls="--", lw=1)
ax.text(overall + 0.005, -0.75, f"overall {overall:.0%}", color=INK2, fontsize=8, va="center")
ax.set_ylim(-1, len(y) - 0.4)
for i, (r, row) in enumerate(by_reason.iterrows()):
    ax.text(row["high"] + 0.01, i, f"{row['rate']:.0%} (n={int(row['count']):,})",
            va="center", fontsize=8, color=INK2)
ax.set_yticks(y)
ax.set_yticklabels(by_reason.index)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
ax.set_xlim(0, max(by_reason["high"]) + 0.15)
ax.set_title("Share still in shortage 90 days after the report, by reason")
fig.savefig("figE2_remaining_over_90_by_reason.png")
plt.show()

# ======================================================================
# 6. FEEDBACK #3: QUICK PROFILE OF THE 615 SHORTAGES OVER FIVE YEARS
# ======================================================================
long5 = df[df["flag_over_5y"] == True]
note("Over five years, total", f"{len(long5):,}")
note("Over five years, still active at snapshot", f"{(long5['event'] == 0).sum():,}")
note("Over five years, resolved", f"{(long5['event'] == 1).sum():,}")
note("Over five years, start year", ", ".join(f"{k}: {v}" for k, v in
                                               long5["start_year"].value_counts().sort_index().items()))

with open("draft_numbers.txt", "w") as f:
    f.write("\n".join(lines))
