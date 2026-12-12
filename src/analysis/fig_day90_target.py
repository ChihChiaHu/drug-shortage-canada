# Figure: share of reports in shortage on day 90 after the report, by reason
# (the RQ2 target used in the final report; origin = report date for every report)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

SNAPSHOT = pd.Timestamp("2026-11-01")
BLUE, GRAY, INK2 = "#2a78d6", "#8f8e89", "#52514e"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.edgecolor": "#c9c8c2",
                     "axes.labelcolor": INK2, "axes.titlelocation": "left", "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": "#ecebe7",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})
SHORT = {"Disruption of the manufacture of the drug.": "Manufacturing disruption",
         "Demand increase for the drug.": "Demand increase", "Delay in shipping of the drug.": "Shipping delay",
         "Other (Please describe in comments)": "Other (see comments)",
         "Requirements related to complying with good manufacturing practices.": "GMP compliance",
         "Shortage of an active ingredient.": "Active ingredient shortage",
         "Shortage of an inactive ingredient or component.": "Inactive ingredient / component"}
df = pd.read_csv("shortages_clean.csv", low_memory=False, parse_dates=["created_date", "actual_start_date", "actual_end_date"])
df["reason"] = df["reason_en"].map(SHORT)
end = df["actual_end_date"].where(df["event"] == 1, SNAPSHOT)
h = df["created_date"] + pd.Timedelta(days=90)
y = ((df["actual_start_date"] <= h) & (end > h)).astype(float)
y[(df["event"] == 0) & (h > SNAPSHOT)] = np.nan
y[(df["event"] == 1) & (df["actual_end_date"] <= df["created_date"])] = np.nan
df["y90"] = y
lab = df[df["y90"].notna()]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - w, c + w


r = lab.groupby("reason")["y90"].agg(["sum", "count"])
r["rate"] = r["sum"] / r["count"]
r[["low", "high"]] = [wilson(k, n) for k, n in zip(r["sum"], r["count"])]
r = r.sort_values("rate")
r.round(4).to_csv("fig_y90_by_reason.csv")
print(r.round(3)); print("overall", round(lab["y90"].mean(), 4), len(lab))
fig, ax = plt.subplots(figsize=(7, 3.8))
yy = np.arange(len(r))
ax.barh(yy, r["rate"], color=BLUE, height=0.6)
ax.errorbar(r["rate"], yy, xerr=[r["rate"] - r["low"], r["high"] - r["rate"]], fmt="none", ecolor=INK2, lw=1, capsize=3)
ov = lab["y90"].mean()
ax.axvline(ov, color=GRAY, ls="--", lw=1)
ax.text(ov + 0.005, -0.75, f"overall {ov:.0%}", color=INK2, fontsize=8, va="center")
for i, (_, row) in enumerate(r.iterrows()):
    ax.text(row["high"] + 0.01, i, f"{row['rate']:.0%} (n={int(row['count']):,})", va="center", fontsize=8, color=INK2)
ax.set_yticks(yy); ax.set_yticklabels(r.index); ax.set_ylim(-1, len(yy) - 0.4)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
ax.set_xlim(0, r["high"].max() + 0.15)
ax.set_title("Share in shortage on day 90 after the report, by reason")
fig.savefig("figE3_in_shortage_day90_by_reason.png")
