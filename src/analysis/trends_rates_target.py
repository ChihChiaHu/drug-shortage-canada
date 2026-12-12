# ======================================================================
# Revision 2: time trends, product-year rates, consistent target, clustered tests,
#             and a leakage sensitivity check
#   1. First-round #6: monthly trend, seasonality, recurring shortages, drug class trends
#   2. First-round #9: shortages per 100 marketed product-years by drug class (DPD history)
#   3. Draft feedback #3: one prediction origin (the report date) for every report
#   4. Draft feedback #10 / first-round #8: GEE logistic regression clustered by DIN
#   5. First-round #5 / draft feedback #4 and #6: models with and without fields that can
#      be edited later, trained only on outcomes known at the training cutoff
# Inputs: shortages_clean.csv, shortages_all.csv, DPD files (drug, drug_ia, status,
#         status_ia, ther, ther_ia) in the folder DPD_DIR
# ======================================================================
import os
from bisect import bisect_right
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

DPD_DIR = "dpd"
SNAPSHOT = pd.Timestamp("2026-11-01")
CUTOFF = pd.Timestamp("2023-12-31")  # training cutoff for the time-based split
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
    "Disruption of the manufacture of the drug.": "Manufacturing",
    "Demand increase for the drug.": "Demand",
    "Delay in shipping of the drug.": "Shipping",
    "Other (Please describe in comments)": "Other",
    "Requirements related to complying with good manufacturing practices.": "GMP",
    "Shortage of an active ingredient.": "ActiveIngredient",
    "Shortage of an inactive ingredient or component.": "InactiveIngredient",
}
ATC1 = {"A": "Alimentary tract & metabolism", "B": "Blood", "C": "Cardiovascular",
        "D": "Dermatologicals", "G": "Genito-urinary & sex hormones",
        "H": "Systemic hormones", "J": "Anti-infectives (systemic)",
        "L": "Antineoplastic & immunomodulating", "M": "Musculo-skeletal",
        "N": "Nervous system", "P": "Antiparasitic", "R": "Respiratory",
        "S": "Sensory organs", "V": "Various"}


def to_date(s):
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_convert(None).dt.normalize()


df = pd.read_csv("shortages_clean.csv", low_memory=False, dtype={"din": str},
                 parse_dates=["created_date", "actual_start_date", "actual_end_date"])
raw = pd.read_csv("shortages_all.csv", low_memory=False,
                  usecols=["id", "updated_date", "anticipated_start_date"])
raw["updated_date"] = to_date(raw["updated_date"])
raw["anticipated_start_date"] = to_date(raw["anticipated_start_date"])
df = df.merge(raw, on="id", how="left")
df["reason"] = df["reason_en"].map(SHORT)
df["end_or_censor"] = df["actual_end_date"].where(df["event"] == 1, SNAPSHOT)

# ======================================================================
# 1. TIME TRENDS (first-round #6)
# ======================================================================
df["ym"] = df["actual_start_date"].dt.to_period("M")
monthly = df[(df["actual_start_date"] >= "2017-01-01") & (df["actual_start_date"] < "2026-11-01")] \
    .groupby("ym").size()
monthly.index = monthly.index.to_timestamp()
mdf = monthly.rename("n").reset_index().rename(columns={"ym": "month"})
mdf["year"] = mdf["month"].dt.year.astype(str)
mdf["mon"] = mdf["month"].dt.month.astype(str)
# Poisson-type model with year effects; negative binomial handles overdispersion
nb = smf.glm("n ~ C(year) + C(mon)", data=mdf, family=sm.families.NegativeBinomial(alpha=0.05)).fit()
nb0 = smf.glm("n ~ C(year)", data=mdf, family=sm.families.NegativeBinomial(alpha=0.05)).fit()
lr = 2 * (nb.llf - nb0.llf)
note("Seasonality test (month effect after year effects, NB GLM)",
     f"LR chi2(11) = {lr:.1f}, p = {stats.chi2.sf(lr, 11):.3g}")
seas = mdf[mdf["month"] < "2026-01-01"].groupby(mdf["month"].dt.month)["n"].mean()
note("Average shortages per calendar month 2017-2025 (min / max)",
     f"{seas.idxmin()}: {seas.min():.0f} / {seas.idxmax()}: {seas.max():.0f}")
mrr = np.exp(nb.params.filter(like="C(mon)"))
note("Month rate ratios vs January (range)", f"{mrr.min():.2f} to {mrr.max():.2f}")

# recurring shortages
per_din = df.groupby("din").size()
note("DINs with more than one shortage", f"{(per_din > 1).mean():.1%} of {len(per_din):,} DINs; "
     f"they account for {per_din[per_din > 1].sum() / len(df):.1%} of reports")
d2 = df.sort_values(["din", "actual_start_date"])
d2["prev_end"] = d2.groupby("din")["end_or_censor"].shift()
gap = (d2["actual_start_date"] - d2["prev_end"]).dt.days.dropna()
note("Days between the end of one shortage and the next for the same DIN (median, IQR)",
     f"{gap.median():.0f} ({gap.quantile(.25):.0f} to {gap.quantile(.75):.0f})")
note("Recurrences that start within 90 days of the previous end", f"{(gap <= 90).mean():.1%}")

# drug class share by year (Jan-Oct for comparability)
jo = df[df["start_month"].between(1, 10) & df["start_year"].between(2017, 2026)]
cls = pd.crosstab(jo["start_year"], jo["atc_level1"], normalize="index")
top5 = jo["atc_level1"].value_counts().head(5).index
chg = (cls.loc[2026, top5] - cls.loc[2017:2019, top5].mean()) * 100
note("Change in class share, 2026 vs 2017-2019 (pp, Jan-Oct)", ", ".join(f"{k} {v:+.1f}" for k, v in chg.items()))
tab = pd.crosstab(jo["start_year"], jo["atc_level1"].where(jo["atc_level1"].isin(top5), "Other"))
chi2, p, dof, _ = stats.chi2_contingency(tab)
note("Class mix by year", f"chi2({dof}) = {chi2:.1f}, p = {p:.2g}, Cramer's V = {np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))):.2f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw={"width_ratios": [1.6, 1, 1.2]})
a = axes[0]
a.plot(monthly.index, monthly.values, color=BLUE, lw=1.2)
a.plot(monthly.index, monthly.rolling(12, center=True).mean(), color=ORANGE, lw=2, label="12-month average")
a.set_title("Shortages starting each month")
a.legend(frameon=False, fontsize=8)
a = axes[1]
a.bar(seas.index, seas.values, color=BLUE, width=0.7)
a.set_xticks(range(1, 13))
a.set_xticklabels(list("JFMAMJJASOND"))
a.set_title("Average by calendar month, 2017-2025")
a = axes[2]
for c, col in zip(top5, [BLUE, ORANGE, AQUA, GRAY, INK2]):
    a.plot(cls.index, cls[c], marker="o", ms=3, color=col, label=ATC1.get(c, c))
a.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
a.set_title("Share by drug class (Jan-Oct)")
a.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig("rev2_time_trends.png")
plt.close(fig)

# ======================================================================
# 2. SHORTAGES PER MARKETED PRODUCT-YEAR (first-round #9)
# ======================================================================
read = lambda f: pd.read_csv(os.path.join(DPD_DIR, f), header=None, dtype=str)
# all four DPD sets: marketed, cancelled (_ia), approved (_ap), dormant (_dr)
read_all = lambda name: pd.concat([read(f"{name}{suf}.txt") for suf in ["", "_ia", "_ap", "_dr"]])
drug = read_all("drug")[[0, 2, 3]]
drug.columns = ["drug_code", "drug_class", "din"]
drug = drug.drop_duplicates("drug_code")
st = read_all("status")[[0, 2, 3]]
st.columns = ["drug_code", "status", "hist_date"]
st["hist_date"] = pd.to_datetime(st["hist_date"], format="%d-%b-%Y", errors="coerce")
st = st.dropna(subset=["hist_date"])
st["rank"] = st["status"].map({"APPROVED": 0, "MARKETED": 1, "DORMANT": 2}).fillna(3)
st = st.sort_values(["drug_code", "hist_date", "rank"])
ther = read_all("ther")[[0, 1]]
ther.columns = ["drug_code", "atc5"]
ther = ther.dropna().drop_duplicates("drug_code")

W0, W1 = pd.Timestamp("2017-01-01"), SNAPSHOT


def marketed_days(g):
    # days the product spent in MARKETED status inside the study window
    d = list(g["hist_date"]) + [W1]
    s = list(g["status"])
    tot = 0
    for i in range(len(s)):
        a, b = max(d[i], W0), min(d[i + 1], W1)
        if s[i] == "MARKETED" and b > a:
            tot += (b - a).days
    return tot


mk = st.groupby("drug_code").apply(marketed_days).rename("mk_days").reset_index()
human = drug[drug["drug_class"] == "Human"].merge(ther, on="drug_code").merge(mk, on="drug_code")
human = human[(human["mk_days"] > 0)]
human["atc1"] = human["atc5"].str[0]
human = human[human["atc1"].isin(list(ATC1))]
human["product_years"] = human["mk_days"] / 365.25
# shortages are linked to DPD products by DIN
human["din8"] = human["din"].str.zfill(8)
df["din8"] = df["din"].astype(str).str.zfill(8)
n_short = df.groupby("din8").size()
human["n_shortages"] = human["din8"].map(n_short).fillna(0)
human["had_shortage"] = (human["n_shortages"] > 0).astype(int)
note("Human products with marketed time in window", f"{len(human):,}; total product-years {human['product_years'].sum():,.0f}")
note("Median marketed years per product in window (IQR)",
     f"{human['product_years'].median():.1f} ({human['product_years'].quantile(.25):.1f} to {human['product_years'].quantile(.75):.1f})")
note("Shortages linked to these products", f"{int(human['n_shortages'].sum()):,} of {len(df):,}")

bc = human.groupby("atc1").agg(products=("drug_code", "size"), with_shortage=("had_shortage", "sum"),
                                shortages=("n_shortages", "sum"), product_years=("product_years", "sum"),
                                median_years=("product_years", "median"))
bc["share_with_shortage"] = bc["with_shortage"] / bc["products"]
bc["per_100_product_years"] = 100 * bc["shortages"] / bc["product_years"]
# exact Poisson 95% CI for the rate
lo = stats.chi2.ppf(0.025, 2 * bc["shortages"]) / 2
hi = stats.chi2.ppf(0.975, 2 * (bc["shortages"] + 1)) / 2
bc["rate_low"], bc["rate_high"] = 100 * lo / bc["product_years"], 100 * hi / bc["product_years"]
bc["rank_share"] = bc["share_with_shortage"].rank(ascending=False).astype(int)
bc["rank_rate"] = bc["per_100_product_years"].rank(ascending=False).astype(int)
bc["class_name"] = bc.index.map(ATC1)
bc.round(3).to_csv("rev2_rates_by_atc.csv")
print(bc[["class_name", "products", "median_years", "share_with_shortage", "per_100_product_years",
          "rank_share", "rank_rate"]].sort_values("rank_rate").round(2).to_string())
rho, p = stats.spearmanr(bc["share_with_shortage"], bc["per_100_product_years"])
note("Spearman rank correlation: share with a shortage vs rate per product-year (14 classes)",
     f"{rho:.2f} (p = {p:.2g})")
note("Classes that moved 3 or more ranks", ", ".join(
    f"{ATC1[i]} {r.rank_share} to {r.rank_rate}" for i, r in bc.iterrows() if abs(r.rank_share - r.rank_rate) >= 3) or "none")
note("Overall rate", f"{100 * bc['shortages'].sum() / bc['product_years'].sum():.1f} shortages per 100 product-years")
r_exp = stats.spearmanr(human["product_years"], human["n_shortages"])[0]
note("Products marketed longer have more shortages (Spearman, product level)", f"{r_exp:.2f}")

# ---- company level (DPD company = current DIN owner of each product) ----
comp = read_all("comp")[[0, 3]]
comp.columns = ["drug_code", "dpd_company"]
comp = comp.drop_duplicates("drug_code")
hc = human.merge(comp, on="drug_code", how="left")
co = hc.groupby("dpd_company").agg(products=("drug_code", "size"), with_shortage=("had_shortage", "sum"),
                                    shortages=("n_shortages", "sum"), product_years=("product_years", "sum"),
                                    median_years=("product_years", "median"))
co = co[co["product_years"] >= 50]  # enough exposure for a stable rate
co["share_with_shortage"] = co["with_shortage"] / co["products"]
co["per_100_product_years"] = 100 * co["shortages"] / co["product_years"]
co["rank_share"] = co["share_with_shortage"].rank(ascending=False, method="min").astype(int)
co["rank_rate"] = co["per_100_product_years"].rank(ascending=False, method="min").astype(int)
co["rank_count"] = co["shortages"].rank(ascending=False, method="min").astype(int)
co.sort_values("rank_rate").round(3).to_csv("rev2_rates_by_company.csv")
note("Companies with at least 50 product-years", f"{len(co)}")
note("Spearman: company share with a shortage vs rate per product-year",
     f"{stats.spearmanr(co['share_with_shortage'], co['per_100_product_years'])[0]:.2f}")
note("Spearman: company raw shortage count vs rate per product-year",
     f"{stats.spearmanr(co['shortages'], co['per_100_product_years'])[0]:.2f}")
top_rate = set(co.nsmallest(10, "rank_rate").index)
top_count = set(co.nsmallest(10, "rank_count").index)
top_share = set(co.nsmallest(10, "rank_share").index)
note("Top 10 by rate that are also top 10 by raw count / by share",
     f"{len(top_rate & top_count)} / {len(top_rate & top_share)}")
print(co.sort_values("rank_rate").head(12)[["products", "median_years", "shortages", "per_100_product_years",
      "rank_rate", "rank_count", "rank_share"]].round(1).to_string())

b = bc.sort_values("per_100_product_years")
fig, ax = plt.subplots(figsize=(7.5, 4.8))
y = np.arange(len(b))
ax.barh(y, b["per_100_product_years"], color=BLUE, height=0.6)
ax.errorbar(b["per_100_product_years"], y, xerr=[b["per_100_product_years"] - b["rate_low"],
            b["rate_high"] - b["per_100_product_years"]], fmt="none", ecolor=INK2, lw=1, capsize=2)
for i, (_, r) in enumerate(b.iterrows()):
    ax.text(r["rate_high"] + 0.3, i, f"{r['per_100_product_years']:.1f}  (rank by share: {r['rank_share']})",
            va="center", fontsize=8, color=INK2)
ax.set_yticks(y)
ax.set_yticklabels(b["class_name"], fontsize=8)
ax.set_xlim(0, b["rate_high"].max() * 1.5)
ax.set_title("Shortages per 100 marketed product-years, by drug class")
ax.set_xlabel("Shortages per 100 product-years (95% CI)")
fig.savefig("rev2_rate_per_product_year.png")
plt.close(fig)

# ======================================================================
# 3. ONE PREDICTION ORIGIN FOR EVERY REPORT (draft feedback #3)
# ======================================================================
# Target: "will this drug be in shortage 90 days after the report date?"
# y = 1 if the shortage has started and has not ended on day 90 after the report.
# The origin is always created_date, for every report. For reports filed before the
# shortage started (anticipated shortages), a shortage that has not started yet on day 90
# counts as 0, so the question stays the same for every report. Features known on the
# report date include "reported before start" and days to the anticipated start date.
df["pre_start"] = df["created_date"] < df["actual_start_date"]
after_end = (df["event"] == 1) & (df["actual_end_date"] <= df["created_date"])
horizon = df["created_date"] + pd.Timedelta(days=90)
in_short = (df["actual_start_date"] <= horizon) & (df["end_or_censor"] > horizon)
df["y90"] = in_short.astype(float)
df.loc[(df["event"] == 0) & (horizon > SNAPSHOT), "y90"] = np.nan
df.loc[after_end, "y90"] = np.nan
lab = df[df["y90"].notna()]
note("Reports filed before the actual start (anticipated)", f"{df['pre_start'].mean():.1%} ({df['pre_start'].sum():,})")
note("Reports filed on or after the end (no prediction possible)", f"{after_end.sum():,}")
note("Labelled reports for the 90-day target", f"{len(lab):,}; positive {lab['y90'].mean():.1%}")
note("Positive rate, reported on/after start vs before start",
     f"{lab.loc[~lab['pre_start'], 'y90'].mean():.1%} vs {lab.loc[lab['pre_start'], 'y90'].mean():.1%}")
note("Anticipated reports where the shortage starts more than 90 days after the report",
     f"{(df['pre_start'] & (df['actual_start_date'] > horizon)).sum():,}")
lead = (df["anticipated_start_date"] - df["created_date"]).dt.days
note("Anticipated reports with an anticipated start date", f"{df.loc[df['pre_start'], 'anticipated_start_date'].notna().mean():.1%}")
df["days_to_anticipated_start"] = lead.where(df["pre_start"]).clip(lower=0).fillna(0)

# ======================================================================
# 4. CLUSTERED TESTS (draft #10, first-round #8): GEE logistic, clusters = DIN
# ======================================================================
g = lab.dropna(subset=["reason"]).copy()
g["reason"] = pd.Categorical(g["reason"], categories=["Manufacturing", "Shipping", "Demand", "Other",
                                                       "GMP", "ActiveIngredient", "InactiveIngredient"])
g = g.sort_values("din")
gee = smf.gee("y90 ~ C(reason)", groups="din", data=g, family=sm.families.Binomial(),
              cov_struct=sm.cov_struct.Exchangeable()).fit()
naive = smf.logit("y90 ~ C(reason)", data=g).fit(disp=0)
out = pd.DataFrame({"OR": np.exp(gee.params), "low": np.exp(gee.conf_int()[0]),
                    "high": np.exp(gee.conf_int()[1]), "naive_se": naive.bse, "gee_se": gee.bse}).iloc[1:]
out.index = [i.replace("C(reason)[T.", "").replace("]", "") for i in out.index]
out.round(3).to_csv("rev2_gee_reason.csv")
print(out.round(3))
note("GEE working correlation within DIN", f"{gee.cov_struct.dep_params:.2f}")
note("GEE vs naive SE ratio (median)", f"{(out['gee_se'] / out['naive_se']).median():.2f}")
wald = gee.wald_test_terms()
note("GEE Wald test for reason", str(wald.table.iloc[-1].to_dict()))
g2 = g.dropna(subset=["atc_level1"]).copy()
g2["atc_level1"] = g2["atc_level1"].where(g2["atc_level1"].map(g2["atc_level1"].value_counts()) >= 100, "Other")
gee2 = smf.gee("y90 ~ C(atc_level1)", groups="din", data=g2, family=sm.families.Binomial(),
               cov_struct=sm.cov_struct.Exchangeable()).fit()
note("GEE Wald test for ATC level 1", str(gee2.wald_test_terms().table.iloc[-1].to_dict()))

# ======================================================================
# 5. LEAKAGE SENSITIVITY + TRAINING CUTOFF (first-round #5, draft #4 and #6)
# ======================================================================
df["days_to_last_update"] = (df["updated_date"] - df["created_date"]).dt.days
note("Days from report to last update (median, p90)",
     f"{df['days_to_last_update'].median():.0f}, {df['days_to_last_update'].quantile(.9):.0f}")
note("Reports last updated within 7 days of creation", f"{(df['days_to_last_update'] <= 7).mean():.1%}")

# training set: created by the cutoff AND outcome known by the cutoff
known_by_cutoff = (df["created_date"] + pd.Timedelta(days=90) <= CUTOFF)
end_at_cut = df["end_or_censor"].where(df["end_or_censor"] <= CUTOFF, CUTOFF + pd.Timedelta(days=1))
y_train_view = ((df["actual_start_date"] <= horizon) & (end_at_cut > horizon)).astype(float)
# at the cutoff, a shortage that ended after the cutoff is treated as still open (administrative censoring)
df["y90_train"] = np.where(known_by_cutoff & ~after_end, y_train_view, np.nan)
diff = (df["y90_train"].notna() & df["y90"].notna() & (df["y90_train"] != df["y90"])).sum()
note("Training labels that differ from full-data labels", f"{diff}")

df["has_comment"] = df["en_comments"].notna().astype(int)
df["tier3"] = df["tier_3"].astype(str).str.lower().eq("true").astype(int)
df["oral"] = df["drug_route"].astype(str).str.upper().str.contains("ORAL").astype(int)
df["log_alt"] = np.log1p(df["alt_marketed_at_report"])
df["alt_missing"] = df["alt_marketed_at_report"].isna().astype(int)
df["plans"] = df["public_plans_covering"]
df["plans_missing"] = df["plans"].isna().astype(int)
df["log_prior_din"] = np.log1p(df["prior_reports_din"].fillna(0))
df["log_prior_co"] = np.log1p(df["prior_reports_company"])
df["atc1"] = df["atc_level1"].fillna("missing")
safe_num = ["log_alt", "alt_missing", "plans", "plans_missing", "log_prior_din", "log_prior_co",
            "oral", "pre_start", "days_to_anticipated_start"]
safe_cat = ["atc1"]
edit_cat = ["reason"]
edit_num = ["has_comment", "tier3"]
train = df[df["y90_train"].notna()].copy()
test = df[(df["created_date"] > CUTOFF) & df["y90"].notna()].copy()
for d_ in (train, test):
    d_["pre_start"] = d_["pre_start"].astype(int)
    for c in ["log_alt", "plans"]:
        d_[c] = d_[c].fillna(train[c].median())
    d_["reason"] = d_["reason"].fillna("missing")
note("Train / test sizes", f"{len(train):,} (positive {train['y90_train'].mean():.1%}) / "
     f"{len(test):,} (positive {test['y90'].mean():.1%})")


def fit_eval(num, cat):
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30), cat)])
    m = make_pipeline(pre, LogisticRegression(max_iter=2000, class_weight="balanced"))
    m.fit(train[num + cat], train["y90_train"])
    return m.predict_proba(test[num + cat])[:, 1]


p_safe = fit_eval(safe_num, safe_cat)
p_full = fit_eval(safe_num + edit_num, safe_cat + edit_cat)
p_reason = fit_eval([], ["reason"])
yt = test["y90"].values
res = {}
for name, pr in [("reason only (baseline)", p_reason), ("report-date safe features", p_safe),
                 ("safe + editable fields", p_full)]:
    res[name] = (roc_auc_score(yt, pr), average_precision_score(yt, pr))
    note(f"Test ROC AUC / PR AUC, {name}", f"{res[name][0]:.3f} / {res[name][1]:.3f}")

# paired cluster bootstrap by DIN for the difference in PR AUC (draft feedback #9)
rng = np.random.default_rng(0)
dins = test["din"].values
ud = np.unique(dins)
idx_by = pd.Series(np.arange(len(test))).groupby(dins).apply(list).to_dict()
diffs_edit, diffs_base = [], []
for _ in range(500):
    pick = rng.choice(ud, size=len(ud), replace=True)
    ii = np.concatenate([idx_by[d] for d in pick])
    if yt[ii].min() == yt[ii].max():
        continue
    diffs_edit.append(average_precision_score(yt[ii], p_full[ii]) - average_precision_score(yt[ii], p_safe[ii]))
    diffs_base.append(average_precision_score(yt[ii], p_safe[ii]) - average_precision_score(yt[ii], p_reason[ii]))
for lab_, dd in [("PR AUC gain from editable fields (paired DIN bootstrap)", diffs_edit),
                 ("PR AUC gain of safe model over reason-only baseline (paired DIN bootstrap)", diffs_base)]:
    note(lab_, f"{np.mean(dd):+.3f} (95% CI {np.percentile(dd, 2.5):+.3f} to {np.percentile(dd, 97.5):+.3f})")

with open("rev2_numbers.txt", "w") as f:
    f.write("\n".join(lines))
