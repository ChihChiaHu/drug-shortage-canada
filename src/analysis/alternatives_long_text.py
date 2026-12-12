# ======================================================================
# Revision 3
#   1. First-round #7: alternatives and duration in a multivariable Cox model
#      (delayed entry, SE clustered by DIN), and "marketed" vs "available"
#      alternatives (alternatives that were themselves in shortage on the report date)
#   2. First-round #3: the 615 shortages over five years (DPD status, last update,
#      classification, sensitivity of the results, sample for manual checking)
#   3. First-round #10: TF-IDF, n-grams, near-duplicate comments, leakage check
#   4. First-round #11: sample and sheet for the manual annotation of "Other" comments
# ======================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.sparse.csgraph import connected_components
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score
from sklearn.feature_selection import chi2 as chi2_sel
import scipy.sparse as sp

DPD_DIR = "dpd"
SNAPSHOT = pd.Timestamp("2026-11-01")
lines = []


def note(label, value):
    print(f"{label}: {value}")
    lines.append(f"{label}: {value}")


BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8f8e89"
INK2 = "#52514e"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.edgecolor": "#c9c8c2",
    "axes.labelcolor": INK2, "axes.titlelocation": "left", "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": "#ecebe7",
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


def to_date(s):
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_convert(None).dt.normalize()


df = pd.read_csv("shortages_clean.csv", low_memory=False, dtype={"din": str},
                 parse_dates=["created_date", "actual_start_date", "actual_end_date"])
raw = pd.read_csv("shortages_all.csv", low_memory=False, usecols=["id", "updated_date"])
raw["updated_date"] = to_date(raw["updated_date"])
df = df.merge(raw, on="id", how="left")
df["reason"] = df["reason_en"].map(SHORT)
df["end_or_censor"] = df["actual_end_date"].where(df["event"] == 1, SNAPSHOT)
df["din8"] = df["din"].str.zfill(8)

read = lambda f: pd.read_csv(os.path.join(DPD_DIR, f), header=None, dtype=str)
# all four DPD sets: marketed, cancelled (_ia), approved (_ap), dormant (_dr)
read_all = lambda name: pd.concat([read(f"{name}{suf}.txt") for suf in ["", "_ia", "_ap", "_dr"]])
drug = read_all("drug")[[0, 3, 10]]
drug.columns = ["drug_code", "din8", "ai_group"]
drug["din8"] = drug["din8"].str.zfill(8)
drug = drug.drop_duplicates("din8")
st = read_all("status")[[0, 2, 3]]
st.columns = ["drug_code", "status", "hist_date"]
st["hist_date"] = pd.to_datetime(st["hist_date"], format="%d-%b-%Y", errors="coerce")
st["rank"] = st["status"].map({"APPROVED": 0, "MARKETED": 1, "DORMANT": 2}).fillna(3)
latest = st.dropna(subset=["hist_date"]).sort_values(["drug_code", "hist_date", "rank"]) \
    .groupby("drug_code").tail(1).set_index("drug_code")
drug["dpd_status_now"] = drug["drug_code"].map(latest["status"])
drug["dpd_status_date"] = drug["drug_code"].map(latest["hist_date"])
df = df.merge(drug[["din8", "ai_group", "dpd_status_now", "dpd_status_date"]], on="din8", how="left")

# ======================================================================
# 1. ALTERNATIVES (first-round #7)
# ======================================================================
# "available" alternatives = marketed alternatives that were NOT in an ongoing
# shortage themselves on the report date
iv = df[["din8", "actual_start_date", "end_or_censor"]]
iv_by_din = {k: list(zip(g["actual_start_date"], g["end_or_censor"])) for k, g in iv.groupby("din8")}
grp_members = drug.dropna(subset=["ai_group"]).groupby("ai_group")["din8"].apply(list).to_dict()


def alts_in_shortage(din, grp, day):
    if pd.isna(grp):
        return np.nan
    n = 0
    for m in grp_members.get(grp, []):
        if m == din:
            continue
        if any(a <= day < b for a, b in iv_by_din.get(m, [])):
            n += 1
    return n


df["alts_in_shortage"] = [alts_in_shortage(d, g, t) for d, g, t in
                          zip(df["din8"], df["ai_group"], df["created_date"])]
df["alts_available"] = (df["alt_marketed_at_report"] - df["alts_in_shortage"]).clip(lower=0)
m = df["alt_marketed_at_report"].notna() & df["alts_in_shortage"].notna()
note("Reports where at least one marketed alternative was itself in shortage",
     f"{(df.loc[m, 'alts_in_shortage'] > 0).mean():.1%}")
note("Among reports with 3+ marketed alternatives, share with 1+ alternative also short",
     f"{(df.loc[m & (df['alt_marketed_at_report'] >= 3), 'alts_in_shortage'] > 0).mean():.1%}")
note("Median share of marketed alternatives that were also short (reports with 1+ alternative)",
     f"{(df.loc[m & (df['alt_marketed_at_report'] > 0), 'alts_in_shortage'] / df.loc[m & (df['alt_marketed_at_report'] > 0), 'alt_marketed_at_report']).median():.1%}")

s = df[df["created_date"] < df["end_or_censor"]].copy()  # reports filed after the end cannot enter
s["entry"] = (s["created_date"] - s["actual_start_date"]).dt.days.clip(lower=0)
s = s[s["entry"] < s["duration_days"]]
s["alt_cat"] = pd.cut(s["alt_marketed_at_report"], [-1, 0, 2, 100], labels=["0", "1-2", "3+"])
s["avail_cat"] = pd.cut(s["alts_available"], [-1, 0, 2, 100], labels=["0", "1-2", "3+"])
top_atc = s["atc_level1"].value_counts().head(8).index
s["atc"] = s["atc_level1"].where(s["atc_level1"].isin(top_atc), "Other")
top_co = s["company_name"].value_counts().head(10).index
s["company"] = s["company_name"].where(s["company_name"].isin(top_co), "Other company")
s["cover"] = s["coverage_group"].fillna("not linked")
s["log_prior_din"] = np.log1p(s["prior_reports_din"].fillna(0))
s["oral"] = s["drug_route"].astype(str).str.upper().str.contains("ORAL").astype(int)
s["reason"] = s["reason"].fillna("missing")


def cox(cols, ref, data):
    d = data[cols + ["duration_days", "event", "entry", "din8"]].dropna()
    X = pd.get_dummies(d[cols], drop_first=False, dtype=float)
    X = X.drop(columns=[c for c in ref if c in X.columns])
    X[["duration_days", "event", "entry"]] = d[["duration_days", "event", "entry"]]
    X["din8"] = d["din8"]
    m = CoxPHFitter(penalizer=0.001).fit(X, "duration_days", "event", entry_col="entry",
                                         cluster_col="din8", robust=True)
    return m, len(d)


ref = ["alt_cat_0", "reason_Manufacturing", "atc_N", "company_Other company", "cover_6-11 provinces"]
uni, n_u = cox(["alt_cat"], ref, s)
full, n_f = cox(["alt_cat", "reason", "atc", "company", "cover", "log_prior_din", "oral"], ref, s)
s2 = s.copy()
s2["alt_cat"] = s2["avail_cat"]
avail, n_a = cox(["alt_cat", "reason", "atc", "company", "cover", "log_prior_din", "oral"], ref, s2)
rows = []
for name, mdl in [("Unadjusted (marketed)", uni), ("Adjusted (marketed)", full),
                  ("Adjusted (available: marketed and not short)", avail)]:
    for k in ["alt_cat_1-2", "alt_cat_3+"]:
        r = mdl.summary.loc[k]
        rows.append((name, k.replace("alt_cat_", ""), r["exp(coef)"], r["exp(coef) lower 95%"],
                     r["exp(coef) upper 95%"]))
        note(f"HR alternatives {k[8:]} vs 0, {name}",
             f"{r['exp(coef)']:.2f} (95% CI {r['exp(coef) lower 95%']:.2f} to {r['exp(coef) upper 95%']:.2f})")
pd.DataFrame(rows, columns=["model", "alternatives", "HR", "low", "high"]).to_csv("rev3_alternatives_hr.csv", index=False)
full.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(3) \
    .to_csv("rev3_cox_adjusted_full.csv")
note("Adjusted Cox model: n, concordance", f"{n_f:,}, {full.concordance_index_:.3f}")
# ======================================================================
# 2. THE 615 SHORTAGES OVER FIVE YEARS (first-round #3)
# ======================================================================
L = df[df["flag_over_5y"] == True].copy()
L["days_since_update"] = (SNAPSHOT - L["updated_date"]).dt.days
L["pre_mandatory"] = L["actual_start_date"] < pd.Timestamp("2017-03-14")
L["dpd_cancelled"] = L["dpd_status_now"].fillna("").str.startswith("CANCELLED")
L["dpd_dormant"] = L["dpd_status_now"].eq("DORMANT")


def classify(r):
    if r["event"] == 1:
        return "Resolved after 5+ years"
    if r["dpd_cancelled"]:
        return "Active, product cancelled in the DPD (likely outdated)"
    if r["dpd_dormant"] and r["days_since_update"] > 365:
        return "Active, product dormant and not updated in over a year (likely outdated)"
    if r["days_since_update"] > 365:
        return "Active, not updated in over a year (possibly stale)"
    return "Active and updated in the last year (likely genuine)"


L["category"] = L.apply(classify, axis=1)
cat = L["category"].value_counts()
for k, v in cat.items():
    note(f"615 over five years: {k}", f"{v} ({v / len(L):.1%})")
note("615 over five years: started before mandatory reporting (Mar 14, 2017)", f"{L['pre_mandatory'].sum()}")
note("615 over five years: DPD status now", ", ".join(f"{k} {v}" for k, v in L["dpd_status_now"].fillna("not in DPD").value_counts().items()))
note("Active ones: days since last update (median)", f"{L.loc[L['event'] == 0, 'days_since_update'].median():.0f}")

# sensitivity: KM median and the adjusted HR for alternatives with and without questionable records
quest_ids = set(L.loc[L["category"].str.contains("outdated|stale"), "id"])
note("Questionable records (outdated or stale)", f"{len(quest_ids)}")
for lab_, data in [("all records", s), ("questionable removed", s[~s["id"].isin(quest_ids)])]:
    k = KaplanMeierFitter().fit(data["duration_days"], data["event"], entry=data["entry"])
    note(f"KM median with delayed entry, {lab_}", f"{k.median_survival_time_:.0f} days; "
         f"share still unresolved at 2 years {float(k.predict(730)):.1%}")
    mdl, _ = cox(["alt_cat", "reason", "atc", "company", "cover", "log_prior_din", "oral"], ref, data)
    r = mdl.summary.loc["alt_cat_3+"]
    r2 = mdl.summary.loc["reason_ActiveIngredient"]
    note(f"Adjusted HR 3+ alternatives / active ingredient, {lab_}",
         f"{r['exp(coef)']:.2f} / {r2['exp(coef)']:.2f}")
# alternative handling: censor questionable active records at their last update
s3 = s.copy()
qa = s3["id"].isin(quest_ids)
upd = df.set_index("id")["updated_date"]
s3.loc[qa, "duration_days"] = (s3.loc[qa, "id"].map(upd) - s3.loc[qa, "actual_start_date"]).dt.days
s3 = s3[s3["duration_days"] > s3["entry"]]
k = KaplanMeierFitter().fit(s3["duration_days"], s3["event"], entry=s3["entry"])
note("KM median, questionable records censored at last update", f"{k.median_survival_time_:.0f} days; "
     f"share unresolved at 2 years {float(k.predict(730)):.1%}")

# stratified sample of 30 for manual checking on the website
samp = L.groupby("category", group_keys=False).apply(
    lambda g: g.sample(min(len(g), max(3, round(30 * len(g) / len(L)))), random_state=1))
if not os.path.exists("rev3_long_shortage_review.csv"):  # keep the reviewed sample fixed
    samp[["id", "din8", "company_name", "status", "actual_start_date", "actual_end_date", "updated_date",
        "dpd_status_now", "category"]].assign(
        website_status="", still_marketed="", reviewer_category="", notes="") \
        .to_csv("rev3_long_shortage_sample.csv", index=False)
note("Manual check sample", f"{len(samp)} records, stratified by category")

# ======================================================================
# 3. TEXT: n-grams, near duplicates, leakage (first-round #10)
# ======================================================================
c = df[df["en_comments"].notna()].copy()
c["text"] = c["en_comments"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
c["text_norm"] = c["text"].str.replace(r"\d+", "#", regex=True).str.replace(r"[^\w#\s]", "", regex=True)
note("Comments", f"{len(c):,}; exact unique {c['text'].nunique():,}; unique after masking numbers "
     f"{c['text_norm'].nunique():,}")
words = c["text"].str.split().str.len()
note("Comments with 3 words or fewer", f"{(words <= 3).mean():.1%}")

# near duplicates: character 3-5 gram TF-IDF, cosine similarity >= 0.9 to another comment
u = c["text_norm"].drop_duplicates().reset_index(drop=True)
vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
Xc = vec_c.fit_transform(u)
nn = NearestNeighbors(n_neighbors=6, metric="cosine").fit(Xc)
dist, ind = nn.kneighbors(Xc)
rows_, cols_ = [], []
for i in range(len(u)):
    for d_, j in zip(dist[i, 1:], ind[i, 1:]):
        if 1 - d_ >= 0.9:
            rows_.append(i)
            cols_.append(j)
A = sp.coo_matrix((np.ones(len(rows_)), (rows_, cols_)), shape=(len(u), len(u)))
ncomp, labels = connected_components(A, directed=False)
gid = pd.Series(labels, index=u)
c["near_group"] = c["text_norm"].map(gid)
grp_size = c["near_group"].map(c["near_group"].value_counts())
note("Distinct near-duplicate groups (cosine >= 0.9 on character n-grams)", f"{ncomp:,}")
note("Comments that share a near-duplicate group with another report", f"{(grp_size > 1).mean():.1%} "
     f"(exact duplicates only: {(c['text'].map(c['text'].value_counts()) > 1).mean():.1%})")
note("Near-duplicate groups spanning more than one company",
     f"{(c.groupby('near_group')['company_name'].nunique() > 1).mean():.1%}")

# classifier on known-reason comments: random folds vs grouped folds (leakage check)
k_ = c[c["reason"].notna() & (c["reason"] != "Other")].reset_index(drop=True)
y = k_["reason"].values
vec_w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def cv_f1(splitter, groups=None):
    f1s = []
    for tr, te in splitter.split(k_["text"], y, groups):
        Xtr = vec_w.fit_transform(k_["text"].iloc[tr])
        Xte = vec_w.transform(k_["text"].iloc[te])
        clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr, y[tr])
        f1s.append(f1_score(y[te], clf.predict(Xte), average="macro"))
    return np.mean(f1s), np.std(f1s)


f_rand = cv_f1(StratifiedKFold(5, shuffle=True, random_state=0))
f_grp = cv_f1(StratifiedGroupKFold(5, shuffle=True, random_state=0), k_["near_group"])
f_grp_co = cv_f1(StratifiedGroupKFold(5, shuffle=True, random_state=0), k_["company_name"])
note("Known-reason comments used", f"{len(k_):,}")
note("Macro F1, random 5-fold (leaky)", f"{f_rand[0]:.3f} (sd {f_rand[1]:.3f})")
note("Macro F1, near-duplicate groups kept together", f"{f_grp[0]:.3f} (sd {f_grp[1]:.3f})")
note("Macro F1, companies kept together", f"{f_grp_co[0]:.3f} (sd {f_grp_co[1]:.3f})")
note("Majority-class baseline macro F1",
     f"{f1_score(y, np.full(len(y), pd.Series(y).mode()[0]), average='macro'):.3f}")

# most distinctive n-grams per reason (chi-square)
Xw = vec_w.fit_transform(k_["text"])
terms = np.array(vec_w.get_feature_names_out())
top_rows = []
for r in pd.unique(y):
    sc, _ = chi2_sel(Xw, (y == r).astype(int))
    for t in terms[np.argsort(sc)[::-1][:8]]:
        top_rows.append((r, t))
pd.DataFrame(top_rows, columns=["reason", "top_ngram"]).to_csv("rev3_top_ngrams.csv", index=False)

# ======================================================================
# 4. ANNOTATION SAMPLE FOR "OTHER" (first-round #11)
# ======================================================================
o = c[c["reason"] == "Other"].drop_duplicates("near_group")
note("'Other' comments after removing near duplicates", f"{len(o):,}")
ann = o.sample(min(200, len(o)), random_state=7)[["id", "company_name", "en_comments"]]
ann = ann.assign(annotator_1="", annotator_2="", notes="")
ann.to_csv("rev3_other_annotation_sample.csv", index=False)

with open("rev3_numbers.txt", "w") as f:
    f.write("\n".join(lines))
