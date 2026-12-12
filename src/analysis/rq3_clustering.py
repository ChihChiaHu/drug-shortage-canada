# ======================================================================
# RQ3: Which companies and drug classes form high-risk groups based on how
#      often, how long, and why their shortages happen?   [Owner: Justin]
#
# Inputs : model_data.csv (step 4) and the dpd folder (all four extract sets,
#          including comp files) for marketed product-years
# Output : rq3_results.txt, rq3_company_clusters.csv, rq3_atc4_clusters.csv,
#          rq3_choose_k.png, rq3_profiles_company.png, rq3_profiles_atc4.png
#
# Design (answers Vivian's draft feedback #7 and #11)
#   - Units: companies with at least 50 marketed product-years, and ATC level-4
#     drug classes with at least 50 product-years (2017 to the snapshot).
#   - Exposure: shortages per 100 marketed product-years from the DPD status
#     history, so products marketed longer do not look riskier just because of time.
#   - Profile of each unit (standardized before clustering):
#       log rate per 100 product-years, median duration of resolved shortages (log),
#       share in shortage on day 90 after the report, share of repeat shortages
#       (same DIN reported before), and the reason mix (upstream supply, logistics
#       and demand, other).
#   - Methods: k-means and Ward hierarchical clustering for k = 2 to 8. k is chosen
#     with silhouette scores and the elbow plot together; agreement between the two
#     methods is measured with the adjusted Rand index (ARI); stability is checked
#     by refitting k-means on 200 bootstrap samples of units.
#   - A cluster is only kept if it is stable and can be described as a distinct
#     business risk profile.
#
# Setup: pip install scikit-learn pandas numpy matplotlib
# ======================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score

DPD_DIR = "dpd"
SETS = ["", "_ia", "_ap", "_dr"]
W0, W1 = pd.Timestamp("2017-01-01"), pd.Timestamp("2026-11-01")
MIN_PY = 50
K_RANGE = range(2, 9)
MIN_SHARE = 0.05  # every cluster must hold at least 5% of the units (and at least 3)
SEED = 42
lines = []


def note(label, value):
    # print a result and keep it for rq3_results.txt
    print(f"{label}: {value}")
    lines.append(f"{label}: {value}")


BLUE, ORANGE, AQUA, GRAY, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#8f8e89", "#52514e"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.edgecolor": "#c9c8c2",
    "axes.labelcolor": INK2, "axes.titlelocation": "left", "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": "#ecebe7",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})

# ---------- 1. marketed product-years for every human product (DPD status history) ----------
read_all = lambda name: pd.concat([pd.read_csv(os.path.join(DPD_DIR, f"{name}{s}.txt"), header=None, dtype=str)
                                   for s in SETS], ignore_index=True)
drug = read_all("drug")[[0, 2, 3]]
drug.columns = ["drug_code", "drug_class", "din8"]
drug["din8"] = drug["din8"].str.zfill(8)
drug = drug.drop_duplicates("drug_code")
st = read_all("status")[[0, 2, 3]]
st.columns = ["drug_code", "status", "hist_date"]
st["hist_date"] = pd.to_datetime(st["hist_date"], format="%d-%b-%Y", errors="coerce")
st["rank"] = st["status"].map({"APPROVED": 0, "MARKETED": 1, "DORMANT": 2}).fillna(3)
st = st.dropna(subset=["hist_date"]).sort_values(["drug_code", "hist_date", "rank"])
# end of each status spell = start of the next one (or the snapshot)
st["next"] = st.groupby("drug_code")["hist_date"].shift(-1).fillna(W1)
mk = st[st["status"] == "MARKETED"].copy()
mk["days"] = (mk["next"].clip(upper=W1) - mk["hist_date"].clip(lower=W0)).dt.days.clip(lower=0)
py = (mk.groupby("drug_code")["days"].sum() / 365.25).rename("product_years")
ther = read_all("ther")[[0, 1]]
ther.columns = ["drug_code", "atc5"]
comp = read_all("comp")[[0, 3]]
comp.columns = ["drug_code", "company"]
prod = (drug[drug["drug_class"] == "Human"]
        .merge(py, left_on="drug_code", right_index=True)
        .merge(ther.drop_duplicates("drug_code"), on="drug_code", how="left")
        .merge(comp.drop_duplicates("drug_code"), on="drug_code", how="left"))
prod = prod[prod["product_years"] > 0]
prod["atc4"] = prod["atc5"].str[:5]
note("Human products with marketed time / total product-years",
     f"{len(prod):,} / {prod['product_years'].sum():,.0f}")

# ---------- 2. shortage profile of each company and ATC level-4 class ----------
md = pd.read_csv("model_data.csv", dtype={"din8": str}, parse_dates=["created_date"])
# use the same unit definitions as the denominators: DPD company and DPD ATC of the DIN
din_info = prod.drop_duplicates("din8").set_index("din8")[["company", "atc4"]]
md = md.join(din_info, on="din8")
md["upstream"] = md["reason"].isin(["ActiveIngredient", "InactiveIngredient", "GMP"]).astype(int)
md["logistics_demand"] = md["reason"].isin(["Shipping", "Demand"]).astype(int)
md["other_reason"] = md["reason"].isin(["Other", "Missing"]).astype(int)
md["repeat"] = (md["prior_reports_din"] > 0).astype(int)
md["resolved_days"] = md["duration_days"].where(md["event"] == 1)


def profiles(unit):
    g = md.dropna(subset=[unit]).groupby(unit)
    p = pd.DataFrame({
        "shortages": g.size(),
        "median_resolved_days": g["resolved_days"].median(),
        "share_in_shortage_day90": g["y90"].mean(),
        "share_repeat": g["repeat"].mean(),
        "share_upstream": g["upstream"].mean(),
        "share_logistics_demand": g["logistics_demand"].mean(),
        "share_other": g["other_reason"].mean(),
    })
    e = prod.groupby(unit).agg(products=("drug_code", "size"), product_years=("product_years", "sum"))
    p = e.join(p, how="left")
    p["shortages"] = p["shortages"].fillna(0)
    p = p[(p["product_years"] >= MIN_PY) & (p["shortages"] >= 10)]  # stable rates and profiles
    p["rate_per_100py"] = 100 * p["shortages"] / p["product_years"]
    return p.dropna()


FEATS = ["log_rate", "log_median_days", "share_in_shortage_day90", "share_repeat",
         "share_upstream", "share_logistics_demand", "share_other"]


def feature_matrix(p):
    X = pd.DataFrame(index=p.index)
    X["log_rate"] = np.log(p["rate_per_100py"])
    X["log_median_days"] = np.log1p(p["median_resolved_days"])
    for c in FEATS[2:]:
        X[c] = p[c]
    # standardize, then cap extreme values at +-2.5 SD so a single unusual unit
    # cannot form a cluster of its own
    return np.clip(StandardScaler().fit_transform(X), -2.5, 2.5), X


units = {"company": profiles("company"), "atc4": profiles("atc4")}
for k, p in units.items():
    note(f"Units clustered ({k})", f"{len(p)} (at least {MIN_PY} product-years and 10 shortages)")


# ---------- 3. choose k: silhouette, elbow, and agreement between methods ----------
def scan_k(Z):
    rows = []
    for k in K_RANGE:
        km = KMeans(k, n_init=50, random_state=SEED).fit(Z)
        wd = AgglomerativeClustering(k, linkage="ward").fit(Z)
        min_size = np.bincount(km.labels_).min()
        rows.append({"k": k, "inertia": km.inertia_, "smallest_cluster": min_size,
                     "silhouette_kmeans": silhouette_score(Z, km.labels_),
                     "silhouette_ward": silhouette_score(Z, wd.labels_),
                     "ari_kmeans_vs_ward": adjusted_rand_score(km.labels_, wd.labels_)})
    return pd.DataFrame(rows).set_index("k")


def stability(Z, k, B=200):
    """Bootstrap stability: refit k-means on resampled units and compare labels on the
    units that were drawn, using the adjusted Rand index with the full-data solution."""
    rng = np.random.default_rng(SEED)
    base = KMeans(k, n_init=50, random_state=SEED).fit(Z).labels_
    aris = []
    for _ in range(B):
        idx = rng.choice(len(Z), len(Z), replace=True)
        lab = KMeans(k, n_init=10, random_state=int(rng.integers(1e9))).fit(Z[idx]).labels_
        aris.append(adjusted_rand_score(base[idx], lab))
    return np.mean(aris), np.percentile(aris, 2.5), np.percentile(aris, 97.5)


fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
chosen = {}
for ax, (name, p) in zip(axes, units.items()):
    Z, X = feature_matrix(p)
    scan = scan_k(Z)
    print(name, "\n", scan.round(3).to_string())
    # rule: highest k-means silhouette among the k values whose smallest cluster holds
    # at least 5% of the units (and at least 3), so every cluster is a real group
    ok = scan[scan["smallest_cluster"] >= max(3, MIN_SHARE * len(Z))]
    k_best = ok["silhouette_kmeans"].idxmax()
    st_mean, st_lo, st_hi = stability(Z, k_best)
    chosen[name] = k_best
    note(f"{name}: chosen k", f"{k_best} (silhouette k-means {scan.loc[k_best, 'silhouette_kmeans']:.2f}, "
         f"Ward {scan.loc[k_best, 'silhouette_ward']:.2f}, ARI k-means vs Ward "
         f"{scan.loc[k_best, 'ari_kmeans_vs_ward']:.2f}, bootstrap stability ARI {st_mean:.2f} "
         f"[{st_lo:.2f}, {st_hi:.2f}])")
    ax2 = ax.twinx()
    ax.plot(scan.index, scan["silhouette_kmeans"], "o-", color=BLUE, label="Silhouette (k-means)")
    ax.plot(scan.index, scan["silhouette_ward"], "s--", color=AQUA, label="Silhouette (Ward)")
    ax2.plot(scan.index, scan["inertia"], "^:", color=GRAY, label="Inertia (elbow)")
    ax2.grid(False)
    ax.axvline(k_best, color=ORANGE, lw=1)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette")
    ax2.set_ylabel("Inertia")
    ax.set_title(f"Choosing k: {'companies' if name == 'company' else 'ATC level-4 classes'}")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig("rq3_choose_k.png")
plt.show()


# ---------- 4. final clusters and their business profiles ----------
def describe(c):
    """Turn a cluster's average profile (z-scores) into a short business label."""
    freq = "frequent" if c["log_rate"] > 0.5 else ("rare" if c["log_rate"] < -0.5 else "average-frequency")
    dur = "prolonged" if c["log_median_days"] > 0.5 else ("short" if c["log_median_days"] < -0.5 else "typical-length")
    why = max(["share_upstream", "share_logistics_demand", "share_other"], key=lambda f: c[f])
    why = {"share_upstream": "upstream supply", "share_logistics_demand": "logistics/demand",
           "share_other": "unclear (Other)"}[why] if c[why] > 0.5 else "mixed reasons"
    return f"{freq}, {dur}, {why}"


for name, p in units.items():
    Z, X = feature_matrix(p)
    k = chosen[name]
    lab = KMeans(k, n_init=50, random_state=SEED).fit(Z).labels_
    out = p.assign(cluster=lab)
    zmean = pd.DataFrame(Z, index=p.index, columns=FEATS).groupby(lab).mean()
    raw_mean = out.groupby("cluster").agg(
        units=("products", "size"), products=("products", "sum"),
        rate_per_100py=("rate_per_100py", "median"), median_resolved_days=("median_resolved_days", "median"),
        share_in_shortage_day90=("share_in_shortage_day90", "mean"), share_repeat=("share_repeat", "mean"),
        share_upstream=("share_upstream", "mean"), share_logistics_demand=("share_logistics_demand", "mean"),
        share_other=("share_other", "mean"))
    raw_mean["profile"] = [describe(zmean.loc[i]) for i in raw_mean.index]
    out["profile"] = out["cluster"].map(raw_mean["profile"])
    out.sort_values(["cluster", "rate_per_100py"], ascending=[True, False]).round(3) \
        .to_csv(f"rq3_{name}_clusters.csv")
    print(raw_mean.round(2).to_string())
    for i, r in raw_mean.iterrows():
        top = out[out["cluster"] == i].nlargest(3, "product_years").index.tolist()
        note(f"{name} cluster {i}: {r['profile']}",
             f"{int(r['units'])} units, {int(r['products'])} products; rate {r['rate_per_100py']:.1f}/100 py, "
             f"median {r['median_resolved_days']:.0f} days, day-90 share {r['share_in_shortage_day90']:.0%}, "
             f"repeat {r['share_repeat']:.0%}; largest: {', '.join(map(str, top))}")

    # profile chart: one row per cluster, one column per feature (z-scores)
    fig, ax = plt.subplots(figsize=(8, 0.6 * k + 1.6))
    im = ax.imshow(zmean.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(FEATS)))
    ax.set_xticklabels(["Rate per\nproduct-year", "Median\nduration", "In shortage\nday 90", "Repeat\nshare",
                        "Upstream\nreasons", "Logistics/\ndemand", "Other\nreason"], fontsize=8)
    ax.set_yticks(range(k))
    ax.set_yticklabels([f"{i}: {raw_mean.loc[i, 'profile']} (n={int(raw_mean.loc[i, 'units'])})" for i in range(k)],
                       fontsize=8)
    for i in range(k):
        for j in range(len(FEATS)):
            ax.text(j, i, f"{zmean.values[i, j]:+.1f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(zmean.values[i, j]) > 1.2 else "black")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Average z-score", shrink=0.8)
    ax.set_title(f"Cluster profiles: {'companies' if name == 'company' else 'ATC level-4 classes'}")
    fig.savefig(f"rq3_profiles_{name}.png")
    plt.show()

with open("rq3_results.txt", "w") as f:
    f.write("\n".join(lines))
