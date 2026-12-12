# ======================================================================
# Join shortage reports to the Drug Product Database (DPD) by DIN.
# Uses all four DPD extract sets: marketed (no suffix), cancelled (_ia),
# approved but not yet marketed (_ap), and dormant (_dr).
# Output: shortages_with_dpd.csv (all shortage rows, DPD columns added)
# ======================================================================
import pandas as pd

DPD_DIR = "dpd/"
SETS = {"": "marketed", "_ia": "inactive", "_ap": "approved", "_dr": "dormant"}
PRIORITY = {"marketed": 0, "dormant": 1, "approved": 2, "inactive": 3}


def rd(name, cols):
    parts = []
    for suf, lab in SETS.items():
        d = pd.read_csv(f"{DPD_DIR}{name}{suf}.txt", header=None, dtype=str, encoding="utf-8",
                        on_bad_lines="skip")
        d = d.iloc[:, :len(cols)]
        d.columns = cols
        d["src"] = lab
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


drug = rd("drug", ["drug_code", "cat", "class", "din", "brand", "desc", "ped", "acc", "n_ai", "upd", "ai_group"])
stat = rd("status", ["drug_code", "current", "status", "hist_date"])
ther = rd("ther", ["drug_code", "atc", "atc_desc"])
print("rows drug", len(drug), drug["src"].value_counts().to_dict())

cur = stat[stat["current"] == "Y"][["drug_code", "status"]].drop_duplicates("drug_code") \
    .rename(columns={"status": "dpd_status"})
drug = drug.merge(cur, on="drug_code", how="left")
sh = pd.read_csv("shortages_all.csv", dtype=str, low_memory=False)
sh["din"] = sh["din"].str.strip().str.zfill(8)
drug["din"] = drug["din"].str.strip().str.zfill(8)
drug["prio"] = drug["src"].map(PRIORITY)
dd = drug.sort_values("prio").drop_duplicates("din")
m = sh.merge(dd[["din", "drug_code", "ai_group", "dpd_status", "class", "src"]], on="din", how="left")
print("shortage rows", len(m), "matched", m["drug_code"].notna().sum(),
      round(m["drug_code"].notna().mean() * 100, 2), "%")
print("matched src", m["src"].value_counts().to_dict())

# alternatives today (kept only for comparison with the point-in-time count)
mk = drug[drug["dpd_status"] == "MARKETED"]
g10 = mk.groupby("ai_group")["din"].nunique()
g7 = mk.assign(g7=mk["ai_group"].str[:7]).groupby("g7")["din"].nunique()
m["alt_same_strength"] = m["ai_group"].map(g10).fillna(0) - (m["dpd_status"] == "MARKETED").astype(int)
m["alt_same_ingredient"] = m["ai_group"].str[:7].map(g7).fillna(0) - (m["dpd_status"] == "MARKETED").astype(int)

at5 = ther.drop_duplicates("drug_code")[["drug_code", "atc", "atc_desc"]] \
    .rename(columns={"atc": "dpd_atc_level5", "atc_desc": "dpd_atc_level5_desc"})
out = m.merge(at5, on="drug_code", how="left")
out["dpd_matched"] = out["drug_code"].notna()
for c in ["alt_same_strength", "alt_same_ingredient"]:
    out[c] = out[c].clip(lower=0).where(out["dpd_matched"])
out = out.rename(columns={"drug_code": "dpd_drug_code", "ai_group": "dpd_ai_group", "class": "dpd_class",
                          "src": "dpd_file", "alt_same_strength": "dpd_alt_same_ingredient_strength",
                          "alt_same_ingredient": "dpd_alt_same_ingredient"})
out.to_csv("shortages_with_dpd.csv", index=False)
print(out.shape, int(out["dpd_matched"].sum()))
