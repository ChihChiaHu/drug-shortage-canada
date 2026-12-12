# ======================================================================
# RQ4: Can company comments be used to classify shortages reported as "Other"
#      into clearer reason categories?   [Owner: Zijuan]
#
# Inputs (same folder):
#   shortages_clean.csv                 cleaned reports with company comments
#   annotation_annotator_1.xlsx         Zijuan's labels (label column filled in)
#   annotation_annotator_2.xlsx         second annotator's labels
#   rq4_consensus.xlsx (optional)       final labels after discussing disagreements
# Outputs: rq4_results.txt, rq4_other_predictions.csv, rq4_disagreements.xlsx
#
# Design (answers Vivian's draft feedback #5 and #8)
#   - Near-duplicate comments (character 3-5 gram TF-IDF, cosine >= 0.9) are grouped.
#   - Model: TF-IDF (word 1-2 grams) + logistic regression in one Pipeline.
#     Sentence embeddings were tested earlier and did not do better (Table 8).
#   - All cross-validation keeps each company's comments in the same fold, so a
#     company's template cannot appear in both training and test folds.
#   - The regularization strength C is chosen with that grouped cross-validation.
#   - The final model labels every "Other" comment; only confident predictions
#     (probability >= 0.6) are counted as reclassified.
#   - Validation: two group members labelled 100 random "Other" comments on their
#     own; we report Cohen's kappa between them and compare the model with the
#     agreed human labels.
#
# Setup: pip install scikit-learn pandas numpy openpyxl
# ======================================================================
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import f1_score, cohen_kappa_score

SEED = 0
CONFIDENT = 0.6
NAMED = ["Manufacturing", "Demand", "Shipping", "GMP", "ActiveIngredient", "InactiveIngredient"]
SHORT = {
    "Disruption of the manufacture of the drug.": "Manufacturing",
    "Demand increase for the drug.": "Demand",
    "Delay in shipping of the drug.": "Shipping",
    "Other (Please describe in comments)": "Other",
    "Requirements related to complying with good manufacturing practices.": "GMP",
    "Shortage of an active ingredient.": "ActiveIngredient",
    "Shortage of an inactive ingredient or component.": "InactiveIngredient",
}
lines = []


def note(label, value):
    # print a result and keep it for rq4_results.txt
    print(f"{label}: {value}")
    lines.append(f"{label}: {value}")


def clean_text(s):
    """Lowercase and standardize spaces (same cleaning as the EDA).
    Excel stores line breaks as _x000D_, so those are removed first."""
    s = s.str.replace("_x000D_", " ", regex=False)
    return s.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - w, c + w


# ---------- 1. comments ----------
df = pd.read_csv("shortages_clean.csv", low_memory=False)
df["reason"] = df["reason_en"].map(SHORT)
c = df[df["en_comments"].notna()].copy()
c["text"] = clean_text(c["en_comments"])
known = c[c["reason"].isin(NAMED)].reset_index(drop=True)
other = c[c["reason"] == "Other"].reset_index(drop=True)
note("Comments with a named reason / with Other", f"{len(known):,} / {len(other):,}")

# ---------- 2. near-duplicate groups ----------
norm = c["text"].str.replace(r"\d+", "#", regex=True).str.replace(r"[^\w#\s]", "", regex=True)
u = norm.drop_duplicates().reset_index(drop=True)
Xc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit_transform(u)
dist, ind = NearestNeighbors(n_neighbors=6, metric="cosine").fit(Xc).kneighbors(Xc)
r_, c_ = zip(*[(i, j) for i in range(len(u)) for d_, j in zip(dist[i, 1:], ind[i, 1:]) if 1 - d_ >= 0.9])
_, lab = connected_components(sp.coo_matrix((np.ones(len(r_)), (r_, c_)), shape=(len(u), len(u))), directed=False)
group_of = dict(zip(u, lab))
note("Near-duplicate groups", f"{len(set(lab)):,}")

# ---------- 3. choose C with company-grouped cross-validation ----------
# Try other values in C_GRID to see how macro F1 changes.
C_GRID = [0.3, 1, 3, 10, 30, 100]
y = known["reason"].values
cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)


def text_pipeline(C):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced")),
    ])


scores = {}
for C in C_GRID:
    pred = cross_val_predict(text_pipeline(C), known["text"], y, cv=cv, groups=known["company_name"])
    scores[C] = f1_score(y, pred, average="macro")
    note(f"Company-grouped CV macro F1, C = {C}", f"{scores[C]:.3f}")
BEST_C = max(scores, key=scores.get)
note("Chosen C", BEST_C)
pred = cross_val_predict(text_pipeline(BEST_C), known["text"], y, cv=cv, groups=known["company_name"])
per_class = f1_score(y, pred, average=None, labels=NAMED)
note("Per-reason F1 (company-grouped CV)", ", ".join(f"{k} {v:.2f}" for k, v in zip(NAMED, per_class)))
note("Majority-class macro F1", f"{f1_score(y, np.full(len(y), pd.Series(y).mode()[0]), average='macro'):.3f}")

# ---------- 4. reclassify the "Other" comments ----------
final = text_pipeline(BEST_C).fit(known["text"], y)
proba = final.predict_proba(other["text"])
other["predicted_reason"] = final.classes_[proba.argmax(1)]
other["confidence"] = proba.max(1)
other["confident"] = other["confidence"] >= CONFIDENT
other[["id", "company_name", "en_comments", "predicted_reason", "confidence"]] \
    .to_csv("rq4_other_predictions.csv", index=False)
note(f"Other comments with a confident prediction (>= {CONFIDENT})",
     f"{other['confident'].mean():.1%} ({other['confident'].sum():,} of {len(other):,})")
note("Confident predictions by reason", other.loc[other["confident"], "predicted_reason"].value_counts().to_dict())

# ---------- 5. agreement between the two annotators ----------
f1, f2 = "annotation_annotator_1.xlsx", "annotation_annotator_2.xlsx"
if not (os.path.exists(f1) and os.path.exists(f2)):
    print("Annotation files not found yet: sections 5 and 6 will run once both files are here.")
else:
    a1 = pd.read_excel(f1, sheet_name="Annotate")[["item", "report_id", "comment", "label"]]
    a2 = pd.read_excel(f2, sheet_name="Annotate")[["item", "label"]]
    ann = a1.merge(a2, on="item", suffixes=("_1", "_2"), validate="one_to_one")
    missing = ann[["label_1", "label_2"]].isna().sum()
    note("Unlabelled items (annotator 1 / 2)", f"{missing['label_1']} / {missing['label_2']}")
    both = ann.dropna(subset=["label_1", "label_2"])
    kappa = cohen_kappa_score(both["label_1"], both["label_2"])
    agree = (both["label_1"] == both["label_2"]).mean()
    note("Cohen's kappa between annotators", f"{kappa:.2f} (raw agreement {agree:.1%}, n = {len(both)})")
    dis = both[both["label_1"] != both["label_2"]].assign(final_label="")
    dis.to_excel("rq4_disagreements.xlsx", index=False)
    note("Items to discuss (saved to rq4_disagreements.xlsx)", len(dis))

    # ---------- 6. human labels vs. the model ----------
    # final labels: the consensus file if it exists, otherwise only the agreed items
    if os.path.exists("rq4_consensus.xlsx"):
        cons = pd.read_excel("rq4_consensus.xlsx")[["item", "final_label"]]
        ann = ann.merge(cons, on="item", how="left")
        ann["final"] = ann["final_label"].fillna(ann["label_1"].where(ann["label_1"] == ann["label_2"]))
        note("Final labels from", "consensus file plus agreed items")
    else:
        ann["final"] = ann["label_1"].where(ann["label_1"] == ann["label_2"])
        note("Final labels from", "agreed items only (no consensus file yet)")
    fin = ann.dropna(subset=["final"])
    k = fin["final"].isin(NAMED).sum()
    lo, hi = wilson(k, len(fin))
    note("H4a: share of Other comments that fit a named reason",
         f"{k / len(fin):.1%} (95% CI {lo:.1%} to {hi:.1%}, n = {len(fin)})")
    note("Final human labels", fin["final"].value_counts().to_dict())
    pa = final.predict_proba(clean_text(fin["comment"].astype(str)))
    fin = fin.assign(model=final.classes_[pa.argmax(1)], conf=pa.max(1))
    named = fin[fin["final"].isin(NAMED)]
    if len(named):
        note("Model agrees with humans on comments humans assigned to a named reason",
             f"{(named['model'] == named['final']).mean():.1%} (n = {len(named)})")
        conf_named = named[named["conf"] >= CONFIDENT]
        if len(conf_named):
            note("Same, confident predictions only",
                 f"{(conf_named['model'] == conf_named['final']).mean():.1%} (n = {len(conf_named)})")
    nocause = fin[~fin["final"].isin(NAMED)]
    if len(nocause):
        note("Comments humans could not assign but the model labelled confidently",
             f"{(nocause['conf'] >= CONFIDENT).mean():.1%} (n = {len(nocause)})")

with open("rq4_results.txt", "w") as f:
    f.write("\n".join(lines))
