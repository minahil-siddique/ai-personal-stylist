# AI Personal Stylist - Step 4: Evaluating the recommendations (and building the app's catalogue)
#
# The question a stylist must answer: if I show 10 suggestions, is the item that really
# completes this look among them? So the main metric is Hit Rate@K, not accuracy.
#
# Run:  python 04_evaluate.py      (a few minutes)

# Importing the libraries
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from stylist.config import DATA_DIR, FEATURE_DIR, MODEL_DIR, REPORT_DIR, SEED
from stylist.model import load_scorer
from stylist.recommend import Recommender

N_NEGATIVES = 99     # each test: the true item hidden among 99 wrong ones -> rank it among 100
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)
sns.set_theme(style="whitegrid")

# Importing the dataset and the trained model
pairs = pd.read_csv(DATA_DIR / "pairs_split.csv")
scenes = np.load(FEATURE_DIR / "scenes.npz")
prod = np.load(FEATURE_DIR / "products.npz")
product_index = {pid: i for i, pid in enumerate(prod["ids"])}
pairs["product_idx"] = pairs["product"].map(product_index)
raw_scene_g, scene_r = scenes["global_"].astype("float32"), scenes["regions"]
raw_product_g = prod["features"].astype("float32")

scorer = load_scorer()
rec = Recommender(scorer)
P, Q = rec.embed_products(raw_product_g)   # every product's style vectors, computed once

train, test = pairs[pairs["split"] == "train"], pairs[pairs["split"] == "test"]
popularity = np.bincount(train["product_idx"], minlength=len(P)).astype(float)
catalog = {c: np.array(sorted(set(g["product_idx"]))) for c, g in pairs.groupby("category")}

# Checking the fast scorer gives the same numbers as the Keras model
row = test.iloc[0]
cand = catalog[row["category"]][:50]
s, R = rec.embed_scene(raw_scene_g[row.name], scene_r[row.name])
fast = rec.score(s, R, P[cand], Q[cand])[0]
sc = rec.sc
keras = scorer.predict([np.repeat(((raw_scene_g[[row.name]] - sc["g_mean"]) / sc["g_std"]), len(cand), 0),
                        np.repeat(scene_r[[row.name]].astype("float32") / float(sc["r_std"]), len(cand), 0),
                        (raw_product_g[cand] - sc["p_mean"]) / sc["p_std"]], verbose=0)[0].ravel()
assert np.allclose(fast, keras, atol=1e-3), "fast scorer and Keras model disagree"
print("Fast scorer matches the Keras model")


# Building the test cases
# "same category" is the hard, honest test (pick the right shoe among other shoes).
# "any category" mixes in other product types: easier, closer to the paper's main setting.
def candidates(true_idx, category, mode):
    pool = catalog[category] if mode == "same category" else np.arange(len(P))
    pool = pool[pool != true_idx]
    return np.concatenate([[true_idx], rng.choice(pool, N_NEGATIVES, replace=False)])


def cosine(a, b):
    return (b @ a) / (np.linalg.norm(b, axis=1) * np.linalg.norm(a) + 1e-9)


# Ranking metrics. The true item is candidate 0; ties count half.
def rank_metrics(scores):
    better, ties = int((scores[1:] > scores[0]).sum()), int((scores[1:] == scores[0]).sum())
    rank = 1 + better + 0.5 * ties
    return {"HR@1": rank <= 1, "HR@5": rank <= 5, "HR@10": rank <= 10,
            "NDCG@10": (1 / np.log2(rank + 1)) if rank <= 10 else 0.0,
            "AUC": 1 - (better + 0.5 * ties) / N_NEGATIVES}


results, scene_cache = [], {}
for mode in ["same category", "any category"]:
    for row in test.itertuples():
        if row.Index not in scene_cache:
            scene_cache[row.Index] = rec.embed_scene(raw_scene_g[row.Index], scene_r[row.Index])
        s, R = scene_cache[row.Index]
        cand = candidates(row.product_idx, row.category, mode)
        full, glob, _ = rec.score(s, R, P[cand], Q[cand])
        methods = {
            "Random": rng.random(len(cand)),
            "Most popular": popularity[cand] + rng.random(len(cand)) * 1e-6,
            "Visual similarity (ResNet)": cosine(raw_scene_g[row.Index], raw_product_g[cand]),
            "Model: global only": glob,
            "Model: global + local (full)": full,
        }
        for name, scores in methods.items():
            results.append({"mode": mode, "method": name, "category": row.category, **rank_metrics(scores)})
    print(f"  done: {mode}")

res = pd.DataFrame(results)
summary = res.groupby(["mode", "method"], sort=False)[["HR@1", "HR@5", "HR@10", "NDCG@10", "AUC"]].mean().round(3)
print(summary)

# Coverage: across test outfits, how much of the catalogue ever appears in a top-10 list?
# A stylist that always suggests the same bestsellers is useless, even if it "hits" often.
coverage = {}
for name in ["Most popular", "Model: global + local (full)"]:
    shown, possible = set(), set()
    for row in test.itertuples():
        cand = catalog[row.category]
        possible |= set(cand.tolist())
        if name == "Most popular":
            top = cand[np.argsort(-popularity[cand], kind="stable")[:10]]
        else:
            s, R = scene_cache[row.Index]
            top = cand[np.argsort(-rec.score(s, R, P[cand], Q[cand])[0])[:10]]
        shown |= set(top.tolist())
    coverage[name] = len(shown) / len(possible)
print("Catalogue coverage of top-10 lists:", {k: f"{v:.1%}" for k, v in coverage.items()})

# Visualising the results
same = summary.loc["same category"].reset_index()
fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(same, y="method", x="HR@10", ax=ax, color="#E58FA8")
for i, v in enumerate(same["HR@10"]):
    ax.text(v + 0.005, i, f"{v:.1%}", va="center")
ax.set(title="Is the right item in the top 10 of 100? (same-category test)", xlabel="Hit Rate@10", ylabel="")
fig.tight_layout(); fig.savefig(FIG_DIR / "01_hit_rate_by_method.png", dpi=130); plt.close(fig)

per_cat = res[(res["mode"] == "same category") & (res["method"] == "Model: global + local (full)")]
per_cat = per_cat.groupby("category")["HR@10"].agg(["mean", "size"]).sort_values("mean")
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh(per_cat.index, per_cat["mean"], color="#C9A0DC")
for i, (v, n) in enumerate(zip(per_cat["mean"], per_cat["size"])):
    ax.text(v + 0.005, i, f"{v:.0%} (n={n})", va="center", fontsize=8)
ax.set(title="Hit Rate@10 by category (full model)", xlabel="Hit Rate@10")
fig.tight_layout(); fig.savefig(FIG_DIR / "02_hit_rate_by_category.png", dpi=130); plt.close(fig)

hist = pd.DataFrame(json.loads((REPORT_DIR / "training_history.json").read_text()))
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(hist["epoch"], hist["loss"], label="train loss", color="#C9A0DC")
ax.set(title="Training the chosen model", xlabel="Epoch", ylabel="Ranking loss")
ax2 = ax.twinx()
ax2.plot(hist["epoch"], hist["val_hr10"], label="validation HR@10", color="#D6457A")
ax2.set_ylabel("Validation HR@10")
fig.legend(loc="upper center", ncol=2, frameon=False); fig.tight_layout(); fig.savefig(FIG_DIR / "03_training_curve.png", dpi=130); plt.close(fig)

# Saving the numbers for the README
report = {
    "test_pairs": len(test), "test_scenes": int(test["scene"].nunique()), "negatives_per_test": N_NEGATIVES,
    "summary": {f"{m} | {meth}": r.to_dict() for (m, meth), r in summary.iterrows()},
    "hr10_by_category": per_cat["mean"].round(3).to_dict(),
    "coverage_top10": coverage,
}
(REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
(REPORT_DIR / "results.md").write_text(summary.to_markdown())

# Building the app's catalogue: product ids, categories and pre-computed style vectors.
# No images are stored: the app shows each product from its Pinterest link.
product_category = pairs.drop_duplicates("product").set_index("product")["category"]
np.savez_compressed(MODEL_DIR / "catalog.npz", ids=prod["ids"], categories=product_category.loc[prod["ids"]].values,
                    P=P.astype("float16"), Q=Q.astype("float16"), popularity=popularity)
print("Saved reports and models/catalog.npz")
