# AI Personal Stylist - Step 5: Testing the matching model and preparing it for the app
#
# Every result is measured on 1,000 test outfits that were used for nothing else. Settings the app needs
# (how to turn a score into "x out of 100", when a lead is clear) are chosen on the validation outfits.
#
# Run:  python 05_evaluate.py      (a few minutes)

# Importing the libraries
import json
from itertools import permutations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import precision_recall_fscore_support

from stylist.config import DATA_DIR, FEATURE_DIR, MODEL_DIR, REPORT_DIR, SEED
from stylist.model import Matcher

RIVALS = 99                 # each right answer is hidden among 99 others of the same category
CLEAR_ACCURACY = 0.80       # how often a "clear" winner must be right on the validation outfits
GRID = np.r_[np.arange(0, 100, 5), 97, 98, 99, 99.5, 99.9, 100]   # finer at the top, where the suggestions are
rng = np.random.default_rng(SEED)

# Importing the dataset and the trained model
pairs = pd.read_csv(DATA_DIR / "pairs.csv")
ids = np.array(sorted(pairs["product"].unique()))
pairs["product_idx"] = pairs["product"].map({pid: i for i, pid in enumerate(ids)})
category = pairs.drop_duplicates("product").set_index("product")["category"].loc[ids].to_numpy()
outfits = np.load(FEATURE_DIR / "outfits.npy").astype("float32")
products = np.load(FEATURE_DIR / "products.npy").astype("float32")
same_kind = {c: np.where(category == c)[0] for c in np.unique(category)}
worn_in_training = np.bincount(pairs.loc[pairs["split"] == "train", "product_idx"], minlength=len(ids))

matcher = Matcher()
goes_with_outfit = matcher.embed("outfit", "right", products)
piece_left, piece_right = matcher.embed("pieces", "left", products), matcher.embed("pieces", "right", products)


def questions(split):
    """(name, style vector, vision features, right answer) for both questions."""
    rows = pairs[pairs["split"] == split]
    yield "outfit", matcher.embed("outfit", "left", outfits[rows.index]), outfits[rows.index], rows["product_idx"].to_numpy()
    both = [(a, b) for _, o in rows.groupby("scene") for a, b in permutations(o["product_idx"].unique(), 2) if category[a] != category[b]]
    left, right = np.array(both).T
    yield "pieces", piece_left[left], products[left], right


# Ranking test
def rank_scores(scores):
    """Scores for 100 candidates, the right answer first. Ties count half."""
    rank = 1 + (scores[:, 1:] > scores[:, :1]).sum(axis=1) + 0.5 * (scores[:, 1:] == scores[:, :1]).sum(axis=1)
    return {"HR@1": (rank <= 1).mean(), "HR@5": (rank <= 5).mean(), "HR@10": (rank <= 10).mean(),
            "NDCG@10": np.where(rank <= 10, 1 / np.log2(rank + 1), 0).mean(), "AUC": 1 - (rank - 1).mean() / RIVALS}, rank


results, by_category = {}, {}
for name, vectors, features, right in questions("test"):
    options = np.array([np.r_[r, rng.choice(same_kind[category[r]][same_kind[category[r]] != r], RIVALS, replace=False)] for r in right])
    right_side = goes_with_outfit if name == "outfit" else piece_right
    methods = {
        "Random": rng.random(options.shape),
        "Most popular": worn_in_training[options].astype(float),
        "Looks alike (vision model only)": np.einsum("nd,nkd->nk", features, products[options]),
        "Matching model": np.einsum("nd,nkd->nk", vectors, right_side[options]),
    }
    results[name] = {"questions": len(right)} | {m: {k: round(float(v), 4) for k, v in rank_scores(s)[0].items()} for m, s in methods.items()}
    if name == "outfit":
        hit = rank_scores(methods["Matching model"])[1] <= 10
        by_category = pd.Series(hit).groupby(category[right]).mean().round(3).to_dict()


# Turning scores into "x out of 100"
# A piece's percentile says how many others of its kind score lower. That is not how likely it is to belong:
# the top pick is still wrong sometimes. So the validation outfits are used to learn, for every percentile,
# how often a piece standing there beats a random one as the piece really worn. 50 means no better than chance.
def percentiles(name, vectors, right):
    right_side = goes_with_outfit if name == "outfit" else piece_right
    out = np.empty(len(right))
    for c, pool in same_kind.items():
        rows = np.where(category[right] == c)[0]
        if len(rows):
            scores = vectors[rows] @ right_side[pool].T
            own = scores[np.arange(len(rows)), np.searchsorted(pool, right[rows])][:, None]
            out[rows] = 100 * ((scores < own).mean(axis=1) + 0.5 * (scores == own).mean(axis=1))
    return out


rules = {"grid": GRID.tolist()}
reached = {split: {n: percentiles(n, v, r) for n, v, _, r in questions(split)} for split in ("val", "test")}
for name in ("outfit", "pieces"):
    worn = reached["val"][name]
    others = np.linspace(0, 100, 100_001)      # random pieces stand anywhere with equal chance; together they count as much as the worn ones
    curve = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
    curve.fit(np.r_[worn, others], np.r_[np.ones(len(worn)), np.zeros(len(others))],
              sample_weight=np.r_[np.ones(len(worn)), np.full(len(others), len(worn) / len(others))])
    rules[name] = [round(float(v), 1) for v in 100 * curve.predict(GRID)]
    # Checking it on the test outfits: when it says 80, is it right about 80% of the time?
    worn, others = reached["test"][name], rng.uniform(0, 100, len(reached["test"][name]))
    said = np.interp(np.r_[worn, others], GRID, rules[name])
    truth = np.r_[np.ones(len(worn)), np.zeros(len(worn))]
    # Asked as a yes/no question (does this piece belong?), with as many wrong pieces as right ones
    precision, recall, f1, _ = precision_recall_fscore_support(truth, said >= 50, average="binary")
    results[name]["belongs"] = {"accuracy": round(float(((said >= 50) == truth).mean()), 3), "precision": round(float(precision), 3),
                                "recall": round(float(recall), 3), "f1": round(float(f1), 3)}
    groups = pd.cut(said, [0, 20, 40, 60, 80, 100], include_lowest=True)
    table = pd.DataFrame({"said": said, "truth": 100 * truth}).groupby(groups, observed=True).agg(["mean", "size"])
    results[name]["calibration"] = [{"says": round(r["said", "mean"], 1), "is": round(r["truth", "mean"], 1), "count": int(r["said", "size"])}
                                    for _, r in table.iterrows()]


# Choosing between two pieces: how often is the higher-scoring one the piece really worn?
def duels(split):
    return np.concatenate([reached[split]["outfit"] - rng.uniform(0, 100, len(reached[split]["outfit"])) for _ in range(20)])


val, test = duels("val"), duels("test")
rules["clear_gap"] = next((g for g in range(96) if (val[np.abs(val) >= g] > 0).mean() >= CLEAR_ACCURACY), 95)
clear = np.abs(test) >= rules["clear_gap"]
rules["accuracy"] = {"clear": round(float((test[clear] > 0).mean()), 3), "close": round(float((test[~clear] > 0).mean()), 3),
                     "outfit": results["outfit"]["Matching model"]["AUC"], "pieces": results["pieces"]["Matching model"]["AUC"]}
(MODEL_DIR / "rules.json").write_text(json.dumps(rules, indent=2))

# Saving the numbers and the two charts for the README
training = json.loads((REPORT_DIR / "training.json").read_text())
(REPORT_DIR / "results.json").write_text(json.dumps(
    {"test_outfits": int(pairs.loc[pairs["split"] == "test", "scene"].nunique())} | results
    | {"hit_rate_by_category": by_category, "two_pieces": rules["accuracy"] | {"share_clear": round(float(clear.mean()), 3)}}, indent=2))

(REPORT_DIR / "figures").mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
methods = [m for m in results["outfit"] if m not in ("questions", "belongs", "calibration")]
fig, ax = plt.subplots(figsize=(7.5, 2.8))
bars = ax.barh(methods, [100 * results["outfit"][m]["HR@10"] for m in methods], color=["#C6C4B8"] * (len(methods) - 1) + ["#6F2B3B"])
ax.bar_label(bars, fmt="%.1f%%", padding=4)
ax.set(title="Right piece in the top 10 of 100 (1,000 unseen outfits)", xticks=[])
ax.spines["bottom"].set_visible(False)
fig.tight_layout()
fig.savefig(REPORT_DIR / "figures" / "hit_rate.png", dpi=150)

fig, ax = plt.subplots(figsize=(7.5, 3.4))
history = training["outfit"]["history"]
epochs = [h["epoch"] for h in history]
ax.plot(epochs, [100 * h["train_hr10"] for h in history], color="#C08B47", label="training outfits")
ax.plot(epochs, [100 * h["val_hr10"] for h in history], color="#6F2B3B", label="unseen validation outfits")
ax.set(title="Training and unseen outfits, epoch by epoch", xlabel="Epoch", ylabel="Right piece in top 10 (%)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(REPORT_DIR / "figures" / "training_curve.png", dpi=150)

# Preparing the catalogue for the app: style vectors only, no images
np.savez_compressed(MODEL_DIR / "catalogue_vectors.npz", ids=ids, outfit=goes_with_outfit.astype("float16"),
                    piece_left=piece_left.astype("float16"), piece_right=piece_right.astype("float16"))
for name in ("outfit", "pieces"):
    print(name, json.dumps(results[name], indent=2))
print("two pieces:", rules["accuracy"], "clear lead:", rules["clear_gap"])
