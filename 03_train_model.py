# AI Personal Stylist - Step 3: Training the compatibility model
#
# Trains a few model settings, compares them on the VALIDATION set with Hit Rate@10
# (the metric that matters for a stylist), and keeps the best one. The test set is not
# touched here: it is used once, in 04_evaluate.py.
#
# Run:  python 03_train_model.py      (about 1 hour on a laptop CPU)

# Importing the libraries
import json
import os
import shutil

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import tensorflow as tf

from stylist.config import DATA_DIR, FEATURE_DIR, MODEL_DIR, REPORT_DIR, SEED
from stylist.model import build_scorer, build_trainer

rng = np.random.default_rng(SEED)
RUN_DIR = MODEL_DIR / "runs"
RUN_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Settings to compare: the first is the original model, which overfitted
# (train loss kept falling while validation stalled). The others shrink it and regularise it.
CONFIGS = [
    {"name": "baseline", "hidden": 512, "dropout": 0.3, "lr": 1e-3, "weight_decay": 0.0, "negatives": 1},
    {"name": "smaller + dropout", "hidden": 256, "dropout": 0.5, "lr": 1e-3, "weight_decay": 0.0, "negatives": 1},
    {"name": "+ 4 negatives, slower", "hidden": 256, "dropout": 0.5, "lr": 5e-4, "weight_decay": 0.0, "negatives": 4},
    {"name": "+ weight decay", "hidden": 256, "dropout": 0.5, "lr": 5e-4, "weight_decay": 1e-2, "negatives": 4},
]

# Importing the dataset
pairs = pd.read_csv(DATA_DIR / "pairs.csv")
scenes = np.load(FEATURE_DIR / "scenes.npz")
scene_g, scene_r = scenes["global_"], scenes["regions"]          # one row per pair, same order as pairs.csv
prod = np.load(FEATURE_DIR / "products.npz")
product_index = {pid: i for i, pid in enumerate(prod["ids"])}
product_g = prod["features"]
pairs["product_idx"] = pairs["product"].map(product_index)

# Splitting the dataset into Training, Validation and Test sets
# Split by *scene*, not by row, so no outfit photo is seen in training and then tested on.
scene_ids = pairs["scene"].unique()
rng.shuffle(scene_ids)
n = len(scene_ids)
split_of = {s: "train" for s in scene_ids[: int(0.8 * n)]}
split_of.update({s: "val" for s in scene_ids[int(0.8 * n): int(0.9 * n)]})
split_of.update({s: "test" for s in scene_ids[int(0.9 * n):]})
pairs["split"] = pairs["scene"].map(split_of)
pairs.to_csv(DATA_DIR / "pairs_split.csv", index=False)
print(pairs["split"].value_counts().to_dict())

# Feature Scaling
# Fitted on the training set only, then applied everywhere.
train = pairs["split"] == "train"
g_mean, g_std = scene_g[train].astype("float32").mean(0), scene_g[train].astype("float32").std(0) + 1e-6
p_mean, p_std = product_g.astype("float32").mean(0), product_g.astype("float32").std(0) + 1e-6
r_std = float(scene_r[np.where(train)[0][:2000]].astype("float32").std())
np.savez(MODEL_DIR / "scaling.npz", g_mean=g_mean, g_std=g_std, p_mean=p_mean, p_std=p_std, r_std=r_std)

scene_g = ((scene_g.astype("float32") - g_mean) / g_std).astype("float16")
scene_r = (scene_r.astype("float32") / r_std).astype("float16")
product_g = ((product_g.astype("float32") - p_mean) / p_std).astype("float16")


# Sampling negatives
# For every (outfit, true product) pair we pick a *wrong product of the same category*.
# Easy negatives (shoes vs a necklace) teach nothing; same-category negatives teach style.
by_category = {c: np.array(sorted(set(g["product_idx"]))) for c, g in pairs[train].groupby("category")}
all_train_products = np.array(sorted(set(pairs.loc[train, "product_idx"])))


def sample_negatives(rows):
    neg = np.empty(len(rows), dtype=int)
    for i, (cat, true_idx) in enumerate(zip(rows["category"], rows["product_idx"])):
        pool = by_category.get(cat, all_train_products)
        pool = pool[pool != true_idx]
        if len(pool) == 0:                       # category with a single product: use any other product
            pool = all_train_products[all_train_products != true_idx]
        neg[i] = pool[rng.integers(len(pool))]
    return neg


def inputs(rows, neg_idx):
    idx = rows.index.values
    return [scene_g[idx], scene_r[idx], product_g[rows["product_idx"].values], product_g[neg_idx]]


train_rows, val_rows = pairs[train], pairs[pairs["split"] == "val"]

# Validation ranking test: each validation pair hidden among 99 same-category products (fixed).
catalog = {c: np.array(sorted(set(g["product_idx"]))) for c, g in pairs.groupby("category")}
val_rng = np.random.default_rng(SEED + 1)
val_candidates = []
for cat, true_idx in zip(val_rows["category"], val_rows["product_idx"]):
    pool = catalog[cat][catalog[cat] != true_idx]
    val_candidates.append(np.concatenate([[true_idx], val_rng.choice(pool, 99, replace=False)]))
val_candidates = np.array(val_candidates)


def validation_hit_rate(scorer):
    """Share of validation outfits whose true item lands in the top 10 of its 100 candidates."""
    P = scorer.get_layer("product_tower").predict(product_g, batch_size=2048, verbose=0)
    Q = scorer.get_layer("product_local_tower").predict(product_g, batch_size=2048, verbose=0)
    idx = val_rows.index.values
    S = scorer.get_layer("scene_tower").predict(scene_g[idx], batch_size=1024, verbose=0)
    R = scorer.get_layer("region_tower").predict(scene_r[idx], batch_size=256, verbose=0)
    hits = 0
    for s, r, cand in zip(S, R, val_candidates):
        sims = Q[cand] @ r.T                                   # [100, 49]
        att = np.exp(10 * sims - (10 * sims).max(1, keepdims=True))
        att /= att.sum(1, keepdims=True)
        scores = P[cand] @ s + (att * sims).sum(1)
        hits += int((scores[1:] > scores[0]).sum()) < 10
    return hits / len(val_candidates)


# Building and training the models
def train_config(cfg):
    tf.keras.utils.set_random_seed(SEED)
    scorer = build_scorer(hidden=cfg["hidden"], dropout=cfg["dropout"])
    trainer = build_trainer(scorer, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    weights = RUN_DIR / f"{cfg['name'].replace(' ', '_').replace('+', 'plus').replace(',', '')}.weights.h5"
    reps = pd.concat([train_rows] * cfg["negatives"])     # each pair seen with several different negatives
    best, wait, history = -1.0, 0, []
    for epoch in range(1, 31):
        # New random negatives every epoch, so the model sees many different wrong answers.
        h = trainer.fit(inputs(reps, sample_negatives(reps)), np.zeros(len(reps)), batch_size=256, epochs=1, verbose=0)
        hr = validation_hit_rate(scorer)
        history.append({"epoch": epoch, "loss": h.history["loss"][0], "val_hr10": hr})
        print(f"  [{cfg['name']}] epoch {epoch:2d}  loss {h.history['loss'][0]:.4f}  validation HR@10 {hr:.1%}")
        # Early stopping on validation HR@10, keeping the best weights (patience 4)
        if hr > best + 1e-4:
            best, wait = hr, 0
            scorer.save_weights(weights)
        else:
            wait += 1
            if wait >= 4:
                break
    return best, weights, history


results = []
for cfg in CONFIGS:
    print(f"Training: {cfg['name']}")
    hr, weights, history = train_config(cfg)
    results.append({**cfg, "val_hr10": hr, "weights": str(weights), "history": history})
    print(f"  best validation HR@10: {hr:.1%}")

# Keeping the best model
best = max(results, key=lambda r: r["val_hr10"])
shutil.copy(best["weights"], MODEL_DIR / "scorer.weights.h5")
(MODEL_DIR / "model_config.json").write_text(json.dumps(
    {"name": best["name"], "hidden": best["hidden"], "dropout": best["dropout"]}, indent=2))
(REPORT_DIR / "training_history.json").write_text(json.dumps(best["history"], indent=2))
(REPORT_DIR / "tuning.json").write_text(json.dumps(
    [{k: v for k, v in r.items() if k not in ("weights", "history")} for r in results], indent=2))
print("\nValidation HR@10 by setting:")
for r in results:
    print(f"  {r['name']:<24} {r['val_hr10']:.1%}")
print(f"Chosen: {best['name']}  -> models/scorer.weights.h5")
