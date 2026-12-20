# AI Personal Stylist - Step 4: Training the matching model
#
# Two questions, learned from 8,000 real outfits:
#   outfit:  does this piece go with this outfit photo?
#   pieces:  do these two pieces go with each other?
#
# Each is a two-tower network: one tower for each side, both ending in the same 128-number style space,
# where things that are worn together end up close. The vision model itself is never retrained.
#
# Run:  python 04_train_model.py      (about half an hour on a laptop CPU)

# Importing the libraries
import json
import os
from itertools import permutations

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import GroupKFold
from tensorflow.keras import layers

from stylist.config import DATA_DIR, FEATURE_DIR, IMAGE_DIR, MODEL_DIR, REPORT_DIR, SEED

NEGATIVES = 32        # wrong pieces of the same category shown next to each right one
PATIENCE = 5          # stop after this many epochs without a better validation score
FOLDS = 5

# The grid, from too simple to too flexible, to find the size that neither underfits nor overfits
GRID = [
    {"name": "linear", "hidden": 0, "dropout": 0.0, "weight_decay": 1e-4, "balanced": False},
    {"name": "linear + dropout", "hidden": 0, "dropout": 0.3, "weight_decay": 1e-2, "balanced": False},
    {"name": "hidden layer", "hidden": 512, "dropout": 0.0, "weight_decay": 1e-4, "balanced": False},
    {"name": "hidden layer + dropout", "hidden": 512, "dropout": 0.5, "weight_decay": 1e-2, "balanced": False},
    {"name": "hidden + dropout, balanced", "hidden": 512, "dropout": 0.5, "weight_decay": 1e-2, "balanced": True},
]

# Importing the dataset
pairs = pd.read_csv(DATA_DIR / "pairs.csv")
ids = np.array(sorted(pairs["product"].unique()))
row_of = {pid: i for i, pid in enumerate(ids)}
pairs["product_idx"] = pairs["product"].map(row_of)
category = pairs.drop_duplicates("product").set_index("product")["category"].loc[ids].to_numpy()
outfits = np.load(FEATURE_DIR / "outfits.npy").astype("float32")
products = np.load(FEATURE_DIR / "products.npy").astype("float32")
same_kind = {c: np.where(category == c)[0] for c in np.unique(category)}

# Cleaning the training data: blurry or tiny photos and wrong category labels would teach wrong lessons.
# They stay in the validation and test sets, so the scores are not flattered.
clean = pd.read_csv(MODEL_DIR / "catalogue.csv", index_col="product").loc[ids, "train_on"].to_numpy()


# Removing leaks: Pinterest saves the same photo under several names, so some outfits sit in two splits.
# A training outfit is dropped when its photo is also in the validation or test set.
def fingerprint(outfit):
    """256 yes/no answers: is each spot brighter than its left neighbour? Copies differ in only a few."""
    grey = np.asarray(Image.open(IMAGE_DIR / f"{outfit}.jpg").convert("L").resize((17, 16), Image.BILINEAR), dtype="int16")
    return (grey[:, 1:] > grey[:, :-1]).ravel()


split_of = pairs.drop_duplicates("scene").set_index("scene")["split"]
prints = np.stack([fingerprint(o) for o in split_of.index]).astype("float32")
photo = np.arange(len(prints))                                            # copies share the number of the first one
for i, one in enumerate(prints):
    alike = i + np.where(np.abs(prints[i:] - one).sum(axis=1) <= 14)[0]
    photo[alike] = np.minimum(photo[alike], photo[i])
photo = pd.Series(photo, index=split_of.index)
leaks = split_of.index[(split_of == "train") & photo.isin(photo[split_of != "train"])]
pairs.loc[pairs["scene"].isin(leaks), "split"] = "leak"
print(f"{len(leaks)} training outfits removed: the same photo is in the validation or test set")


# Building the questions: (left features, index of the right piece)
def outfit_questions(split):
    rows = pairs[pairs["split"] == split]
    if split == "train":
        rows = rows[clean[rows["product_idx"]]]
    return outfits[rows.index], rows["product_idx"].to_numpy(), photo[rows["scene"]].to_numpy()


def piece_questions(split):
    left, right, source = [], [], []
    for scene, outfit in pairs[pairs["split"] == split].groupby("scene"):
        for a, b in permutations(outfit["product_idx"].unique(), 2):
            if category[a] != category[b] and (split != "train" or (clean[a] and clean[b])):
                left.append(a)
                right.append(b)
                source.append(photo[scene])
    return products[left], np.array(right), np.array(source)


def rivals(right, count, rng):
    """`count` other pieces of the same category for every right answer."""
    out = np.empty((len(right), count), dtype=int)
    for c, pool in same_kind.items():
        rows = np.where(category[right] == c)[0]
        picks = rng.integers(len(pool) - 1, size=(len(rows), count))
        at = np.searchsorted(pool, right[rows])[:, None]
        out[rows] = pool[picks + (picks >= at)]          # skips the right answer itself
    return out


def tower(cfg):
    stack = [layers.Input((768,)), layers.Rescaling(768 ** 0.5), layers.Dropout(cfg["dropout"])]
    if cfg["hidden"]:
        stack += [layers.Dense(cfg["hidden"], activation="relu"), layers.Dropout(cfg["dropout"])]
    return tf.keras.Sequential(stack + [layers.Dense(128), layers.UnitNormalization()])


def hit_rate(left_tower, right_tower, left, right, candidates):
    """Share of questions whose right answer is in the top 10 of 100 pieces of the same category."""
    L, R = left_tower.predict(left, batch_size=2048, verbose=0), right_tower.predict(products, batch_size=2048, verbose=0)
    scores = np.einsum("nd,nkd->nk", L, R[np.column_stack([right, candidates])])
    return float(((scores[:, 1:] > scores[:, :1]).sum(axis=1) < 10).mean())


def train(learn, check_on, cfg):
    """Train on `learn`, stop when `check_on` stops improving. Returns the scores, the weights and the history."""
    tf.keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)
    (left, right), (val_left, val_right) = learn, check_on
    check = rng.choice(len(left), min(len(left), len(val_left)), replace=False)          # as many training questions as validation ones
    val_rivals, check_rivals = rivals(val_right, 99, rng), rivals(right[check], 99, rng)
    lt, rt = tower(cfg), tower(cfg)
    # Shoes are 32% of the data and necklaces 2%. When balanced, rare categories count for more.
    share = pd.Series(category[right]).value_counts(normalize=True)
    importance = (share ** -0.5).loc[category[right]].to_numpy() if cfg["balanced"] else np.ones(len(right))
    importance = (importance / importance.mean()).astype("float32")
    heat = tf.Variable(np.log(10.0), dtype="float32")                     # how sharply scores are told apart
    opt = tf.keras.optimizers.AdamW(3e-4, weight_decay=cfg["weight_decay"])
    weights = lt.trainable_variables + rt.trainable_variables + [heat]

    @tf.function(reduce_retracing=True)
    def step(x, pieces, weight):
        with tf.GradientTape() as tape:
            a = lt(x, training=True)
            b = tf.reshape(rt(tf.reshape(pieces, (-1, 768)), training=True), (-1, 1 + NEGATIVES, 128))
            scores = tf.einsum("nd,nkd->nk", a, b) * tf.exp(heat)
            loss = tf.reduce_mean(weight * tf.nn.sparse_softmax_cross_entropy_with_logits(tf.zeros(tf.shape(x)[0], tf.int32), scores))
        opt.apply_gradients(zip(tape.gradient(loss, weights), weights))
        return loss

    best, kept, history = -1.0, None, []
    for epoch in range(1, 41):
        order = rng.permutation(len(left))
        options = np.column_stack([right, rivals(right, NEGATIVES, rng)])   # new wrong answers every epoch
        loss = np.mean([step(left[b], products[options[b]], importance[b]).numpy() for b in np.array_split(order, len(left) // 256)])
        score = hit_rate(lt, rt, val_left, val_right, val_rivals)
        history.append({"epoch": epoch, "loss": float(loss), "val_hr10": score,
                        "train_hr10": hit_rate(lt, rt, left[check], right[check], check_rivals)})
        if score > best:
            best, kept, since = score, (lt.get_weights(), rt.get_weights()), 0
        elif (since := since + 1) >= PATIENCE:
            break
    chosen = max(history, key=lambda h: h["val_hr10"])
    return chosen, kept, history


# Tuning with a grid search and 5-fold cross-validation
# The training outfits are cut into 5 parts. Every setting is trained 5 times, each time checked on the part
# it didn't see. All copies of a photo stay in the same part. Test outfits play no role here.
matcher, report = {}, {}
for question, questions in (("outfit", outfit_questions), ("pieces", piece_questions)):
    left, right, source = questions("train")
    folds = list(GroupKFold(FOLDS).split(left, groups=source))
    print(f"{question}: {len(right):,} training questions")
    tried = []
    for cfg in GRID:
        scores = [train((left[a], right[a]), (left[b], right[b]), cfg)[0] for a, b in folds]
        unseen, seen = (np.array([s[k] for s in scores]) for k in ("val_hr10", "train_hr10"))
        tried.append({**cfg, "unseen_mean": float(unseen.mean()), "unseen_std": float(unseen.std()), "seen_mean": float(seen.mean())})
        print(f"  {cfg['name']:<27} unseen {unseen.mean():.1%} (+/- {unseen.std():.1%})   seen {seen.mean():.1%}", flush=True)
    best = max(tried, key=lambda t: t["unseen_mean"])

    # The winner is trained once more on all training outfits, stopping on the validation outfits
    chosen, kept, history = train((left, right), questions("val")[:2], next(c for c in GRID if c["name"] == best["name"]))
    for side, tower_weights in zip(("left", "right"), kept):
        matcher |= {f"{question}_{side}_{n}": w.astype("float32") for n, w in enumerate(tower_weights)}
    report[question] = {"chosen": best["name"], "grid": tried, "final": chosen, "history": history}
    print(f"  chosen: {best['name']}   validation {chosen['val_hr10']:.1%}   training {chosen['train_hr10']:.1%}")

np.savez(MODEL_DIR / "matcher.npz", **matcher)
(REPORT_DIR / "training.json").write_text(json.dumps(report, indent=2))
