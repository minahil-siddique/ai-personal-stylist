# AI Personal Stylist - Step 3: Cleaning and labelling the catalogue
#
# Decides which of the 17,017 products the app may show, and trains seven small classifiers
# (logistic regression on the vision features) for what the dataset doesn't say:
#   category   what is it?                        labels from the dataset
#   audience   women's, men's or kids'?           labelled by hand: models/product_labels.csv
#   shown      the product alone, or worn?        labelled by hand: models/product_labels.csv
#   bottom     dress, jeans, trousers, skirt...?  labelled by hand: models/outfit_labels.csv
#   layer, top, hat   what else is in the photo?  labelled by hand: models/outfit_labels.csv
#
# Nothing in data/ is changed. Products that fail a check are hidden in the app, not deleted.
#
# Run:  python 03_clean_catalogue.py      (about 10 minutes)

# Importing the libraries
import json

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from stylist.colours import dominant_colours
from stylist.config import DATA_DIR, FEATURE_DIR, IMAGE_DIR, MODEL_DIR, REPORT_DIR, SEED
from stylist.features import FashionEncoder

# Limits, chosen by looking at images just above and below each one
MIN_WIDTH = 180              # px: smaller photos look soft on a tile
MIN_SHARPNESS = 100          # variance of the Laplacian: lower is visibly out of focus
SHAPE = (0.3, 2.2)           # height / width: outside this the product is a thin strip
CENTRE = (0.3, 0.7)          # the middle of the item must be near the middle of its photo
BACKDROP_LIGHT = 240         # a studio backdrop is white...
BACKDROP_PLAIN = 0.6         # ...and most of the border is that one colour
DUPLICATE = 0.985            # vision features this similar are the same product
WRONG_LABEL = 0.90           # the classifier is this sure that the dataset's category is wrong
WOMENSWEAR = 0.90            # strict on purpose: the app shows womenswear only
NAME_IT = 0.90               # how often the app must be right to name what it sees in a photo
CATCH = 0.95                 # share of the labelled dresses, and of the labelled bottoms, the app must catch
CLOTHING = ["Tops", "Pants", "Skirts", "Shorts", "Jackets & Coats"]

# Importing the dataset
pairs = pd.read_csv(DATA_DIR / "pairs.csv")
assert not pairs.isna().any().any() and not pairs.duplicated(["scene", "product"]).any(), "missing or repeated rows"
ids = np.array(sorted(pairs["product"].unique()))
category = pairs.drop_duplicates("product").set_index("product")["category"].loc[ids].to_numpy()
times_worn = pairs["product"].value_counts().loc[ids].to_numpy()
X = np.load(FEATURE_DIR / "products.npy").astype("float32")
assert np.isfinite(X).all(), "some photos were not read: run 02_extract_features.py again"


# Measuring every photo
def measure(pid):
    img = Image.open(IMAGE_DIR / f"{pid}.jpg").convert("RGB")
    rgb, grey = np.asarray(img, dtype="float32"), np.asarray(img.convert("L"), dtype="float32")
    edges = 4 * grey[1:-1, 1:-1] - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]
    border = np.concatenate([side.reshape(-1, 3) for side in (rgb[:4], rgb[-4:], rgb[:, :4], rgb[:, -4:])])
    backdrop = np.median(border, axis=0)
    ys, xs = np.where(np.abs(rgb - backdrop).max(axis=2) > 40)            # pixels that belong to the item
    middle = [(v.min() + v.max()) / 2 / size if len(v) else 0.5 for v, size in ((xs, img.width), (ys, img.height))]
    plain = (np.abs(border - backdrop).max(axis=1) < 20).mean()
    name, hexcode, _ = dominant_colours(img)[0]
    return {"small": img.width < MIN_WIDTH, "blurry": edges.var() < MIN_SHARPNESS,
            "odd shape": not SHAPE[0] <= img.height / img.width <= SHAPE[1],
            "off centre": not all(CENTRE[0] <= m <= CENTRE[1] for m in middle),
            "busy background": backdrop.mean() < BACKDROP_LIGHT or plain < BACKDROP_PLAIN,
            "colour": name, "colour_hex": hexcode}


checks = pd.DataFrame([measure(pid) for pid in ids], index=pd.Index(ids, name="product"))

# Finding duplicates inside each category, keeping the copy worn most often
checks["duplicate"] = False
for c in np.unique(category):
    rows = np.where(category == c)[0]
    rows = rows[np.argsort(-times_worn[rows], kind="stable")]
    same = np.triu(X[rows] @ X[rows].T >= DUPLICATE, k=1)                  # only earlier (more worn) copies count
    checks.iloc[rows[same.any(axis=0)], checks.columns.get_loc("duplicate")] = True

# Training the classifiers
# GridSearchCV tunes each one, and 5-fold cross-validation scores it. The tuning happens again inside every
# fold, so each item is judged by a model that was neither trained nor tuned on it.
models, report = {}, {}


def classify(task, features, labels):
    search = GridSearchCV(LogisticRegression(max_iter=3000), scoring="f1_macro", n_jobs=4,
                          param_grid={"C": [0.1, 1, 10, 100], "class_weight": [None, "balanced"]},
                          cv=StratifiedKFold(3, shuffle=True, random_state=SEED + 1))
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    chance = cross_val_predict(search, features, labels, cv=folds, method="predict_proba")
    names = np.unique(labels)
    guess = names[chance.argmax(axis=1)]
    precision, recall, f1, count = precision_recall_fscore_support(labels, guess, labels=names, zero_division=0)
    report[task] = {"labelled": len(labels), "accuracy": float((guess == labels).mean()), "macro_f1": float(f1.mean()),
                    "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
                    "by_label": {n: {"precision": float(p), "recall": float(r), "f1": float(f), "count": int(k)}
                                 for n, p, r, f, k in zip(names, precision, recall, f1, count)}}
    model = search.fit(features, labels).best_estimator_
    report[task]["tuned"] = search.best_params_
    coef, intercept = (model.coef_, model.intercept_) if len(names) > 2 else (
        np.vstack([-model.coef_, model.coef_]) / 2, np.r_[-model.intercept_, model.intercept_] / 2)
    models.update({f"{task}_coef": coef.astype("float32"), f"{task}_intercept": intercept.astype("float32"), f"{task}_names": names.astype(str)})
    print(f"{task:<9} accuracy {report[task]['accuracy']:.1%}   precision {precision.mean():.1%}   recall {recall.mean():.1%}   F1 {f1.mean():.1%}   {search.best_params_}", flush=True)
    return pd.DataFrame(chance, columns=names), model


row = {pid: i for i, pid in enumerate(ids)}
judged, _ = classify("category", X, category)
checks["wrong label"] = (judged.columns[judged.to_numpy().argmax(axis=1)] != category) & (judged.max(axis=1).to_numpy() >= WRONG_LABEL)

hand = pd.read_csv(MODEL_DIR / "product_labels.csv", index_col="product", keep_default_na=False)
rows = [row[p] for p in hand.index]
_, audience = classify("audience", X[rows], hand["audience"].to_numpy())
photo = hand[hand["shown"].isin(["product", "worn"])]
_, shown = classify("shown", X[[row[p] for p in photo.index]], photo["shown"].to_numpy())

# What is worn in an outfit photo. Blank labels (flat lays, cropped photos) are left out.
outfits = pd.read_csv(MODEL_DIR / "outfit_labels.csv", keep_default_na=False)
encoder = FashionEncoder(threads=8)
photos = np.concatenate([encoder([Image.open(IMAGE_DIR / f"{o}.jpg") for o in outfits["outfit"][i:i + 8]])
                         for i in range(0, len(outfits), 8)])
for task in ("bottom", "layer", "top", "hat"):
    known = (outfits[task] != "").to_numpy()
    labels = outfits.loc[known, task].to_numpy()
    chance, _ = classify(task, photos[known], labels)
    guess, sure = chance.columns[chance.to_numpy().argmax(axis=1)], chance.max(axis=1).to_numpy()
    # The app names a thing only above the certainty where at least 9 in 10 of its answers are right (2 = never)
    limits = []
    for name in chance.columns:
        tried = sorted(sure[guess == name])
        limits.append(next((t for t in tried if (labels[(guess == name) & (sure >= t)] == name).mean() >= NAME_IT), 2.0))
        report[task]["by_label"][name] |= {"limit": float(limits[-1]), "named": float(((guess == name) & (sure >= limits[-1]))[labels == name].mean())}
    models[f"{task}_limits"] = np.array(limits, dtype="float32")
    if task == "bottom":
        # Trousers with a dress is the worst mistake, so a photo counts as a dress already at the chance that catches most dresses
        def catches(chances):
            return np.sort(chances)[::-1][int(np.ceil(CATCH * len(chances))) - 1]

        dress = chance["dress"].to_numpy()
        limit = catches(dress[labels == "dress"])
        caught = dress >= limit
        models["dress_limit"] = np.float32(limit)
        report["dress_rule"] = {"limit": float(limit), "recall": float(caught[labels == "dress"].mean()),
                                "precision": float((labels[caught] == "dress").mean()), "wrongly_caught": float(caught[labels != "dress"].mean())}
        # Below this certainty the photo may show no bottom at all, so one may still be suggested
        models["bottom_limit"] = np.float32(catches(sure[labels != "dress"]))
        report["bottom_rule"] = {"limit": float(models["bottom_limit"]), "recall": float((caught | (sure >= models["bottom_limit"]))[labels != "dress"].mean())}
np.savez(MODEL_DIR / "classifiers.npz", **models)

# Deciding what the app may show. A hand label always wins over a classifier.
womens = pd.Series(audience.predict_proba(X)[:, list(audience.classes_).index("women")] >= WOMENSWEAR, index=ids)
womens[hand.index] = hand["audience"] == "women"
womens &= ~np.isin(category, CLOTHING) | womens.index.isin(hand.index)     # clothing only if checked by eye
alone = pd.Series(shown.predict(X) == "product", index=ids)
alone[hand.index] = hand["shown"] == "product"
checks["not womenswear"], checks["worn by a model"] = ~womens, ~alone

reasons = checks.columns.drop(["colour", "colour_hex"])
jackets = pd.read_csv(MODEL_DIR / "jacket_types.csv", index_col="product")
table = pd.DataFrame({"category": category, "colour": checks["colour"], "colour_hex": checks["colour_hex"],
                      "train_on": ~checks[["wrong label", "blurry", "small"]].any(axis=1), "show": ~checks[reasons].any(axis=1)}, index=checks.index)
cardigans = jackets.index[jackets["type"] == "Cardigans"]                  # few exist, so worn photos are allowed
table.loc[cardigans, "show"] = True
table.to_csv(MODEL_DIR / "catalogue.csv")

report["catalogue"] = {"products": len(table), "shown": int(table["show"].sum()),
                       "reasons_hidden": {r: int(checks[r].sum()) for r in reasons},
                       "shown_by_category": table[table["show"]]["category"].value_counts().to_dict()}
(REPORT_DIR / "catalogue.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report["catalogue"], indent=2))
