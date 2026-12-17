# AI Personal Stylist - Step 2: Extracting style features with ResNet-50
#
# Transfer learning: instead of training a CNN from scratch, we reuse ResNet-50,
# already trained on 1.2 million ImageNet photos, as a fixed "style eye". We don't retrain it:
# with ~25,000 images and no GPU, fine-tuning 25 million weights would overfit and take days.
#
# Run:  python 02_extract_features.py      (1-3 hours on a laptop CPU, saves progress as it goes)

# Importing the libraries
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA

from stylist.config import DATA_DIR, FEATURE_DIR, IMAGE_DIR, MODEL_DIR, REGION_DIM, SEED
from stylist.features import extract, load_resnet, mask_box

BATCH = 64
FEATURE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Importing the dataset
pairs = pd.read_csv(DATA_DIR / "pairs.csv")
products = sorted(pairs["product"].unique())
print(f"{len(pairs):,} pairs, {len(products):,} products")

# Loading the pre-trained CNN
resnet = load_resnet()

# Product features: one 2048-number style vector per product image
out = FEATURE_DIR / "products.npz"
if not out.exists():
    feats = []
    for i in range(0, len(products), BATCH):
        imgs = [Image.open(IMAGE_DIR / f"{p}.jpg") for p in products[i:i + BATCH]]
        g, _ = extract(resnet, imgs)
        feats.append(g.astype("float16"))
        if (i // BATCH) % 20 == 0:
            print(f"  products {i + len(imgs):,}/{len(products):,}")
    np.savez(out, ids=np.array(products), features=np.concatenate(feats))
    print("Saved product features")


# Scene features: one per (scene, product) pair, with that product greyed out
# For each masked scene we keep the overall vector (2048) and the 7x7 grid of region vectors.
# The grid is what lets the model look at *parts* of the outfit (attention, step 3).
# 49 x 2048 numbers per scene is too much to store, so PCA compresses each region to 256.
def scene_batch(rows):
    imgs = [mask_box(Image.open(IMAGE_DIR / f"{r.scene}.jpg"), (r.left, r.top, r.right, r.bottom)) for r in rows]
    return extract(resnet, imgs)


out = FEATURE_DIR / "scenes.npz"
if not out.exists():
    rows = list(pairs.itertuples(index=False))

    # Fitting the PCA on regions from the first 2,048 scenes (a multiple of the batch size, so
    # no row is processed twice and features stay aligned with pairs.csv)
    first = min(len(rows), 32 * BATCH)
    first_g, first_r = [], []
    for i in range(0, first, BATCH):
        g, r = scene_batch(rows[i:min(i + BATCH, first)])
        first_g.append(g)
        first_r.append(r)
    first_r = np.concatenate(first_r)
    rng = np.random.default_rng(SEED)
    n_vectors = len(first_r) * 49
    sample = first_r.reshape(-1, 2048)[rng.choice(n_vectors, min(60_000, n_vectors), replace=False)]
    pca = PCA(n_components=REGION_DIM, random_state=SEED).fit(sample)
    print(f"PCA keeps {pca.explained_variance_ratio_.sum():.0%} of the region variance with {REGION_DIM} numbers")
    np.savez(MODEL_DIR / "region_pca.npz", mean=pca.mean_.astype("float32"), components=pca.components_.astype("float32"))

    def compress(r):
        return ((r.reshape(-1, 2048) - pca.mean_) @ pca.components_.T).reshape(len(r), 49, REGION_DIM).astype("float16")

    globals_ = [np.concatenate(first_g).astype("float16")]
    regions = [compress(first_r)]
    del first_r
    for i in range(first, len(rows), BATCH):
        g, r = scene_batch(rows[i:i + BATCH])
        globals_.append(g.astype("float16"))
        regions.append(compress(r))
        if (i // BATCH) % 20 == 0:
            print(f"  scenes {i + len(g):,}/{len(rows):,}")
    globals_, regions = np.concatenate(globals_), np.concatenate(regions)
    assert len(globals_) == len(rows), "scene features are not aligned with pairs.csv"
    np.savez(out, global_=globals_, regions=regions)
    print("Saved scene features")
