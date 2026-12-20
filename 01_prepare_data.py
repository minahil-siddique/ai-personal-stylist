# AI Personal Stylist - Step 1: Preparing the data
#
# Dataset: Pinterest "Shop The Look" (STL-Fashion), from
# Kang et al. (2019) "Complete the Look: Scene-based Complementary Product Recommendation", CVPR.
# https://github.com/kang205/STL-Dataset
#
# Each row says: this product appears in this scene (outfit photo), inside this bounding box.
# Run:  python 01_prepare_data.py      (downloads ~26,000 small images, resumes if interrupted)

# Importing the libraries
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

from stylist.config import CATEGORY_NAMES, DATA_DIR, IMAGE_DIR, N_SCENES, SEED, image_url

STL_URL = "https://raw.githubusercontent.com/kang205/STL-Dataset/master/"

# Importing the dataset
RAW = DATA_DIR / "raw"
RAW.mkdir(parents=True, exist_ok=True)
for name in ("fashion.json", "fashion-cat.json"):
    if not (RAW / name).exists():
        (RAW / name).write_bytes(requests.get(STL_URL + name, timeout=60).content)

pairs = pd.read_json(RAW / "fashion.json", lines=True)
categories = json.loads((RAW / "fashion-cat.json").read_text())
pairs["category"] = pairs["product"].map(categories).map(CATEGORY_NAMES)
print(f"Full dataset: {len(pairs):,} scene-product pairs, {pairs['scene'].nunique():,} scenes, "
      f"{pairs['product'].nunique():,} products")

# Splitting the bounding box into four columns: (left, top, right, bottom), all between 0 and 1
pairs[["left", "top", "right", "bottom"]] = pd.DataFrame(pairs["bbox"].tolist(), index=pairs.index)
pairs = pairs.drop(columns="bbox")

# Selecting a random subset of scenes
# The full dataset is ~70,000 images; a 10,000-scene subset keeps the download and the
# CPU feature extraction to a few hours. Sampling whole scenes keeps every product of a scene together.
random.seed(SEED)
all_scenes = sorted(pairs["scene"].unique())
chosen = set(random.sample(all_scenes, min(N_SCENES, len(all_scenes))))
pairs = pairs[pairs["scene"].isin(chosen)].reset_index(drop=True)
print(f"Subset: {len(pairs):,} pairs, {pairs['scene'].nunique():,} scenes, {pairs['product'].nunique():,} products")


# Downloading the images
# Parallel download (12 at a time; Pinterest takes 1-4 s per image, so waiting in parallel
# speeds things up), up to 4 tries per image with a growing pause, skips files already on disk,
# and checks every image really opens (a broken file would crash feature extraction later).
def download(signature):
    path = IMAGE_DIR / f"{signature}.jpg"
    if path.exists():
        try:
            Image.open(path).verify()   # a file cut off by an interrupted run is downloaded again
            return signature, True
        except Exception:
            path.unlink()
    for attempt in range(4):
        try:
            r = requests.get(image_url(signature), timeout=60, headers={"User-Agent": "Mozilla/5.0 (research)"})
            if r.status_code == 404:
                return signature, False          # really gone: no point retrying
            r.raise_for_status()
            path.write_bytes(r.content)
            Image.open(path).verify()
            return signature, True
        except Exception:
            path.unlink(missing_ok=True)
            time.sleep(2 * (attempt + 1))
    return signature, False


IMAGE_DIR.mkdir(parents=True, exist_ok=True)
signatures = sorted(set(pairs["scene"]) | set(pairs["product"]))
ok = {}
with ThreadPoolExecutor(max_workers=12) as pool:
    for i, (sig, success) in enumerate(pool.map(download, signatures), 1):
        ok[sig] = success
        if i % 1000 == 0:
            print(f"  {i:,}/{len(signatures):,} images, {sum(ok.values()):,} ok")

# Keeping only pairs where both images downloaded
before = len(pairs)
pairs = pairs[pairs["scene"].map(ok) & pairs["product"].map(ok)].reset_index(drop=True)
print(f"Images: {sum(ok.values()):,}/{len(signatures):,} downloaded. Pairs kept: {len(pairs):,}/{before:,}")

# Splitting the dataset into Training (80%), Validation (10%) and Test (10%) sets
# Split by outfit photo, not by row, so no photo is trained on and then tested on.
scenes = pairs["scene"].unique().to_numpy(dtype=object)
np.random.default_rng(SEED).shuffle(scenes)
n = len(scenes)
split_of = dict(zip(scenes, np.repeat(["train", "val", "test"], [int(0.8 * n), int(0.9 * n) - int(0.8 * n), n - int(0.9 * n)])))
pairs["split"] = pairs["scene"].map(split_of)
print(pairs["split"].value_counts().to_dict())

pairs.to_csv(DATA_DIR / "pairs.csv", index=False)
print("Saved data/pairs.csv")
