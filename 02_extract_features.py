# AI Personal Stylist - Step 2: Reading every image with the vision model
#
# A vision model trained on fashion photos (Marqo-FashionSigLIP) turns each image into 768 numbers.
# The compatibility model in step 3 learns from these numbers, never from raw pixels.
#
# Run:  python 02_extract_features.py      (about 2 hours on a laptop CPU; run it again to continue)

# Importing the libraries
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from stylist.config import DATA_DIR, FEATURE_DIR, IMAGE_DIR
from stylist.features import FashionEncoder, mask_box

WORKERS, BATCH = 6, 4      # fastest mix on an 8-core laptop that still leaves it usable

# Importing the dataset
pairs = pd.read_csv(DATA_DIR / "pairs.csv")
products = sorted(pairs["product"].unique())
FEATURE_DIR.mkdir(parents=True, exist_ok=True)
encoders = [FashionEncoder(threads=1) for _ in range(WORKERS)]


def product_image(i):
    return Image.open(IMAGE_DIR / f"{products[i]}.jpg")


# The product is already inside its own outfit photo. It is greyed out first, so the model has to learn
# what goes *with* an outfit and can't just look for the same item.
def outfit_image(i):
    r = pairs.iloc[i]
    return mask_box(Image.open(IMAGE_DIR / f"{r.scene}.jpg"), (r.left, r.top, r.right, r.bottom))


def read_all(name, count, load_image):
    """Fill FEATURE_DIR/<name>.npy row by row. Rows not read yet are NaN, so a stopped run can continue."""
    path = FEATURE_DIR / f"{name}.npy"
    if not path.exists():
        np.lib.format.open_memmap(path, "w+", "float16", (count, 768))[:] = np.nan
    table = np.lib.format.open_memmap(path, "r+")
    todo = np.where(np.isnan(table[:, 0]))[0]
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]

    def work(n):
        rows = batches[n]
        table[rows] = encoders[n % WORKERS]([load_image(i) for i in rows])

    with ThreadPoolExecutor(WORKERS) as pool:
        for n, _ in enumerate(pool.map(work, range(len(batches)))):
            if n % 250 == 0:
                print(f"  {name} {count - len(todo) + n * BATCH:,}/{count:,}", flush=True)
    print(f"{name}: {count:,} images read")


read_all("products", len(products), product_image)
read_all("outfits", len(pairs), outfit_image)        # one row per (outfit, product) pair, same order as pairs.csv
