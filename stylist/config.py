"""Settings shared by the training scripts and the app."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"        # downloaded Pinterest images: local only, never committed
FEATURE_DIR = DATA_DIR / "embeddings"  # what the vision model saw in each image: local only
MODEL_DIR = ROOT / "models"            # small files the app needs: committed
VISION_MODEL = MODEL_DIR / "fashion" / "vision_model_int8.onnx"   # 94 MB: downloaded when first needed, not committed
VISION_MODEL_URL = ("https://huggingface.co/Marqo/marqo-fashionSigLIP/resolve/"
                    "c56244cc94f92419e8369fa71efdaf403b124ce8/onnx/vision_model_int8.onnx")
VISION_MODEL_SHA256 = "dae6e934667af50590c3d0ca69c7b14edc71f4df1b4f670e5ba6bc623495b691"
REPORT_DIR = ROOT / "reports"

SEED = 42
N_SCENES = 10_000
IMG_SIZE = 224          # the vision model's input size

# The dataset's 10 product categories, with short names for the app.
CATEGORY_NAMES = {
    "Apparel & Accessories|Shoes": "Shoes",
    "Apparel & Accessories|Clothing|Shirts & Tops": "Tops",
    "Apparel & Accessories|Clothing|Pants": "Pants",
    "Apparel & Accessories|Handbags, Wallets & Cases": "Bags",
    "Apparel & Accessories|Clothing|Outerwear|Coats & Jackets": "Jackets & Coats",
    "Apparel & Accessories|Clothing Accessories|Sunglasses": "Sunglasses",
    "Apparel & Accessories|Clothing|Shorts": "Shorts",
    "Apparel & Accessories|Clothing|Skirts": "Skirts",
    "Apparel & Accessories|Jewelry|Earrings": "Earrings",
    "Apparel & Accessories|Jewelry|Necklaces": "Necklaces",
}


def image_url(signature: str, size: str = "236x") -> str:
    """Pinterest image URL for a dataset signature (pattern from the STL-Dataset README).

    The README uses 400x, which now redirects to 474x. 236x is fetched directly, is smaller,
    and is plenty for a 224x224 model input. The app shows products at 474x for sharper cards.
    """
    s = signature
    return f"https://i.pinimg.com/{size}/{s[0:2]}/{s[2:4]}/{s[4:6]}/{s}.jpg"
