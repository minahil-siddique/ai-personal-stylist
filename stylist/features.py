"""Turning photos into numbers with the vision model. Used by training AND by the app, so both see images
prepared exactly the same way."""

import hashlib
import os

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageOps

from stylist.config import IMG_SIZE, VISION_MODEL, VISION_MODEL_SHA256, VISION_MODEL_URL

GREY = (124, 116, 104)  # a neutral fill for padding and for the hidden product


def to_square(img: Image.Image) -> Image.Image:
    """Pad to a square with neutral grey, then resize to 224x224, so outfits keep their proportions."""
    img = img.convert("RGB")
    side = max(img.size)
    canvas = Image.new("RGB", (side, side), GREY)
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


def mask_box(img: Image.Image, box) -> Image.Image:
    """Grey out the product's bounding box (left, top, right, bottom, normalised 0-1).

    Following the Complete-the-Look paper: the product is visible inside its own scene.
    Without this mask the model would learn to *find the same item*, not what *goes with* the outfit.
    """
    img = img.convert("RGB").copy()
    w, h = img.size
    left, top, right, bottom = box
    ImageDraw.Draw(img).rectangle([left * w, top * h, right * w, bottom * h], fill=GREY)
    return img


def download_vision_model() -> None:
    """Fetch the vision model once. It's only kept if it is exactly the file this project was trained with."""
    VISION_MODEL.parent.mkdir(parents=True, exist_ok=True)
    part, seen = VISION_MODEL.with_suffix(".part"), hashlib.sha256()
    with requests.get(VISION_MODEL_URL, stream=True, timeout=30) as reply, open(part, "wb") as f:
        reply.raise_for_status()
        for chunk in reply.iter_content(1 << 20):
            seen.update(chunk)
            f.write(chunk)
    if seen.hexdigest() != VISION_MODEL_SHA256:
        part.unlink()
        raise OSError("the downloaded vision model is damaged")
    os.replace(part, VISION_MODEL)


class FashionEncoder:
    """Marqo-FashionSigLIP (Apache 2.0): a vision model trained on fashion photos. Turns an image into 768 numbers
    that describe the clothes in it. Used as it is, not retrained. Runs on ONNX Runtime, so no deep-learning
    framework is needed, and several threads can share one encoder."""

    def __init__(self, threads: int = 4):
        import onnxruntime as ort

        if not VISION_MODEL.exists():
            download_vision_model()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(VISION_MODEL, options, providers=["CPUExecutionProvider"])

    def __call__(self, images: list) -> np.ndarray:
        """[n, 768], each row of length 1."""
        batch = np.stack([np.asarray(to_square(im), dtype="float32") for im in images])
        batch = (batch / 127.5 - 1).transpose(0, 3, 1, 2)
        out = self._session.run(None, {"pixel_values": batch})[0]
        return out / np.linalg.norm(out, axis=1, keepdims=True)


MAX_PIXELS = 40_000_000
ALLOWED_FORMATS = ("JPEG", "PNG")


def safe_open(file) -> Image.Image:
    """Open an uploaded photo without trusting it.

    - Only real JPEG and PNG files: the content decides, not the file name, and Pillow's other
      (less tested) decoders are never reached.
    - The size is read from the header first, so a tiny file that unpacks into a huge image
      (a "decompression bomb") is refused before it uses any memory.
    - Only the pixels are copied into a fresh image. Anything else in the file (GPS location,
      phone details, hidden or appended data) is left behind. Nothing is written to disk or run.
    """
    with Image.open(file, formats=ALLOWED_FORMATS) as img:
        if img.width * img.height > MAX_PIXELS:
            raise ValueError("image has too many pixels")
        img.verify()                      # raises if the file is damaged
    file.seek(0)
    with Image.open(file, formats=ALLOWED_FORMATS) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
    clean = Image.new("RGB", img.size)
    clean.paste(img)                      # pixels only, no metadata
    clean.thumbnail((1024, 1024))
    return clean
