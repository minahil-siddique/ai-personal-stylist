"""Turning images into ResNet-50 features. Used by training AND by the app, so both see images
prepared exactly the same way."""

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from stylist.config import IMG_SIZE

GREY = (124, 116, 104)  # ImageNet mean colour: a "neutral" fill the network has seen as average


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


def load_resnet():
    """ResNet-50 trained on ImageNet, without its classification layer: outputs a 7x7x2048 feature map."""
    import tensorflow as tf

    return tf.keras.applications.ResNet50(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))


def extract(resnet, images: list) -> tuple[np.ndarray, np.ndarray]:
    """Return (global features [n, 2048], region features [n, 49, 2048]) for a list of PIL images."""
    from tensorflow.keras.applications.resnet50 import preprocess_input

    batch = np.stack([np.asarray(to_square(im), dtype="float32") for im in images])
    fmap = resnet.predict(preprocess_input(batch), verbose=0)          # [n, 7, 7, 2048]
    regions = fmap.reshape(len(images), 49, 2048)
    return regions.mean(axis=1), regions


def safe_open(file) -> Image.Image:
    """Open an uploaded image safely: check it's a real image, apply phone rotation, drop all metadata.

    Privacy: EXIF metadata can hold GPS location and phone details. Copying only the pixels
    into a fresh image throws all of it away. Huge images are shrunk to limit memory use.
    """
    Image.MAX_IMAGE_PIXELS = 40_000_000   # refuse "decompression bomb" files
    img = Image.open(file)
    img.verify()                          # raises if the file is not a valid image
    file.seek(0) if hasattr(file, "seek") else None
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    clean = Image.new("RGB", img.size)
    clean.paste(img)                      # pixels only, no metadata
    clean.thumbnail((1024, 1024))
    return clean
