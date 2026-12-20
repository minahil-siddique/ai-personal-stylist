"""Naming the main colour of a product or outfit photo.

A clearly defined method, not a learned model: separate the item from its backdrop, cluster the
remaining pixels with k-means, and name the largest cluster after the nearest colour in a fixed
fashion palette (distance measured in CIELAB, which follows how people perceive colour differences).
"""

import colorsys

import numpy as np
from PIL import Image

PALETTE = {
    "Black": (25, 25, 25), "Charcoal": (62, 62, 64), "Grey": (128, 128, 128), "Light grey": (196, 196, 196),
    "White": (246, 246, 244), "Ivory": (238, 231, 214), "Beige": (214, 194, 165), "Camel": (190, 145, 95),
    "Tan": (165, 120, 80), "Taupe": (142, 128, 112), "Brown": (102, 68, 44), "Burgundy": (110, 26, 42), "Red": (190, 32, 42),
    "Pink": (232, 140, 170), "Blush": (234, 198, 194), "Orange": (228, 118, 42), "Mustard": (200, 160, 42),
    "Yellow": (240, 218, 72), "Olive": (110, 108, 52), "Green": (52, 120, 72), "Sage": (150, 165, 130),
    "Teal": (32, 118, 120), "Light blue": (160, 195, 225), "Blue": (42, 90, 178), "Denim": (78, 102, 140),
    "Navy": (30, 40, 76), "Purple": (110, 60, 140), "Lilac": (190, 166, 214), "Gold": (196, 160, 80),
    "Silver": (188, 188, 194),
}


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255) -> CIELAB (D65)."""
    c = rgb.astype("float64") / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


_NAMES = list(PALETTE)
_COLOURLESS = np.isin(_NAMES, ["Charcoal", "Grey", "Light grey", "White", "Silver"])
_PALETTE_LAB = _to_lab(np.array(list(PALETTE.values())))


def name_colour(rgb) -> str:
    lab = _to_lab(np.asarray(rgb, dtype="float64").reshape(1, 3))
    distance = ((_PALETTE_LAB - lab) ** 2).sum(axis=1)
    if np.hypot(lab[0, 1], lab[0, 2]) > 10:      # clearly tinted: washed denim is a blue, not a grey
        distance = np.where(_COLOURLESS, np.inf, distance)
    return _NAMES[int(np.argmin(distance))]


def kmeans(x: np.ndarray, k: int, iters: int = 15, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Small k-means (no extra dependency). Returns (centres [k, d], labels [n])."""
    rng = np.random.default_rng(seed)
    centres = x[rng.choice(len(x), size=min(k, len(x)), replace=False)].astype("float64")
    for _ in range(iters):
        labels = ((x[:, None, :] - centres[None]) ** 2).sum(axis=2).argmin(axis=1)
        for j in range(len(centres)):
            if (labels == j).any():
                centres[j] = x[labels == j].mean(axis=0)
    return centres, labels


def item_pixels(img: Image.Image, size: int = 64) -> np.ndarray:
    """Pixels that belong to the item: anything clearly different from the photo's backdrop
    (the median colour of the border). Falls back to every pixel for full-bleed photos."""
    a = np.asarray(img.convert("RGB").resize((size, size)), dtype="float64")
    border = np.concatenate([a[:3].reshape(-1, 3), a[-3:].reshape(-1, 3), a[:, :3].reshape(-1, 3), a[:, -3:].reshape(-1, 3)])
    backdrop = np.median(border, axis=0)
    px = a.reshape(-1, 3)
    item = px[np.linalg.norm(px - backdrop, axis=1) > 40]
    return item if len(item) >= 0.05 * len(px) else px


def dominant_colours(img: Image.Image, k: int = 3) -> list[tuple[str, str, float]]:
    """[(name, hex, share)] for the item's main colours, largest first."""
    px = item_pixels(img)
    centres, labels = kmeans(px, k)
    shares = np.bincount(labels, minlength=len(centres)) / len(labels)
    out = []
    for j in np.argsort(-shares):
        r, g, b = (int(v) for v in centres[j])
        out.append((name_colour((r, g, b)), f"#{r:02X}{g:02X}{b:02X}", float(shares[j])))
    return out


def outfit_colours(img: Image.Image, k: int = 4) -> list[tuple[str, str, float]]:
    """Main colours of a person photo, read from the middle of the frame, where the outfit usually is."""
    w, h = img.size
    middle = img.crop((int(w * 0.3), int(h * 0.2), int(w * 0.7), int(h * 0.9))).convert("RGB").resize((48, 84))
    centres, labels = kmeans(np.asarray(middle, dtype="float64").reshape(-1, 3), k)
    shares = np.bincount(labels, minlength=len(centres)) / len(labels)
    return [(name_colour(centres[j]), "#{:02X}{:02X}{:02X}".format(*(int(v) for v in centres[j])), float(shares[j]))
            for j in np.argsort(-shares)]


def colour_relation(hex_a: str, hex_b: str) -> str:
    """How two colours sit together, by plain colour-wheel rules (not a learned score)."""
    (ha, sa, va), (hb, sb, vb) = (colorsys.rgb_to_hsv(*(int(x[i:i + 2], 16) / 255 for i in (1, 3, 5)))
                                  for x in (hex_a, hex_b))
    if min(sa, sb) < 0.22 or min(va, vb) < 0.2:
        return "neutral"                      # black, white, grey and beige go with everything
    gap = abs(ha - hb) * 360
    gap = min(gap, 360 - gap)
    return "tonal" if gap <= 35 else "complementary" if gap >= 150 else "contrast"
