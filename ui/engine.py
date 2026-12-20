"""Connects the pages to the models: reads a photo, ranks the catalogue, and rates a look."""

import threading
from itertools import combinations

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from stylist.colours import dominant_colours
from stylist.config import MODEL_DIR
from stylist.features import FashionEncoder
from stylist.model import Matcher
from stylist.rating import COVERED, HIDDEN_BY_A_LONG_TOP, PLACES, SHORT_BOTTOMS, Classifiers, Ratings, doubled_places, percentile
from ui.components import GROUPS, ITEM_NAMES, JACKET_TYPES


class Models:
    def __init__(self):
        self.encoder, self.matcher = FashionEncoder(), Matcher()
        self.classifiers, self.ratings = Classifiers(), Ratings()
        self.turn = threading.BoundedSemaphore(2)      # photos read at the same time, across all visitors
        vectors = np.load(MODEL_DIR / "catalogue_vectors.npz")
        self.ids = vectors["ids"].astype(str)
        self.row = {pid: i for i, pid in enumerate(self.ids)}
        self.outfit, self.left, self.right = (vectors[k].astype("float32") for k in ("outfit", "piece_left", "piece_right"))
        table = pd.read_csv(MODEL_DIR / "catalogue.csv", index_col="product").loc[self.ids]
        jackets = pd.read_csv(MODEL_DIR / "jacket_types.csv", index_col="product").reindex(self.ids).fillna("")
        self.category, self.show, self.type = table["category"].to_numpy(), table["show"].to_numpy(), jackets["type"].to_numpy()
        self.cut = pd.read_csv(MODEL_DIR / "cuts.csv", index_col="product")["cut"].reindex(self.ids).fillna("").to_numpy()   # by eye
        self.colour, self.hex = (np.where(jackets[c] != "", jackets[c], table[c]) for c in ("colour", "colour_hex"))   # by eye first

    def read(self, photos: list[Image.Image]) -> np.ndarray:
        with self.turn:
            return self.encoder(photos)


@st.cache_resource(show_spinner=False)
def _models() -> Models:
    return Models()


def load() -> Models:
    """One copy for all visitors. The first start also downloads the vision model, which can fail."""
    try:
        return _models()
    except OSError:       # includes every requests error
        st.error("The AI Stylist couldn't start. Please refresh the page in a minute.", icon=":material/error:")
        st.stop()


def read_outfit(photo: Image.Image) -> dict:
    """The outfit as numbers. Everything else works from these, so the photo can be dropped."""
    m = load()
    seen = m.read([photo])
    return {"style": m.matcher.embed("outfit", "left", seen)[0], "bottom": m.classifiers.bottom(seen), "seen": m.classifiers.sees(seen)}


def recommend(outfit: dict, categories: list[str], per_category: int, jacket_type: str | None = None) -> list[dict]:
    """The best showable pieces for this outfit in each category (or of one jacket type), best first."""
    m, picks = load(), []
    for c in categories:
        if c in COVERED[outfit["bottom"]]:
            continue
        wanted = m.type == jacket_type if jacket_type else (m.category == c) & (m.type != "Cardigans")
        if outfit["bottom"] in SHORT_BOTTOMS:
            wanted = wanted & (m.cut != "long top")
        rows = np.where(wanted & m.show)[0]
        scores = m.outfit[rows] @ outfit["style"]
        order = np.argsort(-scores)
        skinny = m.cut[rows][order] == "skinny jeans"
        order = order[~skinny | (skinny.cumsum() == 1)]                  # out of fashion: only the best-matching pair is suggested
        for rank, n in enumerate(order[:per_category], 1):
            k = rows[n]
            picks.append({"id": m.ids[k], "category": m.category[k], "item": JACKET_TYPES.get(m.type[k]) or ITEM_NAMES[c],
                          "rank": rank, "score": float(scores[n]), "colour": m.colour[k], "hex": m.hex[k]})
    return picks


def judge_look(outfit: dict, product_ids: list[str]) -> dict:
    """How well does each chosen piece go with the outfit, and with the other pieces?"""
    m = load()
    rows = [m.row[p] for p in product_ids]
    kinds = [m.category[k] for k in rows]
    same = {c: m.category == c for c in set(kinds)}
    clash = {m.ids[k] for k, c in zip(rows, kinds) if c in COVERED[outfit["bottom"]]
             or (outfit["bottom"] in SHORT_BOTTOMS and m.cut[k] == "long top")}
    fit = {m.ids[k]: 0.0 if m.ids[k] in clash else
           m.ratings.rate("outfit", float(m.outfit[k] @ outfit["style"]), m.outfit[same[c]] @ outfit["style"])
           for k, c in zip(rows, kinds)}
    pairs, hidden = {p: [] for p in product_ids}, []
    for (a, kind_a), (b, kind_b) in combinations(zip(rows, kinds), 2):
        if PLACES[kind_a] == PLACES[kind_b]:  # two bags, or trousers and a skirt, are never worn together, so they are not rated
            continue
        if (m.cut[a] == "long top" and kind_b in HIDDEN_BY_A_LONG_TOP) or (m.cut[b] == "long top" and kind_a in HIDDEN_BY_A_LONG_TOP):
            both_ways = [0.0]
            hidden.append((m.ids[a], m.ids[b]) if m.cut[a] == "long top" else (m.ids[b], m.ids[a]))
        else:
            both_ways = [m.ratings.rate("pieces", float(m.left[x] @ m.right[y]), m.right[same[kind]] @ m.left[x])
                         for x, y, kind in ((a, b, kind_b), (b, a, kind_a))]
        for k in (a, b):
            pairs[m.ids[k]].append(np.mean(both_ways))
    return {"fit": fit, "together": {p: float(np.mean(v)) for p, v in pairs.items() if v}, "clash": clash, "bottom": outfit["bottom"], "hidden": hidden,
            "doubled": doubled_places(kinds), "accuracy": m.ratings.rules["accuracy"]}


def compare(outfit: Image.Image, pieces: list[Image.Image], category: str | None = None) -> dict:
    """Rank a visitor's own pieces of one kind for this outfit. `category=None` lets the classifier name the kind."""
    m = load()
    seen = m.read([outfit, *pieces])
    style = m.matcher.embed("outfit", "left", seen[:1])[0]
    category = category or m.classifiers.shared_category(seen[1:])
    others = m.outfit[m.category == category] @ style
    options = []
    for n, score in enumerate(m.matcher.embed("outfit", "right", seen[1:]) @ style):
        colour, hexcode, _ = dominant_colours(pieces[n])[0]
        options.append({"n": n, "percentile": percentile(float(score), others), "total": m.ratings.rate("outfit", float(score), others),
                        "colour": colour, "hex": hexcode})
    ranked = sorted(options, key=lambda o: -o["percentile"])
    clear = m.ratings.is_clear(ranked[0]["percentile"], ranked[1]["percentile"])
    return {"category": category, "outfit": {"style": style, "bottom": m.classifiers.bottom(seen[:1])}, "options": options,
            "ranked": ranked, "clear": clear, "right": m.ratings.rules["accuracy"]["clear" if clear else "close"]}


def pool_size() -> int:
    """How many pieces can be suggested to complete a look."""
    m = load()
    return int((m.show & np.isin(m.category, sum(GROUPS.values(), []))).sum())
