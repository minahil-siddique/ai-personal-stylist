"""Turning the models' numbers into ratings people can read.

A rating is the measured chance that a piece belongs, out of 100, where 50 is no better than picking at random.
How a model score becomes that chance is learned in 05_evaluate.py and stored in models/rules.json.
"""

import json

import numpy as np

from stylist.config import MODEL_DIR

# What is worn in the photo already covers these, so they are never suggested or rated well with it
BOTTOMS = {"Pants", "Skirts", "Shorts"}
COVERED = {"dress": {"Tops", *BOTTOMS}, "jeans": BOTTOMS, "trousers": BOTTOMS, "skirt": BOTTOMS, "shorts": BOTTOMS, "": set()}

# A long top hangs over these, so the two are never rated well together
HIDDEN_BY_A_LONG_TOP = {"Skirts", "Shorts"}
SHORT_BOTTOMS = {"skirt", "shorts"}        # the same two, as the photo classifier names them

# Pieces that take the same place in an outfit
PLACES = {"Shoes": "pair of shoes", "Bags": "bag", "Jackets & Coats": "jacket", "Tops": "top", "Pants": "bottom half",
          "Skirts": "bottom half", "Shorts": "bottom half", "Earrings": "pair of earrings", "Necklaces": "necklace",
          "Sunglasses": "pair of sunglasses"}


class Classifiers:
    """The small classifiers from 03_clean_catalogue.py that the app needs: what a piece is, and what is worn in a photo."""

    def __init__(self, path=MODEL_DIR / "classifiers.npz"):
        self._saved = dict(np.load(path))

    def chances(self, task: str, features: np.ndarray) -> np.ndarray:
        z = features @ self._saved[f"{task}_coef"].T + self._saved[f"{task}_intercept"]
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    def shared_category(self, features: np.ndarray) -> str:
        """The one category that best explains all the photos together (pieces are compared like with like)."""
        return str(self._saved["category_names"][np.log(self.chances("category", features) + 1e-9).sum(axis=0).argmax()])

    def bottom(self, features: np.ndarray) -> str:
        """What is worn below: 'dress' (jumpsuits too), 'jeans', 'trousers', 'skirt', 'shorts', or '' if the photo doesn't show it clearly."""
        names, chance = self._saved["bottom_names"].tolist(), self.chances("bottom", features)[0]
        if chance[names.index("dress")] >= self._saved["dress_limit"]:
            return "dress"
        return names[chance.argmax()] if chance.max() >= self._saved["bottom_limit"] else ""

    def sees(self, features: np.ndarray) -> list[str]:
        """Everything recognised in an outfit photo with enough certainty to say it out loud."""
        found = []
        for task in ("bottom", "top", "layer", "hat"):
            chance = self.chances(task, features)[0]
            n = chance.argmax()
            if chance[n] >= self._saved[f"{task}_limits"][n]:
                found.append(str(self._saved[f"{task}_names"][n]))
        return found


class Ratings:
    def __init__(self, path=MODEL_DIR / "rules.json"):
        self.rules = json.loads(path.read_text())

    def rate(self, question: str, score: float, others: np.ndarray) -> float:
        """The chance, out of 100, that a piece with this score belongs. `others`: scores of pieces of the same kind."""
        return float(np.interp(percentile(score, others), self.rules["grid"], self.rules[question]))

    def is_clear(self, best: float, runner_up: float) -> bool:
        """Is the lead between two percentiles big enough to name a winner?"""
        return best - runner_up >= self.rules["clear_gap"]


def percentile(score: float, others: np.ndarray) -> float:
    """Share of `others` below `score`, 0-100. Ties count half."""
    return float(100 * ((others < score).mean() + 0.5 * (others == score).mean()))


def doubled_places(categories: list[str]) -> list[str]:
    """Places filled more than once, e.g. ['bag'] for two bags."""
    places = [PLACES[c] for c in categories]
    return sorted({p for p in places if places.count(p) > 1})
