"""The matching model: does a piece go with an outfit, and do two pieces go with each other?

Trained in 04_train_model.py. A trained tower is only a few matrix multiplications, so the app runs it
with NumPy and doesn't need the deep-learning framework it was trained with.
"""

import numpy as np

from stylist.config import MODEL_DIR


class Matcher:
    def __init__(self, path=MODEL_DIR / "matcher.npz"):
        self._weights = dict(np.load(path))

    def embed(self, question: str, side: str, features: np.ndarray) -> np.ndarray:
        """Vision features [n, 768] -> style vectors [n, 128]. question: outfit or pieces. side: left or right."""
        w = [self._weights[k] for k in sorted(k for k in self._weights if k.startswith(f"{question}_{side}_"))]
        x = features.astype("float32") * 768 ** 0.5
        for n in range(0, len(w), 2):                      # weights come in (matrix, bias) pairs
            if n:
                x = np.maximum(x, 0)                       # ReLU between layers
            x = x @ w[n] + w[n + 1]
        return x / np.linalg.norm(x, axis=1, keepdims=True)
