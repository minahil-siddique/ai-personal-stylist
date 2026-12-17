"""Fast recommendations from the trained model. Used by the evaluation AND the app.

The scorer compares one outfit with one product at a time. To rank a whole catalogue quickly we
pre-compute each product's two style vectors once, then score an outfit against all of them with
a few matrix multiplications. The maths is identical to stylist/model.py (checked in 04_evaluate.py).
"""

import numpy as np

from stylist.config import MODEL_DIR


class Recommender:
    def __init__(self, scorer, scaling_path=MODEL_DIR / "scaling.npz", pca_path=MODEL_DIR / "region_pca.npz"):
        self.scene_tower = scorer.get_layer("scene_tower")
        self.region_tower = scorer.get_layer("region_tower")
        self.product_tower = scorer.get_layer("product_tower")
        self.product_local_tower = scorer.get_layer("product_local_tower")
        self.sc = dict(np.load(scaling_path))
        self.pca = dict(np.load(pca_path))

    # --- products -------------------------------------------------------------------------------
    def embed_products(self, raw_product_features):
        x = (raw_product_features.astype("float32") - self.sc["p_mean"]) / self.sc["p_std"]
        P = self.product_tower.predict(x, batch_size=1024, verbose=0)
        Q = self.product_local_tower.predict(x, batch_size=1024, verbose=0)
        return P, Q

    # --- outfits --------------------------------------------------------------------------------
    def compress_regions(self, raw_regions_2048):
        """[n, 49, 2048] ResNet regions -> [n, 49, 256] with the PCA fitted during feature extraction."""
        flat = raw_regions_2048.reshape(-1, 2048) - self.pca["mean"]
        return (flat @ self.pca["components"].T).reshape(len(raw_regions_2048), 49, -1)

    def embed_scene(self, raw_global, regions_256):
        g = (raw_global.astype("float32") - self.sc["g_mean"]) / self.sc["g_std"]
        r = regions_256.astype("float32") / float(self.sc["r_std"])
        s = self.scene_tower.predict(g[None], verbose=0)[0]            # [128]
        R = self.region_tower.predict(r[None], verbose=0)[0]           # [49, 128]
        return s, R

    @staticmethod
    def score(s, R, P, Q):
        """Same formula as the Keras model: global dot product + attention-weighted local match."""
        global_score = P @ s                                          # [n]
        sims = Q @ R.T                                                # [n, 49]
        z = 10.0 * sims
        att = np.exp(z - z.max(axis=1, keepdims=True))
        att /= att.sum(axis=1, keepdims=True)
        local_score = (att * sims).sum(axis=1)
        return global_score + local_score, global_score, local_score
