"""The compatibility model: how well does a product complete an outfit?"""

import tensorflow as tf
from tensorflow.keras import layers

from stylist.config import EMBED_DIM, REGION_DIM


def tower(name, hidden=512, dropout=0.3):
    """A small fully connected network that maps features into the shared style space."""
    return tf.keras.Sequential([
        layers.Dropout(dropout),
        layers.Dense(hidden, activation="relu"),
        layers.Dense(EMBED_DIM),
        layers.UnitNormalization(),   # unit length, so a dot product = cosine similarity
    ], name=name)


def load_scorer():
    """Rebuild the chosen architecture (saved by 03_train_model.py) and load its trained weights."""
    import json

    from stylist.config import MODEL_DIR

    cfg = json.loads((MODEL_DIR / "model_config.json").read_text())
    scorer = build_scorer(hidden=cfg["hidden"], dropout=cfg["dropout"])
    scorer.load_weights(MODEL_DIR / "scorer.weights.h5")
    return scorer


def build_scorer(hidden=512, dropout=0.3):
    """Inputs: masked scene (overall 2048 + 49 regions x 256) and a product (2048).
    Output: compatibility score, plus its global and local parts.

    Following the Complete-the-Look paper:
    - global score: does the product match the outfit's overall style?
    - local score: attention picks the outfit regions most relevant to this product
      (e.g. the jacket and bag when judging shoes) and compares the product with those.
    """
    scene_g = layers.Input((2048,), name="scene_global")
    scene_r = layers.Input((49, REGION_DIM), name="scene_regions")
    product = layers.Input((2048,), name="product")

    s = tower("scene_tower", hidden, dropout)(scene_g)                      # [b, 128]
    p = tower("product_tower", hidden, dropout)(product)                    # [b, 128]
    r = tower("region_tower", hidden // 2, min(dropout, 0.1))(scene_r)      # [b, 49, 128]
    q = tower("product_local_tower", hidden, dropout)(product)              # [b, 128]

    global_score = layers.Dot(axes=1, name="global_score")([s, p])
    region_sims = layers.Dot(axes=(2, 1))([r, q])               # [b, 49]: similarity of each region
    attention = layers.Softmax(name="attention")(region_sims * 10.0)
    local_score = layers.Dot(axes=1, name="local_score")([attention, region_sims])
    score = layers.Add(name="score")([global_score, local_score])
    return tf.keras.Model([scene_g, scene_r, product], [score, global_score, local_score], name="scorer")


def build_trainer(scorer, margin=0.3, lr=1e-3, weight_decay=0.0):
    """Training model: the true product must score higher than a wrong product of the same category.

    A ranking (triplet / hinge) loss instead of classification. We care about the *order*
    of suggestions, not a yes/no label.
    """
    scene_g = layers.Input((2048,), name="scene_global")
    scene_r = layers.Input((49, REGION_DIM), name="scene_regions")
    pos = layers.Input((2048,), name="positive_product")
    neg = layers.Input((2048,), name="negative_product")
    pos_score = scorer([scene_g, scene_r, pos])[0]
    neg_score = scorer([scene_g, scene_r, neg])[0]
    gap = layers.Subtract(name="gap")([pos_score, neg_score])
    trainer = tf.keras.Model([scene_g, scene_r, pos, neg], gap)

    def ranking_loss(_, gap):
        return tf.reduce_mean(tf.nn.relu(margin - gap))

    # AdamW = Adam plus weight decay, which keeps weights small to reduce overfitting.
    optimizer = (tf.keras.optimizers.AdamW(lr, weight_decay=weight_decay) if weight_decay
                 else tf.keras.optimizers.Adam(lr))
    trainer.compile(optimizer=optimizer, loss=ranking_loss)
    return trainer
