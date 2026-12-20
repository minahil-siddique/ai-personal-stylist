"""Core functions: upload safety, colours, ratings, the dress rule and the catalogue filter.

Run from the project folder:  python -m pytest
"""

import io
import struct
import zlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from stylist import features
from stylist.colours import colour_relation, dominant_colours, name_colour
from stylist.config import MODEL_DIR
from stylist.features import safe_open
from stylist.model import Matcher
from stylist.rating import Classifiers, Ratings, doubled_places, percentile


def as_file(img, fmt="JPEG", **kw):
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    buf.seek(0)
    return buf


# --- uploads ------------------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_real_photos_open(fmt):
    assert safe_open(as_file(Image.new("RGB", (300, 400), "red"), fmt)).size == (300, 400)


@pytest.mark.parametrize("content", [b"", b"not an image", b"MZ\x90\x00" + b"\x00" * 500, b"<script>alert(1)</script>"])
def test_disguised_files_are_refused(content):
    with pytest.raises(Exception):
        safe_open(io.BytesIO(content))


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "TIFF", "WEBP"])
def test_other_image_formats_are_refused(fmt):
    with pytest.raises(Exception):
        safe_open(as_file(Image.new("RGB", (50, 50)), fmt))


def test_huge_image_is_refused_from_its_header():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    header = struct.pack(">IIBBBBB", 9000, 9000, 8, 2, 0, 0, 0)     # 81 million pixels in under 100 bytes
    bomb = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b"")
    with pytest.raises(ValueError, match="too many pixels"):
        safe_open(io.BytesIO(bomb))


def test_location_and_hidden_data_are_removed():
    exif = Image.Exif()
    exif[0x010F] = "SecretPhone"
    data = as_file(Image.new("RGB", (80, 80), "blue"), exif=exif).getvalue() + b"HIDDEN-PAYLOAD"
    clean = safe_open(io.BytesIO(data))
    assert not clean.getexif()
    saved = as_file(clean).getvalue()
    assert b"SecretPhone" not in saved and b"HIDDEN-PAYLOAD" not in saved


# --- colours ------------------------------------------------------------------------------------
@pytest.mark.parametrize("rgb,name", [((20, 20, 20), "Black"), ((250, 250, 250), "White"), ((30, 40, 80), "Navy"),
                                      ((190, 30, 40), "Red"), ((112, 145, 175), "Denim"), ((128, 128, 130), "Grey"), ((143, 130, 113), "Taupe")])
def test_colour_names(rgb, name):
    assert name_colour(rgb) == name


def test_item_colour_ignores_the_backdrop():
    img = Image.new("RGB", (200, 200), "white")
    img.paste((190, 30, 40), (60, 60, 140, 140))
    assert dominant_colours(img)[0][0] == "Red"


def test_colour_relations():
    assert colour_relation("#191919", "#BE202A") == "neutral"
    assert colour_relation("#BE202A", "#D04030") == "tonal"
    assert colour_relation("#0000FF", "#FFFF00") == "complementary"


# --- comparing two pieces -----------------------------------------------------------------------
def test_percentile():
    ref = np.array([1.0, 2.0, 3.0, 4.0])
    assert percentile(5, ref) == 100 and percentile(0, ref) == 0 and percentile(2, ref) == 37.5


def test_a_lead_is_clear_only_from_the_measured_gap():
    ratings = Ratings()
    gap = ratings.rules["clear_gap"]
    assert ratings.is_clear(95, 95 - gap) and not ratings.is_clear(95, 96 - gap)


@pytest.mark.parametrize("question", ["outfit", "pieces"])
def test_ratings_rise_with_the_score_and_stay_between_0_and_100(question):
    others = np.linspace(-1, 1, 201)
    rated = [Ratings().rate(question, s, others) for s in np.linspace(-1.1, 1.1, 23)]
    assert rated == sorted(rated) and 0 <= rated[0] < 50 < rated[-1] <= 100


# --- the models ---------------------------------------------------------------------------------
def test_classifier_chances_add_up():
    features = np.random.default_rng(0).normal(size=(3, 768)).astype("float32")
    assert np.allclose(Classifiers().chances("category", features).sum(axis=1), 1)


@pytest.mark.parametrize("question", ["outfit", "pieces"])
def test_style_vectors_have_length_one(question):
    features = np.random.default_rng(0).normal(size=(4, 768)).astype("float32") / 768 ** 0.5
    for side in ("left", "right"):
        vectors = Matcher().embed(question, side, features)
        assert vectors.shape == (4, 128) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)


def test_completing_a_look_never_offers_clothes_already_worn():
    from ui import engine
    from ui.components import GROUPS
    offered = sum(GROUPS.values(), [])
    assert set(offered) == {"Shoes", "Bags", "Jackets & Coats", "Earrings", "Necklaces", "Sunglasses"}
    m = engine.load()
    assert engine.pool_size() == sum(int((m.show & (m.category == c)).sum()) for c in offered) < m.show.sum()


def test_trousers_are_never_suggested_or_rated_with_a_dress():
    from ui import engine
    from ui.components import ITEM_NAMES
    m = engine.load()
    style = m.matcher.embed("outfit", "left", np.random.default_rng(1).normal(size=(1, 768)).astype("float32") / 768 ** 0.5)[0]
    dress, separates = {"style": style, "bottom": "dress"}, {"style": style, "bottom": ""}
    trousers, shoes = (engine.recommend(separates, [c], 1)[0]["id"] for c in ("Pants", "Shoes"))
    assert {p["category"] for p in engine.recommend(dress, list(ITEM_NAMES), 2)}.isdisjoint({"Tops", "Pants", "Skirts", "Shorts"})
    look = engine.judge_look(dress, [trousers, shoes])
    assert look["fit"][trousers] == 0 and look["clash"] == {trousers} and look["fit"][shoes] > 0
    assert engine.judge_look(separates, [trousers, shoes])["clash"] == set()


@pytest.mark.parametrize("worn", ["jeans", "trousers", "skirt", "shorts"])
def test_a_second_bottom_is_never_suggested_or_rated_well(worn):
    from ui import engine
    from ui.components import ITEM_NAMES
    m = engine.load()
    outfit = {"style": m.outfit[0], "bottom": worn}
    assert {p["category"] for p in engine.recommend(outfit, list(ITEM_NAMES), 2)} == set(ITEM_NAMES) - {"Pants", "Skirts", "Shorts"}
    bottoms = [m.ids[(m.category == c) & m.show][0] for c in ("Pants", "Skirts", "Shorts")]
    assert engine.judge_look(outfit, bottoms)["fit"] == dict.fromkeys(bottoms, 0.0)


def test_clothes_that_clash_are_not_rated_well_together():
    from ui import engine
    m = engine.load()
    outfit = {"style": m.outfit[0], "bottom": ""}
    skirt, trousers = (m.ids[(m.category == c) & m.show][0] for c in ("Skirts", "Pants"))
    long_top, short_top = (m.ids[(m.category == "Tops") & m.show & ((m.cut == "long top") == is_long)][0] for is_long in (True, False))
    look = engine.judge_look(outfit, [skirt, trousers])
    assert look["together"] == {} and look["doubled"] == ["bottom half"]
    look = engine.judge_look(outfit, [skirt, long_top])
    assert look["hidden"] == [(long_top, skirt)] and look["together"] == {skirt: 0, long_top: 0}
    for pieces in ([skirt, short_top], [trousers, long_top]):
        look = engine.judge_look(outfit, pieces)
        assert look["hidden"] == [] and len(look["together"]) == 2


def test_a_long_top_is_never_suggested_or_rated_well_with_a_skirt_you_wear():
    from ui import engine
    m = engine.load()
    long_top = m.ids[(m.cut == "long top") & m.show][0]
    skirt = {"style": m.outfit[m.row[long_top]], "bottom": "skirt"}      # the top's own style, so it would come first
    assert long_top not in {p["id"] for p in engine.recommend(skirt, ["Tops"], 300)}
    assert engine.judge_look(skirt, [long_top])["fit"][long_top] == 0


@pytest.mark.parametrize("seen,said", [(["jeans", "t-shirt", "hat"], "In your photo: jeans, a T-shirt and a hat."),
                                       (["dress", "knit", "no layer"], "In your photo: a dress or jumpsuit."), (["no hat"], "")])
def test_what_the_app_says_it_sees(seen, said):
    from ui.components import what_i_see
    assert what_i_see(seen) == said


def test_only_the_best_pair_of_skinny_jeans_is_suggested():
    from ui import engine
    m = engine.load()
    style = m.outfit[0]
    skinny = m.ids[m.cut == "skinny jeans"]
    picks = [p for p in engine.recommend({"style": style, "bottom": ""}, ["Pants"], 200) if p["id"] in skinny]
    assert [p["id"] for p in picks] == [max(skinny, key=lambda i: m.outfit[m.row[i]] @ style)]


def test_example_look_is_seen_as_a_dress():
    from ui import engine
    with Image.open("assets/example_outfit.jpg") as photo:
        assert engine.read_outfit(photo.convert("RGB"))["bottom"] == "dress"


# --- a whole look ------------------------------------------------------------------------------
def test_doubled_places():
    assert doubled_places(["Bags", "Shoes"]) == []
    assert doubled_places(["Bags", "Bags", "Shoes"]) == ["bag"]
    assert doubled_places(["Pants", "Skirts"]) == ["bottom half"]


# --- catalogue ----------------------------------------------------------------------------------
def test_hand_labelled_mens_and_kids_items_are_hidden():
    catalogue = pd.read_csv(MODEL_DIR / "catalogue.csv", index_col="product")
    labels = pd.read_csv(MODEL_DIR / "product_labels.csv", index_col="product")
    assert not catalogue.loc[labels.index[labels["audience"] != "women"], "show"].any()


def test_a_damaged_vision_model_is_never_kept(monkeypatch, tmp_path):
    class Reply(io.BytesIO):
        raise_for_status = staticmethod(lambda: None)
        iter_content = staticmethod(lambda size: [b"not the model"])
    monkeypatch.setattr(features, "VISION_MODEL", tmp_path / "model.onnx")
    monkeypatch.setattr(features.requests, "get", lambda *a, **k: Reply())
    with pytest.raises(OSError):
        features.download_vision_model()
    assert not list(tmp_path.iterdir())


def test_a_denim_jacket_is_not_called_denim_twice():
    from ui.components import piece_name
    assert piece_name({"colour": "Denim", "item": "Denim jacket"}) == "Denim jacket"
    assert piece_name({"colour": "Navy", "item": "Bag"}) == "Navy bag"
