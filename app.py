"""Your AI Stylist: upload an outfit, get the pieces that complete the look.

Privacy by design:
- the photo is read into memory only: never written to disk, never logged, never used for training
- location and phone metadata (EXIF) is stripped the moment the image is opened
- no outside AI service: everything runs inside this app
- results are not cached between visitors
"""

import io
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# oneDNN makes single-image ResNet calls very slow on some CPUs (about 70 s instead of 0.4 s).
# Must be set before TensorFlow is imported.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import numpy as np
import requests
import streamlit as st
from PIL import Image

from stylist.config import MODEL_DIR, image_url
from stylist.features import extract, load_resnet, safe_open
from stylist.model import load_scorer
from stylist.recommend import Recommender

st.set_page_config(page_title="Your AI Stylist", page_icon="💗", layout="centered")

EMOJI = {"Shoes": "👟", "Bags": "👜", "Earrings": "💎", "Necklaces": "📿", "Sunglasses": "🕶️",
         "Jackets & Coats": "🧥", "Tops": "👚", "Pants": "👖", "Skirts": "👗", "Shorts": "🩳"}
SURPRISE = "✨ Surprise me"
MAX_MB = 10
# A few outfits from the dataset's test set, fetched from Pinterest only when someone clicks.
EXAMPLES = ["9346d8e6fcb854c784f5eaa2c3dbcc1b"]   # a test-set mirror selfie (face hidden by the phone)

st.markdown("""
<style>
.stApp { background: linear-gradient(180deg, #FFF1F5 0%, #FFF8F2 60%, #FFFFFF 100%); }
html, body, [class*="css"], .stMarkdown, p, label { font-family: "Quicksand", "Nunito", "Segoe UI", sans-serif; color: #4A2B3D; }
h1, h2, h3 { font-family: "Playfair Display", Georgia, serif !important; color: #5B2A48 !important; }
.hero { text-align: center; padding: 0.5rem 0 0.2rem; }
.hero h1 { font-size: 2.6rem; margin-bottom: 0.2rem; }
.hero p { font-size: 1.05rem; color: #8A5A73; }
.step { background: #FFFFFFCC; border-radius: 22px; padding: 1.1rem 1.3rem 0.6rem; margin: 0.9rem 0;
        box-shadow: 0 6px 22px rgba(214, 120, 160, 0.12); border: 1px solid #F8D7E3; }
.step h3 { margin: 0 0 0.4rem; font-size: 1.3rem; }
.privacy { background: #FDF0F5; border-radius: 14px; padding: 0.6rem 0.9rem; font-size: 0.88rem; color: #7A4A63; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 14px; margin-top: 0.6rem; }
.card { background: white; border-radius: 18px; overflow: hidden; box-shadow: 0 4px 14px rgba(214, 120, 160, 0.15);
        transition: transform .18s ease, box-shadow .18s ease; border: 1px solid #F8E1EA; }
.card:hover { transform: translateY(-4px); box-shadow: 0 10px 24px rgba(214, 120, 160, 0.25); }
.card img { width: 100%; height: 170px; object-fit: contain; background: #FFFFFF; padding: 6px; box-sizing: border-box; display: block; }
.card .meta { padding: 0.5rem 0.7rem 0.7rem; }
.card .cat { font-size: 0.8rem; color: #A0708A; }
.card .match { font-weight: 700; color: #D6457A; font-size: 0.95rem; }
.stButton > button, .stDownloadButton > button { border-radius: 999px !important; border: 1px solid #E58FA8 !important;
        background: #FFE4EE !important; color: #6B2C4C !important; font-weight: 600; }
.stButton > button:hover { background: #FFD0E1 !important; }
.foot { text-align: center; font-size: 0.78rem; color: #A0708A; margin-top: 2rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Waking up your stylist... ✨")
def load():
    resnet = load_resnet()
    scorer = load_scorer()
    cat = np.load(MODEL_DIR / "catalog.npz", allow_pickle=True)
    extract(resnet, [Image.new("RGB", (224, 224), "white")])   # warm-up, so the first visitor doesn't wait
    return resnet, Recommender(scorer), {k: cat[k] for k in cat.files}


def recommend(img, categories, per_category):
    """Score the outfit against every product in the chosen categories."""
    g, r = extract(resnet, [img])
    s, R = rec.embed_scene(g[0], rec.compress_regions(r)[0])
    picks = []
    for c in categories:
        idx = np.where(catalog["categories"] == c)[0]
        scores = rec.score(s, R, catalog["P"][idx].astype("float32"), catalog["Q"][idx].astype("float32"))[0]
        order = np.argsort(-scores)
        for rank, j in enumerate(order[:per_category], 1):
            picks.append((catalog["ids"][idx[j]], c, rank, len(idx), scores[j]))
    return picks


def cards(picks):
    html = "".join(
        f'<div class="card"><img src="{image_url(pid, "474x")}" loading="lazy" referrerpolicy="no-referrer" alt="{c}">'
        f'<div class="meta"><div class="cat">{EMOJI.get(c, "✨")} {c}</div>'
        f'<div class="match">💗 #{rank} of {pool:,}</div></div></div>'
        for pid, c, rank, pool, _ in picks)
    st.markdown(f'<div class="grid">{html}</div>', unsafe_allow_html=True)


resnet, rec, catalog = load()
all_categories = sorted(set(catalog["categories"].tolist()), key=lambda c: list(EMOJI).index(c) if c in EMOJI else 99)

st.markdown('<div class="hero"><h1>✨ Your AI Stylist</h1>'
            '<p>Show me your outfit, and I\'ll find the pieces that complete the look.</p></div>', unsafe_allow_html=True)

# Step 1
st.markdown('<div class="step"><h3>1 · Show me your outfit 📸</h3></div>', unsafe_allow_html=True)
upload = st.file_uploader("Upload a photo of your outfit (JPG or PNG, up to 10 MB)", type=["jpg", "jpeg", "png"])
st.markdown('<div class="privacy">🔒 <b>Your photo stays private.</b> It is processed in memory, never saved, '
            'never used for training, and gone when you close this page. Location and phone details hidden in '
            'photos are removed straight away.</div>', unsafe_allow_html=True)
use_example = st.button("👗 No photo handy? Try an example outfit")
if use_example:
    st.session_state["example"] = EXAMPLES[0]
if upload is not None:
    st.session_state.pop("example", None)

img = None
try:
    if upload is not None:
        if upload.size > MAX_MB * 1024 * 1024:
            st.error(f"That photo is a little too big 💕 Please use one under {MAX_MB} MB.")
        else:
            img = safe_open(io.BytesIO(upload.getvalue()))
    elif "example" in st.session_state:
        data = requests.get(image_url(st.session_state["example"], "474x"), timeout=20).content
        img = safe_open(io.BytesIO(data))
except Exception:
    st.error("Hmm, that file didn't open 💕 Try a JPG or PNG photo.")

if img is not None:
    st.image(img, caption="Your outfit", width=260)

    # Step 2
    st.markdown('<div class="step"><h3>2 · What\'s missing? 💭</h3></div>', unsafe_allow_html=True)
    options = [SURPRISE] + [f"{EMOJI.get(c, '')} {c}" for c in all_categories]
    chosen = st.pills("Pick one or more", options, selection_mode="multi", default=[SURPRISE])
    chosen = chosen or [SURPRISE]

    # Step 3
    st.markdown('<div class="step"><h3>3 · Your look, completed 💗</h3></div>', unsafe_allow_html=True)
    with st.spinner("Styling... ✨"):
        if SURPRISE in chosen:
            picks = recommend(img, all_categories, per_category=1)
            picks = sorted(picks, key=lambda p: -p[4])[:8]          # best piece from each category, strongest first
        else:
            names = [o.split(" ", 1)[1] for o in chosen]
            picks = recommend(img, names, per_category=8 if len(names) == 1 else 4)
    cards(picks)
    st.caption("💗 #1 of 4,931 means: out of 4,931 items of that kind in the catalogue, this one suits your outfit best.")
    del img   # nothing about the photo is kept after this run

st.markdown('<div class="foot">Made with 💗 by Minahil Siddique · Research demo trained on the Pinterest '
            '"Shop the Look" dataset (Kang et al., CVPR 2019) · Product images load from Pinterest · Not a shop</div>',
            unsafe_allow_html=True)
