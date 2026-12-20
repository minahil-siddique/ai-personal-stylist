"""Shared look and small building blocks. Colours and fonts live in .streamlit/config.toml;
this file only adds what the theme can't: the product tiles, the results panel and the hero type scale.
Every rule targets a `.st-key-*` class of a container this app creates, never Streamlit internals."""

import streamlit as st

from stylist.config import image_url
from stylist.rating import COVERED

# What completes a look, grouped for shoppers. The model also knows tops, trousers, skirts and shorts, but everyone
# who uploads an outfit already wears those, so they only appear when comparing your own pieces.
GROUPS: dict[str, list[str]] = {
    "Shoes": ["Shoes"],
    "Bags": ["Bags"],
    "Jackets & coats": ["Jackets & Coats"],
    "Jewellery & accessories": ["Earrings", "Necklaces", "Sunglasses"],
}

# What one product of each category is called on its tile.
ITEM_NAMES = {
    "Shoes": "Shoes", "Bags": "Bag", "Jackets & Coats": "Jacket", "Tops": "Top", "Pants": "Trousers",
    "Skirts": "Skirt", "Shorts": "Shorts", "Earrings": "Earrings", "Necklaces": "Necklace",
    "Sunglasses": "Sunglasses",
}

# Jacket types, sorted by eye (models/jacket_types.csv), and what one piece of each is called.
JACKET_TYPES = {"Coats": "Coat", "Blazers": "Blazer", "Leather": "Leather jacket", "Denim": "Denim jacket",
                "Fur": "Fur jacket", "Casual": "Casual jacket", "Cardigans": "Cardigan"}

# How the things recognised in a photo are said. Anything not listed here (such as "no hat") stays unsaid.
SEEN = {"dress": "a dress or jumpsuit", "jeans": "jeans", "trousers": "trousers", "skirt": "a skirt", "shorts": "shorts",
        "blouse or shirt": "a blouse or shirt", "knit": "a knit", "t-shirt": "a T-shirt", "tank or cami": "a sleeveless top",
        "jacket": "a jacket or coat", "cardigan": "a cardigan", "hat": "a hat"}

CSS = """
<style>
/* Camel frame around the whole page, as in the reference. The only rule on a Streamlit class. */
@media (min-width: 900px) { .stApp { border: 18px solid #A98F6C; } }
/* Hero: the one place the type gets loud */
.st-key-hero h1 {
  font-size: clamp(2.6rem, 4.6vw, 4.25rem); line-height: 1.04; letter-spacing: -0.015em;
  font-weight: 600; margin-bottom: 0.4rem;
}
.st-key-hero_small h1 { font-size: clamp(2.2rem, 3.4vw, 3.1rem); line-height: 1.08; font-weight: 500; }
.st-key-hero p, .st-key-hero_small p { font-size: 1.08rem; line-height: 1.6; max-width: 34rem; color: #4A3D33; }

/* Landing photo: large, full-bleed, square-cornered */
.st-key-hero_photo img { width: 100%; aspect-ratio: 4 / 5; object-fit: cover; border-radius: 2px; }
/* The one gold action on each page; black on gold stays readable */
.st-key-example button, .st-key-cmp_example button { background: #C08B47; border-color: #C08B47; color: #13120E; }
.st-key-example button:hover, .st-key-cmp_example button:hover { background: #AD7A39; border-color: #AD7A39; color: #13120E; }

/* The visitor's outfit, framed like a lookbook page */
.st-key-lookbook { background: #DAD6CB; border-radius: 24px; padding: 16px; }
.st-key-lookbook img { max-height: 640px; width: 100%; object-fit: contain; border-radius: 14px; }

/* Your look: two matching boxes under the photo */
[class*="st-key-box_"] { background: #DAD6CB; border-radius: 18px; padding: 20px 22px; }
.verdict-title { font-family: "Bodoni Moda", Georgia, serif; font-weight: 600; font-size: 1.5rem; line-height: 1.2; }

[class*="st-key-row_"] [class*="st-key-tile_mini_"] { border-radius: 12px; padding: 6px; }
[class*="st-key-remove_"] button { color: #6F2B3B; text-decoration: underline; text-underline-offset: 3px; }
.total { margin: 4px 0 8px; } .total .reading b { font-size: 1.5rem; color: #6F2B3B; } .total .track { height: 10px; }
.score { display: flex; align-items: center; gap: 10px; margin-top: 3px; }
.track { flex: 1; height: 8px; border-radius: 4px; background: rgba(30, 27, 23, 0.13); overflow: hidden; }
.fill { height: 100%; border-radius: 4px; background: #6F2B3B; }
.fill.okay { background: #C08B47; } .fill.unusual, .fill.clash { background: #8B8478; }
.reading { min-width: 4.4rem; font-size: 0.9rem; white-space: nowrap; }

/* Results panel, like a stylist's look board */
.st-key-panel {
  background: #FFFDFA; border: 1px solid #C6C4B8; border-radius: 28px; padding: 28px 28px 20px;
  box-shadow: 0 24px 48px -32px rgba(43, 33, 27, 0.28);
}
.st-key-panel h2 { font-size: 2rem; margin: 0; }

/* Product tile: the item alone on a soft light card, no frame around the text */
[class*="st-key-tile_"] { background: #F4F1EC; border-radius: 20px; padding: 18px; }
[class*="st-key-tile_"] img { aspect-ratio: 1 / 1; width: 100%; object-fit: contain; mix-blend-mode: multiply; }
.name { font-size: 1.05rem; font-weight: 500; }
/* The whole tile is the button: its click area is stretched over the piece */
[class*="st-key-piece_"] { position: relative; }
[class*="st-key-piece_"] [class*="st-key-like"], [class*="st-key-piece_"] button { position: static; }
[class*="st-key-piece_"] button::after { content: ""; position: absolute; inset: 0; z-index: 2; cursor: pointer; }
[class*="st-key-piece_on_"] [class*="st-key-tile_"] { box-shadow: 0 0 0 2px #6F2B3B; }
/* Saved: a solid red heart drawn over the icon (Streamlit's icon font only has the outline) */
[class*="st-key-liked_"] button span { color: transparent; }
[class*="st-key-liked_"] button {
  background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='%23C0272D' d='M12 21 3.8 12.9A5.3 5.3 0 0 1 12 6.2a5.3 5.3 0 0 1 8.2 6.7z'/%3E%3C/svg%3E") center / 19px no-repeat;
}
.note { color: #6E5D4E; font-size: 0.9rem; }
.tag { color: #6F2B3B; font-size: 0.9rem; font-weight: 500; margin-top: 0.15rem; }
.swatch { display: inline-block; width: 0.7rem; height: 0.7rem; border-radius: 50%;
          margin-right: 0.4rem; vertical-align: -0.05rem; box-shadow: inset 0 0 0 1px rgba(43, 33, 27, 0.18); }

/* A single, quiet entrance; nothing else animates on its own */
@media (prefers-reduced-motion: no-preference) {
  .st-key-hero, .st-key-hero_photo, .st-key-lookbook, .st-key-panel {
    animation: rise 0.7s cubic-bezier(.2, .7, .2, 1) both;
  }
  .st-key-hero_photo, .st-key-lookbook, .st-key-panel { animation-delay: 0.1s; }
  @keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
}
</style>
"""


def inject_css() -> None:
    st.html(CSS)


def toggle_pick(product: dict) -> None:
    picked: dict = st.session_state.setdefault("picked", {})
    if picked.pop(product["id"], None) is None:
        picked[product["id"]] = product


def what_i_see(seen: list[str]) -> str:
    """'In your photo: jeans, a T-shirt and a hat.' A dress leaves no room for a separate top."""
    tops = ("blouse or shirt", "knit", "t-shirt", "tank or cami")
    names = [SEEN[s] for s in seen if s in SEEN and not ("dress" in seen and s in tops)]
    return f"In your photo: {' and '.join([', '.join(names[:-1]), names[-1]] if len(names) > 1 else names)}." if names else ""


def piece_name(product: dict) -> str:
    colour, item = product["colour"], product["item"]
    return item if item.startswith(colour) else f"{colour} {item.lower()}"       # not "Denim denim jacket"


def score_bar(score: float) -> str:
    """One score as a bar, a number and a plain word, so nobody has to interpret the number. Only a rule gives 0."""
    word = "Great" if score >= 80 else "Good" if score >= 60 else "Okay" if score >= 40 else "Unusual" if score else "Clash"
    return (f'<div class="score"><div class="track"><div class="fill {word.lower()}" style="width:{max(score, 3):.0f}%"></div></div>'
            f'<span class="reading"><b>{score:.0f}</b> {word}</span></div>')


def your_look(picked: dict, look: dict) -> None:
    """The chosen pieces rated against the current outfit and each other, with at most one tip.
    The pieces stay when the photo changes; their outfit ratings are worked out again."""
    fit, together = look["fit"], look["together"]
    outfit = sum(fit.values()) / len(fit)
    combo = sum(together.values()) / len(together) if together else None
    worst_fit = min(fit, key=fit.get)
    odd_one = min(together, key=together.get) if together else None
    clash = [piece_name(picked[p]).lower() for p in look["clash"]]
    covered = [piece_name(picked[p]).lower() for p in look["clash"] if picked[p]["category"] in COVERED[look["bottom"]]]
    if clash:
        title = "Not right for this outfit"
        tip = (f"You're already wearing {SEEN[look['bottom']]}, so you don't need the {' or the '.join(covered)}." if covered else
               f"The {' and the '.join(clash)} would hide your {look['bottom']}. Try a shorter top.")
    elif look["doubled"]:
        title, tip = "Choose between them", f"You've added more than one {look['doubled'][0]}. Remove one of them."
    elif look["hidden"]:
        top, bottom = (piece_name(picked[p]).lower() for p in look["hidden"][0])
        title, tip = "Not right together", f"The {top} is long and hides the {bottom}. Try a shorter top."
    else:
        title = ("An unusual choice for this outfit" if outfit < 45 else "Right for this outfit" if combo is None else
                 "A great look" if outfit >= 80 and combo >= 60 else
                 "A good look" if outfit >= 60 and combo >= 60 else "This look works" if combo >= 45 else
                 "Suits the outfit, but an unusual mix")
        tip = (f"People don't often wear a piece like the {piece_name(picked[worst_fit]).lower()} with this kind of outfit. If you love it, keep it." if fit[worst_fit] < 40 else
               f"The {piece_name(picked[odd_one]).lower()} is the most unusual with the rest. If you love it, keep it."
               if len(together) > 2 and together[odd_one] < 40 else "")
    right = min(look["accuracy"][q] for q in (("outfit", "pieces") if together else ("outfit",)))
    with st.container(key="verdict"):
        st.html(f'<div class="verdict-title">{title}</div>' + (f"<div>{tip}</div>" if tip else ""))
        rating_box("outfit", "With this outfit", outfit, fit, picked, removable=True)
        if together:
            rating_box("pieces", "With each other", combo, together, picked)
        st.caption("The score is how well a piece matches, out of 100. 50 is average, and a low score means unusual, not wrong. "
                   f"Right about {right * 10:.0f} times out of 10, so trust your own taste too.")


def rating_box(key: str, title: str, total: float, scores: dict, picked: dict, removable: bool = False) -> None:
    """One question, one box: the overall score on top, then every piece with its own bar."""
    with st.container(key=f"box_{key}", gap="small"):
        st.html(f'<div class="verdict-title">{title}</div><div class="total">{score_bar(total)}</div>')
        for pid, score in scores.items():
            piece = picked[pid]
            with st.container(key=f"row_{key}_{pid}", horizontal=True, vertical_alignment="center", gap="small", wrap=False):
                with st.container(key=f"tile_mini_{key}_{pid}", width=56):
                    st.image(image_url(pid, "236x"), width="stretch", alt=piece_name(piece))
                st.html(f'<span class="name">{piece_name(piece)}</span>{score_bar(score)}', width="stretch")
                if removable:
                    st.button("Remove", key=f"remove_{pid}", type="tertiary", on_click=toggle_pick, args=(piece,))
        if removable and len(scores) > 1:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.button("Remove all", key="remove_all", type="tertiary", on_click=picked.clear)


def product_tile(product: dict, tag: str | None = None) -> None:
    """One recommended product, laid out like the reference look boards: the item on a soft tile, then
    its name, a heart and its colour. The heart's click area covers the whole tile."""
    pid, colour, hexcode = product["id"], product["colour"], product["hex"]
    liked = pid in st.session_state.get("picked", {})
    item = product["item"]
    with st.container(key=f"{'piece_on' if liked else 'piece'}_{pid}", gap="xsmall"):
        with st.container(key=f"tile_{pid}"):
            st.image(image_url(pid, "236x"), width="stretch", alt=f"{colour} {item.lower()}")
        with st.container(key=f"name_{pid}", horizontal=True, vertical_alignment="center", gap="small", wrap=False):
            st.html(f'<span class="name">{item}</span>', width="stretch")
            st.button("", key=f"{'liked' if liked else 'like'}_{pid}", icon=":material/favorite:",
                      type="tertiary", help="Remove from your look" if liked else "Add to your look",
                      on_click=toggle_pick, args=(product,))
        st.html(f'<span class="swatch" style="background:{hexcode}"></span>'
                f'<span class="note">{colour}</span>'
                + (f'<div class="tag">{tag}</div>' if tag else ""))
