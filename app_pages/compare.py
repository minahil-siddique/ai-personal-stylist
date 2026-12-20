import hashlib
import io
from pathlib import Path

import requests
import streamlit as st

from stylist.colours import colour_relation, outfit_colours
from stylist.config import image_url
from stylist.features import safe_open
from stylist.rating import COVERED
from ui import engine
from ui.components import ITEM_NAMES, product_tile, score_bar

MAX_MB, MAX_PIECES = 10, 4
EXAMPLE_OUTFIT = Path("assets/example_outfit.jpg")                  # Unsplash 4tBq5Ur2Q4w, see assets/CREDITS.md
EXAMPLE_PIECES = ["0103afe7f7aca7bab16cf36901bb45ad", "0aa9d87e4a69f91619aa4b8baf1d642c"]   # ripped jeans, navy wide-leg trousers
LETTERS = "ABCD"
RELATIONS = {
    "neutral": "is an easy pairing, because at least one of them is a neutral",
    "tonal": "stays in the same colour family, for a calm, tonal look",
    "complementary": "sits opposite on the colour wheel, so each makes the other stand out",
    "contrast": "is a noticeable contrast, so it reads as a deliberate colour choice",
}


def start_example() -> None:
    st.session_state["cmp_source"] = "example"
    st.session_state["cmp_n"] = st.session_state.get("cmp_n", 0) + 1     # new keys = empty uploaders


def start_upload() -> None:
    st.session_state["cmp_source"] = "upload"


@st.cache_data(show_spinner=False, max_entries=4)
def example_piece(pid: str) -> bytes:
    """Public catalogue photo for the example. Visitors' own photos are never cached."""
    reply = requests.get(image_url(pid, "236x"), timeout=15)
    reply.raise_for_status()
    return reply.content


def read_inputs(outfit_file, piece_files):
    """(outfit, pieces, digest, problems). Every file is checked before anything is analysed."""
    problems, outfit, pieces, seen = [], None, [], hashlib.sha256()
    if st.session_state.get("cmp_source") == "example":
        try:
            blobs = [EXAMPLE_OUTFIT.read_bytes(), *(example_piece(p) for p in EXAMPLE_PIECES)]
        except requests.RequestException:
            return None, [], "", ["The example couldn't load. Check your connection, or upload your own photos."]
        files = list(zip(["outfit", "piece A", "piece B"], blobs))
    else:
        if len(piece_files) > MAX_PIECES:
            problems.append(f"Comparing the first {MAX_PIECES} pieces. Remove one to compare a different set.")
        files = ([("outfit", outfit_file.getvalue())] if outfit_file else [("outfit", None)])
        files += [(f.name, f.getvalue()) for f in piece_files[:MAX_PIECES]]
    for n, (name, blob) in enumerate(files):
        if blob is None:
            continue
        try:
            photo = safe_open(io.BytesIO(blob))
        except Exception:
            problems.append(f"{name} isn't a readable photo. Use a JPG or PNG.")
            continue
        seen.update(hashlib.sha256(blob).digest())
        if n == 0:
            outfit = photo
        else:
            pieces.append(photo)
    return outfit, pieces, seen.hexdigest()[:16], problems


def headline(result: dict) -> str:
    best = result["ranked"][0]
    piece = f"Piece {LETTERS[best['n']]}"
    return f"{piece} suits this outfit better" if result["clear"] else f"Close call, leaning to {piece[0].lower() + piece[1:]}"


def reasons(result: dict, outfit_palette) -> list[str]:
    best, other = result["ranked"][:2]
    a, b = LETTERS[best["n"]], LETTERS[other["n"]]
    lines = []
    if result["outfit"]["bottom"] == "dress" and result["category"] in COVERED["dress"]:
        lines.append("You're wearing a dress in this photo, so neither piece is really needed with it.")
    lines.append(f"Judging by thousands of real outfits, piece {a} is a better match for this one than piece {b}." if result["clear"] else
                 "There's only a small difference between them, so wear the one you feel best in.")
    main = outfit_palette[0]
    if colour_relation(best["hex"], main[1]) != colour_relation(other["hex"], main[1]):     # only worth saying if they differ
        lines.append(f"Piece {a}'s {best['colour'].lower()} with {main[0].lower()} "
                     f"{RELATIONS[colour_relation(best['hex'], main[1])]}.")
    lines.append(f"How sure is this? Answers like this are right about {result['right'] * 10:.0f} times out of 10. A coin flip would get 5.")
    return lines


n = st.session_state.get("cmp_n", 0)
input_col, board_col = st.columns([5, 7], gap="large")
with input_col:
    with st.container(key="hero_small"):
        st.title("Which one suits it better?")
        st.markdown("Can't choose between two pairs of jeans? Upload your outfit and the pieces you own, "
                    "and see which one goes better.")
    outfit_file = st.file_uploader("1. The outfit you'd wear it with", type=["jpg", "jpeg", "png"], key=f"cmp_outfit_{n}",
                                   on_change=start_upload, help=f"A full-length photo, up to {MAX_MB} MB.")
    piece_files = st.file_uploader(f"2. Two to {MAX_PIECES} pieces of the same kind", type=["jpg", "jpeg", "png"],
                                   key=f"cmp_pieces_{n}", accept_multiple_files=True, on_change=start_upload,
                                   help="One piece per photo. Lay it flat or hang it against a plain wall.")
    st.button("Try it with an example", icon=":material/styler:", key="cmp_example", on_click=start_example)
    st.caption(":material/lock: Your photos stay private. They're never saved, and they're gone when you close the page.")

outfit, pieces, digest, problems = read_inputs(outfit_file, piece_files)
missing = []
if outfit is None:
    missing.append("a photo of the outfit in box 1")
if len(pieces) < 2:
    missing.append("two pieces in box 2" if not pieces else "one more piece in box 2")
if missing and (outfit or pieces):
    input_col.warning(f"Still needed: {' and '.join(missing)}. Each piece is checked against your outfit, "
                      "so all the photos are needed.", icon=":material/info:")

with board_col, st.container(key="panel", gap="medium"):
    for p in problems:
        st.warning(p, icon=":material/info:")
    if outfit is None or len(pieces) < 2:
        st.header("Your comparison")
        st.markdown(f"Add {' and '.join(missing)}, and the answer appears here.")
        added = [p for p in (outfit, *pieces) if p is not None]
        if added:
            with st.grid(3, min_column_width=90, gap="medium"):
                for k, photo in enumerate(added):
                    with st.container(key=f"tile_added_{k}"):
                        st.image(photo, width="stretch", alt="Photo you added")
        else:
            with st.container(key="hero_photo"):
                st.image(str(EXAMPLE_OUTFIT), width="stretch",
                         alt="Example outfit: a blush coat with a fur collar over a satin dress, with heels")
    else:
        store = st.session_state.setdefault("cmp_results", {})
        kind_key = f"cmp_kind_{digest}"
        kind = st.session_state.get(kind_key)
        if (digest, kind) not in store:
            with st.spinner("Comparing your pieces"):
                fresh = engine.compare(outfit, pieces, kind)
                fresh["alternatives"] = engine.recommend(fresh["outfit"], [fresh["category"]], per_category=3)
                fresh["palette"] = outfit_colours(outfit)
            store.clear()     # keep only the current comparison
            store[(digest, kind)] = store[(digest, fresh["category"])] = fresh
        result = store[(digest, kind)]

        st.header(headline(result))
        winner = result["ranked"][0]["n"] if result["clear"] else None
        with st.grid(len(pieces), min_column_width=115, gap="medium"):
            for o in result["options"]:
                with st.container(gap="xsmall"):
                    with st.container(key=f"tile_own_{o['n']}"):
                        st.image(pieces[o["n"]], width="stretch", alt=f"Piece {LETTERS[o['n']]}, {o['colour'].lower()}")
                    tag = '<div class="tag">Better match</div>' if o["n"] == winner else ""
                    st.html(f'<b>Piece {LETTERS[o["n"]]}</b><br><span class="swatch" style="background:{o["hex"]}"></span>'
                            f'<span class="note">{o["colour"]}</span>{score_bar(o["total"])}{tag}')
        kinds = list(ITEM_NAMES)
        st.selectbox("Compared as", kinds, index=kinds.index(result["category"]), key=kind_key,
                     format_func=ITEM_NAMES.get, help="Recognised from your photos. Change it if it's wrong.")

        st.subheader("Why")
        st.markdown("\n".join(f"- {line}" for line in reasons(result, result["palette"])))
        st.caption("Scores are out of 100, and 50 is average.")

        if result["alternatives"]:
            st.subheader("Even better with this outfit")
            st.caption("Do you own something similar?")

            @st.fragment
            def ideas(items: list[dict]) -> None:
                with st.grid(3, min_column_width=90, gap="medium"):
                    for item in items:
                        product_tile(item)

            ideas(result["alternatives"])
