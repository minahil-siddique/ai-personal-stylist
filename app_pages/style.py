import hashlib
import io
import time
from pathlib import Path

import streamlit as st

from stylist.features import safe_open
from ui import engine
from ui.components import GROUPS, JACKET_TYPES, product_tile, what_i_see, your_look

MAX_MB = 10
EVERYTHING = "Everything"
PAGE = 9          # pieces shown at a time
MAX_PIECES = 36   # pieces kept per category view
EXAMPLE = Path("assets/example_outfit.jpg")   # Unsplash 4tBq5Ur2Q4w, see assets/CREDITS.md


def set_photo(data: bytes | None) -> None:
    """Switch to a new photo, or to none. A new uploader key empties the upload box every time."""
    if data is None:
        st.session_state.pop("picked", None)
    st.session_state["photo"] = data         # in this visitor's memory only, never on disk
    st.session_state["photo_error"] = None
    st.session_state["upload_n"] = st.session_state.get("upload_n", 0) + 1


def take_upload() -> None:
    """Check an uploaded file first; the current photo stays until the new one is known to be good."""
    upload = st.session_state.get(upload_key())
    if upload is None:
        return
    try:
        if upload.size > MAX_MB * 1024 * 1024:
            raise OverflowError
        small = io.BytesIO()
        safe_open(upload).save(small, "JPEG", quality=95)     # a light copy, so many visitors fit in memory
        set_photo(small.getvalue())
    except OverflowError:
        st.session_state["photo_error"] = f"This photo is over {MAX_MB} MB. Upload a smaller JPG or PNG."
    except Exception:
        st.session_state["photo_error"] = "This file isn't a readable image. Upload a JPG or PNG photo."


def upload_key() -> str:
    return f"upload_{st.session_state.get('upload_n', 0)}"


def photo_controls(compact: bool) -> None:
    if compact:
        st.button("Remove photo", icon=":material/delete:", key="clear_photo", on_click=set_photo, args=(None,))
    st.file_uploader("Use a different photo" if compact else "Outfit photo", type=["jpg", "jpeg", "png"], key=upload_key(),
                     on_change=take_upload, help=f"JPG or PNG, up to {MAX_MB} MB. Full-length photos work best.")
    if not compact:
        st.button("Style the example look", icon=":material/styler:", key="example", on_click=set_photo,
                  args=(EXAMPLE.read_bytes(),))
    if error := st.session_state.get("photo_error"):
        st.error(error, icon=":material/error:")
    st.caption(":material/lock: Your photo stays private. It's never saved, and it's gone when you close the page.")


data = st.session_state.get("photo")
img = safe_open(io.BytesIO(data)) if data else None

page = st.empty()
if st.session_state.get("had_photo", False) != (img is not None):
    page.empty()          # clear the other layout first, so none of it lingers while the model works
    time.sleep(0.1)
st.session_state["had_photo"] = img is not None
if img is None:
    # Landing: the promise on the left, an editorial example on the right
    copy_col, photo_col = page.container().columns([6, 5], gap="large", vertical_alignment="center")
    with copy_col:
        with st.container(key="hero"):
            st.title("Complete the look")
            st.markdown("Upload a photo of what you're wearing and get shoes, bags, jackets and jewellery "
                        "that go with it.")
        photo_controls(compact=False)
    with photo_col:
        with st.container(key="hero_photo"):
            st.image(str(EXAMPLE), width="stretch", alt="Example look: a blush coat with a fur collar over a satin dress, with heels")
else:
    photo_col, board_col = page.container().columns([5, 7], gap="large")
    with photo_col:
        with st.container(key="lookbook"):
            st.image(img, width="stretch", alt="Your outfit")
        seen_slot = st.empty()
        look_slot = st.container()     # filled below, once the outfit has been read
        photo_controls(compact=True)

    with board_col, st.container(key="panel", gap="medium"):
        st.header("Your look, completed")
        choice = st.pills("Category", [EVERYTHING, *GROUPS], default=EVERYTHING, required=True,
                          key="choice", label_visibility="collapsed")

        jacket_type = None
        if choice == "Jackets & coats":
            jacket_type = st.pills("What kind?", list(JACKET_TYPES), key="jacket_type", wrap=True,
                                   help="Pick one, or leave it open to see all jackets and coats.")
        view = (choice, jacket_type)

        # Results are kept for this browser session only, so saving a piece doesn't re-run the model.
        digest = hashlib.sha256(data).hexdigest()[:16]
        state = st.session_state.get("style", {})
        if state.get("digest") != digest:
            with st.spinner("Finding pieces that match"):
                state = {"digest": digest, "outfit": engine.read_outfit(img), "picks": {}, "shown": {}}
            st.session_state["style"] = state      # only style numbers are kept, never the photo
        if view not in state["picks"]:
            cats = sum(GROUPS.values(), []) if choice == EVERYTHING else GROUPS[choice]
            # The best of each kind come first, then the second best of each kind, and so on
            state["picks"][view] = sorted(engine.recommend(state["outfit"], cats, MAX_PIECES // len(cats) + 1, jacket_type),
                                            key=lambda p: (p["rank"] if choice == EVERYTHING else 0, -p["score"]))[:MAX_PIECES]
        if seen := what_i_see(state["outfit"]["seen"]):
            seen_slot.caption(seen)
        picks, shown = state["picks"][view], state["shown"].get(view, PAGE)

        st.caption(f"These are the best choices for your outfit, out of {engine.pool_size():,} pieces. Tap the ones you like.")

        if picks:
            # Tiles are keyed by product, so a new pick never briefly shows the previous picture.
            with st.grid(3, min_column_width=115, gap="medium"):
                for n, p in enumerate(picks[:shown]):
                    product_tile(p, tag="Best match" if n == 0 else None)
            if shown < len(picks):
                st.button("Show more pieces", key="more", on_click=state["shown"].update, args=({view: shown + PAGE},))
        else:
            st.info("There's nothing to show here yet. Try another category.", icon=":material/info:")
    picked = st.session_state.get("picked", {})
    if picked:
        with look_slot:
            your_look(picked, engine.judge_look(state["outfit"], list(picked)))

st.space("large")
st.caption("This is a demo, not a shop. Product photos come from Pinterest and belong to their owners. "
           "Example photo from Unsplash.")

# The page is already on screen; on a cold start, load the model now so the first photo is quick
if img is None:
    engine.load()
