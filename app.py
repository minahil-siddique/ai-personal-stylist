"""AI Stylist: upload an outfit, get the pieces that complete the look.

Privacy by design:
- the photo is read into memory only: never written to disk, never logged, never used for training
- location and phone metadata (EXIF) is stripped the moment the image is opened
- no outside AI service: everything runs inside this app
- results are kept only for the current browser session
"""

import streamlit as st

from ui.components import inject_css

st.set_page_config(page_icon=":material/checkroom:", layout="wide")
inject_css()
st.logo("assets/logo.svg", size="large")

page = st.navigation(
    [
        st.Page("app_pages/style.py", title="Style my outfit", icon=":material/styler:", default=True,
                help="Upload a photo of your outfit and get shoes, bags, jackets and jewellery that complete it."),
        st.Page("app_pages/compare.py", title="Compare my pieces", icon=":material/compare_arrows:",
                help="Upload an outfit and two or more pieces you own, and see which one suits it better."),
        st.Page("app_pages/about.py", title="How it works", icon=":material/insights:",
                help="The model behind the recommendations, how it was tested, and what it can't do."),
    ],
    position="sidebar",
)

with st.sidebar:
    st.space("stretch")
    st.caption("Built by Minahil Siddique  \n[Source on GitHub](https://github.com/minahil-siddique/ai-personal-stylist)")

page.run()
