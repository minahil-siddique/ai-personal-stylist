import json

import plotly.graph_objects as go
import streamlit as st

from stylist.config import REPORT_DIR

results, training, catalogue = (json.loads((REPORT_DIR / f"{name}.json").read_text()) for name in ("results", "training", "catalogue"))
outfit, pieces, two = results["outfit"], results["pieces"], results["two_pieces"]
model, popular, chance = (outfit[m]["HR@10"] * 100 for m in ("Matching model", "Most popular", "Random"))

with st.container(key="hero"):
    st.title("How it works")
    st.markdown("The AI Stylist learned what goes with what by studying thousands of real outfit photos from Pinterest. "
                "It uses that to suggest pieces for yours.")

st.space("medium")
steps_col, chart_col = st.columns([5, 6], gap="large")

with steps_col:
    st.subheader("What happens to your photo")
    st.markdown(
        "1. **It looks at your outfit.** The style, the colours, and what you're already wearing.\n"
        "2. **It compares.** Every piece in the collection gets a score for how well it goes with what you're wearing.\n"
        "3. **It shows you the best ones.** The highest scores come first. You choose what you like, and it tells you "
        "whether your choices go together."
    )

with chart_col:
    st.subheader("Does it really work?")
    st.markdown(f"To test it, a piece someone really wore was mixed in with 99 others. The AI Stylist put the right one in its "
                f"top 10 about **{model:.0f} times out of 100**. Picking at random manages {chance:.0f}.")
    names, values = ["Picking at random", "Suggesting what's popular", "AI Stylist"], [chance, popular, model]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker=dict(color=["#C6C4B8", "#C08B47", "#6F2B3B"]),
        text=[f"{v:.0f}" for v in values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: right %{x:.0f} times out of 100<extra></extra>",
    ))
    fig.update_layout(
        height=190, margin=dict(l=0, r=40, t=10, b=10), showlegend=False, bargap=0.35,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Jost, sans-serif", size=14, color="#1E1B17"),
        xaxis=dict(visible=False, range=[0, max(values) * 1.2]), yaxis=dict(ticks="", automargin=True),
    )
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key="hr10",
                    alt=f"The AI Stylist finds the right piece {model:.0f} times out of 100, suggesting what's popular "
                        f"{popular:.0f}, and picking at random {chance:.0f}.")

st.space("medium")
limits_col, privacy_col = st.columns(2, gap="large")
with limits_col:
    st.subheader("Good to know")
    st.markdown(
        "- It's like a friend's opinion: helpful, but not always right. Your own taste comes first.\n"
        f"- When you compare two pieces, it's right between {two['close'] * 10:.0f} and "
        f"{two['clear'] * 10:.0f} times out of 10. It tells you when it's a close call.\n"
        "- It can't see how clothes will fit your body.\n"
        "- It shows women's clothes only for now."
    )
with privacy_col:
    st.subheader("Your photos stay private")
    st.markdown(
        "- They're never saved, and they're gone when you close the page.\n"
        "- Hidden details, like where a photo was taken, are removed straight away.\n"
        "- They aren't sent to any other AI company."
    )

st.space("medium")
with st.expander("Technical details", icon=":material/insights:"):
    final, best = training["outfit"]["final"], next(g for g in training["outfit"]["grid"] if g["name"] == training["outfit"]["chosen"])
    belongs, worn, shown = outfit["belongs"], catalogue["bottom"], catalogue["catalogue"]
    st.markdown(f"""
**The matching model.** A two-tower neural network, trained for this project on real outfits. It answers two questions: does this piece
go with this outfit, and do these two pieces go together? For every right answer it had to beat 32 other pieces of the same kind.
It reads photos through Marqo-FashionSigLIP, an open vision model that knows fashion. The piece is hidden in its own outfit photo
during training, so the model learns what goes with an outfit and not what is already in it.

| {results['test_outfits']:,} unseen outfits, each right piece hidden among 99 of its kind | Right piece in the top 10 |
|---|---:|
| Random | {chance:.1f}% |
| Looks alike (vision model only) | {outfit['Looks alike (vision model only)']['HR@10']:.1%} |
| Most popular | {popular:.1f}% |
| **Matching model** | **{model:.1f}%** |

**Does this piece belong, yes or no?** Accuracy {belongs['accuracy']:.1%}, precision {belongs['precision']:.1%}, recall
{belongs['recall']:.1%}, F1 {belongs['f1']:.1%}, with as many wrong pieces as right ones.

**Tuning.** Grid search over {len(training['outfit']['grid'])} settings with 5-fold cross-validation. The chosen one finds the right piece for
{best['unseen_mean']:.1%} of unseen outfits (give or take {best['unseen_std']:.1%}). In the final training: {final['train_hr10']:.1%} on outfits it
learned from, {final['val_hr10']:.1%} on validation outfits.

**Scores out of 100** are measured chances: how often a piece ranked that high beats a random one as the piece really worn. 50 is no better
than a guess.

**Two pieces of a kind.** Right {two['clear']:.1%} of the time when the lead is clear ({two['share_clear']:.0%} of cases), {two['close']:.1%} when it's close.

**Pieces with each other.** The piece really worn beats a random one {two['pieces']:.1%} of the time.

**What you're wearing.** Four small classifiers read the photo: what is worn below (accuracy {worn['accuracy']:.1%}, F1 {worn['macro_f1']:.1%}),
the top ({catalogue['top']['accuracy']:.1%}), the layer over it ({catalogue['layer']['accuracy']:.1%}) and a hat ({catalogue['hat']['accuracy']:.1%}).
They're cross-validated on {worn['labelled']:,} outfits labelled by hand. The app names only what it is sure enough about to be right 9 times in 10.

**Catalogue.** {shown['products']:,} products were checked for size, blur, background, duplicates and wrong labels. Classifiers tuned by grid
search then kept women's pieces (F1 {catalogue['audience']['macro_f1']:.1%}) photographed on their own (F1 {catalogue['shown']['macro_f1']:.1%}).
{shown['shown']:,} pieces are shown, and all clothing was also checked by eye.
""")

st.space("large")
st.caption("Learned from the Pinterest Shop the Look dataset (Kang et al., \"Complete the Look\", CVPR 2019), for research use. "
           "Product photos belong to their owners.")
