# ✨ AI Personal Stylist: "Complete the Look"

Upload a photo of your outfit and get the products that complete it: the shoes, bag, earrings or jacket that go with what you're wearing.

**Live demo:** _coming soon_ · **Stack:** Python, TensorFlow/Keras, ResNet-50, scikit-learn, Streamlit

![The app: upload an outfit, pick what is missing, see the pieces that complete the look](docs/app_home.jpg)

## How it works

1. **See the style.** A ResNet-50 network pre-trained on ImageNet turns the outfit photo into style features: one vector for the whole look, and a 7×7 grid of vectors for its parts.
2. **Compare with every product.** A compatibility model scores each product in the catalogue two ways:
   - **Global:** does the product match the outfit's overall style?
   - **Local:** attention finds the parts of the outfit that matter for this product (the trousers and bag when judging shoes, say) and compares the product with those.
3. **Rank.** The top-K products in the chosen categories are shown as "complete the look" suggestions.

The approach follows *Complete the Look: Scene-based Complementary Product Recommendation* (Kang et al., CVPR 2019), trained here on a 10,000-outfit subset of the paper's Pinterest data on a laptop CPU.

### The key trick: hide the product during training

In the training data every product appears *inside* its own outfit photo. A model trained on the raw photos just learns to find the same item again. So the product's bounding box is greyed out before the photo is processed. The model never sees the product it's asked about, which forces it to learn what **goes with** an outfit rather than what **looks like** it.

## Results

Test set: 1,000 outfits never seen in training, 2,557 outfit–product pairs. For each pair, the real product is hidden among 99 others and the model must rank all 100.

**Main test (hard):** the 99 others are from the **same category**. The model has to pick the right pair of shoes out of 100 shoes.

| Method | Hit Rate@1 | Hit Rate@5 | **Hit Rate@10** | NDCG@10 | AUC |
|:--|--:|--:|--:|--:|--:|
| Random | 1.2% | 4.5% | 10.0% | 0.046 | 0.500 |
| Most popular | 7.5% | 15.3% | 20.0% | 0.130 | 0.361 |
| Visual similarity (ResNet) | 2.2% | 7.7% | 13.8% | 0.069 | 0.540 |
| Model, global score only | 5.1% | 15.0% | 23.6% | 0.129 | 0.628 |
| **Model, global + local** | **7.3%** | **17.9%** | **26.0%** | **0.153** | **0.652** |

![Hit rate by method](reports/figures/01_hit_rate_by_method.png)

**Catalogue coverage** (the share of products that ever appear in a top-10 list across the test outfits): **39.3%** for the model, against **0.6%** for "most popular".

### What the numbers say

- **Hit Rate@10 is the main metric.** A shopper looks at a handful of suggestions, so what matters is whether the right item is among them. The model gets it into the top 10 out of 100 for **26%** of outfits: 2.6× random and 1.9× plain visual similarity.
- **Looking alike is not the same as going together.** Visual similarity barely beats random. A model that recommends products resembling the outfit isn't a stylist. Learning compatibility is the hard part.
- **The local (attention) score helps.** Adding it to the global score lifts Hit Rate@10 from 23.6% to 26.0% and Hit Rate@1 from 5.1% to 7.3%.
- **"Most popular" is a trap.** It hits often because a few products appear in many outfits, but it shows everyone the same items (0.6% catalogue coverage), and it can never suggest a new product: its AUC of 0.36 is *worse than random* because new items score zero. The model covers 39% of the catalogue.

By category, Hit Rate@10 ranges from 16% (skirts) to 30% (pants):

![Hit rate by category](reports/figures/02_hit_rate_by_category.png)

### Honest limits

- **Smaller than the paper.** This uses 10,000 of the dataset's 29,438 outfits and a frozen ResNet-50 (no fine-tuning), trained on a laptop CPU. The paper trains on the full data with more compute and reports stronger scores. These results are a solid, honest baseline, not state of the art.
- **"Most popular" still wins on Hit Rate@1** (7.5% vs 7.3%). Blending a small popularity signal into the score could raise it, but it would also cut diversity.
- **Pinterest style only.** The training outfits are Pinterest fashion photos. Results on very different photos (dim lighting, mirror selfies) will be weaker.

## How the model was chosen

The first version overfitted: training loss kept falling while validation stalled. Four settings were compared on the **validation** set using Hit Rate@10, and the test set was used only once, at the end:

| Setting | Validation HR@10 |
|:--|--:|
| Original (512 hidden units, dropout 0.3) | 27.6% |
| Smaller (256) + dropout 0.5 | 28.5% |
| + 4 wrong products per outfit each epoch, lower learning rate | 29.2% |
| **+ weight decay (AdamW)** | **29.5%** ← chosen |

Training uses a **ranking loss**: the real product must score higher than a wrong product of the same category by a margin. Wrong products are sampled from the same category because "right shoe vs wrong shoe" teaches style, while "shoe vs necklace" teaches nothing.

## Privacy

People should never have to think twice before uploading a photo. The app:

- **Never saves photos.** They're processed in memory and discarded when the page reloads or closes. Nothing is written to disk or logged.
- **Never trains on uploads.** The model is fixed. Your photo can't end up in it.
- **Strips metadata.** EXIF data (GPS location, phone model) is removed the moment the image opens, by copying only the pixels into a fresh image.
- **Uses no outside AI services.** The photo never leaves the app.
- **Validates uploads.** JPG/PNG only, up to 10 MB, with checks for corrupt or oversized "decompression bomb" files.
- **Sends no telemetry** (Streamlit usage stats are off) and shows no internal error details.

Product images in the results load directly from Pinterest's servers, so your browser contacts Pinterest to display them. Your photo is never sent there.

## The data

[Pinterest "Shop the Look" (STL-Fashion)](https://github.com/kang205/STL-Dataset): outfit photos with the products inside them, a bounding box for each product, and 10 product categories. 10,000 outfits (24,516 outfit–product pairs, 17,017 products) were sampled at random and split **by outfit** into 80% train, 10% validation and 10% test, so no outfit photo appears in more than one split.

This repository contains **no Pinterest images**: only code, the trained model, and pre-computed product embeddings keyed by Pinterest image IDs. The dataset is for research. This is a portfolio demo, not a shop.

## Run it yourself

```bash
git clone https://github.com/minahil-siddique/ai-personal-stylist.git
cd ai-personal-stylist
python -m venv .venv
.venv\Scripts\activate             # on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py                # the trained model is included

# To retrain from scratch (~5-6 hours on a CPU, mostly downloading and feature extraction):
python 01_prepare_data.py           # picks 10,000 outfits and downloads ~27,000 images
python 02_extract_features.py       # ResNet-50 features, with each product masked out of its outfit
python 03_train_model.py            # compares 4 settings on validation, keeps the best
python 04_evaluate.py               # test-set metrics, figures, app catalogue
```

## Project structure

```
app.py                    the Streamlit app (pink theme, 3-step flow, privacy-safe upload)
01_prepare_data.py        dataset subset + image download
02_extract_features.py    ResNet-50 global and region features, PCA on regions
03_train_model.py         training with same-category negatives, model selection on validation
04_evaluate.py            Hit Rate@K, NDCG, AUC, coverage, baselines, figures
stylist/config.py         settings and the 10 categories
stylist/features.py       image preparation, product masking, safe upload handling
stylist/model.py          the global + local (attention) compatibility model
stylist/recommend.py      fast catalogue ranking (checked to match the Keras model exactly)
models/                   trained weights, scaling, PCA, product catalogue embeddings
reports/                  metrics.json, results table, figures
```

## Reference

Wang-Cheng Kang, Eric Kim, Jure Leskovec, Charles Rosenberg, Julian McAuley. *Complete the Look: Scene-based Complementary Product Recommendation.* CVPR 2019.

---

Built by **Minahil Siddique**, machine learning engineer. Want recommendations like this on your own product catalogue? [Connect on LinkedIn](https://www.linkedin.com/in/minahil-siddique-a9529a24b).
