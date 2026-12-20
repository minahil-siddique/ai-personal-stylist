# AI Personal Stylist

Upload a photo of an outfit and get shoes, bags, jackets and jewellery that go with it, rate a whole look, or compare pieces you own.

A machine learning project: a matching model trained on real outfits, the classifiers that clean its catalogue and read the photo, and a Streamlit app on top.

**[Try the live app](https://minahil-ai-stylist.streamlit.app)**

![The app with an outfit photo, suggested pieces and the ratings](docs/app.jpg)

## Results

Measured on 1,000 test outfits that were used for nothing else. Each piece really worn is hidden among 99 others of the same kind.
Top 10 is the share of questions where the right piece is among the ten best of 100.

| Method | Outfit: top 1 | Outfit: top 10 | Outfit: AUC | Two pieces: top 10 | Two pieces: AUC |
|---|---:|---:|---:|---:|---:|
| Random | 1.1% | 10.1% | 0.504 | 10.2% | 0.507 |
| Most popular | 6.8% | 19.0% | 0.360 | 14.6% | 0.307 |
| Looks alike (vision model only) | 6.6% | 28.7% | 0.670 | 23.8% | 0.640 |
| Matching model | 9.8% | 43.7% | 0.780 | 22.9% | 0.643 |

As a yes or no question (does this piece belong?), with as many wrong pieces as right ones: accuracy 70.7%, precision 71.1%, recall 69.8%, F1 70.4%.

![Right piece in the top 10, by method](reports/figures/hit_rate.png)

## How it works

1. **Data.** 10,000 outfits and 17,017 products from Pinterest's Shop the Look dataset, split 80/10/10 by outfit. No missing values or repeated rows. Copies of the same photo in two splits are removed from training.
2. **Vision features.** Marqo-FashionSigLIP, an open fashion vision model, turns each photo into 768 numbers. The worn piece is hidden in its own outfit photo, so the model can't just look it up.
3. **Matching model.** A two-tower network trained here answers two questions: does this piece go with this outfit, and do these two pieces go together? Each right piece competes with 32 others of its kind.
4. **Ratings.** A score out of 100 is a measured chance: how often a piece ranked that high beats a random one as the piece really worn. 50 is no better than a guess.
5. **Clothing rules.** Some combinations are ruled out whatever the model says: a top or trousers with a dress, a second bottom, or a long top over a skirt or shorts.

### Choosing the model

Grid search with 5-fold cross-validation. All copies of a photo stay in the same fold. The gap between unseen and seen outfits shows how much a setting memorises.

| Setting | Outfit: unseen | Outfit: seen | Two pieces: unseen |
|---|---:|---:|---:|
| linear | 40.5% ± 0.8% | 67.5% | 22.1% ± 3.1% |
| linear + dropout (chosen) | 43.0% ± 0.9% | 75.4% | 23.7% ± 3.2% (chosen) |
| hidden layer | 39.9% ± 0.8% | 82.3% | 20.9% ± 3.5% |
| hidden layer + dropout | 42.2% ± 2.0% | 65.2% | 22.9% ± 4.1% |
| hidden + dropout, balanced | 40.7% ± 1.5% | 59.6% | 23.1% ± 3.9% |

In the final training, the outfit model finds the right piece for 72.0% of outfits it learned from and 42.5% of validation outfits.

![Training and validation, epoch by epoch](reports/figures/training_curve.png)

### Classifiers

Logistic regression on the vision features, tuned with GridSearchCV and scored with nested 5-fold cross-validation. Averages over the classes.

| What it decides | Labelled | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Product category (10) | 17,017 | 97.9% | 97.1% | 97.6% | 97.3% |
| Women's, men's or kids' | 1,254 | 96.3% | 91.6% | 89.8% | 90.6% |
| Product alone, or worn | 1,245 | 99.4% | 99.4% | 97.7% | 98.5% |
| Worn below: dress, jeans, trousers, skirt, shorts | 626 | 86.3% | 85.6% | 85.3% | 85.4% |
| Type of top | 480 | 76.0% | 75.8% | 75.2% | 75.4% |
| Jacket, cardigan or none | 654 | 89.8% | 78.2% | 82.5% | 80.2% |
| Hat or none | 654 | 96.6% | 88.1% | 88.1% | 88.1% |

A photo counts as a dress from a chance of 27.4%, not only when dress is the likeliest answer. That catches 95.9% of dresses, and 89.4% of the photos it catches are dresses. Trousers, skirts and shorts are left out once the app is at least 43.8% sure of what is worn below, which covers 95.3% of outfits with separates. Below that, the photo may be cropped, so they can still be suggested. This only matters when comparing pieces you own: to complete a look, the app suggests shoes, bags, jackets and jewellery, never tops or bottoms.

Of 17,017 products, 7,309 are kept. The rest were hidden for being blurry, small, duplicated, wrongly labelled, worn by a model or not womenswear.

## Limits

- Rating two pieces together is the weak part. The trained model finds the right piece in its top 10 22.9% of the time, no better than comparing looks with the vision model alone (23.8%). The app says how often it is right next to every rating.
- The matching model still memorises part of its training outfits, as the gap above shows.
- Womenswear only.
- The dataset has no hats or scarves as products, so they are never suggested.
- The outfit labels were made in a single pass, without a second labeller to check them.
- The data shows what people wore, not what they would never wear.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

The first start downloads the vision model (94 MB) and checks it.

To train everything again: `pip install -r requirements-train.txt`, then run `01_prepare_data.py` to `05_evaluate.py` in order. Tests: `python -m pytest`.

## Data and licences

Shop the Look dataset: Kang et al., "Complete the Look", CVPR 2019. Product photos belong to their owners, are loaded from Pinterest and are not stored here. This is a research demo, not a shop.
Vision model: Marqo-FashionSigLIP, Apache 2.0.
