# Reddit Subreddit Recommender System

A personalized subreddit recommendation system built on ~132K Reddit submissions (2008–2013), comparing two fundamentally different recommendation paradigms: **collaborative filtering** (matrix factorization via ALS) and **content-based filtering** (TF-IDF + cosine similarity).

---

## Abstract

We use the [Reddit Submissions dataset](https://www.reddit.com) — 132,308 posts collected between July 2008 and January 2013 — to build a system that recommends relevant subreddits to a user based on their past posting behavior. We implement and compare two approaches:

1. **Collaborative Filtering (ALS / Matrix Factorization)** — learns latent user and subreddit factors from the user–subreddit upvote interaction matrix, using the `implicit` library's Alternating Least Squares algorithm.
2. **Content-Based Filtering (TF-IDF + Cosine Similarity)** — builds a TF-IDF profile of each user from their post titles and recommends subreddits whose aggregated title text is most similar to that profile.

Both methods are evaluated with **Precision@5** and **Recall@5** on held-out interactions per user. We find that ALS achieves modest but data-efficient precision (~4.7%) by exploiting interaction patterns alone, while cosine similarity performs better for users with rich, topically distinctive posting history but struggles when titles are generic or sparse. The two methods are complementary rather than interchangeable: ALS captures behavioral/latent signal, cosine similarity captures textual/topical signal.

---

## Dataset

- **Source:** [Reddit resubmissions dataset](https://snap.stanford.edu/data/web-RedditSubmissions.html) (Stanford SNAP), `redditSubmissions.csv`
- **Size:** 132,308 submissions (16,736 unique underlying images), July 2008 – January 2013
- **Key fields used:**
  | Field | Description |
  |---|---|
  | `username` | Author of the post |
  | `subreddit` | Community the post belongs to |
  | `title` | Post title (text) |
  | `number_of_upvotes` / `number_of_downvotes` | Engagement signal |
  | `total_votes` / `score` | Vote aggregates |
  | `number_of_comments` | Comment count |
  | `reddit_id` | Unique post ID |
  | `image_id` | Groups resubmissions of the same underlying image |
  | `unixtime` / `localtime` / `rawtime` | Timestamps |

**Citation:** Himabindu Lakkaraju, Julian McAuley, Jure Leskovec. *"Understanding the interplay between titles, content, and communities in social media."* ICWSM, 2013.

> **Note:** The raw CSV is not committed to this repo (see `.gitignore`) due to size — see [Setup](#setup) and `data/README.md` for how to obtain/place it. This is **not** MovieLens ml-100k.

---

## Goal

Build a personalized subreddit recommendation system: given a user's history of posts/upvotes, recommend subreddits they are likely to engage with next but haven't posted in yet. We evaluate and compare two conceptually different recommendation strategies on the same data.

---

## Repository Structure

```
reddit-subreddit-recommender/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_collaborative_filtering_als.ipynb      # Method 1: Matrix Factorization (ALS)
│   └── 02_content_based_cosine_similarity.ipynb  # Method 2: TF-IDF + Cosine Similarity
├── reports/
│   └── DS_Applications_Presentation.pdf          # Slide deck summary of the project
└── data/
    └── redditSubmissions.csv                     # Raw data (gitignored by default)
```

---

## Method 1 — Collaborative Filtering (Matrix Factorization / ALS)

**Notebook:** `notebooks/01_collaborative_filtering_als.ipynb`

### Pipeline
1. **Preprocessing** — Load CSV, drop rows with missing `username`/`subreddit`/`number_of_upvotes`, keep only positive-upvote rows.
2. **ID Encoding** — Convert `username` and `subreddit` into categorical integer IDs (`user_id`, `item_id`) required by the ALS implementation.
3. **Train/Test Split** — Users with ≥ 5 interactions get an 80/20 per-user split; users with fewer interactions go entirely into training (they can't be fairly evaluated).
4. **Interaction Matrix** — Build a sparse `user × subreddit` matrix (`scipy.sparse.coo_matrix`) using upvote counts as implicit-feedback weights.
5. **Model Training** — `AlternatingLeastSquares(factors=50, regularization=0.1, iterations=15)` from the `implicit` library, trained on the interaction matrix.
6. **Recommendation** — Top-5 subreddits per user via `model.recommend(...)`, filtering out subreddits the user already interacted with.

### Evaluation
- **Precision@5 ≈ 4.66%**, computed as the fraction of the top-5 recommendations that appear in the user's held-out test interactions, averaged across users.
- **Recall@5** computed analogously as the fraction of held-out items that were successfully recovered in the top-5.
- Additional diagnostics: sparsity of the interaction matrix, long-tail distribution of subreddit popularity (most posts are concentrated in a handful of subreddits — a classic long-tail effect that limits how much signal ALS can learn for rare subreddits).

### Strengths
- Captures latent factors in user–item interactions without needing any text.
- Handles implicit feedback (upvotes) well.
- Scales efficiently to large, sparse datasets.

### Pitfalls
- Requires hyperparameter tuning (`factors`, `regularization`, `iterations`).
- Cold-start problem: cannot recommend for users/subreddits with no interactions.
- Latent factors are abstract — recommendations are hard to explain.

---

## Method 2 — Content-Based Filtering (TF-IDF + Cosine Similarity)

**Notebook:** `notebooks/02_content_based_cosine_similarity.ipynb`

### Pipeline
1. **Data Preparation** — Load `username`, `subreddit`, `title`; group all post titles by subreddit into one aggregated "document" per subreddit.
2. **Feature Representation** — Fit a `TfidfVectorizer` (English stop-words removed) on the aggregated subreddit documents, producing one TF-IDF vector per subreddit.
3. **User Profile Construction** — For a target user, collect all their post titles, transform with the same vectorizer, and take the mean TF-IDF vector as the user's content profile.
4. **Recommendation Generation** — Compute cosine similarity between the user profile vector and every subreddit vector; return the top-5 most similar subreddits.

### Evaluation
- Per-user 70/30 train/test split on post titles.
- User profile built only from the training titles; cosine similarity computed against subreddit vectors; **Precision@5**, **Recall@5**, and the set of "hit" subreddits are reported per user.
- Example: user `lyssafaith` → `{'precision@5': 0.0, 'recall@5': 0.0}`; user `Probably_on_Reddit` → `{'precision@5': 0.6, 'recall@5': 0.5, 'hits': {'pics','aww','gifs'}}` — showing large variance depending on how distinctive/consistent a user's posting topics are.

### Strengths
- Leverages rich textual content (titles) — no need for a dense interaction history.
- Intuitive and interpretable: recommendations follow directly from topical similarity.
- Works reasonably even for users with few interactions, as long as titles are informative.

### Pitfalls
- Sensitive to noisy or very short/generic titles.
- Tends to recommend popular or textually similar subreddits, at the cost of diversity.
- Doesn't capture latent behavioral patterns the way collaborative filtering does (e.g., "users who post in X also tend to post in Y" even if the text is unrelated).

---

## Comparison

| | Matrix Factorization (ALS) | Cosine Similarity (TF-IDF) |
|---|---|---|
| Signal used | User–item interaction (upvotes) | Textual content (titles) |
| Cold start | Fails for new users/items | Works if user has any post text |
| Interpretability | Low (latent factors) | High (topical similarity) |
| Diversity of recs | Can surface non-obvious latent connections | Tends toward popular/similar subreddits |
| Data requirement | Needs sufficient interaction density | Needs informative title text |
| Precision@5 (overall) | ≈ 4.7% | Highly variable per user (0–60% in samples) |

**Takeaway:** the two approaches are complementary. ALS exploits behavioral co-occurrence patterns and works even with no text, but degrades badly under sparsity and gives no interpretable rationale. Cosine similarity gives interpretable, content-grounded recommendations and doesn't need a dense interaction matrix, but is only as good as the user's title text and tends to favor popular subreddits. A production system would likely blend both signals (a hybrid recommender).

---

## Key Findings

- Reddit subreddit popularity follows a **long-tail distribution** — a small number of subreddits account for the majority of posts, which limits collaborative filtering's ability to learn good latent factors for rare subreddits.
- ALS precision/recall improves for users with denser, more varied interaction histories.
- TF-IDF cosine similarity precision/recall is highly sensitive to how topically consistent and descriptive a user's post titles are.
- Neither method alone is a complete solution; each addresses a gap the other has (cold-start vs. interpretability vs. behavioral signal).

---

## Setup

```bash
git clone https://github.com/<your-username>/reddit-subreddit-recommender.git
cd reddit-subreddit-recommender
pip install -r requirements.txt
```

Place `redditSubmissions.csv` inside the `data/` folder (see `data/README.md` for the source link and citation), then run the notebooks in `notebooks/` in any order — they are independent.

### Requirements
```
pandas
numpy
scikit-learn
scipy
implicit
matplotlib
```

---

## Authors

This project was completed by a team of 3 as part of the coursework for Data Science Applications, Berliner Hochschule für Technik (BHT)
