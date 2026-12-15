"""
TripAdvisor hotels (Li et al., Kaggle joebeachcapital/hotel-reviews): data, criteria, ground truth and ranking metrics.
Shared by all the approaches of the project.

- offerings.csv: 4 333 hotels (id, name, hotel_class, address with the city);
- reviews.csv: 878 561 reviews (title, text, offering_id = hotel id) with aspect ratings from 1 to 5:
  overall, service, cleanliness, value, location, sleep_quality, rooms.

The reviews of one city are read once from the big CSV (~1 GB) and cached in data/reviews_<city>.parquet.
The ground truth of a criterion for a hotel is the mean rating of the matching aspect over ALL its reviews
(the LLM only sees the texts of a few of them, never the ratings).
"""

import ast
import math
import re
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
KAGGLE_DATASET = "joebeachcapital/hotel-reviews"
ASPECTS = ["overall", "service", "cleanliness", "value", "location", "sleep_quality", "rooms"]

# Criteria a traveller may express, with the aspect rating used as ground truth to evaluate rankings.
CRITERIA = {
    "quiet": {"text": "The hotel is quiet and I can sleep well there.", "aspect": "sleep_quality"},
    "clean": {"text": "The hotel and its rooms are very clean.", "aspect": "cleanliness"},
    "location": {"text": "The hotel is well located, within walking distance of sights, restaurants and public transport.",
                 "aspect": "location"},
    "value": {"text": "The hotel is good value for money.", "aspect": "value"},
    "rooms": {"text": "The rooms are spacious and comfortable.", "aspect": "rooms"},
    "service": {"text": "The staff is friendly and helpful.", "aspect": "service"},
}


# ---------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------

def dataset_file(name):
    """Path of a file of the Kaggle dataset ("offerings.csv" or "reviews.csv"), downloaded on first use
    (kagglehub cache, no Kaggle account needed; reviews.csv is ~1 GB)."""
    import kagglehub

    return Path(kagglehub.dataset_download(KAGGLE_DATASET, path=name))


def load_hotels():
    """All hotels: id (index), name, hotel_class, city, region, street, url."""
    df = pd.read_csv(dataset_file("offerings.csv"))
    address = df["address"].map(lambda a: ast.literal_eval(a) if isinstance(a, str) else {})
    df["city"] = address.map(lambda a: a.get("locality"))
    df["region"] = address.map(lambda a: a.get("region"))
    df["street"] = address.map(lambda a: a.get("street-address"))
    return df[["id", "name", "hotel_class", "city", "region", "street", "url"]].set_index("id")


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _english(text):
    words = re.findall(r"[a-z']+", text.lower())
    return len(words) >= 5 and sum(w in ("the", "and", "was", "we", "to", "is") for w in words) / len(words) > 0.05


def city_reviews(city, hotels=None, overwrite=False):
    """Reviews of the hotels of `city` (English only), with one column per aspect rating (NaN if not rated),
    n_words, and the hotel name. Cached in data/reviews_<city>.parquet."""
    path = DATA_DIR / f"reviews_{_slug(city)}.parquet"
    if path.exists() and not overwrite:
        return pd.read_parquet(path)
    hotels = load_hotels() if hotels is None else hotels
    ids = set(hotels.index[hotels["city"] == city])
    if not ids:
        raise ValueError(f"No hotel in {city!r}; cities: {hotels['city'].value_counts().head(15).to_dict()}")
    parts = []
    cols = ["id", "offering_id", "title", "text", "ratings", "date"]
    for chunk in pd.read_csv(dataset_file("reviews.csv"), usecols=cols, chunksize=100_000):
        parts.append(chunk[chunk["offering_id"].isin(ids)])
    df = pd.concat(parts, ignore_index=True).rename(columns={"id": "review_id", "offering_id": "hotel_id"})
    ratings = df.pop("ratings").map(ast.literal_eval)
    for aspect in ASPECTS:
        df[aspect] = ratings.map(lambda r: r.get(aspect))
    df["title"] = df["title"].fillna("").str.strip("“”\" ")
    df = df[df["text"].fillna("").map(_english)].copy()
    df["n_words"] = df["text"].str.split().str.len()
    df["hotel"] = df["hotel_id"].map(hotels["name"])
    DATA_DIR.mkdir(exist_ok=True)
    df.to_parquet(path)
    return df


def hotel_table(reviews):
    """One row per hotel: name, number of reviews, mean rating of every aspect over all its reviews (ground truth)."""
    g = reviews.groupby("hotel_id")
    table = g[ASPECTS].mean().round(3)
    table.insert(0, "n_reviews", g.size())
    table.insert(0, "hotel", g["hotel"].first())
    return table.sort_values("n_reviews", ascending=False)


def select_hotels(table, n=15, min_reviews=100, seed=0):
    """`n` hotels drawn at random among those with at least `min_reviews` reviews (reliable ground truth)."""
    pool = table[table["n_reviews"] >= min_reviews]
    return pool.sample(min(n, len(pool)), random_state=seed)


def sample_reviews(reviews, hotel_ids, k=8, min_words=30, max_words=200, seed=0):
    """`k` reviews per hotel drawn at random among those of `min_words` to `max_words` words: the arguments the
    LLM will see. Same k for every hotel, so a hotel does not win only because it has more reviews."""
    ok = reviews[reviews["hotel_id"].isin(hotel_ids) & reviews["n_words"].between(min_words, max_words)]
    return ok.sample(frac=1, random_state=seed).groupby("hotel_id").head(k).sort_values("hotel_id").reset_index(drop=True)


def review_text(row):
    """Title and text of a review, as given to the LLM."""
    return f'{row["title"]}. {row["text"]}' if row["title"] else row["text"]


# ---------------------------------------------------------------------------------------------------------------
# Ranking metrics: predicted scores vs ground truth, over the same hotels
# ---------------------------------------------------------------------------------------------------------------

def spearman(pred, truth):
    """Spearman rank correlation (ties get their average rank)."""
    pred, truth = pd.Series(pred), pd.Series(truth).reindex(pd.Series(pred).index)
    return pred.rank().corr(truth.rank())


def kendall(pred, truth):
    """Kendall tau-b (pairs tied in a ranking count for neither concordant nor discordant)."""
    pred, truth = pd.Series(pred), pd.Series(truth).reindex(pd.Series(pred).index)
    p, t = pred.to_numpy(), truth.to_numpy()
    conc = disc = tp = tt = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            dp, dt = p[i] - p[j], t[i] - t[j]
            if dp == 0 and dt == 0:
                continue
            if dp == 0:
                tp += 1
            elif dt == 0:
                tt += 1
            elif dp * dt > 0:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tp) * (conc + disc + tt))
    return (conc - disc) / denom if denom else float("nan")


def ndcg_at_k(pred, truth, k=5):
    """NDCG@k of the ranking by `pred`, with gains = truth - min(truth) (so the worst hotel has gain 0).
    Ties in `pred` are broken pessimistically (worst truth first), so a constant score is not rewarded."""
    df = pd.DataFrame({"pred": pd.Series(pred)})
    df["truth"] = pd.Series(truth).reindex(df.index)
    gain = df["truth"] - df["truth"].min()
    order = df.assign(gain=gain).sort_values(["pred", "gain"], ascending=[False, True])["gain"].to_numpy()[:k]
    ideal = gain.sort_values(ascending=False).to_numpy()[:k]
    disc = [1 / math.log2(i + 2) for i in range(k)]
    dcg = sum(g * d for g, d in zip(order, disc))
    idcg = sum(g * d for g, d in zip(ideal, disc))
    return dcg / idcg if idcg else float("nan")


def evaluate_ranking(scores, truth, k=5):
    """Spearman, Kendall and NDCG@k of every column of `scores` (one row per hotel) against `truth`."""
    rows = {col: {"spearman": spearman(scores[col], truth), "kendall": kendall(scores[col], truth),
                  f"ndcg@{k}": ndcg_at_k(scores[col], truth, k), "distinct values": scores[col].round(4).nunique()}
            for col in scores.columns}
    return pd.DataFrame(rows).T.round(3)
