"""Audit of a run (section 6 of project.ipynb): chosen examples and a few measures, from the cached scores."""
import html
import json
import random

import pandas as pd
from IPython.display import HTML

import argllm as A
import hotels as H
import reco_args as R

SPLITS_FILE = R.RESULTS_DIR / "splits.json"


def pairs(reviews, criteria, scores):
    """One row per (review, criterion): the hotel, the support and attack scores, the text of the review."""
    rows = []
    for _, r in reviews.iterrows():
        rid = str(r["review_id"])
        for c in criteria:
            crit = c["criterion"]
            rows.append({"hotel_id": r["hotel_id"], "review_id": rid, "criterion": crit,
                         "support": scores[(rid, crit, "support")], "attack": scores[(rid, crit, "attack")],
                         "text": H.review_text(r)})
    return pd.DataFrame(rows)


def _passage(text, phrase, width=150):
    """The part of the review around the phrase."""
    i = max(text.lower().find(phrase.lower()), 0)
    start = max(0, i - (width - len(phrase)) // 2)
    end = start + width
    return ("…" if start else "") + text[start:end].strip() + ("…" if end < len(text) else "")


def examples(P, picks):
    """picks: [(review_id, criterion, phrase)]: the scores of these pairs and the passage around the phrase
    (an HTML table, text aligned left, without the index)."""
    rows = []
    for rid, crit, phrase in picks:
        r = P[(P["review_id"] == str(rid)) & (P["criterion"] == crit)].iloc[0]
        rows.append({"criterion": html.escape(crit), "support": f"{r['support']:.2f}", "attack": f"{r['attack']:.2f}",
                     "review (passage)": html.escape(_passage(r["text"], phrase))})
    table = pd.DataFrame(rows).to_html(index=False, escape=False, justify="left")
    return HTML(table.replace("<td>", '<td style="text-align: left">'))


def both_ways(P, t=0.5):
    """Pairs related to the criterion (a score > 0) that are scored >= t as a support and as an attack."""
    rel = P[(P["support"] > 0) | (P["attack"] > 0)]
    both = (rel["support"] >= t) & (rel["attack"] >= t)
    out = pd.DataFrame({"related pairs": rel.groupby("criterion").size(),
                        "support and attack": both.groupby(rel["criterion"]).sum()})
    out["share"] = (out["support and attack"] / out["related pairs"]).round(2)
    n_all = (P.pivot_table(index="review_id", columns="criterion", values="support") >= t).all(axis=1)
    print(f"Reviews scored >= {t} as a support of every criterion: {n_all.sum()} of {len(n_all)}")
    return out


def tree_size(P, S, criteria):
    """Per criterion: related reviews per hotel, hotels whose S is saturated (> 0.95) or stays at 0.5."""
    cols = {c["criterion"]: f"C{i}" for i, c in enumerate(criteria, start=1)}
    rel = ((P["support"] > 0) | (P["attack"] > 0)).groupby([P["criterion"], P["hotel_id"]]).sum()
    out = pd.DataFrame({"related reviews per hotel (median)": rel.groupby("criterion").median(),
                        "hotels with S > 0.95": {c: int((S[col] > 0.95).sum()) for c, col in cols.items()},
                        "hotels with S = 0.5 (no related review)": {c: int((S[col] == 0.5).sum())
                                                                    for c, col in cols.items()}})
    return out.loc[list(cols)]


def split_examples(queries):
    """The criteria of each query (R.split_query, temperature 0), cached in results/splits.json."""
    cache = json.loads(SPLITS_FILE.read_text()) if SPLITS_FILE.exists() else {}
    for q in queries:
        if q not in cache:
            cache[q] = R.split_query(q)
    R.RESULTS_DIR.mkdir(exist_ok=True)
    SPLITS_FILE.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    rows = [{"query": q, **c} for q in queries for c in cache[q]]
    return pd.DataFrame(rows).set_index(["query", "criterion"])


def length_filter(all_reviews, hotel_ids, min_words=30, max_words=200):
    """Share of the reviews and mean overall rating, for the reviews kept and dropped by the length filter."""
    rev = all_reviews[all_reviews["hotel_id"].isin(hotel_ids)]
    group = pd.cut(rev["n_words"], [0, min_words - 1, max_words, float("inf")],
                   labels=[f"< {min_words} words (dropped)", f"{min_words}-{max_words} words (kept)",
                           f"> {max_words} words (dropped)"])
    return pd.DataFrame({"share of the reviews": group.value_counts(normalize=True, sort=False).round(2),
                         "mean overall rating (1-5)": rev.groupby(group, observed=False)["overall"].mean().round(2)})


def stability(P, criteria, k=15, draws=200, seed=0):
    """Keep k of the reviews of every hotel at random, recompute S (QE of the lab: in a one-layer tree the
    leaves keep their score, so E = sum of supports - sum of attacks) and H, compare with the full ranking."""
    def qe_score(E):
        return 0.5 + 0.5 * A.qe_h(E) if E >= 0 else 0.5 - 0.5 * A.qe_h(-E)

    cols = {c["criterion"]: f"C{i}" for i, c in enumerate(criteria, start=1)}
    P = P.assign(E=P["support"] - P["attack"], col=P["criterion"].map(cols))

    def H_of(sub):
        S = sub.groupby(["hotel_id", "col"])["E"].sum().map(qe_score).unstack()
        return R.aggregate(S, criteria)["H"]

    H0 = H_of(P)
    top0, first0 = set(H0.nlargest(10).index), H0.idxmax()
    rng = random.Random(seed)
    by_hotel = P.groupby("hotel_id")["review_id"].unique()
    overlap, same_first, rho = [], 0, []
    for _ in range(draws):
        keep = {rid for ids in by_hotel for rid in rng.sample(list(ids), k)}
        Hb = H_of(P[P["review_id"].isin(keep)])
        overlap.append(len(top0 & set(Hb.nlargest(10).index)))
        same_first += Hb.idxmax() == first0
        rho.append(Hb.rank().corr(H0.rank()))
    return pd.Series({f"top 10 kept (mean of {draws} draws)": f"{sum(overlap) / draws:.1f} / 10",
                      "top 10 kept (worst draw)": f"{min(overlap)} / 10",
                      "same hotel ranked first": f"{same_first / draws:.0%} of the draws",
                      "rank correlation with the full ranking (mean)": f"{sum(rho) / draws:.2f}"},
                     name=f"{k} of the 20 reviews per hotel")
