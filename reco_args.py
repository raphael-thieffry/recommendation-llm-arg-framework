"""
Approach 1: reviews as arguments.

For every hotel h and every criterion c of the traveller, the claim is "hotel h satisfies criterion c".
Each review of h is an argument: the LLM says whether it supports the claim, attacks it, or says nothing about it,
and how strong this evidence is. A gradual semantics (DF-QuAD or QE) on the tree gives the final score sigma(h, c);
hotels are ranked by it, and several criteria are fused into one score.

Every LLM judgement is cached in results/stances/ (one JSON file per model and method), so a notebook can be rerun
without calling the LLM again.
"""

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import argllm as A
import hotels as H

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "stances"

STANCE_PROMPT = """A traveller is looking for a hotel and has this criterion:
"{criterion}"

Here is a review of one hotel:
\"\"\"{review}\"\"\"

Does this review give evidence about whether this hotel satisfies the criterion?
- support: the review gives evidence that the hotel SATISFIES the criterion;
- attack: the review gives evidence that the hotel does NOT satisfy the criterion;
- none: the review says nothing about this criterion.
Then rate the strength of this evidence, from 0% (no evidence) to 100% (explicit, detailed and unambiguous).

Answer exactly in this format, without anything else:
Relation: support, attack or none
Strength: XX%"""

RELATIONS = ("support", "attack", "none")


SPLIT_PROMPT = """A traveller describes the hotel they want:
"{query}"

List the distinct criteria in this request, one per line, each written as a short sentence starting with
"The hotel" (for example: The hotel is quiet and I can sleep well there.). Do not add criteria that are not asked.
Answer with the list only."""


def split_query(query, model=None):
    """Criteria of a free-text request, as {"c1": sentence, ...} (LLM query decomposition, see Korikov et al. 2024).
    Use the returned dict as `criteria` in score_stances."""
    content = A.call_llm(SPLIT_PROMPT.format(query=query), model=model, max_tokens=200).choices[0].message.content or ""
    lines = [l.strip(" -*0123456789.\t") for l in content.splitlines()]
    return {f"c{i}": l for i, l in enumerate((l for l in lines if l.lower().startswith("the hotel")), start=1)}


# ---------------------------------------------------------------------------------------------------------------
# One review, one criterion
# ---------------------------------------------------------------------------------------------------------------

def parse_stance(content):
    """'Relation: attack\\nStrength: 80%' -> ("attack", 0.8). Relation "none" always has strength 0."""
    m = re.search(r"Relation:\s*\**\s*(support|attack|none)", content, flags=re.I)
    if not m:
        raise ValueError(f"No relation in the answer: {content!r}")
    relation = m.group(1).lower()
    if relation == "none":
        return relation, 0.0
    s = re.search(r"Strength:\s*\**\s*(\d+(?:\.\d+)?)\s*%", content, flags=re.I)
    strength = float(s.group(1)) / 100 if s else A.parse_likelihood(content)
    return relation, min(max(strength, 0.0), 1.0)


def relation_probs(prompt, model=None):
    """Probabilities of support / attack / none as the first word after 'Relation: ' (normalised over the three)."""
    probs = dict.fromkeys(RELATIONS, 0.0)
    for tok, p in A.next_token_probs(prompt, "Relation: ", model).items():
        word = tok.strip().strip("*").lower()
        for rel in RELATIONS:
            if word and rel.startswith(word[:3]) and len(word) >= 2:
                probs[rel] += p
                break
    total = sum(probs.values())
    return {r: p / total for r, p in probs.items()} if total else probs


def review_stance(review, criterion, model=None, method="greedy", eps=0.02):
    """Relation and strength of one review for one criterion.

    method "greedy": the answer the model writes (one call).
    method "expected": P(relation) from the token probabilities, then the expected strength given the most likely
    of support / attack (pruned exploration of the digits, see argllm.score_distribution); the argument's strength
    is P(relation) * E[strength | relation], so a review the model hesitates to call relevant stays weak.
    Returns a dict: relation, strength (+ raw answer or probabilities)."""
    prompt = STANCE_PROMPT.format(criterion=criterion, review=review)
    if method == "greedy":
        content = A.llm_text(A.call_llm(prompt, model=model, max_tokens=24))
        relation, strength = parse_stance(content)
        return {"relation": relation, "strength": strength, "raw": content}
    if method == "expected":
        probs = relation_probs(prompt, model)
        relation = max(("support", "attack"), key=probs.get)
        if probs["none"] >= max(probs["support"], probs["attack"]) and probs["none"] > 0.9:
            return {"relation": "none", "strength": 0.0, "probs": probs}
        e, dist, mass = A.expected_likelihood(prompt, model=model, prefix=f"Relation: {relation}\nStrength: ", eps=eps)
        return {"relation": relation, "strength": probs[relation] * e, "probs": probs, "e_strength": e, "mass": mass}
    raise ValueError('method must be "greedy" or "expected"')


# ---------------------------------------------------------------------------------------------------------------
# Many reviews x criteria, cached and in parallel
# ---------------------------------------------------------------------------------------------------------------

def _cache_path(model, method):
    return RESULTS_DIR / f'{(model or A.DEFAULT_MODEL).replace(":", "_").replace("/", "_")}__{method}.json'


def score_stances(reviews, criteria, model=None, method="greedy", workers=4, quiet=False):
    """Stance of every review (rows of `reviews`, from hotels.sample_reviews) for every criterion
    (keys of hotels.CRITERIA, or {key: text}). Cached in results/stances/<model>__<method>.json.
    Returns a long DataFrame: review_id, hotel_id, criterion, relation, strength."""
    criteria = {c: H.CRITERIA[c]["text"] for c in criteria} if not isinstance(criteria, dict) else criteria
    path = _cache_path(model, method)
    cache = json.loads(path.read_text()) if path.exists() else {}
    jobs = []
    for _, row in reviews.iterrows():
        for key, text in criteria.items():
            k = f'{row["review_id"]}|{text}'
            if k not in cache:
                jobs.append((k, H.review_text(row), text))
    if jobs and not quiet:
        print(f"{len(jobs)} LLM judgements to compute ({model or A.DEFAULT_MODEL}, {method}), "
              f"{len(reviews) * len(criteria) - len(jobs)} cached")

    def run(job):
        k, review, text = job
        try:
            return k, review_stance(review, text, model=model, method=method)
        except Exception as e:  # server down or unreadable answer: no evidence for now, reported below
            return k, {"relation": "none", "strength": 0.0, "error": f"{type(e).__name__}: {e}"}

    errors = {}
    if jobs:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(workers) as pool:
            for n, (k, res) in enumerate(pool.map(run, jobs), start=1):
                if "error" in res:  # not cached: computed again next time
                    errors[k] = res
                    continue
                cache[k] = res
                if n % 50 == 0:
                    path.write_text(json.dumps(cache, indent=0, ensure_ascii=False))
                    if not quiet:
                        print(f"  {n}/{len(jobs)}")
        path.write_text(json.dumps(cache, indent=0, ensure_ascii=False))
        if errors:
            print(f"WARNING: {len(errors)} judgements failed (e.g. {next(iter(errors.values()))['error']!r}); "
                  "they count as 'none' here and are not cached: run again to retry")
    rows = []
    for _, row in reviews.iterrows():
        for key, text in criteria.items():
            k = f'{row["review_id"]}|{text}'
            res = cache.get(k) or errors[k]
            rows.append({"review_id": row["review_id"], "hotel_id": row["hotel_id"], "criterion": key,
                         "relation": res["relation"], "strength": res["strength"], "error": res.get("error")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Trees, scores per criterion, fusion of criteria, ranking
# ---------------------------------------------------------------------------------------------------------------

def hotel_tree(stances, reviews, hotel_id, criterion, keep_none=False):
    """Tree of the claim "hotel satisfies criterion": one child per review (support / attack, score = strength).
    Reviews judged "none" are left out (strength 0: no effect on DF-QuAD or QE), unless keep_none."""
    text = H.CRITERIA[criterion]["text"] if criterion in H.CRITERIA else criterion
    name = reviews.loc[reviews["hotel_id"] == hotel_id, "hotel"].iloc[0]
    nodes = [{"id": "C", "parent": None, "type": "claim", "score": 0.5, "text": f"{name}: {text}"}]
    by_id = reviews.set_index("review_id")
    st = stances[(stances["hotel_id"] == hotel_id) & (stances["criterion"] == criterion)]
    for i, row in enumerate(st.itertuples(), start=1):
        if row.relation == "none" and not keep_none:
            continue
        nodes.append({"id": f"R{i}", "parent": "C", "type": "attack" if row.relation == "attack" else "support",
                      "score": float(row.strength), "text": H.review_text(by_id.loc[row.review_id]),
                      "review_id": int(row.review_id)})
    return nodes


def criterion_scores(stances, reviews, mode="base"):
    """Score of every (hotel, criterion): DF-QuAD and QE on the hotel's tree, plus simple baselines on the same
    judgements: mean signed strength over all its reviews ("late fusion": none counts 0), and counts."""
    rows = []
    for (hotel_id, criterion), st in stances.groupby(["hotel_id", "criterion"]):
        tree = hotel_tree(stances, reviews, hotel_id, criterion)
        signed = st["strength"].where(st["relation"] == "support", -st["strength"]).where(st["relation"] != "none", 0.0)
        rows.append({"hotel_id": hotel_id, "criterion": criterion,
                     "dfquad": A.dfquad(tree, mode=mode), "qe": A.qe(tree, mode=mode),
                     "mean_signed": signed.mean(),
                     "n_support": int((st["relation"] == "support").sum()),
                     "n_attack": int((st["relation"] == "attack").sum()),
                     "n_none": int((st["relation"] == "none").sum())})
    return pd.DataFrame(rows).set_index(["hotel_id", "criterion"])


def combine_criteria(scores, criteria, column="dfquad", method="mean", weights=None, semantics="dfquad"):
    """One score per hotel for several criteria, from scores[column] (criterion_scores).
    method: "mean" (weighted by `weights`), "gmean", "min", or "tree": a second-level tree "the hotel suits the
    traveller" (tau = 0.5) whose children are the criteria: a criterion with sigma > 0.5 supports it with strength
    2*sigma - 1, otherwise attacks it with strength 1 - 2*sigma (sigma = 0.5: no evidence, no effect)."""
    weights = weights or {c: 1.0 for c in criteria}
    wide = scores[column].unstack("criterion")[list(criteria)]
    w = pd.Series(weights)[list(criteria)]
    if method == "mean":
        return (wide * w).sum(axis=1) / w.sum()
    if method == "gmean":
        return wide.clip(lower=1e-6).pow(w / w.sum()).prod(axis=1)
    if method == "min":
        return wide.min(axis=1)
    if method == "tree":
        out = {}
        for hotel_id, row in wide.iterrows():
            nodes = [{"id": "U", "parent": None, "type": "claim", "score": 0.5, "text": "suits the traveller"}]
            for c, s in row.items():
                nodes.append({"id": c, "parent": "U", "type": "support" if s > 0.5 else "attack",
                              "score": min(1.0, abs(2 * s - 1) * weights[c] / max(w)), "text": c})
            out[hotel_id] = A.SEMANTICS[semantics](nodes, mode="est")
        return pd.Series(out)
    raise ValueError('method must be "mean", "gmean", "min" or "tree"')


def ranking(score, hotels_table, top=None):
    """Hotels sorted by `score` (Series indexed by hotel_id), with their name."""
    df = pd.DataFrame({"hotel": hotels_table["hotel"].reindex(score.index), "score": score}).sort_values(
        "score", ascending=False)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df.head(top) if top else df


def explain(tree, semantics="dfquad", n_words=30):
    """ADA-style explanation of a claim's score: its strongest supporter and strongest attacker."""
    ev = A.evaluate(tree, semantics, mode="base")
    root = A.root_of(ev)
    kids = [n for n in ev if n["parent"] == root["id"]]
    best = lambda t: max((n for n in kids if n["type"] == t), key=lambda n: n["final"], default=None)
    short = lambda n: " ".join(n["text"].split()[:n_words]) + ("..." if len(n["text"].split()) > n_words else "")
    s, a = best("support"), best("attack")
    msg = f'{root["text"]}  ->  {semantics} = {root["final"]:.3f}'
    if s:
        msg += f'\n  because ({s["id"]}, {s["score"]:.2f}): "{short(s)}"'
    if a:
        msg += f'\n  although ({a["id"]}, {a["score"]:.2f}): "{short(a)}"'
    if not s and not a:
        msg += "\n  no review says anything about this criterion"
    return msg
