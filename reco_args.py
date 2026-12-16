"""
Hotel recommendation with argumentation trees: the pipeline of project.ipynb.

1. An LLM splits the user's query into criteria C_1..C_N, each with a necessity (yes/no) and an importance.
2. For every hotel h_k and criterion C_i, the claim "The hotel satisfies the following criterion: C_i" (base score 0.5).
3. Every review of the hotel is scored twice against the claim, with the lab prompts S_PROMPT (support) and
   A_PROMPT (attack); 0 if the review is unrelated. It becomes two nodes under the claim.
4. QE semantics on the tree: final score of the claim = S_ik.
5. Hotel score H_k = D_k * G_k (weighted mean of the S_ik, gate on the necessary criteria); hotels sorted by H_k.

LLM answers are cached in results/scores_<model>_<prompts id>.json, the evaluated trees of the last run in results/trees.json.
"""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from openai import OpenAI

import argllm as A
import hotels as H

RESULTS_DIR = H.PROJECT_DIR / "results"
TREES_FILE = RESULTS_DIR / "trees.json"

# ---------------------------------------------------------------------------------------------------------------
# LLM servers: one ollama server per GPU when there are several GPUs
# ---------------------------------------------------------------------------------------------------------------
PORT0 = 11434
SLOTS_PER_GPU = 16       # requests processed together by one server
THREADS_PER_SERVER = 4   # ollama's default (48 CPU threads per server) makes several servers choke the CPU
# Measured on 4 x V100 with qwen3.5:9b: 4.4 calls/s with the defaults, 9.3 calls/s with these settings.


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(line.startswith("GPU ") for line in out.splitlines())


def _alive(port):
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/api/tags", timeout=2) as r:
            return {m["name"] for m in json.load(r)["models"]}
    except OSError:
        return None


def start_llm(model="qwen3.5:9b"):
    """Start the LLM servers and return (clients, model name to use).
    Several GPUs: one ollama server per GPU (ports 11434, 11435, ...), SLOTS_PER_GPU parallel requests each, and a
    copy of `model` limited to THREADS_PER_SERVER CPU threads (same weights, only the name changes: "<model>-t4").
    One GPU or none: the lab's default server (A.ensure_ollama) and `model` unchanged."""
    n = gpu_count()
    if n < 2:
        A.ensure_ollama([model])
        return [A.connect(model=model)], model
    exe = os.path.expanduser("~/.local/bin/ollama")
    for g in range(n):
        port = PORT0 + g
        if _alive(port) is None:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "OLLAMA_HOST": f"127.0.0.1:{port}",
                   "OLLAMA_NUM_PARALLEL": str(SLOTS_PER_GPU), "OLLAMA_KEEP_ALIVE": "1h",
                   "OLLAMA_CONTEXT_LENGTH": "4096", "OLLAMA_MAX_LOADED_MODELS": "1"}
            log = open(os.path.expanduser(f"~/ollama-gpu{g}.log"), "a")
            subprocess.Popen([exe, "serve"], stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                             start_new_session=True, env=env)
    for g in range(n):
        for _ in range(60):
            if _alive(PORT0 + g) is not None:
                break
            time.sleep(1)
        else:
            raise RuntimeError(f"ollama server of GPU {g} does not answer: see ~/ollama-gpu{g}.log")
    fast = f"{model}-t{THREADS_PER_SERVER}"
    if fast not in _alive(PORT0):
        with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False) as f:
            f.write(f"FROM {model}\nPARAMETER num_thread {THREADS_PER_SERVER}\n")
        subprocess.run([exe, "create", fast, "-f", f.name], check=True, capture_output=True,
                       env={**os.environ, "OLLAMA_HOST": f"127.0.0.1:{PORT0}"})
        os.unlink(f.name)
    clients = [OpenAI(base_url=f"http://localhost:{PORT0 + g}/v1", api_key="ollama") for g in range(n)]
    A.client, A.MODEL = clients[0], fast
    print(f"{n} GPUs: {n} ollama servers (ports {PORT0}-{PORT0 + n - 1}), model {fast}")
    return clients, fast


# ---------------------------------------------------------------------------------------------------------------
# 1. Query -> criteria
# ---------------------------------------------------------------------------------------------------------------
IMPORTANCE_WEIGHTS = {"low": 1, "medium": 2, "high": 3}

SPLIT_PROMPT = """A traveller describes the hotel they are looking for. Split the request into separate criteria,
one per aspect of the hotel the traveller cares about. For each criterion give:
- "criterion": a short phrase that completes the sentence "The hotel satisfies the following criterion: ...";
- "necessary": true only if the traveller says the criterion is required ("must", "need", "essential",
  "absolutely", "non-negotiable"); "looking for", "would like" or "would be a plus" are not enough: false;
- "importance": "high" if the traveller insists on it ("really", "above all", "very important", "essential"),
  "low" if it is a bonus ("would be a plus", "if possible", "nice to have"), "medium" otherwise.
Answer with a JSON list only.

Request: "We would like a hotel with a nice breakfast, and the room absolutely needs to be big enough for a family of four."
Answer: [{{"criterion": "a good breakfast", "necessary": false, "importance": "medium"}}, {{"criterion": "rooms large enough for a family of four", "necessary": true, "importance": "medium"}}]

Request: "Looking for a cheap place near the convention center. Friendly staff would be a plus."
Answer: [{{"criterion": "low prices", "necessary": false, "importance": "medium"}}, {{"criterion": "close to the convention center", "necessary": false, "importance": "medium"}}, {{"criterion": "friendly staff", "necessary": false, "importance": "low"}}]

Request: "Free parking is essential for me, and above all I want a comfortable bed."
Answer: [{{"criterion": "free parking", "necessary": true, "importance": "high"}}, {{"criterion": "a comfortable bed", "necessary": false, "importance": "high"}}]

Request: "{query}"
Answer:"""


def split_query(query):
    """Criteria of the query: [{"criterion", "necessary", "importance"}, ...] (temperature 0: same query, same
    criteria, so the cached scores are reused)."""
    content = A.call_llm(SPLIT_PROMPT.format(query=query), temperature=0).choices[0].message.content
    found = re.search(r"\[.*\]", content or "", flags=re.S)
    if not found:
        raise ValueError(f"No JSON list in the answer: {content!r}")
    criteria = []
    for c in json.loads(found.group(0)):
        necessary = c.get("necessary", False)
        importance = str(c.get("importance", "medium")).lower()
        criteria.append({
            "criterion": str(c["criterion"]).strip().rstrip("."),
            "necessary": necessary if isinstance(necessary, bool) else str(necessary).lower() in ("true", "yes"),
            "importance": importance if importance in IMPORTANCE_WEIGHTS else "medium",
        })
    return criteria


def criteria_table(criteria):
    """The decomposition of the query, as shown to the user (index i = criterion C_i)."""
    df = pd.DataFrame(criteria)
    df["weight"] = df["importance"].map(IMPORTANCE_WEIGHTS)
    df.index = [f"C{i + 1}" for i in range(len(df))]
    return df


# ---------------------------------------------------------------------------------------------------------------
# 2-3. Claims, and the scores of the reviews
# ---------------------------------------------------------------------------------------------------------------
CLAIM_TEMPLATE = "The hotel satisfies the following criterion: {criterion}."
# The lab prompts, adapted. Their answer line asked how likely the argument is "valid": the LLM then rated whether the
# review is sound, not which side it takes, and often gave the same review 100% as a support AND as an attack
# (61% of the non-zero pairs). Now the answer line names the direction, and two sentences send unrelated or opposite
# reviews to 0% (10% of contradictory pairs left; see docs/architecture.pdf).
UNRELATED = "If the argument is unrelated to the statement, answer 0%."
IF_REFUTES = "If the argument refutes the statement, answer 0%."
IF_SUPPORTS = "If the argument supports the statement, answer 0%."
VALID = "that the considered argument is valid"
S_PROMPT = (A.S_PROMPT.replace("Please respond", f"{UNRELATED} {IF_REFUTES} Please respond")
            .replace(VALID, "that the considered argument supports the statement"))
A_PROMPT = (A.A_PROMPT.replace("Please respond", f"{UNRELATED} {IF_SUPPORTS} Please respond")
            .replace(VALID, "that the considered argument refutes the statement"))
assert IF_REFUTES in S_PROMPT and IF_SUPPORTS in A_PROMPT and VALID not in S_PROMPT + A_PROMPT


def claim_text(criterion):
    return CLAIM_TEMPLATE.format(criterion=criterion)


# The cache file depends on the model and on the prompts: changing a prompt starts a new cache
PROMPTS_ID = hashlib.sha1((S_PROMPT + A_PROMPT + CLAIM_TEMPLATE).encode()).hexdigest()[:8]


def scores_file(model):
    return RESULTS_DIR / f"scores_{model.replace(':', '_').replace('/', '_')}_{PROMPTS_ID}.json"


def score_reviews(reviews, criteria, clients, model, cache_model="qwen3.5:9b", tries=3):
    """Support and attack score of every review (rows of `reviews`) for every criterion.
    Cached in results/scores_<cache_model>_<PROMPTS_ID>.json under "review_id|criterion|support" (or attack).
    Returns {(review_id, criterion, relation): score}."""
    path = scores_file(cache_model)
    cache = json.loads(path.read_text()) if path.exists() else {}
    texts = [c["criterion"] for c in criteria]
    jobs = []
    for _, row in reviews.iterrows():
        for text in texts:
            for relation, template in (("support", S_PROMPT), ("attack", A_PROMPT)):
                key = f'{row["review_id"]}|{text}|{relation}'
                if key not in cache:
                    jobs.append((key, template.format(argument=H.review_text(row), claim=claim_text(text))))
    n_calls = len(reviews) * len(texts) * 2
    print(f"{n_calls} scores needed, {n_calls - len(jobs)} cached, {len(jobs)} LLM calls to make")

    def run(job):
        j, (key, prompt) = job
        for attempt in range(tries):
            try:
                content = A.call_llm(prompt, model=model, llm_client=clients[j % len(clients)]).choices[0].message.content
                return key, {"score": A.parse_likelihood(content or ""), "raw": content}
            except Exception as e:  # server error or no percentage in the answer
                error = f"{type(e).__name__}: {e}"
        return key, {"error": error}

    errors = {}
    if jobs:
        RESULTS_DIR.mkdir(exist_ok=True)
        t0 = time.time()
        workers = len(clients) * SLOTS_PER_GPU if len(clients) > 1 else 4
        with ThreadPoolExecutor(workers) as pool:
            for n, (key, res) in enumerate(pool.map(run, enumerate(jobs)), start=1):
                if "error" in res:
                    errors[key] = res["error"]
                else:
                    cache[key] = res
                if n % 500 == 0 or n == len(jobs):
                    path.write_text(json.dumps(cache, indent=0, ensure_ascii=False))
                    rate = n / (time.time() - t0)
                    print(f"  {n}/{len(jobs)} ({rate:.1f} calls/s, {(len(jobs) - n) / rate / 60:.1f} min left)")
    if errors:
        raise RuntimeError(f"{len(errors)} calls failed (not cached, run the cell again to retry), "
                           f"e.g. {next(iter(errors.items()))}")
    return {(r, t, rel): cache[f"{r}|{t}|{rel}"]["score"]
            for r in reviews["review_id"].astype(str) for t in texts for rel in ("support", "attack")}


# ---------------------------------------------------------------------------------------------------------------
# 4. One tree per (hotel, criterion), QE semantics
# ---------------------------------------------------------------------------------------------------------------
def build_tree(hotel_reviews, criterion, scores):
    """Claim C (base score 0.5) with two children per review: S<j> (support) and A<j> (attack); evaluated with QE."""
    nodes = [{"id": "C", "parent": None, "type": "claim", "score": 0.5, "text": claim_text(criterion)}]
    for j, (_, row) in enumerate(hotel_reviews.iterrows(), start=1):
        rid = str(row["review_id"])
        for prefix, relation in (("S", "support"), ("A", "attack")):
            nodes.append({"id": f"{prefix}{j}", "parent": "C", "type": relation,
                          "score": scores[(rid, criterion, relation)], "text": H.review_text(row), "review_id": rid})
    A.qe(nodes, mode="base")
    return nodes


def claim_scores(reviews, criteria, scores):
    """S_ik for every hotel (rows) and criterion (columns C1..CN), and the evaluated trees
    {"<hotel_id>|<criterion>": nodes}, also saved in results/trees.json for the audit."""
    S, trees = {}, {}
    for hotel_id, hotel_reviews in reviews.groupby("hotel_id"):
        for i, c in enumerate(criteria, start=1):
            nodes = build_tree(hotel_reviews, c["criterion"], scores)
            trees[f'{hotel_id}|{c["criterion"]}'] = nodes
            S.setdefault(f"C{i}", {})[hotel_id] = nodes[0]["final"]
    RESULTS_DIR.mkdir(exist_ok=True)
    TREES_FILE.write_text(json.dumps(trees, indent=0, ensure_ascii=False))
    return pd.DataFrame(S).rename_axis("hotel_id"), trees


# ---------------------------------------------------------------------------------------------------------------
# 5. Hotel score H_k = D_k * G_k
# ---------------------------------------------------------------------------------------------------------------
GATE_THRESHOLD = 0.5   # a criterion nobody mentions (S = 0.5) is not penalised


def aggregate(S, criteria, t=GATE_THRESHOLD):
    """D_k = sum_i w_i S_ik / sum_i w_i (all criteria), G_k = prod_i min(1, S_ik / t) ** gamma_i
    (gamma_i = 1 if C_i is necessary, else 0), H_k = D_k * G_k."""
    cols = [f"C{i + 1}" for i in range(len(criteria))]
    w = pd.Series([IMPORTANCE_WEIGHTS[c["importance"]] for c in criteria], index=cols)
    gamma = pd.Series([1 if c["necessary"] else 0 for c in criteria], index=cols)
    D = (S[cols] * w).sum(axis=1) / w.sum()
    G = ((S[cols] / t).clip(upper=1.0) ** gamma).prod(axis=1)
    return pd.concat({"H": D * G, "D": D, "G": G}, axis=1).join(S[cols])


def ranking(agg, hotels, top=10):
    """The hotels sorted by H_k, with their names."""
    out = agg.join(hotels["hotel"]).sort_values("H", ascending=False)
    out = out[["hotel"] + [c for c in out.columns if c != "hotel"]]
    return out.head(top).round(3)


# ---------------------------------------------------------------------------------------------------------------
# Audit of one S_ik
# ---------------------------------------------------------------------------------------------------------------
def audit(trees, hotel_id, criterion, width=160):
    """Draw the tree of (hotel, criterion) with the lab's viz (only the nodes with a score > 0: the others do not
    change S_ik) and return the reviews with their support and attack scores."""
    nodes = trees[f"{hotel_id}|{criterion}"]
    shown = [n for n in nodes if n["parent"] is None or n["score"] > 0]
    print(f'{nodes[0]["text"]}  ->  S = {nodes[0]["final"]:.3f}  '
          f'({len(shown) - 1} of {len(nodes) - 1} nodes have a score > 0)')
    A.viz(shown, figsize=(max(9, 1.1 * (len(shown) - 1)), 5), title=f"hotel {hotel_id}")
    rows = {}
    for n in nodes[1:]:
        r = rows.setdefault(n["id"][1:], {"review": n["text"][:width] + ("…" if len(n["text"]) > width else "")})
        r[n["type"]] = n["score"]
    table = pd.DataFrame(rows.values(), index=[f"R{j}" for j in rows])[["support", "attack", "review"]]
    return table.sort_values(["support", "attack"], ascending=False)
