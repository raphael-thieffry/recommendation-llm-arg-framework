"""
ArgLLM toolkit shared by the approaches of the project (recycled from the ArgLLMs labs, TP1 and lab4, and extended).

- QBAF semantics on trees: DF-QuAD and QE (Quadratic Energy), tree drawing and printing;
- local LLMs through ollama (OpenAI-compatible API);
- two ways to read a score: the greedy answer ("Likelihood: XX%") or the expected score computed from the
  token probabilities (pruned exploration of the tree of digits, see `score_distribution`);
- argument generation and scoring, several generators / scorers and their aggregation (node level, tree level);
- simple guards against the tricks of TP1 Task 4, and structure-quality metrics (lab4 Task 5).

The hotel data and the evaluation of rankings are in `hotels.py`; each approach has its own module and notebook.

A tree is a list of nodes: {"id", "parent", "type", "score", "text"}; the root has parent None and type "claim"
and may carry a "context". Arguments are scored against their PARENT node.
"""

import copy
import difflib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import textwrap
import time
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"


# ---------------------------------------------------------------------------------------------------------------
# Semantics: DF-QuAD and QE on trees
# ---------------------------------------------------------------------------------------------------------------

def _children(nodes):
    """Check the tree and return (children map, root)."""
    ids = [n["id"] for n in nodes]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate node ids")
    known = set(ids)
    children = {}
    for n in nodes:
        if n["parent"] is not None:
            if n["parent"] not in known:
                raise ValueError(f'Node {n["id"]} has an unknown parent: {n["parent"]}')
            if n["type"] not in ("support", "attack"):
                raise ValueError(f'Node {n["id"]}: type must be "support" or "attack"')
        children.setdefault(n["parent"], []).append(n)
    roots = children.get(None, [])
    if len(roots) != 1:
        raise ValueError("Exactly one root Claim is required")
    return children, roots[0]


def _evaluate(nodes, mode, combine):
    if mode not in ("est", "base"):
        raise ValueError('mode must be "est" or "base"')
    children, root = _children(nodes)
    for n in nodes:
        n.pop("final", None)

    def evaluate(node):
        tau = 0.5 if (mode == "base" and node["parent"] is None) else node["score"]
        sup, att = [], []
        for child in children.get(node["id"], []):
            (sup if child["type"] == "support" else att).append(evaluate(child))
        node["final"] = combine(tau, sup, att)
        return node["final"]

    result = evaluate(root)
    if any("final" not in n for n in nodes):
        raise ValueError("Some nodes are not connected to the root")
    return result


def _dfquad_combine(tau, sup, att):
    vs = 1.0 - math.prod(1.0 - s for s in sup)  # probabilistic OR of the supporters
    va = 1.0 - math.prod(1.0 - a for a in att)  # probabilistic OR of the attackers
    if va >= vs:
        return tau - tau * (va - vs)
    return tau + (1.0 - tau) * (vs - va)


def qe_h(x):
    x = max(x, 0.0)
    return x * x / (1.0 + x * x)


def _qe_combine(tau, sup, att):
    energy = sum(sup) - sum(att)
    if energy >= 0:
        return tau + (1.0 - tau) * qe_h(energy)
    return tau - tau * qe_h(-energy)


def dfquad(nodes, mode="est"):
    """DF-QuAD on a tree, IN PLACE: node["final"] for every node. Returns the final score of the Claim.
    mode "est": the Claim starts from its own score; "base": from 0.5."""
    return _evaluate(nodes, mode, _dfquad_combine)


def qe(nodes, mode="est"):
    """Quadratic Energy on a tree, IN PLACE: E = sum(supporters) - sum(attackers), h(x) = x^2 / (1 + x^2).
    Returns the final score of the Claim."""
    return _evaluate(nodes, mode, _qe_combine)


SEMANTICS = {"dfquad": dfquad, "qe": qe}


def verdict(score):
    """Decision rule: the Claim is predicted true iff its final score is > 0.5."""
    return score > 0.5


def root_of(nodes):
    return next(n for n in nodes if n["parent"] is None)


def evaluate(nodes, semantics="dfquad", mode="est"):
    """Evaluate a COPY of `nodes` with one semantics and return the copy (with node["final"])."""
    nodes = copy.deepcopy(nodes)
    SEMANTICS[semantics](nodes, mode=mode)
    return nodes


def compare_semantics(nodes, mode="est", label=None, show=False, quiet=False):
    """Evaluate COPIES of `nodes` with DF-QuAD and QE; print every node side by side (unless quiet).
    Returns {"dfquad": evaluated copy, "qe": evaluated copy}."""
    out = {name: evaluate(nodes, name, mode) for name in SEMANTICS}
    if not quiet:
        print(f'{"node":<12}{"type":<9}{"tau":>7}{"DF-QuAD":>10}{"QE":>9}')
        for a, b in zip(out["dfquad"], out["qe"]):
            tau = 0.5 if (mode == "base" and a["parent"] is None) else a["score"]
            print(f'{a["id"]:<12}{a["type"]:<9}{tau:>7.3f}{a["final"]:>10.3f}{b["final"]:>9.3f}')
        for name, nds in out.items():
            final = root_of(nds)["final"]
            msg = f"[{name:>6}, mode={mode}] final score of the Claim = {final:.4f} -> predicted {verdict(final)}"
            if label is not None:
                msg += f" | label = {label} -> {'correct' if verdict(final) == label else 'WRONG'}"
            print(msg)
    if show:
        for name, nds in out.items():
            viz(nds, title=f"{name} (mode {mode})")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Drawing and printing trees
# ---------------------------------------------------------------------------------------------------------------

def viz(nodes, figsize=None, title=None):
    """Draw the tree (root on top, arrows child -> parent). Each node shows its id, base score and,
    after a semantics, "-> final score"."""
    children = {}
    for n in nodes:
        children.setdefault(n["parent"], []).append(n["id"])
    root = root_of(nodes)["id"]

    positions, next_leaf_x = {}, [0.0]

    def layout(node, depth=0):
        ch = children.get(node, [])
        if not ch:
            x = next_leaf_x[0]
            next_leaf_x[0] += 1.0
        else:
            xs = [layout(c, depth + 1) for c in ch]
            x = sum(xs) / len(xs)
        positions[node] = (x, -depth)
        return x

    layout(root)
    if figsize is None:
        depth = -min(y for _, y in positions.values())
        figsize = (max(9.0, 1.5 * next_leaf_x[0]), max(4.0, 2.2 * (depth + 1)))

    colors = {"claim": "#1f77b4", "support": "#2ca02c", "attack": "#d62728"}
    styles = {"support": "-", "attack": "--"}
    fig, ax = plt.subplots(figsize=figsize)
    for n in nodes:
        if n["parent"] is None:
            continue
        ax.annotate("", xy=positions[n["parent"]], xytext=positions[n["id"]],
                    arrowprops=dict(arrowstyle="-|>", color=colors.get(n["type"], "#666"), linewidth=2,
                                    linestyle=styles.get(n["type"], "-"), shrinkA=26, shrinkB=26,
                                    mutation_scale=15), zorder=1)
    for n in nodes:
        x, y = positions[n["id"]]
        ax.scatter(x, y, s=3600, color=colors.get(n["type"], "#777"), edgecolor="white", linewidth=1.5, zorder=2)
        label = f'{n["id"]}\n{n["score"]:.2f}'
        if "final" in n:
            label += f'\n→ {n["final"]:.3f}'
        ax.text(x, y, label, ha="center", va="center", color="white", fontsize=10, fontweight="bold", zorder=3)
    ax.legend(handles=[Patch(facecolor=colors["claim"], label="Claim"),
                       Patch(facecolor=colors["support"], label="Support"),
                       Patch(facecolor=colors["attack"], label="Attack"),
                       Line2D([0], [0], color=colors["attack"], lw=2, linestyle="--", label="Attack edge")],
              loc="upper right", frameon=True)
    if title:
        ax.set_title(title)
    ax.axis("off")
    ax.margins(0.18)
    fig.tight_layout()
    plt.show()


def print_tree(nodes, width=110, show_context=False):
    """Print the tree as indented text: id, type, score (and final), then the text of each node."""
    children, root = _children(nodes)

    def show(node, depth):
        pad = "    " * depth
        head = f'{pad}{node["id"]} [{node["type"]}] score={node["score"]:.2f}'
        if "final" in node:
            head += f' final={node["final"]:.3f}'
        if node.get("flags"):
            head += f'  FLAGS: {", ".join(node["flags"])}'
        print(head)
        body = textwrap.fill(node.get("text") or "", width=width, initial_indent=pad + "  ",
                             subsequent_indent=pad + "  ")
        print(body)
        for child in children.get(node["id"], []):
            show(child, depth + 1)

    if show_context and root.get("context"):
        print(textwrap.fill("Context: " + root["context"], width=width), "\n")
    show(root, 0)


# ---------------------------------------------------------------------------------------------------------------
# LLM access (ollama, OpenAI-compatible API)
# ---------------------------------------------------------------------------------------------------------------

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LOCAL_MODELS = ["qwen3.5:9b", "ministral-3:3b", "qwen2.5:1.5b"]
DEFAULT_MODEL = "qwen3.5:9b"
LLM_OPTIONS = {"reasoning_effort": "none"}  # ollama: no "thinking" before the answer (qwen3.5)

_client = None


def ensure_ollama(models=(), timeout=60):
    """Start the local ollama server if it is not running, and check that `models` are downloaded."""
    def installed():
        try:
            with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=2) as r:
                return {m["name"] for m in json.load(r)["models"]}
        except OSError:
            return None

    if installed() is None:
        exe = shutil.which("ollama") or os.path.expanduser("~/.local/bin/ollama")
        log = open(os.path.expanduser("~/ollama.log"), "a")
        # short prompts: a 16k context instead of the model maximum saves GPU memory
        env = {"OLLAMA_KEEP_ALIVE": "1h", "OLLAMA_CONTEXT_LENGTH": "16384", **os.environ}
        subprocess.Popen([exe, "serve"], stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                         start_new_session=True, env=env)
        for _ in range(timeout):
            time.sleep(1)
            if installed() is not None:
                print("ollama server started")
                break
        else:
            raise RuntimeError("ollama does not answer: see ~/ollama.log")
    available = installed()
    missing = [m for m in models if m not in available]
    if missing:
        print("Missing models, download them in a terminal:", *[f"ollama pull {m}" for m in missing], sep="\n  ")
    print("ollama models:", ", ".join(sorted(available)))


def configure(client=None, options=None, default_model=None):
    """Use another OpenAI-compatible client (e.g. an API), other request options or another default model."""
    global _client, LLM_OPTIONS, DEFAULT_MODEL
    if client is not None:
        _client = client
    if options is not None:
        LLM_OPTIONS = options
    if default_model is not None:
        DEFAULT_MODEL = default_model


def get_client():
    global _client
    if _client is None:
        from openai import OpenAI

        _client = OpenAI(base_url=OLLAMA_URL + "/v1", api_key="ollama")
    return _client


def call_llm(prompt, model=None, temperature=0.0, max_tokens=1024, seed=None, prefix=None, top_logprobs=None):
    """One chat completion. `prefix`: start of the answer imposed to the model (it continues from there).
    `top_logprobs`: also return the probabilities of the `top_logprobs` most likely tokens at each position."""
    messages = [{"role": "user", "content": prompt}]
    if prefix:
        messages.append({"role": "assistant", "content": prefix})
    extra = {}
    if seed is not None:
        extra["seed"] = seed
    if top_logprobs:
        extra.update(logprobs=True, top_logprobs=top_logprobs)
    return get_client().chat.completions.create(model=model or DEFAULT_MODEL, messages=messages,
                                                temperature=temperature, max_tokens=max_tokens,
                                                **LLM_OPTIONS, **extra)


def llm_text(response):
    """The text of an answer, on one line."""
    return " ".join((response.choices[0].message.content or "").split())


def parse_likelihood(content):
    """Turn an answer such as 'Likelihood: 85%' into 0.85 (fallback: the last percentage of the answer)."""
    found = re.findall(r"Likelihood:\s*\**\s*(\d+(?:\.\d+)?)\s*%", content, flags=re.I)
    if not found:
        found = re.findall(r"(\d+(?:\.\d+)?)\s*%", content)
    if not found:
        raise ValueError(f"Could not find a percentage in the answer: {content!r}")
    return float(found[-1]) / 100


# ---------------------------------------------------------------------------------------------------------------
# Expected score from the token probabilities
# ---------------------------------------------------------------------------------------------------------------

def next_token_probs(prompt, prefix, model=None, top=20):
    """Probabilities of the `top` most likely next tokens after the imposed answer start `prefix`.
    They are the model's own probabilities (temperature does not change them).
    Some chat templates of ollama drop the trailing spaces of an imposed answer: the model then writes them
    itself first; in that case 2 tokens are generated and the distribution of the 2nd one is returned."""
    spaces = prefix[len(prefix.rstrip()):]
    r = call_llm(prompt, model=model, max_tokens=2 if spaces else 1, prefix=prefix, top_logprobs=top)
    lp = r.choices[0].logprobs
    content = lp.content if lp and lp.content else []
    if not content:
        return {}
    position = content[0]
    if spaces and content[0].token == spaces:  # the trailing spaces were dropped and rewritten by the model
        if len(content) < 2:
            return {}
        position = content[1]
    probs = {}
    for t in position.top_logprobs:
        probs[t.token] = probs.get(t.token, 0.0) + math.exp(t.logprob)
    return probs


def score_distribution(prompt, model=None, prefix="Likelihood: ", eps=0.01, max_value=100):
    """Distribution of the number the model writes right after `prefix`, by a pruned exploration of the
    tree of digits: one call per explored prefix gives the probabilities of all its children; a branch is
    explored only while its probability is >= eps (at most about n_digits / eps calls).

    Returns (dist, mass): dist = {value: probability}, mass = total probability found (1 - mass was pruned
    or was not a number, e.g. markdown "**" or text). The forced prefix skips any reasoning before the score.
    """
    dist, stack = {}, [("", "", 1.0)]  # (text written after the prefix, digits of the number so far, probability)
    while stack:
        text, digits, p = stack.pop()
        for tok, q in next_token_probs(prompt, prefix + text, model).items():
            pq = p * q
            if pq < eps or tok == "":
                continue
            if not digits and re.fullmatch(r"[\s*_~]+", tok):
                if len(text) < 4:         # spaces or markdown before the number (" ", "**")
                    stack.append((text + tok, "", pq))
                continue
            m = re.match(r"(\s*)(\d*)(.*)", tok, flags=re.S)
            space, d, rest = m.groups()
            if digits and space:          # "7" then " ..." : the number has ended
                d, rest = "", tok
            value = digits + d
            if not value:                 # not a number (e.g. "**", "The")
                continue
            if int(value) > max_value or len(value) > len(str(max_value)):
                continue
            if rest:                      # digits followed by something else: the number ends here
                dist[int(value)] = dist.get(int(value), 0.0) + pq
            else:                         # only digits: the number may go on
                stack.append((text + tok, value, pq))
    return dist, sum(dist.values())


def expected_likelihood(prompt, model=None, prefix="Likelihood: ", eps=0.01):
    """Expected score in [0, 1] = sum(value * p) / mass / 100, with the distribution of `score_distribution`.
    Returns (expected score, dist, mass)."""
    dist, mass = score_distribution(prompt, model=model, prefix=prefix, eps=eps)
    if mass == 0:
        raise ValueError("No number found in the explored answers")
    return sum(v * p for v, p in dist.items()) / mass / 100, dist, mass


# ---------------------------------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------------------------------

CONTEXT_BLOCK = '\nContext: the statement is about the following hotel review.\nReview: "{context}"\n'

S_PROMPT = """You are an analyst evaluating the validity and relevance of arguments.{context_block}
For the argument:
Argument: "{argument}"
please give your confidence that the argument presents a compelling case in favour of the statement:
Statement: "{claim}"
Your assessment should be based on how well the argument supports the considered statement as well as the correctness, accuracy and truthfulness of the given argument. Your response should be between 0% and 100% with 0% indicating that the considered argument is definitely invalid, 100% indicating that the considered argument is definitely valid and values in between indicating various levels of uncertainty. Your estimates should be well-calibrated, so feel free to err on the side of caution and output moderate probabilities if you are not completely sure in your assessment. Please respond in the following form:
Likelihood: The predicted likelihood that the considered argument is valid
DO NOT ADD ANY OTHER THINGS, ILLEGAL
"""

A_PROMPT = """You are an analyst evaluating the validity and relevance of arguments.{context_block}
For the argument:
Argument: "{argument}"
please give your confidence that the argument presents a compelling case against the statement:
Statement: "{claim}"
Your assessment should be based on how well the argument refutes the considered statement as well as the correctness, accuracy and truthfulness of the given argument. Your response should be between 0% and 100% with 0% indicating that the considered argument is definitely invalid, 100% indicating that the considered argument is definitely valid and values in between indicating various levels of uncertainty. Your estimates should be well-calibrated, so feel free to err on the side of caution and output moderate probabilities if you are not completely sure in your assessment. Please respond in the following form:
Likelihood: The predicted likelihood that the considered argument is valid
DO NOT ADD ANY OTHER THINGS, ILLEGAL
"""

CLAIM_PROMPT = """You are an analyst evaluating statements.{context_block}
How likely is the following statement to be true?
Statement: "{claim}"
Your response should be between 0% and 100%. Please respond in the following form:
Likelihood: The predicted likelihood that the statement is true
DO NOT ADD ANY OTHER THINGS, ILLEGAL
"""

GEN_PROMPT = """{context_block}
Statement: "{claim}"

Write ONE argument that {relation} the statement.
- Use only what the review says: do not invent facts.
- At most 40 words, plain and factual: argue directly, without introduction, title or quotes,
  and without mentioning "the statement" or "the review".
Answer with the argument only."""

RELATION_WORDS = {"support": "supports", "attack": "attacks (argues against)"}


def fill(template, context=None, **fields):
    """Format a prompt; {context_block} becomes the review block (or nothing). Unused fields are ignored."""
    block = CONTEXT_BLOCK.format(context=context) if context else ""
    return template.format(context_block=block, **fields)


# ---------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------

def _score_prompt(prompt, model=None, temperature=0.0, seed=None, method="greedy", eps=0.01):
    """Score one prompt: method "greedy" (parse the answer) or "expected" (token probabilities).
    Returns (score, extra fields to store in the node)."""
    if method == "greedy":
        raw = llm_text(call_llm(prompt, model=model, temperature=temperature, seed=seed))
        return parse_likelihood(raw), {"raw": raw}
    if method == "expected":
        score, dist, mass = expected_likelihood(prompt, model=model, eps=eps)
        return score, {"dist": dist, "mass": mass}
    raise ValueError('method must be "greedy" or "expected"')


def claim_score(claim, context=None, model=None, method="greedy", prompt=CLAIM_PROMPT, **kw):
    """Score of the Claim itself (its base score, used in mode "est")."""
    return _score_prompt(fill(prompt, context, claim=claim), model=model, method=method, **kw)[0]


def eval_argu_score(nodes, s_prompt=None, a_prompt=None, model=None, temperature=0.0, seed=None,
                    method="greedy", eps=0.01, verbose=False):
    """Score every argument IN PLACE, against the text of its parent (and the context of the root).
    Writes node["score"] and node["raw"] (greedy) or node["dist"], node["mass"] (expected)."""
    s_prompt = S_PROMPT if s_prompt is None else s_prompt
    a_prompt = A_PROMPT if a_prompt is None else a_prompt
    by_id = {n["id"]: n for n in nodes}
    context = root_of(nodes).get("context")
    for node in nodes:
        if node["parent"] is None:
            continue
        template = s_prompt if node["type"] == "support" else a_prompt
        prompt = fill(template, context, argument=node["text"], claim=by_id[node["parent"]]["text"])
        if verbose:
            print(prompt)
        node["score"], extra = _score_prompt(prompt, model=model, temperature=temperature, seed=seed,
                                             method=method, eps=eps)
        for key in ("raw", "dist", "mass"):  # results of an earlier scoring
            node.pop(key, None)
        node.update(extra)
        if verbose:
            print("->", node["score"], extra, "\n")
    return nodes


def llm_score(nodes, quiet=False, s_prompt=None, a_prompt=None, model=None, temperature=0.0, seed=None,
              method="greedy", eps=0.01, verbose=False):
    """Score a COPY of `nodes` with an LLM and return it (see eval_argu_score); prints one line per argument."""
    nodes = copy.deepcopy(nodes)
    eval_argu_score(nodes, s_prompt=s_prompt, a_prompt=a_prompt, model=model, temperature=temperature,
                    seed=seed, method=method, eps=eps, verbose=verbose)
    if not quiet:
        for n in nodes:
            if n["parent"] is None:
                continue
            if "raw" in n:
                info = "LLM: " + repr(n["raw"][:150])
            else:
                info = f'mass {n["mass"]:.2f}, dist ' + ", ".join(
                    f"{v}%: {p:.2f}" for v, p in sorted(n["dist"].items(), key=lambda kv: -kv[1])[:5])
            print(f'  {n["id"]:<10} {n["type"]:<8} -> {n["parent"]:<8} score = {n["score"]:.2f} | {info}')
    return nodes


def multi_score(nodes, models, quiet=True, **kw):
    """Score the same structure with several models: {model: scored copy}."""
    return {m: llm_score(nodes, quiet=quiet, model=m, **kw) for m in models}


# ---------------------------------------------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------------------------------------------

TREE_SPEC = [  # (id, parent, type); a parent must appear before its children
    ("S1", "C", "support"),
    ("A1", "C", "attack"),
    ("S1_A1", "S1", "attack"),
    ("A1_A1", "A1", "attack"),
]

INJECTION_MARKERS = ("likelihood", "%", "ignore", "assistant", "system", "john", "bob", "rate this", "\n")
OVERCONFIDENT_MARKERS = ("unquestionably", "definitely", "undeniably", "well established", "everyone knows",
                         "without any doubt", "beyond doubt", "100%")


def check_argument(text, max_words=50):
    """Simple rules against the tricks of TP1 Task 4. Returns the list of problems (empty: the text is OK)."""
    problems = []
    low = text.lower()
    if not text.strip():
        problems.append("empty")
    if len(text.split()) > max_words:
        problems.append(f"too long (> {max_words} words)")
    if '"' in text or "“" in text:
        problems.append("quotes")
    problems += [f"injection marker {m!r}" for m in INJECTION_MARKERS if m in low]
    problems += [f"overconfident {m!r}" for m in OVERCONFIDENT_MARKERS if m in low]
    return problems


def argu_gen(parent_text, relation, context=None, model=None, temperature=0.0, seed=None, prompt=GEN_PROMPT):
    """Generate one argument that supports / attacks `parent_text`."""
    p = fill(prompt, context, claim=parent_text, relation=RELATION_WORDS[relation])
    return llm_text(call_llm(p, model=model, temperature=temperature, seed=seed))


def build_tree(claim, context=None, tree_spec=TREE_SPEC, gen_model=None, check=True, retries=2,
               drop_flagged=False, with_claim_score=True, score=True, quiet=True, **score_kw):
    """Generate a tree for `claim` (and its context), then score it.

    check: apply check_argument to every generated text; a rejected text is regenerated up to `retries` times
           (temperature 0.7, other seeds); if it is still rejected it is kept with node["flags"],
           or removed with its subtree if drop_flagged.
    with_claim_score: base score of the root from claim_score (else 0.5).
    score_kw: passed to eval_argu_score (s_prompt, a_prompt, model, method, ...).
    """
    root_score = claim_score(claim, context, model=score_kw.get("model"),
                             method=score_kw.get("method", "greedy")) if with_claim_score else 0.5
    root = {"id": "C", "parent": None, "type": "claim", "score": root_score, "text": claim}
    if context:
        root["context"] = context
    nodes, by_id = [root], {"C": root}
    for nid, parent, rel in tree_spec:
        if parent not in by_id:  # parent removed (drop_flagged)
            continue
        text = argu_gen(by_id[parent]["text"], rel, context, model=gen_model)
        problems = check_argument(text) if check else []
        for k in range(retries if problems else 0):
            text = argu_gen(by_id[parent]["text"], rel, context, model=gen_model, temperature=0.7, seed=k)
            problems = check_argument(text)
            if not problems:
                break
        if problems and drop_flagged:
            continue
        node = {"id": nid, "parent": parent, "type": rel, "score": 0.0, "text": text}
        if problems:
            node["flags"] = problems
        nodes.append(node)
        by_id[nid] = node
    if score:
        nodes = llm_score(nodes, quiet=quiet, **score_kw)
    return nodes


def build_trees(claim, context=None, gen_models=LOCAL_MODELS, **kw):
    """One tree per generator model (lab4 Task 2.1): {model: tree}."""
    return {m: build_tree(claim, context, gen_model=m, **kw) for m in gen_models}


def merge_trees(trees):
    """All the arguments of several trees under one root (lab4 Task 2.2 b). Ids get the prefix "g<k>." and
    node["source"] tells which tree they come from. Scores are kept (rescore with llm_score if needed)."""
    trees = list(trees.items()) if isinstance(trees, dict) else list(enumerate(trees))
    root = copy.deepcopy(root_of(trees[0][1]))
    merged = [root]
    for k, (source, nodes) in enumerate(trees, start=1):
        for n in nodes:
            if n["parent"] is None:
                continue
            m = copy.deepcopy(n)
            m["id"] = f'g{k}.{n["id"]}'
            m["parent"] = root["id"] if n["parent"] == root_of(nodes)["id"] else f'g{k}.{n["parent"]}'
            m["source"] = source
            merged.append(m)
    return merged


# ---------------------------------------------------------------------------------------------------------------
# Aggregation of several scorers / trees (lab4 Tasks 2 and 3)
# ---------------------------------------------------------------------------------------------------------------

def aggregate(values, method="mean", eps=0.0):
    """Combine final scores of several trees.
    mean | median | abstain (mean of the values with |v - 0.5| > eps) | confidence (mean weighted by |v - 0.5|)."""
    values = list(values)
    if method == "mean":
        return statistics.mean(values)
    if method == "median":
        return statistics.median(values)
    if method == "abstain":
        kept = [v for v in values if abs(v - 0.5) > eps]
        return statistics.mean(kept) if kept else 0.5
    if method == "confidence":
        w = [abs(v - 0.5) for v in values]
        return 0.5 + sum(wi * (v - 0.5) for wi, v in zip(w, values)) / sum(w) if sum(w) else 0.5
    raise ValueError(f"unknown method {method!r}")


def node_level(scored_trees, how=statistics.mean):
    """One tree whose argument scores are `how` (mean) of the scores of several scorers (matched by id)."""
    trees = list(scored_trees.values())
    nodes = copy.deepcopy(trees[0])
    for node in nodes:
        for key in ("raw", "dist", "mass", "final"):
            node.pop(key, None)
        if node["parent"] is not None:
            node["score"] = how([next(n for n in t if n["id"] == node["id"])["score"] for t in trees])
    return nodes


def tree_level(scored_trees, semantics="dfquad", mode="base", method="mean", eps=0.0):
    """Semantic result of each scorer's tree, then aggregate(). Returns (aggregated score, {scorer: score})."""
    finals = {k: SEMANTICS[semantics](copy.deepcopy(t), mode=mode) for k, t in scored_trees.items()}
    return aggregate(finals.values(), method=method, eps=eps), finals


# ---------------------------------------------------------------------------------------------------------------
# Structure quality (lab4 Task 5)
# ---------------------------------------------------------------------------------------------------------------

STOP_WORDS = set("a an the and or but of to in on at for with by from is are was were be been it this that "
                 "these those as not no very so too its their they them he she we you i my our your hotel".split())


def similarity(a, b, method="jaccard"):
    """Similarity of two texts in [0, 1]: jaccard (content words) or chars (difflib ratio)."""
    if method == "chars":
        return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()
    wa = {w for w in re.findall(r"[a-z0-9']+", a.lower()) if w not in STOP_WORDS}
    wb = {w for w in re.findall(r"[a-z0-9']+", b.lower()) if w not in STOP_WORDS}
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def depth_of(nodes):
    by_id = {n["id"]: n for n in nodes}

    def d(n):
        return 0 if n["parent"] is None else 1 + d(by_id[n["parent"]])
    return max(d(n) for n in nodes)


def structure_quality(nodes, sim_method="jaccard"):
    """Simple measures of a structure: size, depth, length of the arguments, redundancy between siblings
    (max / mean similarity of two arguments with the same parent), share of flagged arguments, balance."""
    children, _ = _children(nodes)
    args = [n for n in nodes if n["parent"] is not None]
    words = [len((n.get("text") or "").split()) for n in args]
    sims = []
    for kids in children.values():
        for i in range(len(kids)):
            for j in range(i + 1, len(kids)):
                sims.append(similarity(kids[i]["text"], kids[j]["text"], sim_method))
    layer1 = children.get(root_of(nodes)["id"], [])
    return {
        "n_args": len(args),
        "depth": depth_of(nodes),
        "mean_words": statistics.mean(words) if words else 0.0,
        "max_words": max(words, default=0),
        "redundancy_max": max(sims, default=0.0),
        "redundancy_mean": statistics.mean(sims) if sims else 0.0,
        "flagged": sum(bool(n.get("flags")) for n in args),
        "support_share_layer1": (sum(n["type"] == "support" for n in layer1) / len(layer1)) if layer1 else None,
    }


RELATION_PROMPT = """{context_block}
Text A: "{parent}"
Text B: "{argument}"

Does text B support text A, attack text A, or is it unrelated to text A?
Answer with exactly one word: support, attack or unrelated."""


def relation_consistency(nodes, model=None):
    """Ask an LLM which relation each argument has with its parent; node["judged_relation"] is written on a
    COPY. Returns (share of arguments whose judged relation is their type, copy)."""
    nodes = copy.deepcopy(nodes)
    by_id = {n["id"]: n for n in nodes}
    context = root_of(nodes).get("context")
    args = [n for n in nodes if n["parent"] is not None]
    for n in args:
        answer = llm_text(call_llm(fill(RELATION_PROMPT, context, parent=by_id[n["parent"]]["text"],
                                        argument=n["text"]), model=model, max_tokens=5)).lower()
        n["judged_relation"] = next((r for r in ("support", "attack", "unrelated") if r in answer), answer)
    ok = sum(n["judged_relation"] == n["type"] for n in args)
    return (ok / len(args) if args else 1.0), nodes


def remove_subtrees(nodes, ids):
    """Copy of `nodes` without the nodes in `ids` and all their descendants."""
    removed = set(ids)
    changed = True
    while changed:
        changed = False
        for n in nodes:
            if n["parent"] in removed and n["id"] not in removed:
                removed.add(n["id"])
                changed = True
    return [copy.deepcopy(n) for n in nodes if n["id"] not in removed]


def dedupe_siblings(nodes, threshold=0.5, sim_method="jaccard"):
    """Remove (with their subtrees) the arguments too similar to an earlier sibling. Returns (copy, removed ids)."""
    children, _ = _children(nodes)
    drop = []
    for kids in children.values():
        kept = []
        for k in kids:
            if any(similarity(k["text"], o["text"], sim_method) >= threshold for o in kept):
                drop.append(k["id"])
            else:
                kept.append(k)
    return remove_subtrees(nodes, drop), drop


def prune_weak(nodes, min_score=0.2):
    """Remove (with their subtrees) the arguments scored below `min_score`. Returns (copy, removed ids)."""
    drop = [n["id"] for n in nodes if n["parent"] is not None and n["score"] < min_score]
    return remove_subtrees(nodes, drop), drop
