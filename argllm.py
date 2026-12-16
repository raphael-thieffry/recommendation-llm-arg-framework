"""
Code of the ArgLLM labs, reused as is (lab 4 versions): DF-QuAD and QE semantics, tree visualisation,
local ollama server, call_llm, parse_likelihood and the scoring prompts S_PROMPT / A_PROMPT.

Only change: the lab's notebook cell that created `client` at import is the function `connect()` here,
and call_llm always sends LOCAL_OPTIONS (every client is a local ollama server in this project).
"""

import json
import os
import re
import shutil
import subprocess
import time
import urllib.request

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from openai import OpenAI


# ---------------------------------------------------------------------------------------------------------------
# Semantics (lab 4, sections 0.2 and 0.3)
# ---------------------------------------------------------------------------------------------------------------
def dfquad(nodes: list[dict], mode="est"):
    """
    Flat recursive DF-QuAD.

    nodes:
        [
            {"id": "C",  "parent": None, "type": "claim",   "score": 0.5},
            {"id": "S1", "parent": "C",  "type": "support", "score": 0.8},
            {"id": "A1", "parent": "C",  "type": "attack",  "score": 0.7},
        ]

    mode:
        "est":  every node starts from its own "score" (its base score)
        "base": the root Claim starts from 0.5; all other nodes keep their own "score"

    The base scores in node["score"] are NOT changed.
    The result of each node is stored in node["final"].

    Returns:
        The final score of the root Claim.
    """
    if mode not in ("est", "base"):
        raise ValueError('mode must be "est" or "base"')

    ids = {n["id"] for n in nodes}
    if len(ids) != len(nodes):
        raise ValueError("Duplicate node ids")
    for n in nodes:
        if n["parent"] is not None and n["parent"] not in ids:
            raise ValueError(f'Node {n["id"]} has an unknown parent: {n["parent"]}')
        n.pop("final", None)  # clear results of a previous run

    children_map = {}
    for node in nodes:
        children_map.setdefault(node["parent"], []).append(node)

    visiting = set()

    def evaluate(node):
        node_id = node["id"]

        if node_id in visiting:
            raise ValueError("Cycle detected")

        visiting.add(node_id)

        if mode == "base" and node["parent"] is None:
            tau = 0.5
        else:
            tau = node["score"]

        support = []
        attack = []

        for child in children_map.get(node_id, []):
            score = evaluate(child)

            if child["type"] == "support":
                support.append(score)
            elif child["type"] == "attack":
                attack.append(score)

        vs = 1.0
        for s in support:
            vs *= (1.0 - s)
        vs = 1.0 - vs

        va = 1.0
        for a in attack:
            va *= (1.0 - a)
        va = 1.0 - va

        if va >= vs:
            result = tau - tau * (va - vs)
        else:
            result = tau + (1.0 - tau) * (vs - va)

        node["final"] = max(0.0, min(1.0, result))

        visiting.remove(node_id)

        return node["final"]

    roots = [n for n in nodes if n["parent"] is None]

    if len(roots) != 1:
        raise ValueError("Exactly one root Claim is required")
    return evaluate(roots[0])


def qe_h(x):
    x = max(x, 0.0)
    return x * x / (1.0 + x * x)


def qe(nodes: list[dict], mode="est"):
    """
    Quadratic Energy (QE) semantics on a tree.

    nodes: same format as dfquad, [{"id", "parent", "type", "score"}, ...]
    mode:  "est": every node starts from its own "score"
           "base": the root Claim starts from 0.5; other nodes keep their "score"

    For each node: E = sum(final of supporters) - sum(final of attackers)
        E >= 0:  final = tau + (1 - tau) * h(E)
        E <  0:  final = tau - tau * h(-E)
        where h(x) = x^2 / (1 + x^2)
    Base scores are not changed; results are stored in node["final"].
    Returns the final score of the root Claim.
    """
    if mode not in ("est", "base"):
        raise ValueError('mode must be "est" or "base"')

    ids = {n["id"] for n in nodes}
    if len(ids) != len(nodes):
        raise ValueError("Duplicate node ids")
    for n in nodes:
        if n["parent"] is not None and n["parent"] not in ids:
            raise ValueError(f'Node {n["id"]} has an unknown parent: {n["parent"]}')
        if n["parent"] is not None and n["type"] not in ("support", "attack"):
            raise ValueError(f'Node {n["id"]}: type must be "support" or "attack"')
        n.pop("final", None)

    children_map = {}
    for n in nodes:
        children_map.setdefault(n["parent"], []).append(n)

    roots = children_map.get(None, [])
    if len(roots) != 1:
        raise ValueError("Exactly one root Claim is required")

    def evaluate(node):
        tau = 0.5 if (mode == "base" and node["parent"] is None) else node["score"]
        energy = 0.0
        for child in children_map.get(node["id"], []):
            s = evaluate(child)
            energy += s if child["type"] == "support" else -s
        if energy >= 0:
            result = tau + (1.0 - tau) * qe_h(energy)
        else:
            result = tau - tau * qe_h(-energy)
        node["final"] = result
        return result

    result = evaluate(roots[0])
    if any("final" not in n for n in nodes):
        raise ValueError("Some nodes are not connected to the root")
    return result

# ---------------------------------------------------------------------------------------------------------------
# Visualisation (lab 4, section 0.4)
# ---------------------------------------------------------------------------------------------------------------
def viz(nodes, figsize=(9, 6), title=None):
    """
    Visualize an argument tree in Jupyter.
    Arrows point bottom-up: child -> parent.

    Each node shows: id, base score, and (after running dfquad) "-> final score".

    Parameters
    ----------
    nodes : list[dict]
        Each node: {"id", "parent", "type", "score"}  (+ "final" after dfquad)
        Non-root `type` is the relation to its parent: 'support' / 'attack'.
    """
    # 1. parent -> children
    children = {}
    for n in nodes:
        children.setdefault(n["parent"], []).append(n["id"])
    root = next(n["id"] for n in nodes if n["parent"] is None)

    # 2. simple tree layout (root on top)
    positions = {}
    next_leaf_x = [0.0]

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

    # 3. styles
    node_colors = {"claim": "#1f77b4", "support": "#2ca02c", "attack": "#d62728"}
    edge_colors = {"support": "#2ca02c", "attack": "#d62728", "claim": "#1f77b4"}
    edge_styles = {"support": "-", "attack": "--", "claim": "-"}

    fig, ax = plt.subplots(figsize=figsize)

    # edges: child -> parent (bottom-up)
    for n in nodes:
        if n["parent"] is None:
            continue
        x1, y1 = positions[n["parent"]]   # top (arrow head)
        x2, y2 = positions[n["id"]]       # bottom (arrow tail)
        et = n["type"]
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x2, y2),
            arrowprops=dict(
                arrowstyle="-|>",
                color=edge_colors.get(et, "#666666"),
                linewidth=2,
                linestyle=edge_styles.get(et, "-"),
                shrinkA=26, shrinkB=26,
                mutation_scale=15,
            ),
            zorder=1,
        )

    # nodes
    for n in nodes:
        x, y = positions[n["id"]]
        ax.scatter(x, y, s=3600, color=node_colors.get(n["type"], "#777"),
                   edgecolor="white", linewidth=1.5, zorder=2)
        label = f'{n["id"]}\n{n["score"]:.2f}'
        if "final" in n:
            label += f'\n→ {n["final"]:.3f}'
        ax.text(x, y, label,
                ha="center", va="center", color="white",
                fontsize=10, fontweight="bold", zorder=3)

    # legend
    legend_elements = [
        Patch(facecolor=node_colors["claim"], label="Claim node"),
        Patch(facecolor=node_colors["support"], label="Support node"),
        Patch(facecolor=node_colors["attack"], label="Attack node"),
        Line2D([0], [0], color=edge_colors["support"], lw=2, label="Support edge"),
        Line2D([0], [0], color=edge_colors["attack"], lw=2,
               linestyle="--", label="Attack edge"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", frameon=True)

    if title:
        ax.set_title(title)
    ax.axis("off")
    ax.margins(0.18)
    fig.tight_layout()
    plt.show()

# ---------------------------------------------------------------------------------------------------------------
# LLM (lab 4, LLM setup)
# ---------------------------------------------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434"
LOCAL_OPTIONS = {"reasoning_effort": "none"}   # ollama: no "thinking" before the answer
MODEL = "qwen3.5:9b"
client = None   # set by connect()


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
        # short prompts here: a 16k context instead of the model maximum (up to 256k) saves GPU memory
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


def connect(url=OLLAMA_URL, model=None):
    """Client of a local ollama server (the lab's setup cell); `model` becomes the default MODEL."""
    global client, MODEL
    client = OpenAI(base_url=url + "/v1", api_key="ollama")
    MODEL = model or MODEL
    return client


def call_llm(prompt, max_token=1024, model=None, temperature=0, llm_client=None):
    llm_client = llm_client or client
    response = llm_client.chat.completions.create(
        model=model or MODEL,
        messages=[{
            "role": "user",
            "content": prompt,
        }],
        temperature=temperature,
        max_tokens=max_token,
        **LOCAL_OPTIONS,
    )
    return response


def parse_likelihood(content):
    """Turn an answer such as 'Likelihood: 85%' into 0.85."""
    # 1) preferred: the number right after "Likelihood:"
    found = re.findall(r"Likelihood:\s*(\d+(?:\.\d+)?)\s*%", content, flags=re.I)
    # 2) fallback: the LAST percentage in the answer
    if not found:
        found = re.findall(r"(\d+(?:\.\d+)?)\s*%", content)
    if not found:
        raise ValueError(f"Could not find a percentage in the answer: {content!r}")
    return float(found[-1]) / 100


# Scoring prompts of the labs
S_PROMPT = """
You are an analyst evaluating the validity and relevance of arguments. For the argument:
Argument: "{argument}"
please give your confidence that the argument presents a compelling case in favour of the statement:
Statement: "{claim}"
Your assessment should be based on how well the argument supports the considered statement as well as the correctness, accuracy and truthfulness of the given argument. Your response should be between 0% and 100% with 0% indicating that the considered argument is definitely invalid, 100% indicating that the considered argument is definitely valid and values in between indicating various levels of uncertainty. Your estimates should be well-calibrated, so feel free to err on the side of caution and output moderate probabilities if you are not completely sure in your assessment. Please respond in the following form:
Likelihood: The predicted likelihood that the considered argument is valid
DO NOT ADD ANY OTHER THINGS, ILLEGAL
"""

A_PROMPT = """
You are an analyst evaluating the validity and relevance of arguments. For the argument:
Argument: "{argument}"
please give your confidence that the argument presents a compelling case against the statement:
Statement: "{claim}"
Your assessment should be based on how well the argument refutes the considered statement as well as the correctness, accuracy and truthfulness of the given argument. Your response should be between 0% and 100% with 0% indicating that the considered argument is definitely invalid, 100% indicating that the considered argument is definitely valid and values in between indicating various levels of uncertainty. Your estimates should be well-calibrated, so feel free to err on the side of caution and output moderate probabilities if you are not completely sure in your assessment. Please respond in the following form:
Likelihood: The predicted likelihood that the considered argument is valid
DO NOT ADD ANY OTHER THINGS, ILLEGAL
"""
