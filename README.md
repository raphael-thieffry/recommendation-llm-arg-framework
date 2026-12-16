# Hotel recommendation with argumentation trees

A traveller describes the hotel they want in one sentence. An LLM splits it into criteria, each marked necessary or not
and with an importance (low, medium, high). For every hotel and criterion, the claim *"The hotel satisfies the following
criterion: C_i"* starts at 0.5; each review of the hotel is scored by the LLM as a support and as an attack of the claim
(0 if unrelated), and the QE semantics gives the criterion score S_ik. The hotel score H_k = D_k · G_k (weighted mean of
the S_ik, gate on the necessary criteria) ranks the hotels, and the tree of every S_ik can be audited.
Project of the ArgLLMs labs (lab 4, Tasks 4 and 5).

## Data

TripAdvisor reviews of Li et al. ([Kaggle: joebeachcapital/hotel-reviews](https://www.kaggle.com/datasets/joebeachcapital/hotel-reviews)):
878 561 reviews of 4 333 hotels (with names and addresses), each with aspect ratings from 1 to 5. Downloaded on first use
with `kagglehub` (no Kaggle account needed, stored in its cache `~/.cache/kagglehub`); the reviews of a city are extracted
once to `data/reviews_<city>.parquet`.

## Contents

| File | |
| :-- | :-- |
| `project.ipynb` | The pipeline, step by step, laid out to be shown as slides |
| `reco_args.py` | The functions of the pipeline: LLM servers, query splitting, review scoring, trees and QE, aggregation, audit |
| `argllm.py` | Code of the labs, reused as is: DF-QuAD and QE, `viz`, ollama server, `call_llm`, `parse_likelihood`, `S_PROMPT` / `A_PROMPT` |
| `hotels.py` | Data: hotels, reviews of a city, sampling of the reviews |
| `results/` | Cache of the LLM scores (`scores_<model>_<prompts id>.json`) and the evaluated trees of the last run (`trees.json`) |
| `docs/literature.tex` / `.pdf` | Summaries of the related papers, with diagrams and takeaways |

## Setup

Requirements: Python 3.10+, [ollama](https://ollama.com) with `qwen3.5:9b`.

```bash
uv venv && uv pip install -r requirements.txt     # or: python -m venv .venv && pip install -r requirements.txt
ollama pull qwen3.5:9b
```

`reco_args.start_llm()` starts what is needed: with several GPUs, one ollama server per GPU (ports 11434, 11435, …) and a
copy of the model limited to 4 CPU threads per server; with one GPU or none, a single default server.
Then open `project.ipynb` with the kernel of `.venv`.
