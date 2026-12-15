# Hotel recommendation with LLM-built argumentation trees

A traveller states criteria in natural language ("a quiet hotel, close to the sights, very clean").
For every hotel *h* and criterion *c*, the claim is *"hotel h satisfies criterion c"*; the hotel's reviews become arguments
that support or attack it (or say nothing), an LLM judges each of them, and a gradual semantics (DF-QuAD or QE) gives the
final score used to rank the hotels. Project of the ArgLLMs labs (lab 4, Tasks 4 and 5).

## Data

TripAdvisor reviews of Li et al. ([Kaggle: joebeachcapital/hotel-reviews](https://www.kaggle.com/datasets/joebeachcapital/hotel-reviews)):
878 561 reviews of 4 333 hotels (with names and addresses), each with aspect ratings from 1 to 5
(overall, service, cleanliness, value, location, sleep quality, rooms). The mean aspect rating of a hotel is the ground truth of
the matching criterion. Downloaded on first use with `kagglehub` (no Kaggle account needed); the reviews of a city are cached in `data/`.

## Contents

| File | |
| :-- | :-- |
| `hotels.py` | Shared by all approaches: data loading, criteria and their ground-truth aspect, review sampling, ranking metrics (Spearman, Kendall, NDCG@k) |
| `argllm.py` | Shared ArgLLM toolkit: DF-QuAD / QE semantics, tree drawing, local LLMs through ollama, greedy or expected (token-probability) scores, aggregation of several LLMs, structure-quality measures |
| `reco_args.py` + `project.ipynb` | Approach 1, *reviews as arguments*: one tree per (hotel, criterion), stance + strength of each review, ranking, fusion of criteria |
| `results/stances/` | Cache of the LLM judgements (one JSON per model and method), so notebooks rerun without the LLM |
| `docs/literature.tex` / `.pdf` | Summaries of the related papers, with diagrams and takeaways |

Other approaches: add `reco_<name>.py` + `<name>.ipynb` and reuse `hotels.py` (same data, same metrics), so each approach lives in its own files.

## Setup

Requirements: Python 3.10+, [ollama](https://ollama.com) with the models below (any OpenAI-compatible API also works, see `argllm.configure`).

```bash
uv venv && uv pip install -r requirements.txt     # or: python -m venv .venv && pip install -r requirements.txt
ollama pull qwen3.5:9b && ollama pull ministral-3:3b && ollama pull qwen2.5:1.5b
```

`argllm.ensure_ollama()` starts the ollama server if needed. Then open `project.ipynb` with the `.venv` kernel.
