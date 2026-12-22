# Evidencer — self-contained pilot

Everything the notebook needs lives in this folder. Paths are resolved against the
`evidencer` package, not the working directory, so the agent behaves the same from the
notebook, a shell or a test.

```
pilot.ipynb        the walkthrough: one section per pipeline stage, then an end-to-end run
model_comparison.ipynb  the same pipeline as a LangGraph graph, run on two chat models
evidencer/         the agent
tests/             guardrail + scoring tests (no network, no LLM)
config.yaml        every tunable number: k, tau, retrieval weights, scoring weights
.env               OPENAI_API_KEY
data/chroma/       the vector store (seed abstracts + anything fetched live)
outputs/           brief_<Disease>.json and .md
runs/              trace_<timestamp>_<Disease>.jsonl, one JSON record per step
```

## Run it

```bash
python -m pytest -q          # 28 tests, no network
python -m evidencer          # the four demo diseases
python -m evidencer "Glioblastoma" --tau 0.6
python -m evidencer.retrieval # re-estimate tau from labelled queries
```

In Python:

```python
from evidencer import EvidenceAgent
result = EvidenceAgent("Parkinson's disease").run()
```

## The modules

| Module | What it owns |
| --- | --- |
| `config.py` | `Settings` from `config.yaml`; project paths; `.env` loading |
| `schema.py` | Pydantic models and the shared literals (tiers, outcomes, entity types) |
| `llm.py` | the only two OpenAI calls: `chat_json` and `embed`, on a lazy client |
| `documents.py` | the doc dict — PMIDs, years, MeSH, similarity, chunks, titles, drug matching |
| `store.py` | Chroma: open, query, upsert, `reset_to_seed` |
| `pubmed.py` | `query_pubmed` over NCBI Entrez |
| `retrieval.py` | `retrieve_internal`, `evaluate_retrieval`, `fetch_live`, `estimate_tau` |
| `rerank.py` | LLM reranking with a deterministic heuristic fallback |
| `extraction.py` | candidate extraction plus the entity gate and PMID whitelist |
| `scoring.py` | the pure scorer, `score_breakdown`, and deterministic ranking |
| `briefing.py` | citations drawn from the cache, grounded narratives, boilerplate |
| `reporting.py` | Markdown rendering |
| `agent.py` | the state machine, the audit trace, validation and saving |
| `cli.py` | `python -m evidencer` |
| `backends.py` | swappable model backends (OpenAI / local Ollama) + per-call logging |
| `graph.py` | the pipeline as a LangGraph state machine, with node activation metrics |

## Guardrails

- Reranking returns a reordered **subset** of its input, so the citation whitelist can
  never widen.
- Extraction keeps only single substances and fixed-dose combos, and drops any PMID that
  is not in the retrieval cache — candidate PMIDs and context PMIDs alike.
- `EvidenceAgent._validate` **raises** rather than saving a brief whose citation is not in
  the cache, and traces `citations_verified` / `citations_rejected` on every run.
- Scoring is pure: no LLM, no randomness, no clock.

## Comparing two chat models

`model_comparison.ipynb` runs the pipeline as a LangGraph state machine
(`evidencer/graph.py`) and asks it three identical questions twice: once with OpenAI
`gpt-4o-mini`, once with a local `nemotron-3.5-lightning:30b-a3b-nvfp4` served by Ollama
through `langchain-ollama`. The graph is the pipeline of `agent.py` plus one node in
front — `parse_question`, which turns a natural-language question into the disease to
search for, and is the first place the two models can disagree.

Needs `langchain-ollama`, `grandalf` and a running `ollama serve`. Writes briefs to
`outputs/langgraph_<backend>/` and per-run summaries (routes, activations, tokens,
candidates) to `runs/langgraph_<backend>_summary.json`.

### How the comparison is kept fair

Embeddings (`text-embedding-3-small`), the `pubmed_seed` collection, `k`, τ and every
prompt are identical on both sides; only the chat model changes. `store.reset_to_seed()`
runs before each of the six runs, because the live fetch is permanent and would otherwise
leave the second model a store the first had already grown. Retrieval and the confidence
gate therefore produced **identical numbers on both sides** — 0.6760, 0.6917, and
0.6472 → 0.7145 after the fallback — so every remaining difference is the model.

Both models are put in JSON mode (`response_format={"type": "json_object"}` for OpenAI,
`format="json"` for Ollama). Nemotron's reasoning is **off** for the main comparison, so
neither model reasons; §7 of the notebook turns it on.

### Results (one run of three questions each)

Both models are sampling, so re-running shifts the yield and the drug lists. The pattern
below held across repeat runs; the exact counts are from the executed notebook.

| | `gpt-4o-mini` | `nemotron-3.5-lightning` |
| --- | --- | --- |
| route taken, all 3 questions | identical | identical |
| invalid JSON / schema rejects | 0 / 0 | 0 / 0 |
| rerank kept the LLM order | 3/3 | 3/3 |
| narrative stubs after a failed call | 0 | 0 |
| **PMIDs invented (dropped by the whitelist)** | **0** | **0** |
| **drug classes caught by the entity gate** | **1** | **3** |
| citations verified / rejected | 17 / 0 | 15 / 0 |
| briefs passing validation | 3/3 | 3/3 |
| candidates raw → kept | 18 → 17 | 19 → 16 |
| output tokens | 3,203 | 4,182 |
| LLM seconds / seconds per question | 59.2 / 20.9 | 21.9 / 8.3 |

Per node, summed over the three questions (seconds, and output tokens):

| node | `gpt-4o-mini` | `nemotron` |
| --- | --- | --- |
| `parse_question` | 3.1s, 31 tok | 0.3s, 30 tok |
| `rerank` | 9.0s, 425 tok | 3.6s, 575 tok |
| `extract` | 26.6s, 1,869 tok | 13.1s, 2,845 tok |
| `synthesize` | 20.5s, 878 tok | 4.9s, 732 tok |

**Both models drove the graph correctly**, including the Duchenne fallback, where the
gate fired on both sides and `live_fetch` + `requery` activated before a second
`evaluate`. Format compliance was perfect for both — for a 30B local model asked for
strict JSON at every step, that is the headline result. Neither model forced a guardrail
to fire: 0 invented PMIDs, 0 rejected citations. (The whitelist makes fabricated
references impossible by construction, so this says the guardrail was not *needed*, not
that it is unnecessary.)

**Where they differ.** Nemotron was ~2.5× faster here — a resident local model against
API round trips, so this measures the network as much as the models — while being 30%
more verbose for fewer kept candidates, and looser on the single-substance instruction
(3 class/platform names dropped by the entity gate, against 1). It also returns names
unnormalized (`ifetroban` for `Ifetroban`), which `rank_candidates` folds together but a
stricter consumer would not.

**Agreement between the two** (Jaccard over the drug sets) was 0.29 on Parkinson's, 0.25
on glioblastoma and 0.75 on Duchenne, with the same top pick on the last two. Both models
read the *same* reranked abstracts, so this is a difference in reading, not in evidence.
After the live fetch the Duchenne corpus is small and focused and the two nearly converge
(Ifetroban, Dimethyl Fumarate, SAT-3247, plus Givinostat from `gpt-4o-mini`); broad
in-domain literature leaves far more room to disagree, and there nemotron's extra picks
included bare abbreviations (`OMA`, `VP3.15`) where `gpt-4o-mini` named approved drugs.

**Reasoning mode is not worth it for this pipeline.** On Parkinson's it turned 1,590
output tokens into 36,458 and 9s into 219s — 23× both — for 5 kept candidates against 4,
inside run-to-run variance. These nodes do bounded extraction and reformatting over
supplied text, which is not what a thinking budget buys.

**Verdict.** The local model is a viable drop-in: no contract broken, no guardrail
tripped, faster, no API cost. `gpt-4o-mini` produced cleaner candidate names and fewer
entity-gate rejects, which matters most in `extract`. A sensible split runs
`parse_question`, `rerank` and `synthesize` locally — bounded work, guardrails behind it
— and keeps `extract` on the stronger model, since the whole brief is built on its output.

> Research tooling only — **not medical advice**.

The write-up, including the τ justification and the fallback evidence, is in
[`../REPORT.md`](../REPORT.md). The parent folder holds the original flat-module version
of this project; the two are independent copies.
