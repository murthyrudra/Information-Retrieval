---
title: "Agentic RAG"
---

# Agentic RAG

So far, *we* decided what to search: one query, top k, done. An **agent** decides for itself. It can split a question into parts, search several times, switch to exact keyword search when meaning-based search fails, read a section in full, and stop when it has enough. This is the step from static RAG to agentic RAG (Search-o1, Search-R1, Interact-RAG).

We use the **Gemini API free tier** for both embeddings and the LLM, through Google's OpenAI-compatible endpoint, so this notebook runs on CPU. The same code works with any OpenAI-compatible provider by changing `base_url` and `model` in `OpenAICompatibleLLM`.

!!! warning "Teaching material"
    Nothing here is legal advice.

[:material-google: Open in Colab](https://colab.research.google.com/github/murthyrudra/Information-Retrieval/blob/main/notebooks/agentic_rag.ipynb){ .md-button .md-button--primary }
[:material-github: View the notebook](https://github.com/murthyrudra/Information-Retrieval/blob/main/notebooks/agentic_rag.ipynb){ .md-button }

| | |
|---|---|
| **Runs on** | CPU, with a free Gemini API key |
| **Install** | `pip install numpy pandas openai` |

!!! info "What you will learn"
    - How an agent decides what to search, how often and when to stop
    - How to give an LLM search tools through an OpenAI-compatible API
    - How an agent compares with one-shot RAG on questions about two acts

## Get a free Gemini API key
1. Go to **aistudio.google.com**, sign in with a Google account, and choose **Get API key → Create API key**.
2. On Colab, open the key icon (**Secrets**) on the left, add a secret named `GEMINI_API_KEY`, paste the key, and turn on notebook access. On your own machine, set the environment variable `GEMINI_API_KEY`.

Free-tier limits are per Google Cloud project and change over time (check **Rate limits** in AI Studio). In November 2026 the Flash-Lite models allowed about 15 requests per minute and a few hundred per day, while Flash allowed far fewer, so we default to Flash-Lite. Google may use free-tier inputs to improve its products: the BNS is public, but don't paste anything private.

## Setup

Run this cell first. On Google Colab it clones the repository and installs what this notebook needs; on your own machine (inside `notebooks/`, as in the README) it only sets the import path.

```python
import os
import sys

if "google.colab" in sys.modules:  # running on Colab: get the code and the BNS sections
    if not os.path.exists("/content/Information-Retrieval"):
        os.system("git clone -q --depth 1 https://github.com/murthyrudra/Information-Retrieval.git /content/Information-Retrieval")
    os.chdir("/content/Information-Retrieval/notebooks")
    os.system("pip -q install openai")

sys.path.append(os.path.abspath(".."))
```

```python
from src.utils import load_bns_sections, load_test_queries, section_title
from src.BM25Retriever import BM25Retriever
from src.APIEmbeddingRetriever import APIEmbeddingRetriever
from src.LLM import OpenAICompatibleLLM
from src.RAGPipeline import RAGPipeline
from src.AgenticRAG import AgenticRAG, act_coverage
from src.evaluation import evaluate

try:
    from google.colab import userdata
    API_KEY = userdata.get("GEMINI_API_KEY")
except Exception:
    API_KEY = os.environ.get("GEMINI_API_KEY")
assert API_KEY, "No key found: add a secret named GEMINI_API_KEY (Colab: key icon on the left) or set the environment variable"
```

## A polite client
`OpenAICompatibleLLM` spaces chat requests 4.5 seconds apart (about 13 per minute), retries when the API answers 429 (too many requests), and counts the requests you have spent in `llm.calls`.

```python
llm = OpenAICompatibleLLM(api_key=API_KEY, model="gemini-3.5-flash-lite", embed_model="gemini-embedding-001")

# Confirm that your key can use these models
print([m for m in llm.list_models() if "flash" in m or "embedding" in m])
print(llm.generate("In one sentence, what is the Bharatiya Nyaya Sanhita?"))
```

!!! success "Checkpoint"
    a list that includes `gemini-3.5-flash-lite` and `gemini-embedding-001`, then one sentence. If the model is missing, pick another `...flash-lite` ID from the list (use the part after `models/`).

## Load the BNS sections and index them twice

Gemini embeddings for meaning-based search (about 8 requests; the vectors are saved to `bns_gemini.npy`, so rerunning does not spend quota again), and BM25 for exact keyword search.

```python
bns_data = load_bns_sections("ilab_sdg/")
doc_to_section = {d["_id"]: d["section"] for d in bns_data}
documents = {d["_id"]: d["text"] for d in bns_data}
test = load_test_queries("data/bns_test_queries.json")

semantic = APIEmbeddingRetriever(llm, cache_path="bns_gemini.npy")
keyword = BM25Retriever()
for d in bns_data:
    semantic.add_document(d["_id"], d["text"])
    keyword.add_document(d["_id"], d["text"])
semantic.build_index()
keyword.build_index()
print(semantic.matrix.shape)

evaluate(semantic, test["queries"], doc_to_section, name="Gemini embeddings")
evaluate(keyword, test["queries"], doc_to_section, name="BM25")
```

!!! success "Checkpoint"
    shape `(358, 3072)` and two rows of numbers to compare with the earlier notebooks. Each of the 25 questions is embedded once (query vectors are cached).

## The tools
`AgenticRAG` gives the model three tools, like the interaction primitives in Interact-RAG: `semantic_search` (meaning), `keyword_search` (BM25) and `read_section` (one section in full).

```python
agent = AgenticRAG(llm, semantic, keyword, bns_data, max_steps=6)

print(agent.semantic_search("someone grabbed my chain", k=3))
import json
print(json.dumps(agent.tool_schemas()[0], indent=1))
```

## The agent loop
Each turn the model either calls tools or answers. `run()` runs the tools, hands back the results, and repeats, up to `max_steps`. Every step is printed so you can follow its reasoning. Read `AgenticRAG.run` in `src/AgenticRAG.py`: the whole loop is about 20 lines.

```python
question = "Someone hit my parked car on purpose and then started abusing me to pick a fight."
answer, n_tools = agent.run(question)
print(f"\n{n_tools} tool calls\n")
print(answer)
```

!!! success "Checkpoint"
    a printed trace with a few tool calls, then an answer that names Section 324 (mischief) for the car and Section 352 (intentional insult) for the abuse. If the agent answers without calling any tool, look at `agent.SYSTEM`: what would make it search first?

## Agent vs one-shot RAG on two-part questions
Each question describes two separate acts. One-shot RAG does one search with the whole question and answers from the top 3. We score how many of the acts get a correct section in the final answer.

```python
import pandas as pd

one_shot = RAGPipeline(semantic, llm, documents, top_k=3)
rows = []
for q in test["multi_act"]:
    base = one_shot.answer(q["question"])
    answer, n_tools = agent.run(q["question"], verbose=False)
    rows.append({"question": q["question"][:60],
                 "one-shot": act_coverage(base, q["acts"]),
                 "agent": act_coverage(answer, q["acts"]),
                 "tool calls": n_tools})
    print(rows[-1])

df = pd.DataFrame(rows)
print(df[["one-shot", "agent", "tool calls"]].mean().round(2))
print("requests used:", llm.calls)
```

!!! success "Checkpoint"
    the agent should cover more acts than one-shot RAG, at the cost of more requests (watch `tool calls` and `requests used`). This uses roughly 50 to 70 chat requests, so on the free tier it takes several minutes; in a class, run it once per group if quota is tight.

    | | Acts covered | Chat requests |
    |---|---|---|
    | One-shot RAG | | |
    | Agent | | |

!!! question "Try it yourself (pick one)
- **Give it a new tool.** Subclass `AgenticRAG` and add, for example, `list_chapter(chapter)` that lists section titles in a chapter, or a way to `exclude` sections from a search, as in Interact-RAG's context shaping. Does the agent use it?
- **Change the budget.** Set `max_steps` to 2, 4 and 8. When does more searching stop helping?
- **Hindi in, sections out.** Ask a question from `test["hindi"]`. Does the agent translate legal terms into English for `keyword_search` by itself?"
    - **Break it.** Write a question where the agent picks the wrong section.
