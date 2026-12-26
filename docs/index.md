---
title: Introduction to Information Retrieval
description: Hands-on Python notebooks on classical retrieval, neural retrieval, RAG, agentic RAG and voice agents over the Bharatiya Nyaya Sanhita
---

# Introduction to Information Retrieval

Build search systems in Python, from a Boolean index to an agent that decides what to search. Every notebook works on the same corpus: the 358 sections of India's **Bharatiya Nyaya Sanhita (BNS)**, searched with questions written in everyday language.

Each page below follows one notebook from the [`notebooks/`](https://github.com/murthyrudra/Information-Retrieval/tree/main/notebooks) folder. The classes the notebooks use live in [`src/`](https://github.com/murthyrudra/Information-Retrieval/tree/main/src), so you can read one retriever at a time.

## Learning path

<div class="grid cards" markdown>

-   :material-filter-variant: **Classical retrievers**

    ---

    Match words. Fast, transparent, and still a strong baseline.

    - [Boolean Retrieval](boolean_retrieval/index.md): AND, OR and NOT over an inverted index
    - [TF-IDF Retriever](tfidf_retriever/index.md): weight terms that are frequent here and rare elsewhere
    - [BM25 Retriever](bm25_retriever/index.md): saturation and length normalisation, plus Recall@k and MRR

-   :material-vector-triangle: **Neural retrievers**

    ---

    Match meaning, so "grabbed my chain" can find "snatching".

    - [DPR](neural_retriever/index.md): a bi-encoder with FAISS
    - [Dense Retrieval with E5](dense_retriever/index.md): query and passage prefixes, chunking long sections
    - [Hybrid Retrieval and Reranking](hybrid_retriever/index.md): reciprocal rank fusion, a cross-encoder, and Hindi questions

-   :material-robot-outline: **Retrieval-augmented generation**

    ---

    Put a retriever in front of an LLM and make it cite its sources.

    - [RAG Pipeline](rag_pipeline/index.md): answers with and without retrieval
    - [Agentic RAG](agentic_rag/index.md): an agent with search tools, using the free Gemini API
    - [Voice Agentic RAG](voice_agentic_rag/index.md): ask the agent out loud, with Bodhan AI's open speech models running on a GPU

</div>

## Run the notebooks

=== "Google Colab"

    Open a notebook from the **Open in Colab** button at the top of its page. In the BM25 notebook and the ones after it, the first cell clones this repository and installs what that notebook needs.

    - Dense, hybrid and RAG Pipeline notebooks run faster on a GPU: **Runtime → Change runtime type → T4 GPU**.
    - The RAG Pipeline and Agentic RAG notebooks need a free Gemini API key from [aistudio.google.com](https://aistudio.google.com), saved in Colab **Secrets** as `GEMINI_API_KEY`.
    - The Voice Agentic RAG notebook needs that key, a T4 GPU, and a Hugging Face Read token saved as `HF_TOKEN`. Accept the licence for [indic-transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core) and [indic-speak](https://huggingface.co/bodhan-ai/indic-speak) first.

=== "Your own machine"

    ```bash
    git clone https://github.com/murthyrudra/Information-Retrieval.git
    cd Information-Retrieval
    python -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    cd notebooks && jupyter lab
    ```

    Run the notebooks from inside `notebooks/`, so that `src/` and the BNS sections in `ilab_sdg/` are found.

## Slides

The notebooks were taught at the ACM Winter School 2026, IIIT Allahabad. The PowerPoint decks are in the [`slides/`](https://github.com/murthyrudra/Information-Retrieval/tree/main/slides) folder.

## The corpus and the test set

| | |
|---|---|
| **Sections** | 358 BNS sections, one Markdown file each, in `notebooks/ilab_sdg/` |
| **Length** | 29 to 2,199 words per section (median 124) |
| **Test questions** | 25 in English, 6 in Hindi and 8 that describe two separate acts, in `notebooks/data/bns_test_queries.json` |

!!! warning "Teaching material"
    The test questions were labelled from section titles for teaching. Nothing on this site is legal advice.
