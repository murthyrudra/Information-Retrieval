---
title: "Boolean Retrieval"
---

# Boolean Retrieval

This page builds a simple Boolean retrieval system over the BNS sections. It answers AND, OR and NOT queries from an inverted index, using NLTK for stopword removal and regular expressions to parse the query.

[:material-github: View the notebook](https://github.com/murthyrudra/Information-Retrieval/blob/main/notebooks/boolean_retriever.ipynb){ .md-button .md-button--primary }

!!! info "What you will learn"
    - How an inverted index maps each word to the sections that contain it
    - How AND, OR and NOT combine those lists
    - Why Boolean search returns either too many results or too few, with no ranking

!!! tip "Run it locally"
    This notebook reads the BNS sections from `notebooks/ilab_sdg/`, so run it from inside `notebooks/` after cloning the repository (see [Run the notebooks](../index.md#run-the-notebooks)).

## Installation

```bash
pip install nltk
python -c "import nltk; nltk.download('stopwords')"
```

## Load the retriever

Import the BooleanRetrieval class. Passing `"BNS"` loads every section from `ilab_sdg/`.

```python
import sys
import os

sys.path.append(os.path.abspath(".."))
from src.BooleanRetriever import BooleanRetrieval

bool_retriever = BooleanRetrieval("BNS")
```

Print one section to see what a document looks like.

```python
print(bool_retriever.dataset[0]["_id"])
print(bool_retriever.dataset[0]["text"])
```

## Build the inverted index

```python
bool_retriever.build_index()

# Every section that contains the word "robbery"
for each_doc in bool_retriever.inverted_index["robbery"]:
    print(bool_retriever.documents[each_doc])
```

## Search with a Boolean query

```python
search_results = bool_retriever.search("robbery AND chain-snatching")

for doc_id, content in search_results.items():
    print(f"DocID: {doc_id}\nContent: {content}\n")
```

!!! question "Try it yourself"
    - Search for `robbery OR theft` and `robbery AND NOT dacoity`. How many sections come back each time?
    - Write a query for "someone hit my car". Which words would you need, and does the right section appear?
