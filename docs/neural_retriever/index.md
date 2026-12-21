---
title: "Neural Retrieval (DPR)"
---

# Neural Retrieval (DPR)

This page builds a dense passage retriever over the BNS sections: a sentence-transformers encoder turns every section into a vector, and FAISS finds the sections closest to the query vector.

[:material-github: View the notebook](https://github.com/murthyrudra/Information-Retrieval/blob/main/notebooks/NeuralRetriever.ipynb){ .md-button .md-button--primary }

!!! info "What you will learn"
    - How a bi-encoder turns questions and sections into vectors
    - How a FAISS index finds the nearest sections
    - How meaning-based search handles everyday questions that share no words with the statute

!!! tip "Run it locally"
    This notebook reads the BNS sections from `notebooks/ilab_sdg/`, so run it from inside `notebooks/` after cloning the repository (see [Run the notebooks](../index.md#run-the-notebooks)). The [Dense Retrieval with E5](../dense_retriever/index.md) page goes further, with E5's prefixes and chunking.

## Installation

```bash
pip install sentence-transformers faiss-cpu
```

## Load the retriever and the sections

```python
import sys
import os

sys.path.append(os.path.abspath(".."))
from src.NeuralRetriever import NeuralRetriever

retriever = NeuralRetriever("intfloat/e5-small-v2")
```

Load the BNS sections, add them to the retriever and build the index.

```python
def load_md_files(base_folder):
    md_files_dict = []

    # Each .md file under a chapter folder is one section
    for folder in os.listdir(base_folder):
        folder_path = os.path.join(base_folder, folder)
        if os.path.isdir(folder_path):
            for filename in os.listdir(folder_path):
                if filename.endswith(".md"):
                    file_path = os.path.join(folder_path, filename)
                    with open(file_path, "r", encoding="utf-8") as file:
                        file_contents = file.read()
                    md_files_dict.append({"_id": f"{folder}/{filename}", "text": file_contents})

    return md_files_dict

bns_data = load_md_files("ilab_sdg/")

for each_section in bns_data:
    retriever.add_document(each_section["_id"], each_section["text"])

retriever.build_index()
```

## Search

`search` returns the text of the top sections, closest first.

```python
query = "I had parked my car in the basement. Someone came and hit my car. What section in BNS will help me?"
results = retriever.search(query, top_k=4)

for text in results:
    print(text[:300], "\n")
```

!!! question "Try it yourself"
    - Compare these results with TF-IDF on the same question. Which finds Section 324 (mischief)?
    - E5 was trained with `query: ` and `passage: ` prefixes. What happens if you add them? The next page measures this.
