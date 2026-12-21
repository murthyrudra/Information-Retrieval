---
title: "TF-IDF Retrieval"
---

# TF-IDF Retrieval

This page builds a TF-IDF retriever over the BNS sections. Unlike Boolean search, it ranks sections by how well they match the query, using NLTK for stopword removal.

[:material-github: View the notebook](https://github.com/murthyrudra/Information-Retrieval/blob/main/notebooks/tf_idf.ipynb){ .md-button .md-button--primary }

!!! info "What you will learn"
    - How TF-IDF weights words that are frequent in a section and rare elsewhere
    - How queries and sections become vectors compared by cosine similarity
    - Where word weighting still fails on everyday questions

!!! abstract "How a word is weighted"
    \[
    w(t, d) = \left(1 + \log_{10} tf(t, d)\right) \times \log_{10} \frac{N}{df(t)}
    \]

    \(tf(t, d)\) is how often the word occurs in the section, \(df(t)\) is how many sections contain it, and \(N\) is the number of sections. Sections are ranked by the cosine similarity of their vector with the query's.

!!! tip "Run it locally"
    This notebook reads the BNS sections from `notebooks/ilab_sdg/`, so run it from inside `notebooks/` after cloning the repository (see [Run the notebooks](../index.md#run-the-notebooks)).

## Installation

```bash
pip install nltk
python -c "import nltk; nltk.download('stopwords')"
```

## Load the retriever and the sections

```python
import sys
import os

sys.path.append(os.path.abspath(".."))
from src.TF_IDFRetriever import TFIDFRetriever

retriever = TFIDFRetriever()
```

Load the BNS sections and add them to the retriever for indexing.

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

retriever.update_index()
```

## Search

`search` returns the top results as `(doc_id, score)` pairs, together with the query vector.

```python
results, query_vector = retriever.search("robbery")

for doc_id, score in results:
    print(f"Document {doc_id} (Score: {score:.4f}): {retriever.documents[doc_id]}")
```

Now try an everyday question.

```python
query = "I was going on a morning walk today. Someone came by bike and tried snatching my necklace. What should I do?"
results, query_vector = retriever.search(query, top_k=4)

for doc_id, score in results:
    print(f"Document {doc_id} (Score: {score:.4f}): {retriever.documents[doc_id][:300]}\n")
```

!!! question "Try it yourself"
    - Which words in the necklace question carry the most weight? Print the largest entries of `query_vector`.
    - Ask "someone hit my parked car". Why does TF-IDF struggle when the section says "mischief"?
