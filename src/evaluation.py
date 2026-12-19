import numpy as np


def first_relevant_rank(results, gold, doc_to_section):
    """1-based rank of the first retrieved document whose section is in gold, or None."""
    for rank, (doc_id, _) in enumerate(results, start=1):
        if doc_to_section[doc_id] in gold:
            return rank
    return None


def evaluate(retriever, queries, doc_to_section, ks=(1, 3, 5, 10), depth=50, name=None):
    """
    Recall@k: fraction of questions with a correct section in the top k.
    MRR: mean of 1 / rank of the first correct section (0 if not in the top `depth`).

    queries: list of {"question": str, "sections": [int, ...]}
    doc_to_section: {doc_id: section number}
    """
    ranks = []
    for q in queries:
        results = retriever.search(q["question"], top_k=depth)
        ranks.append(first_relevant_rank(results, set(q["sections"]), doc_to_section))
    scores = {f"R@{k}": float(np.mean([r is not None and r <= k for r in ranks])) for k in ks}
    scores["MRR"] = float(np.mean([1.0 / r if r else 0.0 for r in ranks]))
    if name:
        print(f"{name:24s}", "  ".join(f"{m}={v:.2f}" for m, v in scores.items()))
    return scores
