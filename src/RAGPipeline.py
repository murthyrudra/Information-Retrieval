class RAGPipeline:
    """
    Retrieve-then-generate: one search, top-k passages into the prompt, one answer.

    retriever: any object with search(query, top_k) -> [(doc_id, score)]
    llm: any object with generate(prompt, system=None) -> str
    system, instruction: your own prompt. With an instruction, the question is shown as a situation
    and the instruction comes last, right before the model answers.
    """

    SYSTEM = (
        "You answer questions about India's Bharatiya Nyaya Sanhita (BNS). "
        "Use only the numbered passages you are given. Name the relevant section numbers in the form 'Section N' "
        "and cite passages like [1]. If the passages do not answer the question, say \"I don't know\". "
        "This is not legal advice."
    )

    def __init__(self, retriever, llm, documents, top_k=3, max_words=250, system=None, instruction=None):
        self.retriever = retriever
        self.llm = llm
        self.documents = documents
        self.top_k = top_k
        self.max_words = max_words
        self.system = system or self.SYSTEM
        self.instruction = instruction

    def build_prompt(self, question, doc_ids):
        passages = "\n\n".join(
            f"[{i + 1}] " + " ".join(self.documents[d].split()[: self.max_words]) for i, d in enumerate(doc_ids)
        )
        if self.instruction:
            return f"Passages:\n{passages}\n\nSituation: {question}\n\n{self.instruction}"
        return f"Passages:\n{passages}\n\nQuestion: {question}"

    def answer(self, question, return_context=False):
        doc_ids = [d for d, _ in self.retriever.search(question, top_k=self.top_k)]
        response = self.llm.generate(self.build_prompt(question, doc_ids), system=self.system)
        return (response, doc_ids) if return_context else response

    def closed_book(self, question):
        """Answer from the model's own knowledge, with no retrieval, for comparison."""
        return self.llm.generate(
            "Which sections of the Bharatiya Nyaya Sanhita (BNS) apply? Answer briefly.\nQuestion: " + question
        )
