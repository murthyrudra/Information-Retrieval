import json
import re


class AgenticRAG:
    """
    An agent that decides for itself what to search, how often, and when to stop.

    Each turn the LLM either calls tools or answers. We run the tools, return the
    results, and repeat up to max_steps. The tools mirror the interaction primitives
    of Interact-RAG: meaning-based search, exact keyword search, and reading a section.

    llm: an OpenAICompatibleLLM (needs tool calling)
    semantic: retriever used by semantic_search, keyword: retriever used by keyword_search
    sections: list of {"_id", "section", "text"} from utils.load_bns_sections
    """

    SYSTEM = (
        "You are a legal research assistant for India's Bharatiya Nyaya Sanhita (BNS). "
        "A question may describe several separate acts. Identify each act, search for each one, "
        "and read a section before you rely on it. If semantic search misses, try keyword_search with legal terms. "
        "Finish with a short answer that lists, for each act, the most relevant section numbers in the form "
        "'Section N', with one line on why. Use only sections you found with the tools. This is not legal advice."
    )

    def __init__(self, llm, semantic, keyword, sections, max_steps=6, snippet_words=60, read_words=900):
        self.llm = llm
        self.semantic = semantic
        self.keyword = keyword
        self.by_id = {d["_id"]: d for d in sections}
        self.by_number = {d["section"]: d for d in sections}
        self.max_steps = max_steps
        self.snippet_words = snippet_words
        self.read_words = read_words
        self.tools = {
            "semantic_search": self.semantic_search,
            "keyword_search": self.keyword_search,
            "read_section": self.read_section,
        }
        self.trace = []

    # ---- tools -------------------------------------------------------------
    def _hits(self, results):
        out = []
        for doc_id, _ in results:
            d = self.by_id[doc_id]
            title = re.search(r"Section \d+: .*", d["text"])
            out.append({"section": d["section"], "title": title.group(0)[:90] if title else "",
                        "snippet": " ".join(d["text"].split()[: self.snippet_words])})
        return out

    def semantic_search(self, query, k=5):
        return self._hits(self.semantic.search(query, top_k=min(int(k), 8)))

    def keyword_search(self, query, k=5):
        return self._hits(self.keyword.search(query, top_k=min(int(k), 8)))

    def read_section(self, section_number):
        d = self.by_number.get(int(section_number))
        if d is None:
            return {"error": f"Section {section_number} not found"}
        return {"section": d["section"], "text": " ".join(d["text"].split()[: self.read_words])}

    @staticmethod
    def _tool(name, description, properties, required):
        return {"type": "function", "function": {"name": name, "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required}}}

    def tool_schemas(self):
        return [
            self._tool("semantic_search", "Search BNS sections by meaning. Best for everyday descriptions of what happened.",
                       {"query": {"type": "string"}, "k": {"type": "integer", "description": "results, at most 8"}}, ["query"]),
            self._tool("keyword_search", "Search BNS sections by exact words (BM25). Best for legal terms such as 'snatching' or 'mischief'.",
                       {"query": {"type": "string"}, "k": {"type": "integer"}}, ["query"]),
            self._tool("read_section", "Read the text of one BNS section by its number.",
                       {"section_number": {"type": "integer"}}, ["section_number"]),
        ]

    # ---- the loop ----------------------------------------------------------
    def run(self, question, max_steps=None, verbose=True):
        """Returns (answer, number of tool calls). The steps are kept in self.trace."""
        max_steps = max_steps or self.max_steps
        messages = [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": question}]
        self.trace = []
        for step in range(max_steps):
            msg = self.llm.chat(messages, tools=self.tool_schemas())
            # model_dump keeps any extra fields the API needs on the next turn (Gemini's thought signatures)
            messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                return msg.content, len(self.trace)
            for call in msg.tool_calls:
                args = json.loads(call.function.arguments or "{}")
                fn = self.tools.get(call.function.name)
                result = fn(**args) if fn else {"error": "unknown tool"}
                self.trace.append((step + 1, call.function.name, args, result))
                if verbose:
                    shown = [h["section"] for h in result] if isinstance(result, list) else result.get("section", result)
                    print(f"  step {step + 1}: {call.function.name}({args}) -> {shown}")
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": json.dumps(result, ensure_ascii=False)})
        messages.append({"role": "user", "content": "Stop searching now and give your final answer."})
        return self.llm.chat(messages).content, len(self.trace)


def cited_sections(text):
    """Section numbers mentioned as 'Section N' (or Hindi 'धारा N') in an answer."""
    return {int(n) for n in re.findall(r"(?:Section|धारा)\s+(\d+)", text or "")}


def act_coverage(text, groups):
    """Share of acts (each a list of acceptable sections) with at least one section cited."""
    cited = cited_sections(text)
    return sum(any(s in cited for s in g) for g in groups) / len(groups)
