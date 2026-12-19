import time


class OpenAICompatibleLLM:
    """
    Chat and embeddings through any OpenAI-compatible API.

    Default: the Gemini API free tier through Google's OpenAI-compatible endpoint.
    Change base_url, model and embed_model to use another provider.

    Free tiers return HTTP 429 when you go too fast, so requests are spaced out
    (min_gap seconds between chat calls) and retried with a growing delay.
    """

    GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

    def __init__(self, api_key, base_url=GEMINI_BASE_URL, model="gemini-3.5-flash-lite",
                 embed_model="gemini-embedding-001", min_gap=4.5, client=None):
        from openai import OpenAI

        self.client = client or OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.embed_model = embed_model
        self.min_gap = min_gap
        self.calls = {"chat": 0, "embed": 0}
        self._last = 0.0

    def list_models(self):
        """Model IDs your key can use (useful when free-tier model names change)."""
        return sorted(m.id for m in self.client.models.list())

    def _with_retry(self, fn, kind, tries=6):
        from openai import RateLimitError

        for attempt in range(tries):
            if kind == "chat":
                wait = self.min_gap - (time.time() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.time()
            try:
                self.calls[kind] += 1
                return fn()
            except RateLimitError:
                delay = 10 * (attempt + 1)
                print(f"  rate limited, waiting {delay}s")
                time.sleep(delay)
        raise RuntimeError("Still rate limited: wait a minute, or switch to another model")

    def chat(self, messages, tools=None, temperature=0):
        """Returns the assistant message (with .content and .tool_calls)."""
        kwargs = {"model": self.model, "messages": messages, "temperature": temperature}
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")
        response = self._with_retry(lambda: self.client.chat.completions.create(**kwargs), "chat")
        return response.choices[0].message

    def generate(self, prompt, system=None):
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return self.chat(messages).content

    def embed(self, texts):
        """Embeddings for a list of texts, as a list of lists of floats."""
        response = self._with_retry(lambda: self.client.embeddings.create(model=self.embed_model, input=texts), "embed")
        return [d.embedding for d in response.data]


class HFLocalLLM:
    """A small instruction-tuned model run locally with transformers (needs a GPU for speed)."""

    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens=160):
        from transformers import pipeline

        self.pipe = pipeline("text-generation", model=model_name, torch_dtype="auto", device_map="auto")
        self.max_new_tokens = max_new_tokens

    def generate(self, prompt, system=None):
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        out = self.pipe(messages, max_new_tokens=self.max_new_tokens, do_sample=False)
        return out[0]["generated_text"][-1]["content"].strip()
