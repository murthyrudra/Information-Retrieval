---
title: "Voice Agentic RAG"
---

# Voice Agentic RAG

In the last notebook the agent read a typed question and wrote back an answer. Most people in India would rather **ask out loud, in their own language**, and hear the answer. In this notebook we put speech on both ends of the agent:

```
your voice ──► Indic-Transcribe (ASR) ──► text question ──► agent (search tools + LLM) ──► text answer ──► Indic-Speak (TTS) ──► spoken answer
```

**Indic-Transcribe** and **Indic-Speak** are Bodhan AI's open-weight speech models. They cover English and 22 Indian languages. We download both from Hugging Face and run them on the Colab GPU, so no speech API or speech credit is needed. The agent in the middle is the one from `agentic_rag`, with the free Gemini API.

!!! warning "Teaching material"
    Nothing here is legal advice.

[:material-google: Open in Colab](https://colab.research.google.com/github/murthyrudra/Information-Retrieval/blob/main/notebooks/voice_agentic_rag.ipynb){ .md-button .md-button--primary }
[:material-github: View the notebook](https://github.com/murthyrudra/Information-Retrieval/blob/main/notebooks/voice_agentic_rag.ipynb){ .md-button }

| | |
|---|---|
| **Runs on** | A GPU (free Colab T4), with a Hugging Face token and a free Gemini API key |
| **Models** | [indic-transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core) and [indic-speak](https://huggingface.co/bodhan-ai/indic-speak), both gated, about 11.5 GB together |
| **Install** | `pip install openai 'transformers>=5' snac soundfile torch torchaudio` |

!!! info "What you will learn"
    - How to put speech recognition and text-to-speech around a RAG agent
    - How to run Bodhan's Indic-Transcribe and Indic-Speak models from Hugging Face on your own GPU
    - How much ASR errors change retrieval on Hindi questions

## Before you start
1. **Hugging Face access.** Sign in at **huggingface.co**, open both model pages, read the licence and accept it:
    - [bodhan-ai/indic-transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core)
    - [bodhan-ai/indic-speak](https://huggingface.co/bodhan-ai/indic-speak)

    Do this a day early, in case access is not immediate. Then create a **Read** token under **Settings → Access Tokens**.
2. **Gemini API key** for the agent, as in `agentic_rag`: **aistudio.google.com → Get API key**.
3. **Colab Secrets.** Open the key icon on the left, add the two as `HF_TOKEN` and `GEMINI_API_KEY`, and turn on notebook access for both.
4. **GPU.** Choose **Runtime → Change runtime type → T4 GPU**. If you still have an earlier notebook open on a GPU, first disconnect it with **Runtime → Disconnect and delete runtime**.

Your recording stays on your Colab machine. The transcribed question goes to the Gemini API, so ask questions, not private details.

## Setup

Run this cell first. On Google Colab it clones the repository and installs what this notebook needs; on your own machine (inside `notebooks/`, as in the README) it only sets the import path.

```python
import os
import sys

if "google.colab" in sys.modules:  # running on Colab: get the code and the BNS sections
    if not os.path.exists("/content/Information-Retrieval"):
        os.system("git clone -q --depth 1 https://github.com/murthyrudra/Information-Retrieval.git /content/Information-Retrieval")
    os.chdir("/content/Information-Retrieval/notebooks")
    os.system("pip -q install openai 'transformers>=5' snac soundfile torchaudio")

sys.path.append(os.path.abspath(".."))
```

```python
import json
from IPython.display import Audio, display

from src.utils import load_bns_sections, load_test_queries, section_title
from src.BM25Retriever import BM25Retriever
from src.APIEmbeddingRetriever import APIEmbeddingRetriever
from src.LLM import OpenAICompatibleLLM
from src.AgenticRAG import AgenticRAG, cited_sections
from src.BodhanSpeech import BodhanSpeech
from src.VoiceAgent import VoiceAgenticRAG, record_from_microphone, clean_for_speech
from src.evaluation import evaluate


def secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return os.environ.get(name)


HF_TOKEN, GEMINI_KEY = secret("HF_TOKEN"), secret("GEMINI_API_KEY")
assert HF_TOKEN, "No HF_TOKEN: create a Read token at huggingface.co and add it to Colab Secrets"
assert GEMINI_KEY, "No GEMINI_API_KEY: create one at aistudio.google.com and add it to Colab Secrets"

BodhanSpeech.check_access(HF_TOKEN)
```

!!! success "Checkpoint"
    Two lines that start with `OK`. If you see `NO ACCESS`, open that model's page, accept the licence with the same account that made the token, and run the cell again. The cells up to here also work without a GPU, so you can check your access before class.

## Load the two speech models
This is the slow cell: it downloads about 11.5 GB (4.9 GB for ASR, 6.6 GB for TTS) to the Colab machine, not to your laptop. **Start it early**, for example while you work on `agentic_rag` in another tab. It needs to run once per session.

The two models need different versions of the `transformers` library: Indic-Speak needs version 5, and Indic-Transcribe Core gives wrong text with version 5. `BodhanSpeech` in `src/BodhanSpeech.py` handles this by running the ASR model in a separate worker process (`src/asr_worker.py`) with its own `transformers` 4. This happens often when you combine open models, and a separate process per model is a common way out.

```python
speech = BodhanSpeech(token=HF_TOKEN)
print("Both speech models are ready")
!nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
```

!!! success "Checkpoint"
    "Both speech models are ready", with GPU memory left over. Together the two models should take about 9 GB of a T4's 15 GB.

## Step 1: hear Indic-Speak
`speak()` gives the model one sentence at a time, then joins the clips into one WAV. Each language has a female and a male voice in `BodhanSpeech.VOICES`. The voice you choose carries the language.

```python
print(speech.VOICES["hi"], speech.VOICES["ta"])

hello = speech.speak("नमस्ते! आज हम भारतीय न्याय संहिता के बारे में सवाल बोलकर पूछेंगे।", lang="hi", voice="Kavya")
print(round(speech.wav_seconds(hello), 1), "seconds of audio;", speech.speed())
display(Audio(hello))
```

!!! success "Checkpoint"
    A few seconds of clear Hindi speech. `speed()` prints seconds of work per second of audio, so a value above 1 is slower than real time. Expect that for TTS on a T4: the model writes the audio one token at a time.

## Step 2: Indic-Transcribe, round trip
Now the reverse: send audio, get text. Indic-Transcribe was trained on clips of up to 30 seconds and refuses anything over 45, so keep questions short. We tell it the language (it can detect the language itself, but less reliably). We feed it the clip we just made, so we know what it should say.

```python
print(speech.transcribe(hello, language="hi"))
```

!!! success "Checkpoint"
    The same Hindi sentence back, perhaps with small differences in punctuation. This model writes everything in the language's own script: numbers come back as words, and English words come back in Devanagari. Speech recognition returns what it *heard*, not what you *meant*: keep that in mind for the agent.

## Step 3: the agent in the middle
The same set-up as `agentic_rag`: Gemini embeddings for meaning-based search, BM25 for exact keywords, and an agent with three tools. The section text is English, so the agent has to search in English even when the question is in Hindi.

```python
llm = OpenAICompatibleLLM(api_key=GEMINI_KEY, model="gemini-3.5-flash-lite", embed_model="gemini-embedding-001")

bns_data = load_bns_sections("ilab_sdg/")
doc_to_section = {d["_id"]: d["section"] for d in bns_data}
test = load_test_queries("data/bns_test_queries.json")

semantic = APIEmbeddingRetriever(llm, cache_path="bns_gemini.npy")
keyword = BM25Retriever()
for d in bns_data:
    semantic.add_document(d["_id"], d["text"])
    keyword.add_document(d["_id"], d["text"])
semantic.build_index()
keyword.build_index()

agent = AgenticRAG(llm, semantic, keyword, bns_data, max_steps=6)
print(semantic.matrix.shape)
```

## Step 4: ask a question out loud
`VoiceAgenticRAG` in `src/VoiceAgent.py` chains the three parts. It adds one instruction to the question before the agent sees it: search in English, answer in the speaker's language in at most three short sentences, with no lists or Markdown, because the answer will be *heard*. Then `clean_for_speech()` strips anything a TTS model would read out literally, such as `**` or `[1]`.

To test without a microphone, we let Indic-Speak say the question with a male voice, and the voice agent answers with a female voice.

```python
voice = VoiceAgenticRAG(agent, speech, language="hi", voice="Kavya")

question_audio = speech.speak("किसी ने सुबह की सैर के दौरान मेरी सोने की चेन झपटी और भाग गया। पुलिस में कौन सी धारा लगेगी?",
                              lang="hi", voice="Amit")
display(Audio(question_audio))

result = voice.ask(question_audio)
print("\nAnswer:", result["answer"])
print("Sections cited:", sorted(cited_sections(result["answer"])))
print(result["timings"])
display(Audio(result["audio"]))
```

!!! success "Checkpoint"
    A printed trace in which the agent searches in English (for example "snatching" or "theft"), a short Hindi answer that names धारा 304 (snatching), and an audio answer. Look at `timings`: which of ASR, agent and TTS takes longest, and why?

## Step 5: now use your own voice
On Colab, `record_from_microphone()` records from your browser (allow the microphone when asked) and saves a 16 kHz mono WAV. Ask about any situation, in Hindi or English. Not on Colab, or no microphone? Upload a WAV, FLAC or MP3 recording instead and set `my_question` to its path.

```python
my_question = record_from_microphone(seconds=7)   # or: my_question = "my_question.wav"
display(Audio(my_question))

result = voice.ask(my_question)
print("\nAnswer:", result["answer"])
display(Audio(result["audio"]))
```

```python
# English in, English out: same agent, another language and voice
voice_en = VoiceAgenticRAG(agent, speech, language="en", voice="Amit")
result = voice_en.ask(record_from_microphone(seconds=7))
print("\nAnswer:", result["answer"])
display(Audio(result["audio"]))
```

## Step 6: does speech hurt retrieval?
Every ASR mistake becomes a wrong search query. Let's measure it on the Hindi test questions: Indic-Speak reads each one, Indic-Transcribe writes it back, and we compare retrieval on the typed and the transcribed versions with the same `evaluate()` as before. Speaking all six takes a few minutes on a T4. Short of time? Set `N = 3`.

```python
N = 6
typed, spoken = test["hindi"][:N], []
for q in typed:
    heard = speech.transcribe(speech.speak(q["question"], lang="hi", voice="Amit"), language="hi")
    spoken.append({"question": heard, "sections": q["sections"]})
    print("typed:", q["question"])
    print("heard:", heard, "\n")

evaluate(semantic, typed, doc_to_section, name="typed Hindi")
evaluate(semantic, spoken, doc_to_section, name="spoken Hindi (ASR)")
```

!!! success "Checkpoint"
    The two rows should be close. Where a transcript differs from the typed question, did the difference change the retrieved sections? Real voices, background noise and phone microphones make more errors than this clean synthetic speech, so treat this as a best case.

    | | R@3 | MRR |
    |---|---|---|
    | Typed Hindi | | |
    | Spoken Hindi | | |

## How fast was it?
`speech.usage` holds the seconds of audio each model handled and the time it took, and `speed()` divides the two. `llm.calls` counts Gemini requests. Below 1 is faster than real time. Which part would you speed up first if this were a helpline?

```python
print({k: round(v, 1) for k, v in speech.usage.items()})
print("seconds of work per second of audio:", speech.speed())
print("Gemini requests:", llm.calls)
```

!!! question "Try it yourself (pick one)"
    - **Another language.** Make a `VoiceAgenticRAG` with `language="ta"` (or `te`, `bn`, `mr`, ...) and a voice from `speech.VOICES`. Does the agent still find the right section when it must translate both ways?
    - **Code-mixed speech.** Ask in Hinglish ("mera phone kisi ne chura liya, kya karun?"). What does the transcript look like, and does the agent cope?
    - **Make it sound right.** Pass `style="ANGER"` or a short description such as `style="calm and slow"` to `speak()` (the model card calls style control preview quality). Then change `spoken_instruction()` so the agent says the section number first. Which version would you rather hear on a helpline?
    - **Fix a mishearing.** Find a question where ASR gets a key word wrong. Could the agent recover, for example by searching for several spellings?
