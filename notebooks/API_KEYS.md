# Get your two keys for the hands-on

Do this before the class. You need a Google account, a Hugging Face account and a browser.

| Notebook | `GEMINI_API_KEY` | `HF_TOKEN` | T4 GPU |
|---|---|---|---|
| `bm25_retriever` | no | no | no |
| `dense_retriever`, `hybrid_retriever` | no | no | faster with one |
| `rag_pipeline` | **yes** | no | faster with one |
| `agentic_rag` | **yes** | no | no |
| `voice_agentic_rag` | **yes** | **yes** | yes |
| `indic_ocr_demo` | no | **yes** | yes |

> **Treat both keys like passwords.** Never type one into a notebook cell, a chat or a GitHub file. Keep them in Colab Secrets (part 3).

## 1. Google AI Studio key (`GEMINI_API_KEY`)

1. Open [aistudio.google.com/apikey](https://aistudio.google.com/apikey) and sign in with your Google account.
2. The first time, read the terms and accept them if you agree.
3. If a key is already listed, you can use it: Google makes a first one for some new accounts. Otherwise, click **Create API key**. If it asks for a project, choose one or create a new one.
4. Copy the key.

Good to know:

- The free tier is enough for these notebooks, so you don't need to set up billing.
- The free tier limits how many requests you can send per minute and per day. The limits are per project, so a second key in the same project doesn't raise them. See **Rate limits** in AI Studio for yours.
- On the free tier, Google may use what you send to improve its products. Don't send anything private.
- If **Create API key** is greyed out on a college or work account, your administrator may have restricted it. Try a personal Google account.

## 2. Hugging Face token (`HF_TOKEN`)

**Create the token**

1. Sign up or sign in at [huggingface.co](https://huggingface.co/join), and confirm your email address.
2. Open [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (**Settings → Access Tokens**).
3. Create a new token and choose the type **Read**. These notebooks only download models, so you don't need Write.
4. Name it, for example `winter-school`, and create it.
5. Copy the token now. It starts with `hf_`.

**Accept the model licences**

A token alone isn't enough, because these models are gated. Stay signed in to the **same account**, open each page, read the licence, and accept it if you agree:

- [bodhan-ai/indic-transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core), for `voice_agentic_rag`
- [bodhan-ai/indic-speak](https://huggingface.co/bodhan-ai/indic-speak), for `voice_agentic_rag`
- [bodhan-ai/indic-ocr](https://huggingface.co/bodhan-ai/indic-ocr), for `indic_ocr_demo`

Do this a day early, in case access isn't immediate.

## 3. Save both keys in Colab

1. Open any notebook in [Google Colab](https://colab.research.google.com).
2. Click the **key icon** (Secrets) in the left sidebar.
3. Add a secret named `GEMINI_API_KEY` and paste the Google key as its value.
4. Add a secret named `HF_TOKEN` and paste the Hugging Face token as its value.
5. Turn on **Notebook access** for both. Each new notebook needs this switch turned on again.

The names must match exactly, in capitals and with no spaces. Secrets stay with your account, so people you share a notebook with can't see them.

**Not using Colab?** Set them as environment variables before you start Jupyter:

```bash
export GEMINI_API_KEY="paste-your-key-here"
export HF_TOKEN="paste-your-token-here"
```

## 4. Check that they work

Paste this into a Colab cell and run it. It never prints your keys.

```python
import os, requests
from huggingface_hub import HfApi

def secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return os.environ.get(name)

gemini, hf = secret("GEMINI_API_KEY"), secret("HF_TOKEN")

if not gemini:
    print("GEMINI_API_KEY: not found. Check the name and the Notebook access switch")
else:
    r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                     headers={"x-goog-api-key": gemini.strip()}, timeout=30)
    print("GEMINI_API_KEY:", "OK" if r.ok else f"problem, error {r.status_code}")

if not hf:
    print("HF_TOKEN: not found. Check the name and the Notebook access switch")
else:
    for m in ["indic-transcribe-core", "indic-speak", "indic-ocr"]:
        try:
            HfApi(token=hf.strip()).auth_check(f"bodhan-ai/{m}")
            print(f"HF_TOKEN: {m} OK")
        except Exception as e:
            print(f"HF_TOKEN: {m} NO ACCESS ({type(e).__name__})")
```

You want four lines that end in `OK`.

## If something goes wrong

| What you see | What to do |
|---|---|
| `not found` | Check the secret's name, and turn on **Notebook access** for this notebook. |
| Gemini error 400 or 403 | Copy the whole key again, with no spaces. If it still fails, create a new key. |
| Gemini error 429 | You reached the free limit. Wait a minute. If it continues, you may have used up the day's requests. |
| `NO ACCESS (GatedRepoError)` | Accept the licence on that model's page, with the account that made the token. |
| `NO ACCESS` for all three | The token may be wrong or deleted. Create a new **Read** token. |
| You shared a key by accident | Delete it on the page where you made it, and create a new one. |

Google and Hugging Face change their pages now and then, so a button may have a slightly different name.
