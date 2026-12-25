import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path


class BodhanSpeech:
    """
    Speech to text and text to speech with Bodhan AI's open-weight models from Hugging Face,
    running on your own GPU. No speech API is called.

      ASR: bodhan-ai/indic-transcribe-core  (1.2B parameters, 4.9 GB download)
      TTS: bodhan-ai/indic-speak            (3B Llama-based speech LM, 6.6 GB download)

    Both models are gated: accept the licence on each model page, then pass a Hugging Face read token.
    The loading code follows the two public model cards.

    The two models need different versions of transformers: indic-speak needs 5 or newer, while
    indic-transcribe-core gives wrong transcripts after the first word on 5.x (see the
    live_meeting_interpreter example in Bodhan's public cookbook). So the ASR model runs in a small
    worker process (src/asr_worker.py) that has its own transformers 4.57.6, and the TTS model runs here.
    """

    ASR_REPO = "bodhan-ai/indic-transcribe-core"
    TTS_REPO = "bodhan-ai/indic-speak"
    ASR_PACKAGES = ["transformers==4.57.6", "huggingface_hub==0.36.2", "sentencepiece==0.2.1", "soundfile"]
    TTS_RATE = 24000

    # One female and one male voice per language (the model card lists more for English)
    VOICES = {
        "as": ("Prastuti", "Ankur"), "bn": ("Ishita", "Sourav"), "brx": ("Gwrbw", "Sansuma"),
        "doi": ("Preeti", "Sham"), "en": ("Kavya", "Amit"), "gu": ("Dhara", "Parth"),
        "hi": ("Kavya", "Amit"), "kn": ("Deepika", "Adarsh"), "kok": ("Anjali", "Sandeep"),
        "ks": ("Zoon", "Ishfaq"), "mai": ("Vaidehi", "Madhukar"), "ml": ("Lakshmi", "Kiran"),
        "mni": ("Thoibi", "Chaoba"), "mr": ("Anagha", "Chinmay"), "ne": ("Srijana", "Sagar"),
        "or": ("Itishree", "Akash"), "pa": ("Kaur", "Manpreet"), "sa": ("Bharati", "Aryaman"),
        "sat": ("Phulmani", "Sibu"), "sd": ("Moomal", "Rano"), "ta": ("Anitha", "Arun"),
        "te": ("Sravani", "Vamsi"), "ur": ("Saba", "Zaid"),
    }

    def __init__(self, token=None, asr_env=None):
        """token: Hugging Face read token (default: the one you logged in with).
        asr_env: folder for the ASR worker's own packages."""
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("The speech models need a GPU. On Colab: Runtime → Change runtime type → T4 GPU, "
                               "then run the notebook again from the first cell.")
        self.asr_env = Path(asr_env or Path.home() / ".cache" / "bodhan_asr_env")
        self.usage = {"asr_audio_s": 0.0, "asr_time_s": 0.0, "tts_audio_s": 0.0, "tts_time_s": 0.0}

        # Download both first, so that a missing licence shows up before anything is loaded
        asr_dir = self._download(self.ASR_REPO, token)
        tts_dir = self._download(self.TTS_REPO, token)
        self._install_asr_packages()
        self._start_asr(asr_dir)
        self._load_tts(tts_dir)

    # ---- access and loading --------------------------------------------------
    @classmethod
    def check_access(cls, token=None):
        """Can this token download both models? Quick, and needs no GPU: run it before class."""
        from huggingface_hub import HfApi

        ok = True
        for repo in (cls.ASR_REPO, cls.TTS_REPO):
            try:
                HfApi(token=token).auth_check(repo)
                print(f"OK         {repo}")
            except Exception as err:
                ok = False
                print(f"NO ACCESS  {repo} ({type(err).__name__}): accept the licence at https://huggingface.co/{repo}")
        return ok

    @staticmethod
    def _download(repo, token):
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        try:
            return snapshot_download(repo, token=token, ignore_patterns=["nemo/*", "*.png"])
        except (GatedRepoError, RepositoryNotFoundError) as err:
            raise RuntimeError(f"No access to {repo}. Accept the licence at https://huggingface.co/{repo} with the "
                               f"account your HF_TOKEN belongs to, then run this cell again.") from err

    def _install_asr_packages(self):
        """Put the ASR model's packages in their own folder, away from this notebook's transformers."""
        import numpy

        done = self.asr_env / "installed.txt"
        wanted = " ".join(self.ASR_PACKAGES)
        if done.exists() and done.read_text() == wanted:
            return
        run = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--target", str(self.asr_env),
                              *self.ASR_PACKAGES, f"numpy=={numpy.__version__}"], capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"Could not install the ASR worker's packages:\n{run.stderr[-1500:]}")
        done.write_text(wanted)

    def _start_asr(self, model_dir):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(self.asr_env), env.get("PYTHONPATH")) if p)
        self._asr_log = tempfile.NamedTemporaryFile("w+", suffix="_asr.log", delete=False)
        self._asr = subprocess.Popen([sys.executable, str(Path(__file__).with_name("asr_worker.py")), str(model_dir)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._asr_log,
                                     text=True, encoding="utf-8", env=env)
        self._asr_reply()  # wait until the model is loaded

    def _asr_reply(self):
        line = self._asr.stdout.readline()
        if not line:
            tail = Path(self._asr_log.name).read_text(errors="replace")[-1500:]
            raise RuntimeError(f"The ASR worker stopped. End of its log:\n{tail}")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(f"Indic-Transcribe: {reply['error']}")
        return reply

    def _load_tts(self, model_dir):
        sys.path.insert(0, str(model_dir))  # the model code (inference.py) ships inside the download
        from inference import TTS

        self.tts = TTS(str(model_dir))

    def close(self):
        """Stop the ASR worker and free its GPU memory."""
        self._asr.stdin.close()
        self._asr.wait(timeout=30)

    # ---- audio helpers -------------------------------------------------------
    @staticmethod
    def wav_seconds(wav_bytes):
        with wave.open(io.BytesIO(wav_bytes)) as w:
            return w.getnframes() / w.getframerate()

    @staticmethod
    def split_sentences(text, max_chars=220):
        parts = [p.strip() for p in re.split(r"(?<=[।.!?])\s+", text.strip()) if p.strip()]
        out = []
        for p in parts:  # very long sentences: split again at commas
            while len(p) > max_chars and "," in p[:max_chars]:
                cut = p[:max_chars].rfind(",") + 1
                out.append(p[:cut].strip())
                p = p[cut:].strip()
            out.append(p)
        return out

    def to_wav(self, samples):
        """float samples in [-1, 1] at 24 kHz -> WAV bytes."""
        import numpy as np

        pcm = (np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1, 1) * 32767).astype("<i2").tobytes()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.TTS_RATE)
            w.writeframes(pcm)
        return buf.getvalue()

    # ---- ASR -----------------------------------------------------------------
    def transcribe(self, audio, language="hi"):
        """audio: path to a WAV, FLAC or MP3 file, or WAV bytes. Keep it under 30 seconds: the model was
        trained on clips up to 30 s and refuses more than 45 s. Returns the text."""
        t0 = time.perf_counter()
        temp = None
        if isinstance(audio, (bytes, bytearray)):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(audio)
            audio = temp = f.name
        try:
            self._asr.stdin.write(json.dumps({"audio": os.path.abspath(audio), "lang": language}) + "\n")
            self._asr.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass  # the worker has stopped: _asr_reply() shows its log
        try:
            reply = self._asr_reply()
        finally:
            if temp:
                os.remove(temp)
        self.usage["asr_audio_s"] += reply["seconds"]
        self.usage["asr_time_s"] += time.perf_counter() - t0
        return reply["text"]

    # ---- TTS -----------------------------------------------------------------
    def speak(self, text, lang="hi", voice=None, style=None):
        """
        Speak any length of text, one sentence at a time, joined into one WAV (24 kHz, mono).

        voice: a name from VOICES (default: the female voice for `lang`). The voice carries the language.
        style: an uppercase emotion label such as "ANGER", or a short description. Preview quality.
        """
        import numpy as np

        voice = voice or self.VOICES.get(lang, self.VOICES["hi"])[0]
        extra = {"style": style} if style else {}
        t0 = time.perf_counter()
        clips = [np.asarray(self.tts(s, speaker=voice, **extra), dtype=np.float32).reshape(-1)
                 for s in self.split_sentences(text)]
        wav = self.to_wav(np.concatenate(clips) if clips else [])
        self.usage["tts_time_s"] += time.perf_counter() - t0
        self.usage["tts_audio_s"] += self.wav_seconds(wav)
        return wav

    def speed(self):
        """Seconds of work per second of audio so far: below 1 is faster than real time."""
        u = self.usage
        return {k: round(u[f"{k}_time_s"] / u[f"{k}_audio_s"], 2) for k in ("asr", "tts") if u[f"{k}_audio_s"]}
