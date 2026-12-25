import re
import time


LANGUAGE_NAMES = {"hi": "Hindi", "en": "English", "mr": "Marathi", "bn": "Bengali", "ta": "Tamil",
                  "te": "Telugu", "kn": "Kannada", "ml": "Malayalam", "gu": "Gujarati", "pa": "Punjabi",
                  "or": "Odia", "ur": "Urdu", "as": "Assamese"}


def clean_for_speech(text):
    """Remove Markdown and brackets that a TTS model would read out or stumble on."""
    text = re.sub(r"\[(\d+)\]", "", text or "")          # citation markers like [1]
    text = re.sub(r"[*_#`>|]", " ", text)                 # Markdown symbols
    text = re.sub(r"^\s*[-•]\s*", "", text, flags=re.M)   # bullet points
    text = re.sub(r"\s*\n+\s*", ". ", text)               # line breaks become sentence ends
    text = re.sub(r"\.\s*\.", ".", text)
    return re.sub(r"\s{2,}", " ", text).strip()


class VoiceAgenticRAG:
    """
    Speech in, speech out:  ASR (Bodhan indic-transcribe)  ->  AgenticRAG  ->  TTS (Bodhan indic-speak).

    agent:  an AgenticRAG (its tools search the English BNS sections)
    speech: a BodhanSpeech (both speech models, loaded from Hugging Face)
    The agent is asked to reply in the speaker's language, briefly, in a form that sounds natural aloud.
    """

    def __init__(self, agent, speech, language="hi", voice=None, style=None, max_steps=6):
        self.agent = agent
        self.speech = speech
        self.language = language
        self.voice = voice
        self.style = style
        self.max_steps = max_steps
        self.timings = {}

    def spoken_instruction(self):
        name = LANGUAGE_NAMES.get(self.language, self.language)
        section = "धारा" if self.language == "hi" else "Section"
        return (f"\n\n(The question above was spoken in {name} and your answer will be read aloud. "
                f"Search in English, since the BNS text is in English. Reply in {name}, in at most three short "
                f"sentences, with no lists, Markdown or brackets. Name each section as '{section} <number>', "
                f"written with digits.)")

    def answer_text(self, question, verbose=True):
        answer, n_tools = self.agent.run(question + self.spoken_instruction(), max_steps=self.max_steps,
                                         verbose=verbose)
        return answer, n_tools

    def ask(self, audio, verbose=True):
        """audio: path or WAV bytes. Returns a dict with the transcript, answer, answer audio and timings."""
        t0 = time.perf_counter()
        transcript = self.speech.transcribe(audio, language=self.language)
        t1 = time.perf_counter()
        if verbose:
            print("heard:", transcript)
        answer, n_tools = self.answer_text(transcript, verbose=verbose)
        t2 = time.perf_counter()
        spoken = clean_for_speech(answer)
        audio_out = self.speech.speak(spoken, lang=self.language, voice=self.voice, style=self.style)
        t3 = time.perf_counter()
        self.timings = {"ASR (s)": round(t1 - t0, 2), "agent (s)": round(t2 - t1, 2),
                        "TTS (s)": round(t3 - t2, 2), "total (s)": round(t3 - t0, 2), "tool calls": n_tools}
        return {"transcript": transcript, "answer": answer, "spoken_text": spoken,
                "audio": audio_out, "timings": self.timings}


def record_from_microphone(seconds=6, path="question.wav"):
    """
    Record from the browser's microphone in Google Colab and save a 16 kHz mono WAV (needs ffmpeg,
    which Colab has). Your browser asks for microphone permission the first time.
    """
    import os
    from base64 import b64decode
    from IPython.display import Javascript, display
    from google.colab import output

    display(Javascript("""
    const sleep = t => new Promise(r => setTimeout(r, t));
    const b2text = blob => new Promise(r => { const f = new FileReader(); f.onloadend = e => r(e.target.result); f.readAsDataURL(blob); });
    var record = t => new Promise(async resolve => {
      const stream = await navigator.mediaDevices.getUserMedia({audio: true});
      const rec = new MediaRecorder(stream); const chunks = [];
      rec.ondataavailable = e => chunks.push(e.data);
      rec.onstop = async () => { stream.getTracks().forEach(x => x.stop()); resolve(await b2text(new Blob(chunks))); };
      rec.start(); await sleep(t); rec.stop();
    });
    """))
    print(f"Recording for {seconds} seconds: speak now")
    data_url = output.eval_js(f"record({int(seconds * 1000)})")
    with open("recording.webm", "wb") as f:
        f.write(b64decode(data_url.split(",")[1]))
    os.system(f"ffmpeg -y -loglevel error -i recording.webm -ac 1 -ar 16000 {path}")
    print("saved", path)
    return path
