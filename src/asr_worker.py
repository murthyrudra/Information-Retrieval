"""
Runs Bodhan's Indic-Transcribe Core in its own process, started by BodhanSpeech.

It needs its own process because the model needs transformers 4.x, while Indic-Speak needs 5.x.
Reads one JSON request per line ({"audio": path, "lang": "hi"}) and writes one JSON reply per line.
"""
import json
import os
import sys


def main(model_dir):
    # Keep the real stdout for replies, and send anything the libraries print to the log (stderr)
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def reply(**message):
        replies.write(json.dumps(message) + "\n")
        replies.flush()

    # This file's folder is src/: take it off the path so that only the model's own modules are found
    sys.path[0] = model_dir
    import soundfile as sf
    from indic_transcribe import IndicTranscribe  # the model code ships inside the download

    asr = IndicTranscribe.from_pretrained(model_dir)
    reply(ready=True)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            text = asr(request["audio"], lang=request["lang"])
            reply(text=str(text).strip(), seconds=sf.info(request["audio"]).duration)
        except Exception as err:
            reply(error=f"{type(err).__name__}: {err}")


if __name__ == "__main__":
    main(sys.argv[1])
