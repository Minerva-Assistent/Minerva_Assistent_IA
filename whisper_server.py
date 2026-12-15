"""
whisper_server.py — faster-whisper transcription server for Minerva.

The Kivy app records audio on the user's device and uploads it here for
transcription; nothing is transcribed on-device. Run this on whichever
machine also hosts Ollama (or any machine with a decent CPU/GPU) and point
the client's VOICE_SERVER_URL at this host.

Install:
    pip install flask faster-whisper

Run:
    python whisper_server.py

The first run will download the model weights (needs internet access once);
subsequent runs load from the local cache.
"""

import os
import tempfile

from flask import Flask, jsonify, request
from faster_whisper import WhisperModel

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MODEL_SIZE = "small"    # tiny / base / small / medium / large-v3 — bigger = more accurate, slower
DEVICE = "cpu"          # use "cuda" here if this machine has an NVIDIA GPU
COMPUTE_TYPE = "int8"   # "int8" is fastest on CPU; use "float16" with DEVICE="cuda"
LANGUAGE = "pt"         # Minerva's prompts/UI are in Portuguese

app = Flask(__name__)

print(f"Loading faster-whisper model '{MODEL_SIZE}' ({DEVICE}/{COMPUTE_TYPE})...")
model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
print("Model loaded — ready to transcribe.")


@app.route("/transcribe", methods=["POST"])
def transcribe():
    if "audio" not in request.files:
        return jsonify({"error": "No 'audio' file part in the request"}), 400

    audio_file = request.files["audio"]

    # The client may send different container/codec formats depending on
    # platform (.wav from desktop tools, .3gp/AMR from Android's
    # MediaRecorder via plyer). faster-whisper decodes via ffmpeg/PyAV,
    # which picks the right decoder from the extension, so we preserve it
    # rather than assuming .wav.
    _, ext = os.path.splitext(audio_file.filename or "")
    suffix = ext if ext else ".3gp"

    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        audio_file.save(tmp.name)

        segments, info = model.transcribe(tmp.name, language=LANGUAGE)
        text = "".join(segment.text for segment in segments).strip()

    return jsonify(
        {
            "text": text,
            "language": info.language,
            "language_probability": info.language_probability,
        }
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_SIZE, "device": DEVICE})


if __name__ == "__main__":
    # Listen on all interfaces so the Kivy client — potentially running on
    # a different device on the same network — can reach this server.
    app.run(host="0.0.0.0", port=5005)
