"""
tts_server.py — Piper text-to-speech server for Minerva.

The Kivy app sends text here and plays back the returned WAV audio.
Run it on the same machine as whisper_server.py / Ollama.

Install:
    pip install flask piper-tts

Download a Brazilian Portuguese voice (once, in the folder you run the server from):
    python -m piper.download_voices pt_BR-faber-medium

Run:
    python tts_server.py

Quick test (writes teste.wav):
    python -c "import requests; open('teste.wav','wb').write(requests.post('http://localhost:5006/speak', json={'text':'Olá, eu sou a Minerva.'}).content)"
"""

import io
import os
import threading
import wave

from flask import Flask, Response, jsonify, request
from piper import PiperVoice

# Path to the .onnx voice file (its .onnx.json config must sit next to it).
VOICE_MODEL = os.environ.get("PIPER_VOICE", r"C:\VSCode\Minerva\Minerva APK (most updated)\pt_BR-faber-medium.onnx")
MAX_CHARS = 2000

app = Flask(__name__)

print(f"Loading Piper voice '{VOICE_MODEL}'...")
voice = PiperVoice.load(VOICE_MODEL)
print("Voice loaded — ready to speak.")

# Piper voices are not guaranteed to be thread-safe; serialize synthesis.
_synth_lock = threading.Lock()


def synthesize_wav(text: str) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        with _synth_lock:
            if hasattr(voice, "synthesize_wav"):  # piper-tts >= 1.3
                voice.synthesize_wav(text, wf)
            else:                                  # older piper-tts
                voice.synthesize(text, wf)
    return buffer.getvalue()


@app.route("/speak", methods=["POST"])
def speak():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' in JSON body"}), 400
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]

    try:
        wav_bytes = synthesize_wav(text)
    except Exception as exc:
        app.logger.exception("Speech synthesis failed")
        return jsonify({"error": f"Synthesis failed: {exc}"}), 500

    return Response(wav_bytes, mimetype="audio/wav")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "voice": os.path.basename(VOICE_MODEL)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5006)
