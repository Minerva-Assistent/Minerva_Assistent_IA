"""
speech.py — plays text aloud via the Piper TTS server (tts_server.py).

Usage:
    from speech import SpeechPlayer
    speaker = SpeechPlayer("http://Luans_Notebook.local:5006")
    speaker.speak("Olá!")   # queued, non-blocking
    speaker.stop()          # cancel current + queued speech
"""

import io
import queue
import re
import threading
import wave

import numpy as np
import requests
import sounddevice as sd


def clean_for_speech(text: str) -> str:
    """Strip Kivy markup / markdown so the voice doesn't read symbols."""
    text = re.sub(r"\[/?[a-zA-Z]+(=[^\]]*)?\]", "", text)   # [b], [/b], [color=..]
    text = re.sub(r"```.*?```", " ", text, flags=re.S)       # code blocks
    text = re.sub(r"[*_`#>]+", "", text)                     # markdown symbols
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)      # bullet markers
    text = re.sub(r"(\d+)\s*/\s*10", r"\1 de 10", text)      # "7/10" -> "7 de 10"
    text = text.replace("…", " ")
    return re.sub(r"\s+", " ", text).strip()


class SpeechPlayer:
    def __init__(self, server_url: str, timeout: int = 60, enabled: bool = True):
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout
        self.enabled = enabled
        self._queue = queue.Queue()
        self._generation = 0          # bumped by stop() to invalidate queued items
        self._lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def speak(self, text: str):
        """Queue text to be spoken. Returns immediately."""
        if not self.enabled:
            return
        cleaned = clean_for_speech(text)
        if cleaned:
            with self._lock:
                gen = self._generation
            self._queue.put((gen, cleaned))

    def stop(self):
        """Cancel the current utterance and drop anything still queued."""
        with self._lock:
            self._generation += 1
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        sd.stop()

    def set_enabled(self, enabled: bool):
        self.enabled = enabled
        if not enabled:
            self.stop()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _is_current(self, gen: int) -> bool:
        with self._lock:
            return gen == self._generation

    def _worker(self):
        while True:
            gen, text = self._queue.get()
            if not self._is_current(gen):
                continue
            try:
                audio, rate = self._synthesize(text)
                if not self._is_current(gen):
                    continue
                sd.play(audio, rate)
                sd.wait()  # blocks until finished or sd.stop() is called
            except Exception as exc:
                # Never let a TTS failure break the chat; just log it.
                print(f"[speech] {exc}")

    def _synthesize(self, text: str):
        response = requests.post(
            f"{self.server_url}/speak",
            json={"text": text},
            timeout=self.timeout,
        )
        response.raise_for_status()
        with wave.open(io.BytesIO(response.content), "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            frames = wf.readframes(wf.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16)
        if channels > 1:
            audio = audio.reshape(-1, channels)
        return audio, rate
