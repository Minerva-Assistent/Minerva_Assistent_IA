"""
Minerva

Flow:
  1. ChatScreen  → Minerva converses with the user and extracts a "matrix word".
  2. DrawScreen  → The word is displayed as a prompt; the user traces/writes it
                   on the canvas with a pen or eraser.

Run:
    python main.py

Make sure Ollama is running and accessible at the host configured in
`ChatScreen.fetch_reply_helper`.
"""

import base64
import io
import re
import threading
import time as t
import wave
from datetime import datetime

import numpy as np
import ollama
import requests
import sounddevice as sd
from PIL import Image

from kivy.app import App
from kivy.clock import Clock
from kivy.graphics import Color, Line, Rectangle
from kivy.properties import BooleanProperty, ListProperty, StringProperty
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.screenmanager import ScreenManager, Screen, FadeTransition
from kivy.uix.scrollview import ScrollView
from kivy.uix.widget import Widget
from speech import SpeechPlayer

TTS_SERVER_URL = "http://Luans_Notebook.local:5006"
speaker = SpeechPlayer(TTS_SERVER_URL)

# ---------------------------------------------------------------------------
# Shared Ollama configuration
# ---------------------------------------------------------------------------
OLLAMA_HOST = "http://Luans_Notebook.local:11434"
CHAT_MODEL = "minerva"
VISION_MODEL = "qwen3-vl"  # run `ollama pull qwen3-vl` on the Ollama host beforehand

# Vision inference can comfortably exceed 120s on modest hardware; give it
# a generous ceiling so evaluation doesn't raise a ReadTimeout mid-request.
VISION_REQUEST_TIMEOUT_SECONDS = 600

EVALUATION_PROMPT_TEMPLATE = """Você é um professor de caligrafia solidário observando uma foto de \
uma palavra escrita à mão em uma tela escura (traços claros sobre fundo preto).

A palavra que o(a) estudante deveria escrever é: "{word}"

Por favor:
1. Confirme qual palavra você consegue ler na imagem (pode ser diferente da palavra-alvo, \
caso tenha sido escrita de forma ilegível).
2. Dê uma nota de 0 a 10 apenas para a LEGIBILIDADE da caligrafia (não para o estilo artístico), \
onde 0 é totalmente ilegível e 10 é uma caligrafia perfeitamente clara, consistente e bem formada.
3. Dê de 2 a 4 dicas curtas, concretas e encorajadoras para melhorar a legibilidade (ex: espaçamento \
entre letras, tamanho consistente das letras, fechamento de loops, alinhamento na linha de base).

Responda em texto simples, usando exatamente este formato:

Texto detectado: <o que você leu>
Nota: <n>/10
Dicas:
- <dica 1>
- <dica 2>
- <dica 3 (opcional)>
"""

# ---------------------------------------------------------------------------
# Voice dictation configuration (faster-whisper server)
# ---------------------------------------------------------------------------
# Audio is recorded on-device (this app) and sent to a small HTTP server that
# runs faster-whisper for transcription — see whisper_server.py. Only the
# recorded audio and the resulting text cross the network; nothing is
# transcribed on-device.
VOICE_SERVER_URL = "http://Luans_Notebook.local:5005"
VOICE_SAMPLE_RATE = 16000  # Hz — matches what Whisper expects internally
VOICE_CHANNELS = 1
VOICE_REQUEST_TIMEOUT_SECONDS = 120

# ---------------------------------------------------------------------------
# KV string – keeps all layout rules in one file without a separate .kv
# ---------------------------------------------------------------------------
KV = """
#:import dp kivy.metrics.dp

# ── MessageBubble ────────────────────────────────────────────────────────────
<MessageBubble>:
    orientation: 'vertical'
    size_hint_y: None
    height: self.minimum_height
    padding: [dp(8), dp(4)]
    spacing: dp(2)

    BoxLayout:
        size_hint_y: None
        height: self.minimum_height
        orientation: 'horizontal'
        padding:
            (dp(60), dp(2), dp(8), dp(2)) if root.is_user else \
            (dp(8), dp(2), dp(60), dp(2)) if not root.is_system else \
            (dp(20), dp(2), dp(20), dp(2))

        BoxLayout:
            id: card
            orientation: 'vertical'
            size_hint_x: None
            width: (root.width * 0.72) if not root.is_system else (root.width - dp(40))
            size_hint_y: None
            height: self.minimum_height
            padding: [dp(12), dp(8), dp(12), dp(8)]
            spacing: dp(4)

            canvas.before:
                Color:
                    rgba: root.msg_color
                RoundedRectangle:
                    pos: self.pos
                    size: self.size
                    radius:
                        [dp(18), dp(4), dp(18), dp(18)] if root.is_user else \
                        [dp(4), dp(18), dp(18), dp(18)] if not root.is_system else \
                        [dp(10), dp(10), dp(10), dp(10)]

            Label:
                text:
                    '' if root.is_user else \
                    'System' if root.is_system else \
                    'Minerva'
                size_hint_y: None
                height: self.texture_size[1] if self.text else 0
                font_size: dp(11)
                bold: True
                color:
                    (0.639, 0.639, 1, 1) if not root.is_system else \
                    (0.4, 0.9, 0.4, 1)
                halign: 'left'
                text_size: self.width, None

            Label:
                id: msg_label
                text: root.msg_text
                font_size: dp(14.5)
                color: root.text_color
                text_size: card.width - dp(24), None
                size_hint_y: None
                height: self.texture_size[1]
                halign: 'left'
                valign: 'top'
                markup: True

            Label:
                text: root.msg_time
                font_size: dp(10)
                color: (0.471, 0.471, 0.627, 1)
                size_hint_y: None
                height: self.texture_size[1]
                halign: 'right' if root.is_user else 'left'
                text_size: card.width - dp(24), None


# ── ChatHistory ──────────────────────────────────────────────────────────────
<ChatHistory>:
    orientation: 'vertical'
    size_hint_y: None
    height: self.minimum_height
    padding: [dp(6), dp(10), dp(6), dp(10)]
    spacing: dp(8)


# ── ChatScreen ───────────────────────────────────────────────────────────────
<ChatScreen>:
    orientation: 'vertical'
    name: 'chat'

    canvas.before:
        Color:
            rgba: root.background_color
        Rectangle:
            pos: self.pos
            size: self.size

    # Header
    BoxLayout:
        size_hint_y: None
        height: dp(180)
        padding: [dp(16), dp(10), dp(16), dp(10)]
        spacing: dp(10)

        canvas.before:
            Color:
                rgba: root.background_color
            Rectangle:
                pos: self.pos
                size: self.size

        Widget:
            size_hint: None, None
            size: dp(36), dp(36)
            canvas:
                Color:
                    rgba: root.background_color
                Ellipse:
                    pos: self.pos
                    size: self.size

        BoxLayout:
            orientation: 'vertical'
            spacing: dp(1)

            Label:
                text: 'Minerva'
                font_size: dp(16)
                bold: True
                color: (0.933, 0.933, 0.961, 1)
                halign: 'left'
                text_size: self.size

            Label:
                text: 'IA Tutora'
                font_size: dp(11)
                color: (0.471, 0.471, 0.627, 1)
                halign: 'left'
                text_size: self.size

            Label:
                text: 'Bem-vindo(a) à Minerva, sua IA tutora de alfabetização!'
                font_size: dp(11)
                color: (0.933, 0.933, 0.961, 1)
                halign: 'left'
                text_size: self.size

            Label:
                text: 'Minerva é um instrumento de apoio à sala de aula tradicional e não deve ser usada sem a supervisão de um professor!'
                font_size: dp(11)
                color: (0.933, 0.933, 0.961, 1)
                halign: 'left'
                text_size: self.size

            Label:
                text: 'Minerva não é uma terapeuta, nunca compartilhe dados sensíveis como senhas com ela.'
                font_size: dp(11)
                color: (0.933, 0.933, 0.961, 1)
                halign: 'left'
                text_size: self.size

            Label:
                text: 'Minerva começará lhe fazendo algumas perguntas para lhe conhecer melhor. Bons estudos!'
                font_size: dp(11)
                color: (0.933, 0.933, 0.961, 1)
                halign: 'left'
                text_size: self.size

    # Message area
    ScrollView:
        id: scroll_view
        do_scroll_x: False
        bar_width: dp(3)
        bar_color: (0.357, 0.357, 0.839, 0.5)
        bar_inactive_color: (0.357, 0.357, 0.839, 0.15)
        effect_cls: 'ScrollEffect'

        ChatHistory:
            id: chat_history

    # Input bar
    BoxLayout:
        size_hint_y: None
        height: dp(64)
        padding: [dp(12), dp(10), dp(12), dp(10)]
        spacing: dp(8)

        canvas.before:
            Color:
                rgba: root.background_color
            Rectangle:
                pos: self.pos
                size: self.size

        Button:
            id: speaker_button
            text: '\U0001F50A'
            size_hint: None, None
            size: dp(44), dp(44)
            font_size: dp(18)
            on_release: root.toggle_speech()
            background_color: (0.2, 0.2, 0.35, 1)
            background_normal: ''          

        Button:
            id: mic_button
            text: '\U0001F3A4'
            size_hint: None, None
            size: dp(44), dp(44)
            font_size: dp(18)
            on_release: root.toggle_voice_recording()
            background_color: (0.2, 0.2, 0.35, 1)
            background_normal: ''

        TextInput:
            id: text_input
            hint_text: 'Digite sua mensagem…'
            hint_text_color: (0.35, 0.35, 0.50, 1)
            foreground_color: root.background_color
            background_color: root.contrast_color
            background_normal: ''
            cursor_color: (0.639, 0.639, 1, 1)
            padding: [dp(14), dp(10), dp(14), dp(10)]
            font_size: dp(14)
            multiline: False
            size_hint_y: None
            height: dp(44)
            on_text_validate: root.send_user_message()

        Button:
            size_hint: None, None
            size: dp(44), dp(44)
            on_release: root.send_user_message()
            background_color: (0, 0, 0, 0)

            canvas.before:
                Color:
                    rgba: (0.357, 0.357, 0.839, 1)
                Ellipse:
                    pos: self.pos
                    size: self.size

            Label:
                text: '↑'
                font_size: dp(20)
                bold: True
                color: (0.933, 0.933, 0.961, 1)
                pos: self.parent.pos
                size: self.parent.size


# ── DrawScreen ───────────────────────────────────────────────────────────────
<DrawScreen>:
    orientation: 'vertical'
    name: 'draw'

    canvas.before:
        Color:
            rgba: 0.07, 0.07, 0.12, 1
        Rectangle:
            pos: self.pos
            size: self.size

    # Instruction label at the top
    BoxLayout:
        size_hint_y: None
        height: dp(72)
        padding: [dp(16), dp(8)]

        canvas.before:
            Color:
                rgba: 0.12, 0.12, 0.20, 1
            Rectangle:
                pos: self.pos
                size: self.size

        Label:
            id: instruction_label
            text: root.instruction_text
            font_size: dp(18)
            bold: True
            color: (0.933, 0.933, 0.961, 1)
            halign: 'center'
            text_size: self.size
            valign: 'middle'

    # Drawing canvas
    PaintWidget:
        id: paint_widget

    # Toolbar
    BoxLayout:
        size_hint_y: None
        height: dp(56)
        padding: [dp(8), dp(6)]
        spacing: dp(8)

        canvas.before:
            Color:
                rgba: 0.12, 0.12, 0.20, 1
            Rectangle:
                pos: self.pos
                size: self.size

        Button:
            text: 'Caneta'
            font_size: dp(14)
            on_release: root.use_pen()
            background_color: (0.357, 0.357, 0.839, 1)
            background_normal: ''

        Button:
            text: 'Borracha'
            font_size: dp(14)
            on_release: root.use_eraser()
            background_color: (0.2, 0.2, 0.35, 1)
            background_normal: ''

        Button:
            text: 'Limpar'
            font_size: dp(14)
            on_release: root.clear_canvas()
            background_color: (0.2, 0.2, 0.35, 1)
            background_normal: ''

        Button:
            id: evaluate_button
            text: 'Avaliar'
            font_size: dp(14)
            on_release: root.evaluate_handwriting()
            background_color: (0.196, 0.6, 0.196, 1)
            background_normal: ''
"""

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class Message:
    def __init__(self, role: str, text: str):
        self.role = role          # "user" | "assistant" | "system"
        self.text = text
        self.timestamp = datetime.now().strftime("%H:%M")


# ---------------------------------------------------------------------------
# Chat widgets
# ---------------------------------------------------------------------------

class MessageBubble(BoxLayout):
    msg_color  = ListProperty([1, 1, 1, 1])
    text_color = ListProperty([0, 0, 0, 1])
    msg_text   = StringProperty("")
    msg_time   = StringProperty("")
    is_user    = BooleanProperty(False)
    is_system  = BooleanProperty(False)

    def __init__(self, message: Message, **kwargs):
        super().__init__(**kwargs)
        self.update_message(message)

    def update_message(self, message: Message):
        self.msg_text  = message.text
        self.msg_time  = message.timestamp
        self.is_user   = (message.role == "user")
        self.is_system = (message.role == "system")


class ChatHistory(BoxLayout):
    pass


class ChatScreen(Screen):
    background_color      = ListProperty([0, 0, 0, 1])
    contrast_color        = ListProperty([1, 1, 1, 1])
    minerva_is_answering  = BooleanProperty(False)

    # How long (seconds) Minerva will chat before asking for the matrix word
    CHAT_DURATION = 300

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.conversation = []
        self.is_recording = False
        self._audio_frames = []
        self._record_stream = None

    # ------------------------------------------------------------------
    # Message helpers
    # ------------------------------------------------------------------

    def update_message_bubbles(self):
        bubbles = self.ids.chat_history.children

        while len(self.conversation) > len(bubbles):
            idx = len(bubbles)
            self.append_message(self.conversation[idx])
            bubbles = self.ids.chat_history.children

        for i, message in enumerate(self.conversation):
            reversed_i = len(self.conversation) - 1 - i
            bubble = bubbles[reversed_i]
            if isinstance(bubble, MessageBubble):
                bubble.update_message(message)

        self._scroll_to_bottom()

    def append_message(self, message: Message):
        bubble = MessageBubble(message=message)
        self.ids.chat_history.add_widget(bubble)

    def _scroll_to_bottom(self):
        sv: ScrollView = self.ids.scroll_view
        sv.scroll_y = 0

    # ------------------------------------------------------------------
    # User sends a message
    # ------------------------------------------------------------------

    def send_user_message(self):
        speaker.stop()
        text_input = self.ids.text_input
        raw = text_input.text.strip()
        if not raw:
            return
        user_message = Message("user", raw)
        self.conversation.append(user_message)
        text_input.text = ""
        Clock.schedule_once(lambda dt: self.update_message_bubbles())
        self.fetch_reply()

    # ------------------------------------------------------------------
    # Voice dictation (recorded on-device, transcribed on the faster-whisper
    # server — never processed locally)
    # ------------------------------------------------------------------

    def toggle_voice_recording(self):
        if self.is_recording:
            self._stop_recording_and_transcribe()
        else:
            self._start_recording()

    def _start_recording(self):
        speaker.stop()
        try:
            self._audio_frames = []

            def _on_audio_block(indata, frames, time_info, status):
                # Runs on PortAudio's own thread; just buffer the samples.
                self._audio_frames.append(indata.copy())

            self._record_stream = sd.InputStream(
                samplerate=VOICE_SAMPLE_RATE,
                channels=VOICE_CHANNELS,
                dtype="int16",
                callback=_on_audio_block,
            )
            self._record_stream.start()
            self.is_recording = True
            mic_button = self.ids.mic_button
            mic_button.text = "\u23F9"  # ⏹ stop icon
        except Exception as exc:
            self.conversation.append(Message("system", f"Não foi possível acessar o microfone: {exc}"))
            Clock.schedule_once(lambda dt: self.update_message_bubbles())

    def _stop_recording_and_transcribe(self):
        self.is_recording = False
        mic_button = self.ids.mic_button

        if self._record_stream is not None:
            self._record_stream.stop()
            self._record_stream.close()
            self._record_stream = None

        if not self._audio_frames:
            mic_button.text = "\U0001F3A4"
            return

        audio_data = np.concatenate(self._audio_frames, axis=0)
        self._audio_frames = []

        mic_button.disabled = True
        mic_button.text = "..."

        threading.Thread(
            target=self._transcribe_audio,
            args=(audio_data,),
            daemon=True,
        ).start()

    def _transcribe_audio(self, audio_data):
        """Runs in a background thread: uploads the recording to the
        faster-whisper server and schedules the UI update on the main thread."""
        try:
            wav_bytes = self._encode_wav(audio_data)
            files = {"audio": ("recording.wav", wav_bytes, "audio/wav")}
            response = requests.post(
                f"{VOICE_SERVER_URL}/transcribe",
                files=files,
                timeout=VOICE_REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            text = response.json().get("text", "").strip()
            error_text = None
            if not text:
                error_text = "Não entendi nenhuma fala nessa gravação. Tente novamente."
        except requests.exceptions.ConnectionError:
            text = None
            error_text = (
                f"Não foi possível conectar ao servidor de voz em {VOICE_SERVER_URL}.\n"
                "Verifique se o whisper_server.py está rodando nesse endereço."
            )
        except requests.exceptions.Timeout:
            text = None
            error_text = "O servidor de voz demorou demais para responder. Tente uma gravação mais curta."
        except Exception as exc:
            text = None
            error_text = f"Algo deu errado ao transcrever o áudio:\n{exc}"

        Clock.schedule_once(lambda dt: self._on_transcription_result(text, error_text))

    def _on_transcription_result(self, text, error_text):
        mic_button = self.ids.mic_button
        mic_button.disabled = False
        mic_button.text = "\U0001F3A4"

        if error_text:
            self.conversation.append(Message("system", error_text))
            self.update_message_bubbles()
            return

        # Dictation only: fill the text box so the user can review/edit
        # before sending — never auto-sends on their behalf.
        self.ids.text_input.text = text

    @staticmethod
    def _encode_wav(audio_data: "np.ndarray") -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            wf.setnchannels(VOICE_CHANNELS)
            wf.setsampwidth(2)  # int16 -> 2 bytes per sample
            wf.setframerate(VOICE_SAMPLE_RATE)
            wf.writeframes(audio_data.tobytes())
        return buffer.getvalue()

    # ------------------------------------------------------------------
    # Ollama streaming reply
    # ------------------------------------------------------------------

    def fetch_reply(self):
        threading.Thread(
            target=self._fetch_reply_worker,
            args=(CHAT_MODEL, OLLAMA_HOST),
            daemon=True,
        ).start()

    def _fetch_reply_worker(self, model: str, host: str):
        try:
            self.minerva_is_answering = True
            client = ollama.Client(host=host)

            messages = [{"role": m.role, "content": m.text} for m in self.conversation]

            placeholder = Message("assistant", "…")
            self.conversation.append(placeholder)
            Clock.schedule_once(lambda dt: self.update_message_bubbles())

            full_response = ""
            for chunk in client.chat(model=model, messages=messages, stream=True):
                token = chunk["message"]["content"]

                print(token, end="", flush=True)
                full_response += token
                self.conversation[-1] = Message("assistant", full_response)
                Clock.schedule_once(lambda dt: self.update_message_bubbles())

            print()
            self.minerva_is_answering = False

        except Exception as exc:
            error_msg = f"[Error] {exc}"
            self.conversation.append(Message("system", f"Erro! {error_msg}"))
            Clock.schedule_once(lambda dt: self.update_message_bubbles())
            self.minerva_is_answering = False

    # ------------------------------------------------------------------
    # Matrix-word flow
    # ------------------------------------------------------------------

    def start_matrix_word_flow(self):
        """
        Send the initial familiarity-interview prompt to Minerva, then
        after CHAT_DURATION seconds ask for the matrix word and transition
        to the drawing screen.
        """
        initial_prompt = Message(
            "system",
            "Por favor, faça perguntas - uma de cada vez, sempre esperando resposta antes de fazer a "
            "próxima - sobre a vida cotidiana do(a) usuário(a). Pergunte coisas como sobre seu trabalho, "
            "família e vivência. Não faça perguntas sobre o lazer do(a) usuário(a). "
            "Não comece o processo de alfabetização ainda, e mantenha suas respostas sucintas, contendo "
            "apenas as perguntas, porém mantendo a naturalidade e conversacionalidade",
        )
        self.conversation.append(initial_prompt)
        self.fetch_reply()

        start_time = t.time()

        def check_and_send_final_prompt(_):
            time_over       = (t.time() - start_time) > self.CHAT_DURATION
            input_empty     = self.ids.text_input.text == ""
            minerva_idle    = not self.minerva_is_answering

            if time_over and input_empty and minerva_idle:
                self._request_matrix_word()
            else:
                progress = 100 * (t.time() - start_time) / self.CHAT_DURATION
                print(f"Aguardando fim da conversa… {progress:.1f}%")
                Clock.schedule_once(check_and_send_final_prompt, 1)

        Clock.schedule_once(check_and_send_final_prompt, 1)

    def _request_matrix_word(self):
        """Ask Minerva for the matrix word, then hand it off to DrawScreen."""
        final_prompt = Message(
            "system",
            "Por favor, use as informações que você acabou de receber sobre o(a) estudante, seu usuário, "
            "para escolher uma palavra que seja significativa para ele(a), seja de fácil pronúncia e tenha "
            "três ou mais sílabas. Preferivelmente uma que ele(a) tenha usado várias vezes. "
            "Responda com apenas essa palavra, sem quaisqueres tipos de marcação ou afins",
        )
        self.conversation.append(final_prompt)

        threading.Thread(
            target=self._fetch_matrix_word_worker,
            args=(CHAT_MODEL, OLLAMA_HOST),
            daemon=True,
        ).start()

    def _fetch_matrix_word_worker(self, model: str, host: str):
        try:
            self.minerva_is_answering = True
            client  = ollama.Client(host=host)
            messages = [{"role": m.role, "content": m.text} for m in self.conversation]

            placeholder = Message("assistant", "…")
            self.conversation.append(placeholder)
            Clock.schedule_once(lambda dt: self.update_message_bubbles())

            full_response = ""
            for chunk in client.chat(model=model, messages=messages, stream=True):
                token = chunk["message"]["content"]
                full_response += token
                self.conversation[-1] = Message("assistant", full_response)
                Clock.schedule_once(lambda dt: self.update_message_bubbles())

            speaker.speak(full_response)
            self.minerva_is_answering = False

            # Strip to letters only and switch screens
            matrix_word = re.sub(r"[^a-zA-ZÀ-ú]", "", full_response).strip()
            print(f"Palavra geradora: {matrix_word!r}")
            Clock.schedule_once(lambda dt: self._transition_to_draw(matrix_word))

        except Exception as exc:
            self.conversation.append(Message("system", f"Erro ao obter palavra geradora: {exc}"))
            Clock.schedule_once(lambda dt: self.update_message_bubbles())
            self.minerva_is_answering = False

    def _transition_to_draw(self, matrix_word: str):
        draw_screen: DrawScreen = self.manager.get_screen("draw")
        draw_screen.set_matrix_word(matrix_word)
        self.manager.current = "draw"

    def toggle_speech(self):
        speaker.set_enabled(not speaker.enabled)
        self.ids.speaker_button.text = "\U0001F50A" if speaker.enabled else "\U0001F507"


# ---------------------------------------------------------------------------
# Drawing widgets
# ---------------------------------------------------------------------------

class PaintWidget(Widget):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.line_width  = 3
        self.pen_color   = (1, 1, 1)
        self.bg_color    = (0, 0, 0)
        self.eraser_mode = False

        with self.canvas.before:
            Color(*self.bg_color)
            self.bg_rect = Rectangle(pos=self.pos, size=self.size)

        self.bind(pos=self._update_bg, size=self._update_bg)

    def _update_bg(self, *args):
        self.bg_rect.pos  = self.pos
        self.bg_rect.size = self.size

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos):
            return False
        with self.canvas:
            if self.eraser_mode:
                Color(*self.bg_color)
                width = 24
            else:
                Color(*self.pen_color)
                width = self.line_width
            touch.ud["line"] = Line(points=(touch.x, touch.y), width=width)
        return True

    def on_touch_move(self, touch):
        if "line" in touch.ud:
            touch.ud["line"].points += [touch.x, touch.y]

    def clear(self):
        self.canvas.clear()
        with self.canvas.before:
            Color(*self.bg_color)
            self.bg_rect = Rectangle(pos=self.pos, size=self.size)
        self.bind(pos=self._update_bg, size=self._update_bg)

    def export_to_base64_png(self):
        """Render the current canvas to an in-memory PNG and return base64 text."""
        tmp_path = "._handwriting_capture.png"
        self.export_to_png(tmp_path)
        img = Image.open(tmp_path).convert("RGB")
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")


class DrawScreen(Screen):
    instruction_text = StringProperty("Escreva a palavra:")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.matrix_word = None

    def set_matrix_word(self, word: str):
        self.matrix_word = word
        self.instruction_text = f"Escreva a palavra:  [b]{word.upper()}[/b]"
        # Enable markup on the label so bold renders
        Clock.schedule_once(lambda dt: self._enable_markup())

    def _enable_markup(self):
        label = self.ids.instruction_label
        label.markup = True

    def use_pen(self):
        self.ids.paint_widget.eraser_mode = False

    def use_eraser(self):
        self.ids.paint_widget.eraser_mode = True

    def clear_canvas(self):
        self.ids.paint_widget.clear()

    # ------------------------------------------------------------------
    # Handwriting evaluation (qwen3-vl via Ollama)
    # ------------------------------------------------------------------

    def evaluate_handwriting(self):
        if not self.matrix_word:
            self._show_message("Nenhuma palavra definida", "Ainda não recebi a palavra da Minerva.")
            return

        evaluate_button = self.ids.evaluate_button
        evaluate_button.disabled = True
        evaluate_button.text = "Avaliando..."

        image_b64 = self.ids.paint_widget.export_to_base64_png()
        word = self.matrix_word

        threading.Thread(
            target=self._call_qwen_vl,
            args=(image_b64, word),
            daemon=True,
        ).start()

    def _call_qwen_vl(self, image_b64: str, word: str):
        """Runs in a background thread; schedules the UI update on the main thread."""
        try:
            client = ollama.Client(host=OLLAMA_HOST, timeout=VISION_REQUEST_TIMEOUT_SECONDS)
            prompt = EVALUATION_PROMPT_TEMPLATE.format(word=word)
            response = client.chat(
                model=VISION_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [image_b64],
                    }
                ],
                stream=False,
            )
            result_text = response["message"]["content"].strip()
            if not result_text:
                result_text = "O modelo retornou uma resposta vazia. Tente novamente."
        except ConnectionError:
            result_text = (
                f"Não foi possível conectar ao Ollama em {OLLAMA_HOST}.\n"
                "Verifique se o servidor Ollama está rodando e se o modelo foi baixado com:\n"
                f"  ollama pull {VISION_MODEL}"
            )
        except ollama.ResponseError as exc:
            result_text = f"O Ollama retornou um erro: {exc.error}"
        except Exception as exc:
            result_text = f"Algo deu errado ao chamar {VISION_MODEL}:\n{exc}"

        Clock.schedule_once(lambda dt: self._show_evaluation_result(result_text))

    def _show_evaluation_result(self, result_text: str):
        evaluate_button = self.ids.evaluate_button
        evaluate_button.disabled = False
        evaluate_button.text = "Avaliar"
        self._show_message(f'Avaliação para "{self.matrix_word}"', result_text)
        speaker.speak(result_text)

    def _show_message(self, title: str, message: str):
        content = BoxLayout(orientation="vertical", padding=10, spacing=10)
        scroll = ScrollView()
        label = Label(
            text=message,
            size_hint_y=None,
            text_size=(380, None),
            halign="left",
            valign="top",
        )
        label.bind(texture_size=lambda inst, val: setattr(label, "height", val[1]))
        scroll.add_widget(label)
        content.add_widget(scroll)

        close_btn = Button(text="Fechar", size_hint_y=None, height=40)
        content.add_widget(close_btn)

        popup = Popup(title=title, content=content, size_hint=(0.85, 0.7))
        close_btn.bind(on_release=popup.dismiss)
        popup.open()


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

class MinervaApp(App):
    def build(self):
        from kivy.lang import Builder
        Builder.load_string(KV)

        sm = ScreenManager(transition=FadeTransition())
        sm.add_widget(ChatScreen(name="chat"))
        sm.add_widget(DrawScreen(name="draw"))
        return sm

    def on_start(self):
        chat_screen: ChatScreen = self.root.get_screen("chat")
        chat_screen.start_matrix_word_flow()


if __name__ == "__main__":
    MinervaApp().run()
