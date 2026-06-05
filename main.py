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

import re
import threading
import time as t
from datetime import datetime

import ollama

from kivy.app import App
from kivy.clock import Clock
from kivy.graphics import Color, Line, Rectangle
from kivy.properties import BooleanProperty, ListProperty, StringProperty
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.screenmanager import ScreenManager, Screen, FadeTransition
from kivy.uix.scrollview import ScrollView
from kivy.uix.widget import Widget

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
    # Ollama streaming reply
    # ------------------------------------------------------------------

    def fetch_reply(self):
        threading.Thread(
            target=self._fetch_reply_worker,
            args=("minerva", "http://Luans_Notebook.local:11434"),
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
            args=("minerva", "http://Luans_Notebook.local:11434"),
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


class DrawScreen(Screen):
    instruction_text = StringProperty("Escreva a palavra:")

    def set_matrix_word(self, word: str):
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
