import threading
import time as t
from datetime import datetime

from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.scrollview import ScrollView
from kivy.clock import Clock
from kivy.properties import BooleanProperty, StringProperty, ListProperty

import re

import ollama

class ThreadWithReturn(threading.Thread):
   def __init__(self, *args, **kwargs):
       super().__init__(*args, **kwargs)
       self._result = None
   def run(self):
       if self._target:
           self._result = self._target(*self._args, **self._kwargs)
   def join(self, *args):
       super().join(*args)
       return self._result

class Message:
    def __init__(self, role: str, text: str):
        self.role = role  # "user" | "assistant" | "system"
        self.text = text
        self.timestamp = datetime.now().strftime("%H:%M")


class MessageBubble(BoxLayout):
    """A single chat bubble. Properties are read by the .kv file."""

    # Properties that will be read by the .kv file 
    # Maybe it'd be better to use just black and grey, idk
    msg_color = ListProperty([1, 1, 1, 1]) # Light
    text_color = ListProperty([0, 0, 0, 1]) # Dark
    msg_text = StringProperty("")
    msg_time = StringProperty("")
    is_user = BooleanProperty(False)
    is_system = BooleanProperty(False)

    def __init__(self, message: Message, **kwargs):
        super().__init__(**kwargs)
        self.message = message
        self.update_message(message)

    def update_message(self, message: Message):
        self.msg_text = message.text
        self.msg_time = message.timestamp
        self.is_user = (message.role == 'user')
        self.is_system = (message.role == 'system')



class ChatHistory(BoxLayout):
    """Vertical stack that holds all MessageBubble widgets."""
    pass


class ChatScreen(BoxLayout):
    """Root widget wired to <ChatScreen> rule in chat.kv."""

    orientation = 'vertical'
    background_color = ListProperty([0, 0, 0, 1]) # Dark
    contrast_color = ListProperty([1, 1, 1, 1]) # Light
    minerva_is_answering = BooleanProperty(False)
    user_is_typing = BooleanProperty(False)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.conversation = []   # conversation history sent to the API. 
        #Conversation is a custom property, not part of the BoxLayout object

    def update_message_bubbles(self):
        bubbles = self.ids.chat_history.children  # note: Kivy reverses order
    
        # Add missing bubbles
        while len(self.conversation) > len(bubbles):
            idx = len(bubbles)  # next missing index
            self.append_message(self.conversation[idx])
            bubbles = self.ids.chat_history.children  # refresh reference

        # Update existing bubbles by index (Kivy stores children reversed)
        for i, message in enumerate(self.conversation):
            reversed_i = len(self.conversation) - 1 - i
            bubble = bubbles[reversed_i]
            if isinstance(bubble, MessageBubble):
                bubble.update_message(message)

        self._scroll_to_bottom()

    # as it is, this function does both updating the bubbles and the conversation list. I need the bubbles to be reactive so that 
    # they update every time conversation does, making so send_message only needs to update the list
    def send_user_message(self):
        text_input = self.ids.text_input
        user_message = Message('user', text_input.text)
        self.conversation.append(user_message)
        text_input.text = ''  # Clear the input field

        # Update all message bubbles based on the new conversation list
        Clock.schedule_once(lambda dt: self.update_message_bubbles())
        self.fetch_reply()

    def fetch_reply(self):
        threading.Thread(
        target=self.fetch_reply_helper,
        args=("minerva", "http://Luans_Notebook.local:11434"),
        daemon=True
        ).start()

    def fetch_reply_helper(self, model: str, host: str):
        try:
            self.minerva_is_answering = True
            client = ollama.Client(host=host)

            messages = [{'role': m.role, 'content': m.text} for m in self.conversation]

            placeholder = Message('assistant', '…')
            self.conversation.append(placeholder)
            Clock.schedule_once(lambda dt: self.update_message_bubbles())

            full_response = ""
            for chunk in client.chat(model=model, messages=messages, stream=True):
                token = chunk["message"]["content"]
                print(token, end="", flush=True)
                full_response += token
                self.conversation[-1] = Message('assistant', full_response)
                Clock.schedule_once(lambda dt: self.update_message_bubbles())
            
            print()  # newline after streaming finishes
            
            self.minerva_is_answering = False

            return full_response
        
        except Exception as exc:
            error_msg = f"[Error] {exc}"
            self.conversation.append(Message('system', f'Erro! {error_msg}'))
            Clock.schedule_once(lambda dt: self.update_message_bubbles())

    def _scroll_to_bottom(self):
        sv: ScrollView = self.ids.scroll_view
        sv.scroll_y = 0

    def append_message(self, message):
        bubble = MessageBubble(message=message)
        self.ids.chat_history.add_widget(bubble)


class ChatApp(App):

    global DURATION
    DURATION = 300  # Change to 300 when using it for real

    def build(self):
        return ChatScreen()

    def get_matrix_word(self, screen: ChatScreen):
        initial_prompt = Message('system', """
        Por favor, faça perguntas - uma de cada vez, sempre esperando resposta antes de fazer a próxima - 
        sobre a vida cotidiana do(a) usuário(a). Pergunte coisas como sobre seu trabalho, família e vivência. 
        Não comece o processo de alfabetização ainda, e mantenha suas respostas sucintas, contendo apenas as perguntas, 
        porém mantendo a naturalidade e conversacionalidade""")
        final_prompt = Message('system', """Por favor, use as informações que você acabou de receber sobre o(a) estudante, 
        seu usuário, para escolher uma palavra que seja significativa para ele(a), seja de fácil pronúncia e tenha três ou mais sílabas. 
        Preferivelmente uma que ele(a) tenha usado várias vezes. 
        Responda com apenas essa palavra, sem quaisqueres tipos de marcação ou afins""")
        
        screen.conversation.append(initial_prompt)

        # Fetch initial prompt
        screen.fetch_reply()

        start = t.time()
        
        def check_time_and_send_final_prompt(_):
            time_over = (t.time() - start) > DURATION
            text_input_is_empty = screen.ids.text_input.text == ''

            if time_over and text_input_is_empty and not screen.minerva_is_answering:
                screen.conversation.append(final_prompt)
                screen.fetch_reply()
            else:
                print(f'Carregando. {100 * (t.time() - start) / DURATION}%')
                Clock.schedule_once(check_time_and_send_final_prompt, 1)

        Clock.schedule_once(check_time_and_send_final_prompt)

        return screen.conversation[-1]

    def on_start(self):
        screen = self.root

        matrix_word_message = self.get_matrix_word(screen)

        matrix_word_text = re.sub(r'[^a-zA-Z]', '', matrix_word_message.text)

        print(matrix_word_text)

if __name__ == "__main__":
    ChatApp().run()

# Lembrar de botar a Minerva pra rodar na command line antes de executar esse código