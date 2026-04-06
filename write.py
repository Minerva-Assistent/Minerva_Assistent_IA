from kivy.app import App
from kivy.uix.widget import Widget
from kivy.graphics import Color, Line
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button


class PaintWidget(Widget):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.line_width = 2
        self.pen_color = (1, 1, 1)  # Caneta brance
        self.bg_color = (0, 0, 0)   # background preto
        self.eraser_mode = False

        # Set background color
        with self.canvas.before:
            Color(*self.bg_color)
            from kivy.graphics import Rectangle
            self.bg_rect = Rectangle(pos=self.pos, size=self.size)

        self.bind(pos=self.update_bg, size=self.update_bg)

    def update_bg(self, *args):
        """Update background rectangle when widget resizes."""
        self.bg_rect.pos = self.pos
        self.bg_rect.size = self.size

    def on_touch_down(self, touch):
        with self.canvas:
            if not self.collide_point(*touch.pos):
                return False
            # Choose color based on mode
            if self.eraser_mode:
                Color(*self.bg_color)
                width = 20  # Eraser size
            else:
                Color(*self.pen_color)
                width = self.line_width

            touch.ud['line'] = Line(points=(touch.x, touch.y), width=width)
        return True

    def on_touch_move(self, touch):
        if 'line' in touch.ud:
            touch.ud['line'].points += [touch.x, touch.y]


class PaintApp(App):
    def build(self):
        root = BoxLayout(orientation='vertical')
        self.painter = PaintWidget()

        # Toolbar
        toolbar = BoxLayout(size_hint_y=None, height=50)
        btn_pen = Button(text="Pen")
        btn_eraser = Button(text="Eraser")
        btn_clear = Button(text="Clear")

        btn_pen.bind(on_release=self.use_pen)
        btn_eraser.bind(on_release=self.use_eraser)
        btn_clear.bind(on_release=self.clear_canvas)

        toolbar.add_widget(btn_pen)
        toolbar.add_widget(btn_eraser)
        toolbar.add_widget(btn_clear)

        root.add_widget(toolbar)
        root.add_widget(self.painter)
        return root

    def use_pen(self, *args):
        self.painter.eraser_mode = False

    def use_eraser(self, *args):
        self.painter.eraser_mode = True

    def clear_canvas(self, *args):
        self.painter.canvas.clear()
        # Redraw background after clearing
        with self.painter.canvas.before:
            Color(*self.painter.bg_color)
            from kivy.graphics import Rectangle
            self.painter.bg_rect = Rectangle(pos=self.painter.pos, size=self.painter.size)
        self.painter.bind(pos=self.painter.update_bg, size=self.painter.update_bg)


if __name__ == '__main__':
    PaintApp().run()
