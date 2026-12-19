from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPalette
from PyQt5.QtWidgets import QLabel, QStyle, QStyleOption, QStylePainter


class MarqueeLabel(QLabel):
    """A label that scrolls overflowing text from right to left."""

    def __init__(self, parent=None, interval_ms=35):
        super().__init__(parent)
        self._offset = -36
        self._gap = 48
        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._advance)
        self.setAlignment(Qt.AlignCenter)

    def setText(self, text):
        super().setText(text)
        self._offset = -36
        self._refresh_animation()
        self.update()

    def is_scrolling(self):
        return self.fontMetrics().horizontalAdvance(self.text()) > self.contentsRect().width()

    def _refresh_animation(self):
        if self.isVisible() and self.is_scrolling() and self.text():
            self._timer.start()
        else:
            self._timer.stop()
            self._offset = -36

    def _advance(self):
        text_width = self.fontMetrics().horizontalAdvance(self.text())
        if text_width <= self.contentsRect().width():
            self._refresh_animation()
            return
        self._offset += 1
        if self._offset > text_width + self._gap:
            self._offset = -36
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh_animation()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_animation()

    def paintEvent(self, event):
        if not self.is_scrolling() or not self.text():
            super().paintEvent(event)
            return

        option = QStyleOption()
        option.initFrom(self)
        painter = QStylePainter(self)
        painter.drawPrimitive(QStyle.PE_Widget, option)
        painter.setRenderHint(QStylePainter.TextAntialiasing, True)
        painter.setPen(self.palette().color(QPalette.WindowText))
        painter.setClipRect(self.contentsRect())

        rect = self.contentsRect()
        text_width = self.fontMetrics().horizontalAdvance(self.text())
        active_offset = max(0, self._offset)
        x = rect.left() - active_offset
        baseline = rect.center().y() + (
            self.fontMetrics().ascent() - self.fontMetrics().descent()
        ) // 2
        painter.drawText(x, baseline, self.text())
        painter.drawText(x + text_width + self._gap, baseline, self.text())
