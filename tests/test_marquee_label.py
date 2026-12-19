import unittest

from PyQt5.QtWidgets import QApplication

from bot.MarqueeLabel import MarqueeLabel


class MarqueeLabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_only_scrolls_when_text_overflows(self):
        label = MarqueeLabel()
        label.resize(260, 40)
        label.setText("Elo: 1900")
        self.assertFalse(label.is_scrolling())

        label.resize(90, 40)
        label.setText("Elo engine: 2600 (Focused deep calculation)")
        self.assertTrue(label.is_scrolling())

    def test_scroll_offset_advances_from_right_to_left(self):
        label = MarqueeLabel()
        label.resize(80, 40)
        label.setText("A deliberately long Elo status")
        initial_offset = label._offset

        label._advance()

        self.assertGreater(label._offset, initial_offset)


if __name__ == "__main__":
    unittest.main()
