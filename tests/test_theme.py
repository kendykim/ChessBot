import unittest
from unittest.mock import patch

from PyQt5.QtWidgets import QApplication

from bot.theme import (
    CHECKMARK_PATH,
    THEME_ASSET_DIRECTORY,
    ThemeController,
    main_window_stylesheet,
    normalize_theme_mode,
    resolve_theme,
    settings_window_stylesheet,
)


class ThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_theme_mode_normalization(self):
        self.assertEqual(normalize_theme_mode("LIGHT"), "light")
        self.assertEqual(normalize_theme_mode("dark"), "dark")
        self.assertEqual(normalize_theme_mode("unexpected"), "system")

    def test_system_mode_uses_current_operating_system_theme(self):
        with patch("bot.theme.system_theme", return_value="dark"):
            self.assertEqual(resolve_theme("system"), "dark")
        self.assertEqual(resolve_theme("light"), "light")

    def test_both_windows_have_complete_dark_styles(self):
        main_style = main_window_stylesheet("dark")
        settings_style = settings_window_stylesheet("dark")

        self.assertIn("background: #171a17", main_style)
        self.assertIn("QComboBox QAbstractItemView", main_style)
        self.assertIn("background: #171a17", settings_style)
        self.assertIn("QScrollBar::handle:vertical", settings_style)
        self.assertIn("QCheckBox::indicator:checked", settings_style)
        self.assertIn("image: url(", settings_style)
        self.assertIn("color: #edf1ea", settings_style)
        self.assertNotIn("#191d19_text", settings_style)
        self.assertIn("chevron-down-dark.svg", settings_style)
        self.assertNotIn("$", main_style)
        self.assertNotIn("$", settings_style)

        self.assertTrue(CHECKMARK_PATH.is_file())
        self.assertTrue((THEME_ASSET_DIRECTORY / "chevron-down-dark.svg").is_file())
        self.assertTrue((THEME_ASSET_DIRECTORY / "chevron-up-dark.svg").is_file())
        self.assertTrue((THEME_ASSET_DIRECTORY / "chevron-down-light.svg").is_file())
        self.assertTrue((THEME_ASSET_DIRECTORY / "chevron-up-light.svg").is_file())

        light_style = main_window_stylesheet("light")
        self.assertIn("background: #efeee8", light_style)
        self.assertIn("background: #e7e6e0", light_style)

    def test_scrollbars_are_fully_themed_in_both_windows(self):
        required_rules = (
            "QScrollBar:vertical",
            "QScrollBar:horizontal",
            "QScrollBar::handle:vertical",
            "QScrollBar::handle:horizontal",
            "QScrollBar::handle:hover",
            "QScrollBar::handle:pressed",
            "QScrollBar::add-page",
            "QScrollBar::sub-page",
            "QAbstractScrollArea::corner",
        )

        for theme in ("light", "dark"):
            for stylesheet in (
                main_window_stylesheet(theme),
                settings_window_stylesheet(theme),
            ):
                for rule in required_rules:
                    self.assertIn(rule, stylesheet)
                self.assertNotIn("$", stylesheet)

    def test_controller_reapplies_system_theme_only_when_it_changes(self):
        applied = []
        controller = ThemeController(applied.append, interval_ms=60_000)
        with patch("bot.theme.system_theme", side_effect=("light", "light", "dark")):
            controller.set_mode("system")
            controller.refresh()
            controller.refresh()

        self.assertEqual(applied, ["light", "dark"])
        controller.stop()


if __name__ == "__main__":
    unittest.main()
