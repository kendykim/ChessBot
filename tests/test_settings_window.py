import unittest
from unittest.mock import patch

from PyQt5.QtGui import QPalette
from PyQt5.QtWidgets import QApplication

from bot.SettingsWindow import ClampedEloSpinBox, SettingsWindow
from bot.config import MAX_ENGINE_ELO, MIN_ENGINE_ELO


class ClampedEloSpinBoxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.spin_box = ClampedEloSpinBox()
        self.spin_box.setRange(MIN_ENGINE_ELO, MAX_ENGINE_ELO)
        self.spin_box.setSuffix(" Elo")

    def test_input_above_maximum_becomes_maximum(self):
        self.spin_box.lineEdit().setText("9999 Elo")
        self.spin_box.interpretText()
        self.assertEqual(self.spin_box.value(), MAX_ENGINE_ELO)

    def test_input_below_minimum_becomes_minimum(self):
        self.spin_box.lineEdit().setText("1 Elo")
        self.spin_box.interpretText()
        self.assertEqual(self.spin_box.value(), MIN_ENGINE_ELO)

    def test_maia_page_contains_reasoning_and_risk_controls(self):
        window = SettingsWindow()
        window.combo_engine_type.setCurrentIndex(1)
        maia_page = window.engine_stack.currentWidget()

        self.assertEqual(window.combo_maia_reasoning.count(), 2)
        self.assertTrue(maia_page.isAncestorOf(window.combo_maia_reasoning))
        self.assertTrue(maia_page.isAncestorOf(window.combo_maia_risk))
        self.assertTrue(maia_page.isAncestorOf(window.check_maia_avoid_bad_trades))
        self.assertTrue(maia_page.isAncestorOf(window.check_maia_tactical_bait))
        self.assertTrue(maia_page.isAncestorOf(window.check_maia_adaptive_stockfish))
        self.assertTrue(maia_page.isAncestorOf(window.check_maia_endgame_stockfish))
        self.assertTrue(maia_page.isAncestorOf(window.combo_maia_rescue_engine))
        self.assertGreater(window.combo_maia_rodent_style.count(), 10)
        self.assertNotEqual(window.combo_maia_rodent_style.findData("tal"), -1)
        self.assertNotEqual(
            window.combo_maia_rodent_style.findData("improvisational"), -1
        )
        self.assertFalse(maia_page.isAncestorOf(window.combo_maia_rodent_style))
        self.assertTrue(window.isAncestorOf(window.combo_maia_rodent_style))
        window.close()

    def test_lc0_has_its_own_executable_weights_and_elo_page(self):
        window = SettingsWindow()
        lc0_index = window.combo_engine_type.findData("lc0")
        window.combo_engine_type.setCurrentIndex(lc0_index)
        lc0_page = window.engine_stack.currentWidget()

        self.assertTrue(lc0_page.isAncestorOf(window.lineEdit_lc0_path))
        self.assertTrue(lc0_page.isAncestorOf(window.lineEdit_lc0_weights))
        self.assertTrue(lc0_page.isAncestorOf(window.spin_lc0_elo))
        window.close()

    def test_kitty_has_its_own_model_depth_and_learning_page(self):
        window = SettingsWindow()
        kitty_index = window.combo_engine_type.findData("kitty")
        self.assertNotEqual(kitty_index, -1)

        window.combo_engine_type.setCurrentIndex(kitty_index)
        kitty_page = window.engine_stack.currentWidget()

        self.assertTrue(kitty_page.isAncestorOf(window.lineEdit_kitty_model))
        self.assertTrue(kitty_page.isAncestorOf(window.spin_kitty_depth))
        self.assertTrue(kitty_page.isAncestorOf(window.check_kitty_learning))
        window.close()

    @patch("bot.SettingsWindow.Config.save")
    def test_saves_advanced_reasoning_and_strict_risk_from_maia_page(self, save):
        window = SettingsWindow()
        window.combo_maia_reasoning.setCurrentIndex(1)
        window.combo_maia_risk.setCurrentIndex(2)
        window.check_maia_avoid_bad_trades.setChecked(True)
        window.check_maia_tactical_bait.setChecked(True)
        window.check_maia_adaptive_stockfish.setChecked(True)
        window.check_maia_endgame_stockfish.setChecked(True)
        window.combo_maia_rescue_engine.setCurrentIndex(
            window.combo_maia_rescue_engine.findData("lc0")
        )
        window.combo_maia_rodent_style.setCurrentIndex(
            window.combo_maia_rodent_style.findData("tal")
        )

        window.save_settings()

        self.assertEqual(save.call_args.kwargs["maia_reasoning_mode"], "advanced")
        self.assertEqual(save.call_args.kwargs["maia_risk_reduction"], "strict")
        self.assertTrue(save.call_args.kwargs["maia_avoid_bad_trades"])
        self.assertTrue(save.call_args.kwargs["maia_tactical_bait"])
        self.assertTrue(save.call_args.kwargs["maia_adaptive_stockfish"])
        self.assertTrue(save.call_args.kwargs["maia_endgame_stockfish"])
        self.assertEqual(save.call_args.kwargs["maia_rescue_engine"], "lc0")
        self.assertEqual(save.call_args.kwargs["maia_rodent_style"], "tal")

    @patch("bot.SettingsWindow.Config.save")
    def test_saves_opponent_analysis_toggle(self, save):
        window = SettingsWindow()
        window.check_opponent_analysis.setChecked(True)

        window.save_settings()

        self.assertTrue(save.call_args.kwargs["opponent_analysis_enabled"])

    @patch("bot.SettingsWindow.Config.save")
    def test_theme_selector_offers_system_light_dark_and_saves_selection(self, save):
        window = SettingsWindow()

        self.assertEqual(
            [window.combo_theme.itemData(index) for index in range(window.combo_theme.count())],
            ["system", "light", "dark"],
        )
        window.show()
        window.combo_theme.setCurrentIndex(window.combo_theme.findData("light"))
        window.combo_theme.setCurrentIndex(window.combo_theme.findData("dark"))
        self.app.processEvents()
        self.assertEqual(
            window.combo_engine_type.palette().color(QPalette.Text).name(),
            "#edf1ea",
        )
        window.save_settings()

        self.assertEqual(save.call_args.kwargs["theme"], "dark")

    def test_dark_theme_recolors_settings_controls_and_checkbox_text(self):
        window = SettingsWindow()
        window.show()
        window.theme_controller.set_mode("dark")
        self.app.processEvents()

        self.assertEqual(
            window.combo_engine_type.palette().color(QPalette.Text).name(),
            "#edf1ea",
        )
        self.assertEqual(
            window.check_maia_avoid_bad_trades.palette()
            .color(QPalette.WindowText)
            .name(),
            "#e7ebe4",
        )
        self.assertEqual(
            window.lineEdit_maia_lc0.palette().color(QPalette.Base).name(),
            "#191d19",
        )
        window.close()

    def test_dynamic_settings_pages_collapse_to_current_page_height(self):
        window = SettingsWindow()
        window.show()
        self.app.processEvents()

        game_section_positions = {}
        for engine in ("maia", "stockfish", "lc0", "kitty"):
            window.combo_engine_type.setCurrentIndex(
                window.combo_engine_type.findData(engine)
            )
            self.app.processEvents()
            current_page = window.engine_stack.currentWidget()
            self.assertEqual(
                window.engine_stack.height(),
                max(
                    current_page.sizeHint().height(),
                    current_page.minimumSizeHint().height(),
                ),
                engine,
            )
            game_section_positions[engine] = window.game_section.y()

        self.assertLess(
            game_section_positions["stockfish"],
            game_section_positions["maia"],
        )

        content_heights = {}
        for delay_index in range(window.combo_delay_mode.count()):
            window.combo_delay_mode.setCurrentIndex(delay_index)
            self.app.processEvents()
            current_page = window.delay_stack.currentWidget()
            self.assertEqual(
                window.delay_stack.height(),
                max(
                    current_page.sizeHint().height(),
                    current_page.minimumSizeHint().height(),
                ),
                str(delay_index),
            )
            content_heights[delay_index] = window.settings_content.sizeHint().height()

        self.assertLess(content_heights[0], content_heights[3])

        window.close()

    def test_dynamic_page_refits_when_current_page_style_changes(self):
        window = SettingsWindow()
        window.show()
        window.combo_engine_type.setCurrentIndex(
            window.combo_engine_type.findData("maia")
        )
        self.app.processEvents()

        current_page = window.engine_stack.currentWidget()
        original_page_height = current_page.sizeHint().height()
        original_stack_height = window.engine_stack.height()
        current_page.setStyleSheet("* { font-size: 24px; }")
        self.app.processEvents()
        self.app.processEvents()

        self.assertGreater(current_page.sizeHint().height(), original_page_height)
        self.assertGreater(window.engine_stack.height(), original_stack_height)
        self.assertEqual(
            window.engine_stack.height(),
            max(
                current_page.sizeHint().height(),
                current_page.minimumSizeHint().height(),
            ),
        )
        window.close()

    @patch("bot.SettingsWindow.Config.save")
    def test_human_v4_can_be_selected_and_saved(self, save):
        window = SettingsWindow()
        index = window.combo_delay_mode.findText("Human V4")
        self.assertGreaterEqual(index, 0)
        window.combo_delay_mode.setCurrentIndex(index)
        self.assertEqual(window.delay_stack.currentIndex(), 3)
        self.assertTrue(window.spin_v3_elo_swing.isHidden())
        window.save_settings()
        self.assertEqual(save.call_args.args[6], "human_v4")

    @patch("bot.SettingsWindow.Config.save")
    def test_puzzle_solver_is_in_settings_and_is_saved(self, save):
        window = SettingsWindow()
        window.check_puzzle_solver.setChecked(True)
        window.check_puzzle_solver_always.setChecked(True)
        window.check_puzzle_battle.setChecked(True)

        window.save_settings()

        self.assertTrue(save.call_args.kwargs["puzzle_solver_enabled"])
        self.assertTrue(save.call_args.kwargs["puzzle_solver_always"])
        self.assertTrue(save.call_args.kwargs["puzzle_battle_enabled"])

    @patch("bot.SettingsWindow.Config.save")
    def test_saves_kitty_engine_settings(self, save):
        window = SettingsWindow()
        window.combo_engine_type.setCurrentIndex(
            window.combo_engine_type.findData("kitty")
        )
        window.lineEdit_kitty_model.setText("models/kitty-live.json")
        window.spin_kitty_depth.setValue(5)
        window.check_kitty_learning.setChecked(False)

        window.save_settings()

        self.assertEqual(save.call_args.kwargs["engine_type"], "kitty")
        self.assertEqual(
            save.call_args.kwargs["kitty_model_path"], "models/kitty-live.json"
        )
        self.assertEqual(save.call_args.kwargs["kitty_depth"], 5)
        self.assertFalse(save.call_args.kwargs["kitty_learning"])


if __name__ == "__main__":
    unittest.main()
