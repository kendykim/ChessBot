import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PyQt5 import sip
from PyQt5.QtCore import QThread
from PyQt5.QtGui import QPalette
from PyQt5.QtWidgets import QApplication, QBoxLayout

from bot.Manager import GUI
from bot.GameEndDetector import GameResult
from bot.theme import theme_color


class GuiLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_castling_moves_use_standard_chess_notation(self):
        self.assertEqual(GUI._format_move("e1g1"), "O-O")
        self.assertEqual(GUI._format_move("e1c1"), "O-O-O")
        self.assertEqual(GUI._format_move("e8g8"), "O-O")
        self.assertEqual(GUI._format_move("e8c8"), "O-O-O")

    def test_dark_theme_keeps_main_controls_readable_and_engine_badge_visible(self):
        with patch.object(GUI, "show"):
            window = GUI()
        window.show()
        window.apply_theme("dark")
        self.app.processEvents()

        self.assertEqual(
            window.combo_engine_type.palette().color(QPalette.Text).name(),
            "#edf1ea",
        )
        self.assertEqual(
            window.b_Settings.palette().color(QPalette.ButtonText).name(),
            "#f1f4ef",
        )
        self.assertEqual(
            window.b_pause.palette()
            .color(QPalette.Disabled, QPalette.ButtonText)
            .name(),
            "#737a71",
        )
        self.assertEqual(
            window.label_elo.palette().color(QPalette.Window).name(),
            "#30452a",
        )
        window.close()
        window.deleteLater()

    def test_main_window_style_selector_tracks_engine_and_running_state(self):
        with patch.object(GUI, "show"), patch(
            "bot.Manager.Config.save_engine_type", side_effect=lambda value: value
        ):
            window = GUI()
            window.combo_engine_type.setCurrentIndex(1)
            self.assertFalse(window.combo_maia_style.isHidden())
            self.assertTrue(window.combo_maia_style.isEnabled())

            window.started = True
            window._update_maia_style_enabled()
            self.assertFalse(window.combo_maia_style.isEnabled())

            window.started = False
            window.combo_engine_type.setCurrentIndex(0)
            self.assertFalse(window.combo_maia_style.isHidden())
            self.assertTrue(window.combo_maia_style.isEnabled())
        window.deleteLater()

    def test_main_window_can_select_lc0_as_active_engine(self):
        with patch.object(GUI, "show"), patch(
            "bot.Manager.Config.save_engine_type", return_value="lc0"
        ) as save:
            window = GUI()
            lc0_index = window.combo_engine_type.findData("lc0")

            window.combo_engine_type.setCurrentIndex(lc0_index)

        save.assert_called_with("lc0")
        self.assertEqual(window.config.engine_type, "lc0")
        self.assertIn("Lc0", window.label_elo.text())
        window.deleteLater()

    def test_main_window_can_select_kitty_as_active_engine(self):
        with patch.object(GUI, "show"), patch(
            "bot.Manager.Config.save_engine_type", return_value="kitty"
        ) as save:
            window = GUI()
            kitty_index = window.combo_engine_type.findData("kitty")
            self.assertNotEqual(kitty_index, -1)

            window.combo_engine_type.setCurrentIndex(kitty_index)

        save.assert_called_with("kitty")
        self.assertEqual(window.config.engine_type, "kitty")
        self.assertIn("Kitty", window.label_elo.text())
        window.deleteLater()

    def test_puzzle_mode_is_not_on_main_window_and_auto_mouse_stays_independent(self):
        with patch.object(GUI, "show"):
            window = GUI()

        self.assertFalse(hasattr(window, "box_puzzle_mode"))
        self.assertTrue(window.box_automove.isEnabled())
        window.box_automove.setChecked(True)
        self.assertTrue(window.box_automove.isChecked())
        window.box_automove.setChecked(False)
        self.assertFalse(window.box_automove.isChecked())
        window.deleteLater()

    def test_improvisational_style_displays_current_personality_while_running(self):
        with patch.object(GUI, "show"), patch(
            "bot.Manager.Config.save_maia_rodent_style",
            side_effect=lambda value: value,
        ):
            window = GUI()
            index = window.combo_maia_style.findData("improvisational")
            window.combo_maia_style.setCurrentIndex(index)
            window.started = True
            window._update_maia_style_enabled()

            window.set_active_playing_style("tal")

            self.assertFalse(window.combo_maia_style.isEnabled())
            self.assertIn("Tal", window.combo_maia_style.currentText())
        window.deleteLater()

    def test_main_window_style_selector_saves_selection(self):
        with patch.object(GUI, "show"):
            window = GUI()
        tal_index = window.combo_maia_style.findData("tal")
        self.assertGreaterEqual(tal_index, 0)
        with patch("bot.Manager.Config.save_maia_rodent_style", return_value="tal") as save:
            window.on_maia_style_changed(tal_index)
        save.assert_called_once_with("tal")
        self.assertEqual(window.config.maia_rodent_style, "tal")
        window.deleteLater()

    def test_pause_button_toggles_without_stopping_the_bot(self):
        with patch.object(GUI, "show"):
            window = GUI()
        window.started = True
        emitted = []
        window.pause_changed.connect(emitted.append)

        window.toggle_pause()

        self.assertTrue(window.paused)
        self.assertEqual(emitted, [True])
        self.assertEqual(window.b_pause.text(), "Tiếp tục")

        window.toggle_pause()

        self.assertFalse(window.paused)
        self.assertEqual(emitted, [True, False])
        self.assertEqual(window.b_pause.text(), "Tạm dừng")
        window.deleteLater()

    def test_restarting_bot_does_not_sleep_on_the_gui_thread(self):
        with patch.object(GUI, "show"):
            window = GUI()
        window.games_played = 2
        window.boardCoordinates = [(0, 0)]
        window.fieldHeight = 80
        window.fieldWidth = 80
        window.boardHeight = 640
        window.boardWidth = 640

        with patch("bot.Manager.time.sleep") as sleep, patch.object(
            QThread, "start"
        ):
            window.start_bot()

        sleep.assert_not_called()
        window.stopped.emit()
        window.deleteLater()

    def test_start_waits_for_running_detection_thread_without_replacing_it(self):
        with patch.object(GUI, "show"):
            window = GUI()
        window.boardCoordinates = [(0, 0)]
        window.fieldHeight = window.fieldWidth = 80
        window.boardHeight = window.boardWidth = 640
        detection_thread = MagicMock()
        detection_thread.isRunning.return_value = True
        window.thread = detection_thread

        with patch("bot.Manager.QThread") as thread_type:
            window.start_bot()

        thread_type.assert_not_called()
        self.assertIs(window.thread, detection_thread)
        self.assertFalse(window.started)
        detection_thread.finished.connect.assert_called()
        window.thread = None
        window.deleteLater()

    def test_close_ignores_a_worker_thread_already_deleted_by_qt(self):
        with patch.object(GUI, "show"):
            window = GUI()
        deleted_thread = QThread()
        window.thread = deleted_thread
        sip.delete(deleted_thread)
        event = MagicMock()

        window.closeEvent(event)

        event.accept.assert_called_once_with()
        window.__dict__.pop("thread", None)
        window.deleteLater()

    @patch("bot.Manager.sip.isdeleted", return_value=False)
    def test_close_does_not_wait_on_a_running_worker(self, _isdeleted):
        with patch.object(GUI, "show"):
            window = GUI()
        thread = MagicMock()
        thread.isRunning.return_value = True
        window.thread = thread
        event = MagicMock()

        window.closeEvent(event)

        thread.wait.assert_not_called()
        event.ignore.assert_called_once_with()
        self.assertTrue(window._close_pending)
        window.thread = None
        window.deleteLater()

    @patch("bot.Manager.sip.isdeleted", return_value=False)
    def test_close_force_stops_all_manager_engines_before_waiting_for_thread(
        self, _isdeleted
    ):
        with patch.object(GUI, "show"):
            window = GUI()
        manager = MagicMock()
        window.manager = manager
        thread = MagicMock()
        thread.isRunning.return_value = True
        window.thread = thread
        event = MagicMock()

        window.closeEvent(event)

        manager.shutdown_engines.assert_called_once_with(force=True)
        event.ignore.assert_called_once_with()
        window.thread = None
        window.deleteLater()

    def test_opponent_profile_uses_separate_coloured_metrics(self):
        with patch.object(GUI, "show"):
            window = GUI()
        report = SimpleNamespace(
            sample_count=12,
            elo_low=2750,
            elo_high=3200,
            estimated_elo=3050,
            confidence="medium",
            engine_likelihood="high",
            average_cp_loss=1.8,
            engine_sample_count=12,
            has_enough_samples=True,
        )

        window.set_opponent_analysis_report(report)

        self.assertEqual(window.opponent_elo_value.text(), "2750–3200")
        self.assertEqual(window.opponent_elo_value.property("level"), "red")
        self.assertEqual(window.opponent_engine_value.property("level"), "red")
        self.assertEqual(window.opponent_status_value.property("level"), "red")
        self.assertEqual(
            window.opponent_status_value.parentWidget(),
            window.opponent_engine_metric,
        )
        self.assertFalse(hasattr(window, "opponent_status_caption"))
        engine_layout = window.opponent_engine_metric.layout()
        self.assertLess(
            engine_layout.indexOf(window.opponent_engine_value),
            engine_layout.indexOf(window.opponent_status_value),
        )
        self.assertEqual(window.analysis_metrics_layout.count(), 2)
        window.deleteLater()

    def test_opponent_elo_is_visible_from_first_analyzed_move(self):
        with patch.object(GUI, "show"):
            window = GUI()
        report = SimpleNamespace(
            sample_count=1,
            elo_low=2450,
            elo_high=3200,
            estimated_elo=3000,
            confidence="low",
            engine_likelihood="high",
            average_cp_loss=0.0,
            engine_sample_count=0,
            has_enough_samples=False,
        )

        window.set_opponent_analysis_report(report)

        self.assertEqual(window.opponent_elo_value.text(), "2450–3200")
        self.assertEqual(window.opponent_elo_value.property("level"), "red")
        self.assertEqual(window.opponent_engine_value.property("level"), "slate")
        self.assertEqual(window.opponent_status_value.property("level"), "blue")
        window.deleteLater()

    def test_opponent_status_panel_hides_and_layout_refills_when_disabled(self):
        with patch.object(GUI, "show"):
            window = GUI()
        window.show()
        window.resize(1600, 900)
        window.config.opponent_analysis_enabled = False
        window._update_responsive_layout(force=True)
        self.app.processEvents()

        self.assertTrue(window.opponent_analysis_panel.isHidden())
        self.assertEqual(window.activity_row.parentWidget(), window.board_panel)
        self.assertGreater(window.status_panel.height(), 450)
        self.assertEqual(window.label_image.width(), window.label_image.height())

        window.config.opponent_analysis_enabled = True
        window._update_responsive_layout(force=True)
        self.app.processEvents()
        self.assertFalse(window.opponent_analysis_panel.isHidden())
        self.assertEqual(window.activity_row.parentWidget(), window.board_panel)
        window.close()
        window.deleteLater()

    def test_opponent_analysis_status_keeps_changing_after_each_stage(self):
        with patch.object(GUI, "show"):
            window = GUI()
        states = []
        for samples, engine_samples, likelihood in (
            (1, 0, "low"),
            (2, 1, "low"),
            (5, 4, "low"),
            (9, 8, "low"),
            (13, 12, "low"),
            (14, 13, "medium"),
            (15, 14, "high"),
        ):
            report = SimpleNamespace(
                sample_count=samples,
                engine_sample_count=engine_samples,
                elo_low=1600,
                elo_high=2200,
                estimated_elo=1900,
                confidence="low",
                engine_likelihood=likelihood,
                average_cp_loss=20.0,
                has_enough_samples=engine_samples >= 12,
            )
            window.set_opponent_analysis_report(report)
            states.append(window.opponent_status_value.text())

        self.assertEqual(len(set(states)), len(states))
        self.assertNotIn("Đã đủ mẫu", states)
        window.deleteLater()

    def test_main_layout_has_no_scroll_area_and_keeps_side_panel_visible(self):
        with patch.object(GUI, "show"):
            window = GUI()

        window.resize(980, 680)
        window._update_responsive_layout(force=True)

        self.assertFalse(hasattr(window, "content_scroll"))
        self.assertEqual(window.centralWidget(), window.centralwidget)
        board_position = window.main_layout.getItemPosition(
            window.main_layout.indexOf(window.board_panel)
        )
        control_position = window.main_layout.getItemPosition(
            window.main_layout.indexOf(window.control_panel)
        )
        self.assertEqual(board_position[:2], (0, 0))
        self.assertEqual(control_position[:2], (0, 1))
        self.assertGreaterEqual(window.control_panel.width(), 400)
        window.deleteLater()

    def test_layout_adapts_between_compact_standard_and_wide_sizes(self):
        with patch.object(GUI, "show"):
            window = GUI()
        window.show()

        window.resize(900, 680)
        self.app.processEvents()
        window._update_responsive_layout(force=True)
        self.app.processEvents()
        compact_checkbox = window.control_layout.getItemPosition(
            window.control_layout.indexOf(window.box_automove)
        )
        self.assertEqual(window._compact_layout, ("compact", True))
        self.assertEqual(compact_checkbox[:2], (1, 1))
        self.assertEqual(compact_checkbox[3], 1)
        self.assertFalse(window.control_subtitle.isVisible())
        self.assertEqual(window.label_image.width(), window.label_image.height())
        self.assertEqual(window.activity_row.parentWidget(), window.board_panel)
        self.assertGreaterEqual(
            window.activity_row.geometry().top(),
            window.board_workspace.geometry().bottom(),
        )

        window.resize(1200, 800)
        self.app.processEvents()
        standard_checkbox = window.control_layout.getItemPosition(
            window.control_layout.indexOf(window.box_automove)
        )
        self.assertEqual(window._compact_layout, ("standard", False))
        self.assertEqual(standard_checkbox[:2], (1, 1))
        self.assertTrue(window.control_subtitle.isVisible())
        self.assertLessEqual(window.status_panel.height(), 158)

        window.resize(1600, 900)
        self.app.processEvents()
        self.assertEqual(window._compact_layout, ("wide", False))
        self.assertGreaterEqual(window.control_panel.width(), 480)
        self.assertEqual(window.activity_row.parentWidget(), window.board_panel)
        self.assertEqual(
            window.activity_layout.direction(),
            QBoxLayout.LeftToRight,
        )
        self.assertEqual(
            window.analysis_metrics_layout.direction(),
            QBoxLayout.LeftToRight,
        )
        self.assertEqual(window.activity_row.height(), 116)
        self.assertEqual(window.status_panel.parentWidget(), window.control_panel)
        self.assertGreater(window.opponent_analysis_panel.height(), 220)
        self.assertGreaterEqual(window.opponent_engine_metric.height(), 130)
        self.assertGreaterEqual(window.opponent_move_card.width(), 140)
        self.assertGreaterEqual(window.bot_move_card.width(), 140)
        self.assertEqual(window.label_image.width(), window.label_image.height())
        self.assertLessEqual(
            abs(
                window.label_image.geometry().center().x()
                - window.board_workspace.rect().center().x()
            ),
            1,
        )
        self.assertLessEqual(
            abs(
                window.label_image.geometry().center().y()
                - window.board_workspace.rect().center().y()
            ),
            1,
        )
        window.close()
        window.deleteLater()

    def test_portrait_layout_uses_empty_height_for_live_panels(self):
        with patch.object(GUI, "show"):
            window = GUI()
        window.show()
        window.resize(830, 1000)
        self.app.processEvents()
        self.app.processEvents()

        self.assertEqual(window._compact_layout, ("portrait", False))
        self.assertEqual(
            window.activity_layout.direction(),
            QBoxLayout.LeftToRight,
        )
        self.assertEqual(
            window.analysis_metrics_layout.direction(),
            QBoxLayout.LeftToRight,
        )
        self.assertEqual(window.activity_row.parentWidget(), window.board_panel)
        self.assertEqual(window.activity_row.height(), 116)
        self.assertEqual(window.status_panel.parentWidget(), window.control_panel)
        self.assertGreater(window.opponent_analysis_panel.height(), 260)
        self.assertGreater(window.opponent_engine_metric.width(), window.opponent_elo_metric.width())
        self.assertEqual(window.label_image.width(), window.label_image.height())
        self.assertLessEqual(
            abs(
                window.label_image.geometry().center().x()
                - window.board_workspace.rect().center().x()
            ),
            1,
        )
        self.assertLessEqual(
            abs(
                window.label_image.geometry().center().y()
                - window.board_workspace.rect().center().y()
            ),
            1,
        )

        window.resize(1200, 800)
        self.app.processEvents()
        self.app.processEvents()
        self.assertEqual(window._compact_layout, ("standard", False))
        self.assertEqual(
            window.activity_layout.direction(),
            QBoxLayout.LeftToRight,
        )
        self.assertEqual(window.activity_row.parentWidget(), window.board_panel)
        window.close()
        window.deleteLater()

    def test_short_standard_window_keeps_opponent_status_fully_visible(self):
        with patch.object(GUI, "show"):
            window = GUI()
        window.show()

        window.resize(1165, 735)
        self.app.processEvents()
        window._update_responsive_layout(force=True)
        self.app.processEvents()

        self.assertEqual(window._compact_layout, ("standard", True))
        self.assertGreaterEqual(window.opponent_analysis_panel.height(), 170)
        self.assertGreaterEqual(window.opponent_engine_metric.height(), 120)
        self.assertLessEqual(
            window.opponent_analysis_panel.geometry().bottom(),
            window.progressBar.geometry().top(),
        )
        self.assertLessEqual(
            window.progressBar.geometry().bottom(),
            window.control_panel.contentsRect().bottom(),
        )
        window.close()
        window.deleteLater()

    def test_game_result_shows_centered_summary_overlay(self):
        with patch.object(GUI, "show"):
            window = GUI()
        result = GameResult(
            outcome="loss",
            reason="external_result",
            winner_is_white=False,
            source="overlay",
        )

        window.show_game_result(result)

        self.assertFalse(window.game_result_overlay.isHidden())
        self.assertEqual(window.result_title.text(), "Đối thủ thắng")
        self.assertIn("đầu hàng", window.result_reason.text())
        window.deleteLater()

    def test_starting_new_game_closes_previous_result_overlay(self):
        with patch.object(GUI, "show"):
            window = GUI()
        window.game_result_overlay.show()
        window.board_detected = True
        window.boardCoordinates = [(0, 0)]
        window.fieldHeight = window.fieldWidth = 80
        window.boardHeight = window.boardWidth = 640

        with patch("bot.Manager.QThread.start"):
            window.start_bot()

        self.assertTrue(window.game_result_overlay.isHidden())
        window.stopped.emit()
        window.deleteLater()

    def test_stockfish_rescue_status_is_red(self):
        with patch.object(GUI, "show"):
            window = GUI()

        window.set_elo_text("Stockfish cứu nguy")

        self.assertIn(
            theme_color(window._effective_theme, "danger_text"),
            window.label_elo.styleSheet(),
        )
        window.deleteLater()

    def test_timeout_result_shows_the_specific_reason(self):
        with patch.object(GUI, "show"):
            window = GUI()
        result = GameResult(
            outcome="loss",
            reason="timeout",
            winner_is_white=False,
            source="overlay",
        )

        window.show_game_result(result)

        self.assertEqual(window.result_title.text(), "Đối thủ thắng")
        self.assertIn("hết thời gian", window.result_reason.text())
        window.deleteLater()

    def test_final_analysis_replaces_monitoring_with_a_verdict(self):
        with patch.object(GUI, "show"):
            window = GUI()
        report = SimpleNamespace(
            sample_count=12,
            estimated_elo=3000,
            elo_low=2700,
            elo_high=3200,
            confidence="low",
            engine_likelihood="high",
            average_cp_loss=0,
            top_move_rate=1,
            informative=True,
            engine_sample_count=2,
            finalized=True,
        )
        result = GameResult("draw", "draw", None, "overlay", report)

        window.show_game_result(result)

        self.assertEqual(window.opponent_engine_value.text(), "Khả năng cao")
        self.assertEqual(window.opponent_status_value.text(), "Đã hoàn tất")
        window.deleteLater()


if __name__ == "__main__":
    unittest.main()
