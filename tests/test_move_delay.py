import unittest
from types import SimpleNamespace
from unittest.mock import patch

import chess

from bot.Manager import Manager


class MoveDelayTests(unittest.TestCase):
    def make_manager(self, **settings):
        manager = Manager.__new__(Manager)
        manager.config = SimpleNamespace(
            move_delay=settings.get("move_delay", 0.8),
            random_delay=settings.get("random_delay", False),
            random_delay_min=settings.get("random_delay_min", 0.4),
            random_delay_max=settings.get("random_delay_max", 1.2),
            delay_mode=settings.get("delay_mode", "fixed"),
            smart_normal_min=settings.get("smart_normal_min", 0.8),
            smart_normal_max=settings.get("smart_normal_max", 2.0),
            smart_urgent_min=settings.get("smart_urgent_min", 0.1),
            smart_urgent_max=settings.get("smart_urgent_max", 0.5),
            smart_forced_max_moves=settings.get("smart_forced_max_moves", 3),
            smart_speed_in_check=settings.get("smart_speed_in_check", True),
            smart_speed_forced=settings.get("smart_speed_forced", True),
            smart_speed_capture=settings.get("smart_speed_capture", True),
            smart_speed_gives_check=settings.get("smart_speed_gives_check", True),
        )
        manager.game_stopped = False
        manager.logger = SimpleNamespace(info=lambda message: None)
        return manager

    def test_fixed_delay_is_returned(self):
        manager = self.make_manager(move_delay=1.7)
        self.assertEqual(manager.get_move_delay(), 1.7)

    @patch("bot.Manager.random.uniform", return_value=0.73)
    def test_random_delay_uses_configured_range(self, uniform):
        manager = self.make_manager(
            delay_mode="random",
            random_delay=True,
            random_delay_min=0.4,
            random_delay_max=1.2,
        )
        self.assertEqual(manager.get_move_delay(), 0.73)
        uniform.assert_called_once_with(0.4, 1.2)

    @patch("bot.Manager.random.uniform", return_value=0.22)
    def test_smart_v2_uses_urgent_range_when_king_is_in_check(self, uniform):
        manager = self.make_manager(delay_mode="smart")
        board = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
        move = next(iter(board.legal_moves)).uci()

        self.assertEqual(manager.get_move_delay(board, move), 0.22)
        uniform.assert_called_once_with(0.1, 0.5)

    @patch("bot.Manager.random.uniform", return_value=1.4)
    def test_smart_v2_uses_normal_range_for_non_urgent_move(self, uniform):
        manager = self.make_manager(delay_mode="smart")
        board = chess.Board()

        self.assertEqual(manager.get_move_delay(board, "e2e4"), 1.4)
        uniform.assert_called_once_with(0.8, 2.0)

    @patch("bot.Manager.random.uniform", return_value=0.3)
    def test_smart_v2_capture_can_be_configured_as_urgent(self, uniform):
        manager = self.make_manager(delay_mode="smart")
        board = chess.Board("4k3/8/8/8/8/8/4r3/3Q2K1 w - - 0 1")

        self.assertEqual(manager.get_move_delay(board, "d1e2"), 0.3)
        uniform.assert_called_once_with(0.1, 0.5)

    def test_stopped_bot_does_not_wait_or_move(self):
        manager = self.make_manager(move_delay=30.0)
        manager.game_stopped = True
        self.assertFalse(manager.wait_before_auto_move())

    def test_v4_counts_engine_work_toward_thinking_time(self):
        manager = self.make_manager(delay_mode="human_v4")
        manager.paused = False
        with patch.object(manager, "get_move_delay", return_value=3.0), patch(
            "bot.Manager.time.monotonic", return_value=103.5
        ), patch("bot.Manager.time.sleep") as sleep:
            self.assertTrue(manager.wait_before_auto_move(started_at=100.0))
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
