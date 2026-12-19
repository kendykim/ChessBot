from pathlib import Path
import tempfile
import unittest

import chess

from bot.GameEndDetector import GameResult
from bot.KittyManager import KittyManager


class KittyManagerTests(unittest.TestCase):
    def test_observed_start_position_can_learn_before_kittys_first_move(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = KittyManager(
                Path(directory) / "kitty.json", depth=1, learning_enabled=True
            )
            manager.observe_position(chess.Board())

            report = manager.finish_game(
                GameResult("draw", "external_result", None, "overlay")
            )

            self.assertEqual(report.games_played, 1)
            self.assertEqual(manager.learning_stats()["draws"], 1)

    def test_plays_a_legal_move_and_learns_the_reported_result_once(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "kitty.json"
            manager = KittyManager(model_path, depth=2, learning_enabled=True)
            board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")

            move = chess.Move.from_uci(manager.get_best_move(board, time_limit=0.2))
            self.assertIn(move, board.legal_moves)
            board.push(move)
            self.assertTrue(board.is_checkmate())

            report = manager.finish_game(
                GameResult("win", "checkmate", True, "board")
            )
            duplicate = manager.finish_game(
                GameResult("win", "checkmate", True, "board")
            )

            self.assertEqual(report.model_version, 1)
            self.assertIsNone(duplicate)
            self.assertEqual(manager.learning_stats()["white_wins"], 1)
            self.assertTrue(model_path.exists())

    def test_disabled_learning_discards_the_game_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "kitty.json"
            manager = KittyManager(model_path, depth=1, learning_enabled=False)
            manager.get_best_move(chess.Board(), time_limit=0.1)

            report = manager.finish_game(
                GameResult("loss", "resignation", False, "screen")
            )

            self.assertIsNone(report)
            self.assertEqual(manager.learning_stats()["games_played"], 0)
            self.assertFalse(model_path.exists())


if __name__ == "__main__":
    unittest.main()
