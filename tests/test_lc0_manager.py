import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import chess

from bot.Lc0Manager import Lc0Manager


class Lc0ManagerTests(unittest.TestCase):
    @patch("bot.Lc0Manager.chess.engine.SimpleEngine.popen_uci")
    def test_uses_separate_weights_and_elo_node_budget(self, popen):
        engine = MagicMock()
        engine.play.return_value = SimpleNamespace(move=chess.Move.from_uci("e2e4"))
        popen.return_value = engine

        manager = Lc0Manager("lc0.exe", "network.pb.gz", 2000)
        move = manager.get_best_move(chess.Board())

        popen.assert_called_once_with(["lc0.exe", "--weights=network.pb.gz"])
        self.assertEqual(move, "e2e4")
        self.assertEqual(engine.play.call_args.args[1].nodes, 100)
        self.assertEqual(engine.play.call_args.args[1].time, 0.5)

    @patch("bot.Lc0Manager.chess.engine.SimpleEngine.popen_uci")
    def test_configure_elo_updates_future_search_budget(self, popen):
        engine = MagicMock()
        engine.play.return_value = SimpleNamespace(move=chess.Move.from_uci("e2e4"))
        popen.return_value = engine
        manager = Lc0Manager("lc0.exe", "network.pb.gz", 1400)

        manager.configure_elo(2600)
        manager.get_best_move(chess.Board())

        self.assertEqual(manager.current_elo, 2600)
        self.assertEqual(engine.play.call_args.args[1].nodes, 1000)

    @patch("bot.Lc0Manager.chess.engine.SimpleEngine.popen_uci")
    def test_evaluate_position_returns_requested_pov_with_a_deadline(self, popen):
        engine = MagicMock()
        engine.analyse.return_value = {
            "score": chess.engine.PovScore(chess.engine.Cp(75), chess.WHITE)
        }
        popen.return_value = engine
        manager = Lc0Manager("lc0.exe", "network.pb.gz", 1400)

        white_score = manager.evaluate_position(
            chess.Board(), chess.WHITE, time_limit=0.12
        )
        black_score = manager.evaluate_position(
            chess.Board(), chess.BLACK, time_limit=0.12
        )

        self.assertEqual(white_score, 75)
        self.assertEqual(black_score, -75)
        limit = engine.analyse.call_args.args[1]
        self.assertEqual(limit.time, 0.12)
        self.assertEqual(limit.nodes, 128)


if __name__ == "__main__":
    unittest.main()
