from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess

from kitty_chess.engine import KittyEngine
from kitty_chess.uci import UCIController


class UCIBehaviorTests(unittest.TestCase):
    def test_uci_can_search_and_learn_a_finished_game(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.json"
            controller = UCIController(KittyEngine(model_path=model_path))

            identity = controller.handle("uci")
            self.assertEqual(identity[-1], "uciok")
            self.assertEqual(controller.handle("isready"), ["readyok"])

            fen = "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"
            controller.handle(f"position fen {fen}")
            output = controller.handle("go depth 2")
            bestmove = chess.Move.from_uci(output[-1].split()[1])
            board = chess.Board(fen)
            board.push(bestmove)
            self.assertTrue(board.is_checkmate())
            self.assertTrue(model_path.exists())
            self.assertEqual(controller.engine.learning_stats()["model_version"], 1)

            learned = controller.handle("gameover 1-0")
            self.assertIn("model_version 1", learned[0])
            self.assertEqual(controller.engine.learning_stats()["games_played"], 1)

    def test_persistence_error_reports_failure_but_still_returns_bestmove(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            controller = UCIController(
                KittyEngine(model_path=Path(directory) / "model.json")
            )
            fen = "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"
            controller.handle(f"position fen {fen}")

            with patch(
                "kitty_chess.learning.LearningModel.save",
                side_effect=OSError("disk full"),
            ):
                output = controller.handle("go depth 2")

            self.assertTrue(output[-1].startswith("bestmove "))
            self.assertTrue(any("learning error" in line for line in output))
            self.assertEqual(controller.engine.learning_stats()["games_played"], 0)

            retried = controller.handle("gameover 1-0")
            self.assertIn("model_version 1", retried[0])


if __name__ == "__main__":
    unittest.main()
