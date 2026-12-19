import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess

from kitty_chess.engine import KittyEngine
from kitty_chess.evaluation import FEATURE_NAMES


class PersistentLearningTests(unittest.TestCase):
    def test_completed_game_updates_and_persists_the_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.json"
            engine = KittyEngine(model_path=model_path)
            board = chess.Board()

            engine.start_game()
            move = engine.choose_move(board, max_depth=1)
            board.push(move)
            engine.observe_position(board)
            report = engine.finish_game("1-0")

            self.assertEqual(report.games_played, 1)
            self.assertEqual(report.model_version, 1)
            self.assertTrue(model_path.exists())
            saved = json.loads(model_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["games_played"], 1)

            reloaded = KittyEngine(model_path=model_path)
            self.assertEqual(reloaded.learning_stats()["games_played"], 1)
            self.assertEqual(reloaded.learning_stats()["model_version"], 1)

    def test_out_of_bounds_persisted_weights_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.json"
            model_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "feature_names": list(FEATURE_NAMES),
                        "weights": [10_000.0] * len(FEATURE_NAMES),
                        "games_played": 0,
                        "model_version": 0,
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "outside safe bounds"):
                KittyEngine(model_path=model_path)

    def test_failed_save_rolls_back_and_allows_one_clean_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            engine = KittyEngine(model_path=Path(directory) / "model.json")
            engine.observe_position(chess.Board())

            with patch(
                "kitty_chess.learning.LearningModel.save",
                side_effect=OSError("disk full"),
            ):
                with self.assertRaises(OSError):
                    engine.finish_game("1-0")

            self.assertEqual(engine.learning_stats()["games_played"], 0)
            report = engine.finish_game("1-0")
            self.assertEqual(report.games_played, 1)
            self.assertEqual(engine.learning_stats()["games_played"], 1)


if __name__ == "__main__":
    unittest.main()
