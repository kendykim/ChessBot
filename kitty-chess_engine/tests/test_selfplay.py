from pathlib import Path
import tempfile
import unittest

from kitty_chess.engine import KittyEngine
from kitty_chess.selfplay import play_self_game


class SelfPlayBehaviorTests(unittest.TestCase):
    def test_safety_cutoff_is_not_mislabeled_or_learned_as_a_draw(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            engine = KittyEngine(model_path=Path(directory) / "model.json")

            game = play_self_game(
                engine, depth=1, max_plies=2, opening_random_plies=0, seed=7
            )

            self.assertEqual(game.result, "*")
            self.assertEqual(game.plies, 2)
            self.assertIsNone(game.learning)
            self.assertEqual(engine.learning_stats()["games_played"], 0)
            self.assertFalse((Path(directory) / "model.json").exists())


if __name__ == "__main__":
    unittest.main()
