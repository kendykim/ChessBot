import unittest

import chess

from bot.RodentStyle import discover_rodent_styles, load_rodent_style


class RodentStyleTests(unittest.TestCase):
    def test_discovers_bundled_personalities(self):
        styles = discover_rodent_styles()

        self.assertIn("tal", styles)
        self.assertIn("karpov", styles)

    def test_loads_personality_options_and_scores_legal_move(self):
        style = load_rodent_style("tal")

        self.assertEqual(style.value("OwnAttack"), 450.0)
        self.assertIsInstance(style.score_move(chess.Board(), "e2e4"), float)

    def test_improvisational_style_changes_personality_with_position(self):
        style = load_rodent_style("improvisational")
        self.assertEqual(style.active_style_name(chess.Board()), "morphy")

        checked = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
        self.assertEqual(style.active_style_name(checked), "defender")
        self.assertIsInstance(style.score_move(checked, "e1e2"), float)


if __name__ == "__main__":
    unittest.main()
