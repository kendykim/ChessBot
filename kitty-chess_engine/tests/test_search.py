import unittest
from unittest.mock import patch

import chess

from kitty_chess.engine import KittyEngine


class SearchBehaviorTests(unittest.TestCase):
    def test_engine_finishes_a_mate_in_one(self) -> None:
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        engine = KittyEngine()

        move = engine.choose_move(board, max_depth=2)

        self.assertIn(move, board.legal_moves)
        board.push(move)
        self.assertTrue(board.is_checkmate(), f"expected mate, got {move.uci()}")

    def test_timed_search_never_mutates_the_callers_board(self) -> None:
        board = chess.Board()
        original_fen = board.fen()
        engine = KittyEngine()

        # The third clock read occurs inside the child node, after root push().
        with patch(
            "kitty_chess.search.time.monotonic",
            side_effect=[0.0, 0.0, 1.0, 1.0],
        ):
            move = engine.choose_move(board, max_depth=8, time_limit_ms=500)

        self.assertIn(move, board.legal_moves)
        self.assertEqual(board.fen(), original_fen)


if __name__ == "__main__":
    unittest.main()
