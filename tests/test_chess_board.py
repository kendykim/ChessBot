import unittest
import chess

from bot.ChessBoard import ChessBoard
from bot.Manager import infer_turn_from_initial_position


class ChessBoardTests(unittest.TestCase):
    def test_turn_is_inferred_after_whites_first_move_without_highlights(self):
        board = chess.Board()
        board.push_uci("e2e4")

        self.assertFalse(infer_turn_from_initial_position(board.board_fen()))

    def test_coordinate_move_is_applied_as_uci(self):
        board = ChessBoard()
        board.makeMove("e2e4")
        self.assertEqual(board.getBoard().peek().uci(), "e2e4")

    def test_saved_fen_restores_turn_and_position(self):
        board = ChessBoard()
        board.makeMove("e2e4")
        board.makeMove("c7c5")

        restored = ChessBoard(board.getFen())

        self.assertEqual(restored.getFen(), board.getFen())
        self.assertTrue(restored.getBoard().turn)


if __name__ == "__main__":
    unittest.main()
