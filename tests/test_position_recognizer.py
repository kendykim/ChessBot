import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from bot.PositionRecognizer import PositionRecognizer, RecognitionResult


class PositionRecognizerTests(unittest.TestCase):
    def test_fen_restores_castling_rights_from_home_kings_and_rooks(self):
        result = RecognitionResult(
            placement="r3k2r/8/8/8/8/8/8/R3K2R",
            confidences=(0.99,) * 64,
            minimum_confidence=0.99,
            mean_confidence=0.99,
            is_plausible=True,
            player_is_white=True,
        )

        fen = result.fen(white_to_move=True)

        self.assertEqual(fen.split()[2], "KQkq")

    def test_recognizes_upright_pieces_on_black_oriented_android_board(self):
        desktop = cv.imread(str(Path("tests/fixtures/black-oriented-e4-desktop.png")))
        # The unobscured board preview in this captured desktop is black-oriented.
        board_image = desktop[216:776, 996:1556]

        result = PositionRecognizer().recognize(board_image)

        self.assertFalse(result.player_is_white)
        self.assertTrue(result.is_plausible)
        self.assertGreater(result.minimum_confidence, 0.70)
        self.assertEqual(
            result.placement,
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
        )
    def test_recognizes_active_chess_com_position_as_fen(self):
        screenshot = cv.imread(str(Path("tests/fixtures/chesscom-italian-white.png")))
        board_image = screenshot[66:834, 222:990]

        result = PositionRecognizer().recognize(board_image, player_is_white=True)

        self.assertEqual(
            result.placement,
            "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R",
        )
        self.assertGreater(result.minimum_confidence, 0.70)
        self.assertTrue(result.is_plausible)

    def test_last_black_move_highlights_make_white_the_next_side(self):
        board = np.zeros((256, 256, 3), dtype=np.uint8)
        colours = ((119, 149, 86), (235, 236, 208))
        for row in range(8):
            for column in range(8):
                board[row * 32:(row + 1) * 32, column * 32:(column + 1) * 32] = colours[(row + column) % 2]
        board[32:64, 0:32] = (80, 220, 220)   # a7, source
        board[96:128, 0:32] = (80, 220, 220)  # a5, destination
        result = RecognitionResult(
            "4k3/8/8/p7/8/8/8/4K3", (), 1.0, 1.0, True, True
        )

        self.assertTrue(PositionRecognizer.has_last_move_highlights(board))
        self.assertTrue(PositionRecognizer.infer_white_to_move(board, result))
        self.assertEqual(
            PositionRecognizer.infer_en_passant_square(board, result, True),
            "a6",
        )

    def test_plain_board_has_no_last_move_highlights(self):
        board = np.zeros((256, 256, 3), dtype=np.uint8)
        colours = ((119, 149, 86), (235, 236, 208))
        for row in range(8):
            for column in range(8):
                board[row * 32:(row + 1) * 32, column * 32:(column + 1) * 32] = colours[(row + column) % 2]

        self.assertFalse(PositionRecognizer.has_last_move_highlights(board))

    def test_last_white_move_highlights_make_black_the_next_side_on_black_oriented_board(self):
        board = np.zeros((256, 256, 3), dtype=np.uint8)
        colours = ((119, 149, 86), (235, 236, 208))
        for row in range(8):
            for column in range(8):
                board[row * 32:(row + 1) * 32, column * 32:(column + 1) * 32] = colours[(row + column) % 2]
        # On a black-oriented board (top-left is h1, col 3 is e-file):
        # e2 is at row 1, col 3: y in 32:64, x in 96:128
        # e4 is at row 3, col 3: y in 96:128, x in 96:128
        board[32:64, 96:128] = (80, 220, 220)
        board[96:128, 96:128] = (80, 220, 220)
        result = RecognitionResult(
            "4k3/8/8/8/4P3/8/8/4K3", (), 1.0, 1.0, True, False
        )

        self.assertFalse(PositionRecognizer.infer_white_to_move(board, result))

    def test_recognizes_same_position_when_player_is_black(self):
        screenshot = cv.imread(str(Path("tests/fixtures/chesscom-italian-white.png")))
        board_image = screenshot[66:834, 222:990]
        tile = board_image.shape[0] // 8
        black_view = np.empty_like(board_image)
        for row in range(8):
            for column in range(8):
                # Chess.com changes square locations but leaves glyphs upright.
                black_view[row * tile:(row + 1) * tile, column * tile:(column + 1) * tile] = (
                    board_image[(7 - row) * tile:(8 - row) * tile,
                                (7 - column) * tile:(8 - column) * tile]
                )

        result = PositionRecognizer().recognize(black_view, player_is_white=False)

        self.assertEqual(
            result.placement,
            "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R",
        )
        self.assertFalse(result.player_is_white)


if __name__ == "__main__":
    unittest.main()
