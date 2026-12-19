import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import chess
from PyQt5.QtCore import QObject, pyqtSignal

from bot.ImageDetection import ImageDetection
from bot.Manager import choose_non_overlapping_position


class SignalProbe(QObject):
    value = pyqtSignal(int)


class FakeManager:
    def update_bar(self, value):
        self.progress = value

    def update_image(self, path):
        self.image = path


class FakeLogger:
    def info(self, message):
        pass

    def error(self, message):
        pass


class BoardGeometryTests(unittest.TestCase):
    def test_bot_window_is_moved_off_detected_board(self):
        position = choose_non_overlapping_position(
            board=(274, 393, 411, 411),
            window=(0, 0, 958, 1000),
            screen=(0, 0, 1920, 1080),
        )

        self.assertIsNotNone(position)
        x, _ = position
        self.assertGreaterEqual(x, 685)
        self.assertLessEqual(x + 958, 1920)

    def test_detect_button_finds_board_in_active_midgame(self):
        fixture = Path(__file__).parent / "fixtures" / "active-midgame-desktop.png"
        detector = ImageDetection(FakeManager(), FakeLogger())

        result = detector.searchBoard(str(fixture))

        self.assertIsNotNone(result)
        top_left = result[1][0]
        self.assertLessEqual(abs(top_left[0] - 275), 4)
        self.assertLessEqual(abs(top_left[1] - 393), 4)
        self.assertLessEqual(abs(result[4] - 409), 8)
        self.assertLessEqual(abs(result[5] - 409), 8)

    @patch("bot.ImageDetection.cv.imwrite", return_value=True)
    @patch("bot.ImageDetection.cv.imread")
    def test_orientation_uses_all_back_rank_pieces_not_one_corner_pixel(self, imread, imwrite):
        field_size = 80
        screen = np.full((field_size * 8, field_size * 8, 3), 120, dtype=np.uint8)
        # White is at the bottom: most top pieces are dark and bottom pieces bright.
        for column in range(8):
            for row, value in ((0, 45), (1, 45), (6, 225), (7, 225)):
                cy = row * field_size + field_size // 2
                cx = column * field_size + field_size // 2
                screen[cy - 12:cy + 13, cx - 12:cx + 13] = value
        # A specular highlight on a8 used to flip the entire board orientation.
        screen[field_size // 2, field_size // 2] = 255
        imread.return_value = screen

        fields, player_is_white = ImageDetection(FakeManager(), FakeLogger()).calculate_field_cords(
            (0, 0), field_size, field_size, FakeManager()
        )

        self.assertTrue(player_is_white)
        self.assertEqual(fields["a8"], [40, 40])
        self.assertEqual(fields["h1"], [600, 600])

    @patch("bot.ImageDetection.cv.imwrite", return_value=True)
    @patch("bot.ImageDetection.cv.resize")
    @patch("bot.ImageDetection.cv.minMaxLoc", return_value=(0.0, 0.95, (0, 0), (250, 183)))
    @patch("bot.ImageDetection.cv.matchTemplate", return_value=np.zeros((1, 1)))
    @patch("bot.ImageDetection.cv.imread")
    def test_detected_field_sizes_are_safe_for_integer_qt_signals(
        self, imread, match_template, min_max_loc, resize, imwrite
    ):
        screenshot = np.zeros((1080, 1920, 3), dtype=np.uint8)
        board = np.zeros((532, 532, 3), dtype=np.uint8)
        imread.side_effect = [screenshot, board]
        resize.return_value = board

        result = ImageDetection(FakeManager(), FakeLogger()).searchBoard("screen.png")
        field_height, field_width = result[2], result[3]

        self.assertEqual((field_height, field_width), (66, 66))
        self.assertIsInstance(field_height, int)
        self.assertIsInstance(field_width, int)

        received = []
        probe = SignalProbe()
        probe.value.connect(received.append)
        probe.value.emit(field_height)
        self.assertEqual(received, [66])

    @patch("bot.ImageDetection.cv.imread", return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))
    def test_invalid_field_size_is_rejected_before_pixel_lookup(self, imread):
        detector = ImageDetection(FakeManager(), FakeLogger())
        with self.assertRaisesRegex(ValueError, "Invalid board field size"):
            detector.calculate_field_cords((250, 183), -665472744, -665473160, FakeManager())

    def test_current_chess_com_highlight_colour_detects_legal_move(self):
        field_size = 80
        screen = np.zeros((field_size * 8, field_size * 8, 3), dtype=np.uint8)
        field_cords = {}
        normal_colours = (np.array([86, 149, 119]), np.array([208, 236, 235]))

        for row, rank in enumerate("87654321"):
            for column, file_name in enumerate("abcdefgh"):
                parity = (row + column) % 2
                y1, y2 = row * field_size, (row + 1) * field_size
                x1, x2 = column * field_size, (column + 1) * field_size
                screen[y1:y2, x1:x2] = normal_colours[parity]
                field_cords[file_name + rank] = [
                    x1 + field_size // 2,
                    y1 + field_size // 2,
                ]

        # Colour captured from the user's current Chess.com theme.
        highlight = np.array([67, 202, 185])
        for square in ("c7", "c5"):
            x, y = field_cords[square]
            screen[
                y - field_size // 2:y + field_size // 2,
                x - field_size // 2:x + field_size // 2,
            ] = highlight

        board = chess.Board()
        board.push_uci("e2e4")
        move = ImageDetection(None, FakeLogger()).detect_legal_move(
            screen, field_cords, field_size, field_size, board, "e2e4"
        )

        self.assertEqual(move, "c7c5")

    def test_black_oriented_board_detects_pawn_move_when_one_sample_is_obscured(self):
        field_size = 80
        screen = np.zeros((field_size * 8, field_size * 8, 3), dtype=np.uint8)
        field_cords = {}
        normal_colours = (np.array([86, 149, 119]), np.array([208, 236, 235]))

        for row, rank in enumerate("12345678"):
            for column, file_name in enumerate("hgfedcba"):
                parity = (row + column) % 2
                y1, y2 = row * field_size, (row + 1) * field_size
                x1, x2 = column * field_size, (column + 1) * field_size
                screen[y1:y2, x1:x2] = normal_colours[parity]
                field_cords[file_name + rank] = [
                    x1 + field_size // 2, y1 + field_size // 2,
                ]

        highlight = np.array([67, 202, 185])
        for square in ("h2", "h4"):
            x, y = field_cords[square]
            screen[y - 40:y + 40, x - 40:x + 40] = highlight
            # Coordinate text/piece detail covers the detector's old single sample.
            sample_x, sample_y = x + 35, y - 30
            parity = ((y // field_size) + (x // field_size)) % 2
            screen[sample_y - 5:sample_y + 6, sample_x - 5:sample_x + 6] = normal_colours[parity]

        board = chess.Board("4k3/8/8/8/8/8/7P/4K3 w - - 0 1")
        move = ImageDetection(None, FakeLogger()).detect_legal_move(
            screen, field_cords, field_size, field_size, board
        )

        self.assertEqual(move, "h2h4")

    def test_stale_previous_move_highlights_are_not_detected_as_new_move(self):
        field_size = 80
        screen = np.zeros((field_size * 8, field_size * 8, 3), dtype=np.uint8)
        field_cords = {}
        normal_colours = (np.array([86, 149, 119]), np.array([208, 236, 235]))

        for row, rank in enumerate("87654321"):
            for column, file_name in enumerate("abcdefgh"):
                parity = (row + column) % 2
                y1, y2 = row * field_size, (row + 1) * field_size
                x1, x2 = column * field_size, (column + 1) * field_size
                screen[y1:y2, x1:x2] = normal_colours[parity]
                field_cords[file_name + rank] = [
                    x1 + field_size // 2,
                    y1 + field_size // 2,
                ]

        # Stale highlights from previous move Nd5 (c3d5)
        highlight = np.array([67, 202, 185])
        for square in ("c3", "d5"):
            x, y = field_cords[square]
            screen[
                y - field_size // 2:y + field_size // 2,
                x - field_size // 2:x + field_size // 2,
            ] = highlight

        # Noise on another square
        x_g7, y_g7 = field_cords["g7"]
        screen[
            y_g7 - field_size // 2:y_g7 + field_size // 2,
            x_g7 - field_size // 2:x_g7 + field_size // 2,
        ] = normal_colours[0] + 35

        # Position after White played c3d5: Black to move
        board = chess.Board("r1bqk1nr/ppp2pbp/2n3p1/3N4/2p1P3/6Q1/PPPP2PP/R1B1K1NR b - - 3 9")
        move = ImageDetection(None, FakeLogger()).detect_legal_move(
            screen, field_cords, field_size, field_size, board, "c3d5"
        )
        self.assertIsNone(move)

    def test_reversed_endpoints_of_excluded_move_are_rejected(self):
        field_size = 80
        screen = np.zeros((field_size * 8, field_size * 8, 3), dtype=np.uint8)
        field_cords = {}
        normal_colours = (np.array([86, 149, 119]), np.array([208, 236, 235]))

        for row, rank in enumerate("87654321"):
            for column, file_name in enumerate("abcdefgh"):
                parity = (row + column) % 2
                y1, y2 = row * field_size, (row + 1) * field_size
                x1, x2 = column * field_size, (column + 1) * field_size
                screen[y1:y2, x1:x2] = normal_colours[parity]
                field_cords[file_name + rank] = [
                    x1 + field_size // 2,
                    y1 + field_size // 2,
                ]

        highlight = np.array([67, 202, 185])
        for square in ("c3", "d5"):
            x, y = field_cords[square]
            screen[
                y - field_size // 2:y + field_size // 2,
                x - field_size // 2:x + field_size // 2,
            ] = highlight

        # Even if White's turn has legal move d5c3, it cannot reuse c3d5 highlights
        board = chess.Board("r1bqk1nr/ppp2p1p/2n3p1/3N4/2p1P3/2b3Q1/PPPP2PP/R1B1K1NR w - - 4 10")
        move = ImageDetection(None, FakeLogger()).detect_legal_move(
            screen, field_cords, field_size, field_size, board, "c3d5"
        )
        self.assertIsNone(move)

    def test_piece_relocation_requires_source_to_clear_and_destination_to_fill(self):
        field_size = 80
        before = np.full((field_size * 2, field_size * 2, 3), 120, dtype=np.uint8)
        after = before.copy()
        field_cords = {"e2": [40, 40], "e4": [120, 120]}
        cv_colour = (235, 235, 235)
        import cv2 as cv

        cv.circle(before, tuple(field_cords["e2"]), 22, cv_colour, -1)
        cv.circle(before, tuple(field_cords["e2"]), 12, (30, 30, 30), 2)
        cv.circle(after, tuple(field_cords["e4"]), 22, cv_colour, -1)
        cv.circle(after, tuple(field_cords["e4"]), 12, (30, 30, 30), 2)
        detector = ImageDetection(None, FakeLogger())

        self.assertTrue(
            detector.has_piece_relocated(
                before,
                after,
                field_cords,
                field_size,
                field_size,
                chess.Board(),
                "e2e4",
            )
        )
        self.assertFalse(
            detector.has_piece_relocated(
                before,
                before,
                field_cords,
                field_size,
                field_size,
                chess.Board(),
                "e2e4",
            )
        )


if __name__ == "__main__":
    unittest.main()
