import unittest

import chess
import cv2 as cv
import numpy as np

from bot.GameEndDetector import GameEndDetector


class GameEndDetectorTests(unittest.TestCase):
    @staticmethod
    def board_screen(with_modal=False, with_draw_badge=False):
        screen = np.zeros((640, 640, 3), dtype=np.uint8)
        colours = ((210, 238, 238), (86, 150, 118))
        for row in range(8):
            for column in range(8):
                screen[row * 80:(row + 1) * 80, column * 80:(column + 1) * 80] = (
                    colours[(row + column) % 2]
                )
        if with_modal:
            cv.rectangle(screen, (140, 120), (500, 520), (42, 42, 42), -1)
            cv.rectangle(screen, (185, 260), (455, 335), (245, 245, 245), -1)
            cv.rectangle(screen, (165, 390), (475, 455), (70, 145, 85), -1)
        if with_draw_badge:
            # Initial white king e1 is centred at (360, 600); Chess.com places
            # its neutral result badge just above and to the right.
            cv.circle(screen, (395, 573), 20, (62, 62, 62), -1)
            cv.putText(
                screen,
                "1/2",
                (382, 579),
                cv.FONT_HERSHEY_SIMPLEX,
                0.45,
                (245, 245, 245),
                2,
                cv.LINE_AA,
            )
        return screen

    @staticmethod
    def field_coordinates():
        return {
            f"{file_name}{rank}": [
                file_index * 80 + 40,
                (8 - rank) * 80 + 40,
            ]
            for file_index, file_name in enumerate("abcdefgh")
            for rank in range(1, 9)
        }

    def test_rule_based_checkmate_reports_relative_winner(self):
        board = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")

        result = GameEndDetector.from_board(board, player_is_white=True)

        self.assertEqual(result.outcome, "win")
        self.assertEqual(result.reason, "checkmate")

    def test_rule_based_stalemate_reports_draw(self):
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")

        result = GameEndDetector.from_board(board, player_is_white=True)

        self.assertEqual(result.outcome, "draw")
        self.assertEqual(result.reason, "stalemate")

    def test_normal_board_is_not_an_end_overlay(self):
        result = GameEndDetector.from_screen(
            self.board_screen(),
            (0, 0, 640, 640),
            chess.Board(),
            self.field_coordinates(),
            80,
            80,
            True,
        )

        self.assertIsNone(result)

    def test_generic_dark_modal_without_result_marker_is_ignored(self):
        result = GameEndDetector.from_screen(
            self.board_screen(with_modal=True),
            (0, 0, 640, 640),
            chess.Board(),
            self.field_coordinates(),
            80,
            80,
            True,
        )

        self.assertIsNone(result)

    def test_result_modal_without_winner_crown_reports_draw(self):
        result = GameEndDetector.from_screen(
            self.board_screen(with_modal=True, with_draw_badge=True),
            (0, 0, 640, 640),
            chess.Board(),
            self.field_coordinates(),
            80,
            80,
            True,
        )

        self.assertEqual(result.outcome, "draw")
        self.assertEqual(result.reason, "draw")

    def test_half_badge_takes_priority_over_a_misleading_winner_marker(self):
        screen = self.board_screen(with_modal=True)
        board = chess.Board("8/6k1/8/8/8/8/6K1/8 w - - 0 1")
        coordinates = self.field_coordinates()
        player_king_x, player_king_y = coordinates["g2"]
        draw_badge_center = (player_king_x + 35, player_king_y - 27)
        cv.circle(screen, draw_badge_center, 20, (62, 62, 62), -1)
        cv.putText(
            screen,
            "1/2",
            (draw_badge_center[0] - 13, draw_badge_center[1] + 6),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            (245, 245, 245),
            2,
            cv.LINE_AA,
        )
        king_x, king_y = coordinates["g7"]
        crown_center = (king_x + 28, king_y - 28)
        cv.circle(screen, crown_center, 16, (76, 182, 129), -1)
        cv.rectangle(
            screen,
            (crown_center[0] - 6, crown_center[1] - 5),
            (crown_center[0] + 6, crown_center[1] + 5),
            (245, 245, 245),
            -1,
        )

        result = GameEndDetector.from_screen(
            screen,
            (0, 0, 640, 640),
            board,
            coordinates,
            80,
            80,
            True,
        )

        self.assertEqual(result.outcome, "draw")
        self.assertEqual(result.reason, "draw")

    def test_red_badge_near_checked_king_reports_checkmate(self):
        screen = self.board_screen(with_modal=True)
        board = chess.Board("8/6k1/8/8/8/8/6K1/8 w - - 0 1")
        coordinates = self.field_coordinates()
        king_x, king_y = coordinates["g2"]
        badge_center = (king_x + 35, king_y - 27)
        cv.circle(screen, badge_center, 20, (55, 55, 220), -1)
        cv.line(
            screen,
            (badge_center[0] - 8, badge_center[1] - 7),
            (badge_center[0] + 8, badge_center[1] + 7),
            (245, 245, 245),
            4,
        )
        cv.line(
            screen,
            (badge_center[0] + 8, badge_center[1] - 7),
            (badge_center[0] - 8, badge_center[1] + 7),
            (245, 245, 245),
            4,
        )

        result = GameEndDetector.from_screen(
            screen,
            (0, 0, 640, 640),
            board,
            coordinates,
            80,
            80,
            True,
        )

        self.assertEqual(result.outcome, "loss")
        self.assertEqual(result.reason, "checkmate")

    def test_clock_badge_near_player_king_reports_timeout_loss(self):
        screen = self.board_screen(with_modal=True)
        board = chess.Board("8/6k1/8/8/8/8/6K1/8 w - - 0 1")
        coordinates = self.field_coordinates()
        king_x, king_y = coordinates["g2"]
        badge_center = (king_x + 35, king_y - 27)
        cv.circle(screen, badge_center, 20, (55, 55, 220), -1)
        cv.circle(screen, badge_center, 10, (245, 245, 245), 3)
        cv.line(
            screen,
            badge_center,
            (badge_center[0], badge_center[1] - 6),
            (245, 245, 245),
            3,
        )
        cv.line(
            screen,
            badge_center,
            (badge_center[0] + 5, badge_center[1] + 3),
            (245, 245, 245),
            3,
        )

        result = GameEndDetector.from_screen(
            screen,
            (0, 0, 640, 640),
            board,
            coordinates,
            80,
            80,
            True,
        )

        self.assertEqual(result.outcome, "loss")
        self.assertEqual(result.reason, "timeout")

    def test_clock_badge_near_opponent_king_reports_timeout_win(self):
        screen = self.board_screen(with_modal=True)
        board = chess.Board("8/6k1/8/8/8/8/6K1/8 w - - 0 1")
        coordinates = self.field_coordinates()
        king_x, king_y = coordinates["g7"]
        badge_center = (king_x + 35, king_y - 27)
        cv.circle(screen, badge_center, 20, (55, 55, 220), -1)
        cv.circle(screen, badge_center, 10, (245, 245, 245), 3)
        cv.line(
            screen,
            badge_center,
            (badge_center[0], badge_center[1] - 6),
            (245, 245, 245),
            3,
        )
        cv.line(
            screen,
            badge_center,
            (badge_center[0] + 5, badge_center[1] + 3),
            (245, 245, 245),
            3,
        )

        result = GameEndDetector.from_screen(
            screen,
            (0, 0, 640, 640),
            board,
            coordinates,
            80,
            80,
            True,
        )

        self.assertEqual(result.outcome, "win")
        self.assertEqual(result.reason, "timeout")

    def test_settings_style_modal_without_half_badge_is_not_a_draw(self):
        screen = self.board_screen(with_modal=True)
        cv.line(screen, (467, 141), (479, 153), (165, 165, 165), 3)
        cv.line(screen, (479, 141), (467, 153), (165, 165, 165), 3)

        result = GameEndDetector.from_screen(
            screen,
            (0, 0, 640, 640),
            chess.Board(),
            self.field_coordinates(),
            80,
            80,
            True,
        )

        self.assertIsNone(result)

    def test_claimable_draw_is_not_finished_until_claimed(self):
        board = chess.Board("8/8/8/8/8/5k2/7r/7K w - - 100 1")

        result = GameEndDetector.from_board(board, player_is_white=True)

        self.assertIsNone(result)

    def test_modal_crown_near_black_king_reports_opponent_win(self):
        screen = self.board_screen(with_modal=True)
        board = chess.Board("8/6k1/8/8/8/8/6K1/8 w - - 0 1")
        coordinates = self.field_coordinates()
        king_x, king_y = coordinates["g7"]
        crown_center = (king_x + 28, king_y - 28)
        cv.circle(screen, crown_center, 16, (76, 182, 129), -1)
        cv.rectangle(
            screen,
            (crown_center[0] - 6, crown_center[1] - 5),
            (crown_center[0] + 6, crown_center[1] + 5),
            (245, 245, 245),
            -1,
        )

        result = GameEndDetector.from_screen(
            screen,
            (0, 0, 640, 640),
            board,
            coordinates,
            80,
            80,
            True,
        )

        self.assertEqual(result.outcome, "loss")
        self.assertEqual(result.reason, "external_result")

    def test_modal_crown_near_player_king_reports_player_win(self):
        screen = self.board_screen(with_modal=True)
        board = chess.Board("8/6k1/8/8/8/8/6K1/8 w - - 0 1")
        coordinates = self.field_coordinates()
        king_x, king_y = coordinates["g2"]
        crown_center = (king_x + 28, king_y - 28)
        cv.circle(screen, crown_center, 16, (76, 182, 129), -1)
        cv.rectangle(
            screen,
            (crown_center[0] - 6, crown_center[1] - 5),
            (crown_center[0] + 6, crown_center[1] + 5),
            (245, 245, 245),
            -1,
        )

        result = GameEndDetector.from_screen(
            screen,
            (0, 0, 640, 640),
            board,
            coordinates,
            80,
            80,
            True,
        )

        self.assertEqual(result.outcome, "win")
        self.assertEqual(result.reason, "external_result")


if __name__ == "__main__":
    unittest.main()
