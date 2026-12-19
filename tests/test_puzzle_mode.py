import unittest
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2 as cv
import chess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bot.ChessBoard import ChessBoard
from bot.Manager import Manager
from bot.PositionRecognizer import RecognitionResult
from bot.PuzzleMode import (
    PuzzleBattlePosition,
    PuzzleMoveConfirmation,
    PuzzleResultDetector,
    PuzzleTurnDetector,
)


class PuzzleTurnDetectorTests(unittest.TestCase):
    @staticmethod
    def prompt_screen(text):
        image = Image.new("RGB", (900, 700), "#d7d2c8")
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((660, 500, 890, 610), radius=12, fill="white")
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
        draw.text((700, 520), text, font=font, fill="#202020")
        return cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)

    def test_detects_white_to_move_prompt_outside_the_board(self):
        screen = self.prompt_screen("White to move")

        detected = PuzzleTurnDetector().detect_side_to_move(
            screen, board_rect=(0, 0, 640, 640)
        )

        self.assertIs(detected, True)

    def test_detects_black_to_move_prompt_outside_the_board(self):
        screen = self.prompt_screen("Black to move")

        detected = PuzzleTurnDetector().detect_side_to_move(
            screen, board_rect=(0, 0, 640, 640)
        )

        self.assertIs(detected, False)

    def test_detects_vietnamese_white_to_move_prompt_with_a_piece_hint(self):
        screen = self.prompt_screen("Đến lượt quân trắng")
        # The cyan square mimics Chess.com's one-square piece hint. It must not
        # be required for, or interfere with, prompt-based turn recognition.
        screen[300:380, 300:380] = (174, 166, 55)

        detected = PuzzleTurnDetector().detect_side_to_move(
            screen, board_rect=(0, 0, 640, 640)
        )

        self.assertIs(detected, True)

    def test_detects_vietnamese_black_to_move_prompt(self):
        screen = self.prompt_screen("Đến lượt quân đen")

        detected = PuzzleTurnDetector().detect_side_to_move(
            screen, board_rect=(0, 0, 640, 640)
        )

        self.assertIs(detected, False)

    def test_detects_dark_multiline_vietnamese_battle_prompt(self):
        image = Image.new("RGB", (1200, 800), "#181818")
        draw = ImageDraw.Draw(image)
        draw.rectangle((730, 100, 1060, 205), fill="#3a3432")
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 24)
        draw.multiline_text(
            (775, 112),
            "Đến lượt quân đen\ndi chuyển",
            font=font,
            fill="white",
            spacing=4,
            align="center",
        )
        screen = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)

        detected = PuzzleTurnDetector().detect_side_to_move(
            screen, board_rect=(60, 100, 640, 640)
        )

        self.assertIs(detected, False)

    def test_dark_panel_username_is_not_a_turn_prompt(self):
        image = Image.new("RGB", (1200, 800), "#181818")
        draw = ImageDraw.Draw(image)
        draw.rectangle((730, 100, 1060, 205), fill="#3a3432")
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 24)
        draw.text((810, 125), "BlackKnight", font=font, fill="white")
        screen = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)

        detected = PuzzleTurnDetector().detect_side_to_move(
            screen, board_rect=(60, 100, 640, 640)
        )

        self.assertIsNone(detected)

    def test_does_not_guess_without_a_turn_prompt(self):
        screen = np.full((700, 900, 3), 215, dtype=np.uint8)

        detected = PuzzleTurnDetector().detect_side_to_move(
            screen, board_rect=(0, 0, 640, 640)
        )

        self.assertIsNone(detected)

    def test_detects_speech_bubble_with_white_square_indicator(self):
        image = Image.new("RGB", (900, 700), "#262421")
        draw = ImageDraw.Draw(image)
        # Coach speech bubble
        draw.rounded_rectangle((419, 118, 555, 201), radius=8, fill="white")
        # Turn square indicator (white box with dark border)
        draw.rectangle((455, 135, 467, 148), fill="white", outline="#888888", width=1)
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 8)
        draw.text((472, 126), "Đến lượt quân", font=font, fill="#202020")
        draw.text((472, 138), "trắng", font=font, fill="#202020")
        screen = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)

        detected = PuzzleTurnDetector().detect_side_to_move(
            screen, board_rect=(39, 73, 346, 345)
        )

        self.assertIs(detected, True)

    def test_detects_speech_bubble_with_black_square_indicator(self):
        image = Image.new("RGB", (900, 700), "#262421")
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((419, 118, 555, 201), radius=8, fill="white")
        # Turn square indicator (black box)
        draw.rectangle((455, 135, 467, 148), fill="#202020", outline="#202020", width=1)
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 8)
        draw.text((472, 126), "Đến lượt quân", font=font, fill="#202020")
        draw.text((472, 138), "đen", font=font, fill="#202020")
        screen = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)

        detected = PuzzleTurnDetector().detect_side_to_move(
            screen, board_rect=(39, 73, 346, 345)
        )

        self.assertIs(detected, False)


class PuzzleResultDetectorTests(unittest.TestCase):
    def test_detects_positive_puzzle_completion_message(self):
        screen = PuzzleTurnDetectorTests.prompt_screen("Puzzle Complete!")

        result = PuzzleResultDetector().detect_result(
            screen, board_rect=(0, 0, 640, 640)
        )

        self.assertEqual(result, "solved")

    def test_detects_failed_puzzle_message(self):
        screen = PuzzleTurnDetectorTests.prompt_screen("Try again")

        result = PuzzleResultDetector().detect_result(
            screen, board_rect=(0, 0, 640, 640)
        )

        self.assertEqual(result, "failed")

    def test_detects_new_missed_key_idea_failure_message(self):
        screen = PuzzleTurnDetectorTests.prompt_screen("You missed a key idea")

        result = PuzzleResultDetector().detect_result(
            screen, board_rect=(0, 0, 640, 640)
        )

        self.assertEqual(result, "failed")

    def test_detects_way_forward_failure_message(self):
        screen = PuzzleTurnDetectorTests.prompt_screen(
            "This wasn't the way forward"
        )

        result = PuzzleResultDetector().detect_result(
            screen, board_rect=(0, 0, 640, 640)
        )

        self.assertEqual(result, "failed")

    def test_detects_vietnamese_sai_failure_message(self):
        screen = PuzzleTurnDetectorTests.prompt_screen("Sai")

        result = PuzzleResultDetector().detect_result(
            screen, board_rect=(0, 0, 640, 640)
        )

        self.assertEqual(result, "failed")

    def test_detects_chinh_xac_solved_message(self):
        screen = PuzzleTurnDetectorTests.prompt_screen("Chính xác!")

        result = PuzzleResultDetector().detect_result(
            screen, board_rect=(0, 0, 640, 640)
        )

        self.assertEqual(result, "solved")

    def test_detects_failed_message_on_dark_battle_card(self):
        image = Image.new("RGB", (1200, 800), "#181818")
        draw = ImageDraw.Draw(image)
        draw.rectangle((730, 100, 1060, 205), fill="#3a3432")
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 24)
        draw.text((810, 125), "Try again", font=font, fill="white")
        screen = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)

        result = PuzzleResultDetector().detect_result(
            screen, board_rect=(60, 100, 640, 640)
        )

        self.assertEqual(result, "failed")

    def test_detects_vietnamese_failed_message_on_dark_battle_card(self):
        image = Image.new("RGB", (1200, 800), "#181818")
        draw = ImageDraw.Draw(image)
        draw.rectangle((730, 100, 1060, 205), fill="#3a3432")
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 24)
        draw.text((810, 125), "Thử lại", font=font, fill="white")
        screen = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)

        result = PuzzleResultDetector().detect_result(
            screen, board_rect=(60, 100, 640, 640)
        )

        self.assertEqual(result, "failed")

    def test_does_not_treat_an_unchanged_board_as_a_result(self):
        screen = np.full((700, 900, 3), 215, dtype=np.uint8)

        result = PuzzleResultDetector().detect_result(screen)

        self.assertIsNone(result)


class PuzzleBattlePositionTests(unittest.TestCase):
    def test_rejects_orientation_that_disagrees_with_side_to_move(self):
        with self.assertRaisesRegex(ValueError, "orientation"):
            PuzzleBattlePosition(chess.Board(), player_is_white=False)

    def test_move_confirmation_rejects_contradictory_states(self):
        with self.assertRaisesRegex(ValueError, "contradictory"):
            PuzzleMoveConfirmation(True, cancelled=True)


class PuzzleInitialTurnTests(unittest.TestCase):
    def test_current_prompt_overrides_stale_saved_puzzle_turn(self):
        detector = MagicMock()
        detector.detect_side_to_move.return_value = False
        manager = SimpleNamespace(
            board_coordinates=[(10, 20)], board_width=640, board_height=640,
            puzzle_turn_detector=MagicMock(return_value=detector),
        )
        screen = np.zeros((800, 1000, 3), dtype=np.uint8)

        side = Manager._initial_puzzle_side_from_screen(manager, screen, True)

        self.assertIs(side, False)

    def test_saved_puzzle_turn_is_fallback_when_prompt_is_unreadable(self):
        detector = MagicMock()
        detector.detect_side_to_move.return_value = None
        manager = SimpleNamespace(
            board_coordinates=[(10, 20)], board_width=640, board_height=640,
            puzzle_turn_detector=MagicMock(return_value=detector),
        )

        side = Manager._initial_puzzle_side_from_screen(
            manager, np.zeros((800, 1000, 3), dtype=np.uint8), True
        )

        self.assertIs(side, True)

    def test_live_turn_preserves_saved_castling_metadata(self):
        saved = ChessBoard("r3k2r/8/8/8/8/8/8/R3K2R w KQkq e6 7 12")
        recognized = ChessBoard("r3k2r/8/8/8/8/8/8/R3K2R b - - 0 1")
        manager = SimpleNamespace(puzzle_mode=True, logger=MagicMock())

        selected = Manager._select_initial_board(manager, saved, recognized, False)

        self.assertIs(selected, saved)
        self.assertIs(selected.getBoard().turn, False)
        self.assertEqual(selected.getBoard().castling_xfen(), "KQkq")
        self.assertIsNone(selected.getBoard().ep_square)

class PuzzleManagerTests(unittest.TestCase):
    @staticmethod
    def recognition(placement, player_is_white=True):
        return RecognitionResult(
            placement=placement,
            confidences=(0.99,) * 64,
            minimum_confidence=0.99,
            mean_confidence=0.99,
            is_plausible=True,
            player_is_white=player_is_white,
        )

    def test_forced_solver_reuses_the_turn_saved_by_detect_board(self):
        manager = SimpleNamespace(
            puzzle_solver_enabled=True,
            puzzle_solver_always=True,
            initial_board_fen="7k/8/8/8/8/8/8/K7 b - - 0 1",
        )

        side = Manager.saved_puzzle_side_to_move(manager)

        self.assertIs(side, False)

    def test_puzzle_battle_does_not_reuse_a_stale_saved_turn(self):
        manager = SimpleNamespace(
            puzzle_battle_enabled=True,
            puzzle_solver_enabled=False,
            puzzle_solver_always=False,
            initial_board_fen="7k/8/8/8/8/8/8/K7 b - - 0 1",
        )

        side = Manager.saved_puzzle_side_to_move(manager)

        self.assertIsNone(side)

    def test_enabled_solver_treats_a_board_without_highlights_as_a_puzzle(self):
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(
            "r3r1k1/pp3ppp/2p5/8/8/5N2/PP3PPP/R3R1K1"
        )
        recognizer.has_last_move_highlights.return_value = False
        manager = SimpleNamespace(
            puzzle_solver_enabled=True,
            board_coordinates=[(10, 20)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
        )
        screen = np.zeros((700, 900, 3), dtype=np.uint8)

        detected = Manager.detect_puzzle_mode_from_screen(manager, screen)

        self.assertTrue(detected)
        recognizer.recognize.assert_called_once()

    def test_starting_position_without_highlights_stays_in_normal_mode(self):
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(chess.STARTING_BOARD_FEN)
        recognizer.has_last_move_highlights.return_value = False
        manager = SimpleNamespace(
            puzzle_solver_enabled=True,
            puzzle_solver_always=False,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
        )

        detected = Manager.detect_puzzle_mode_from_screen(
            manager, np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertFalse(detected)

    def test_enabled_solver_keeps_normal_mode_when_highlights_are_present(self):
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(chess.STARTING_BOARD_FEN)
        recognizer.has_last_move_highlights.return_value = True
        manager = SimpleNamespace(
            puzzle_solver_enabled=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
        )

        detected = Manager.detect_puzzle_mode_from_screen(
            manager, np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertFalse(detected)

    def test_puzzle_solver_detects_puzzle_with_highlights_when_turn_prompt_present(self):
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition("8/8/4K3/r1k5/8/1PP5/8/8")
        recognizer.has_last_move_highlights.return_value = True
        manager = SimpleNamespace(
            puzzle_solver_enabled=True,
            puzzle_solver_always=False,
            board_coordinates=[(39, 73)],
            board_height=345,
            board_width=346,
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_turn_detector=MagicMock(
                return_value=MagicMock(detect_side_to_move=MagicMock(return_value=True))
            ),
        )

        detected = Manager.detect_puzzle_mode_from_screen(
            manager, np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertTrue(detected)
        self.assertTrue(manager._puzzle_highlight_side_to_move)
        self.assertTrue(manager._puzzle_highlight_player_is_white)

    def test_always_solver_treats_a_highlighted_board_as_a_puzzle(self):
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(
            chess.STARTING_BOARD_FEN, player_is_white=False
        )
        recognizer.has_last_move_highlights.return_value = True
        recognizer.infer_white_to_move.return_value = False
        manager = SimpleNamespace(
            puzzle_solver_enabled=True,
            puzzle_solver_always=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
        )

        detected = Manager.detect_puzzle_mode_from_screen(
            manager, np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertTrue(detected)
        self.assertFalse(manager._puzzle_highlight_side_to_move)

    def test_always_solver_without_highlights_still_waits_for_turn_card(self):
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(chess.STARTING_BOARD_FEN)
        recognizer.has_last_move_highlights.return_value = False
        manager = SimpleNamespace(
            puzzle_solver_enabled=True,
            puzzle_solver_always=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
        )

        detected = Manager.detect_puzzle_mode_from_screen(
            manager, np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertTrue(detected)
        self.assertIsNone(manager._puzzle_highlight_side_to_move)

    def test_always_solver_does_not_guess_turn_from_board_orientation(self):
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(
            chess.STARTING_BOARD_FEN, player_is_white=False
        )
        recognizer.has_last_move_highlights.return_value = True
        recognizer.infer_white_to_move.return_value = None
        manager = SimpleNamespace(
            puzzle_solver_enabled=True,
            puzzle_solver_always=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
        )

        detected = Manager.detect_puzzle_mode_from_screen(
            manager, np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertTrue(detected)
        self.assertIsNone(manager._puzzle_highlight_side_to_move)

    def test_ambiguous_highlights_still_keep_normal_game_mode(self):
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(chess.STARTING_BOARD_FEN)
        recognizer.has_last_move_highlights.return_value = True
        recognizer.infer_white_to_move.return_value = None
        manager = SimpleNamespace(
            puzzle_solver_enabled=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
        )

        detected = Manager.detect_puzzle_mode_from_screen(
            manager, np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertFalse(detected)

    def test_disabled_solver_never_changes_to_puzzle_mode(self):
        manager = SimpleNamespace(
            puzzle_solver_enabled=False,
            puzzle_solver_always=True,
            position_recognizer=MagicMock(),
        )

        detected = Manager.detect_puzzle_mode_from_screen(
            manager, np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertFalse(detected)
        manager.position_recognizer.assert_not_called()

    def test_puzzle_battle_forces_highlighted_board_into_puzzle_mode(self):
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(
            "7k/8/8/8/8/8/8/KQ6"
        )
        recognizer.has_last_move_highlights.return_value = True
        recognizer.infer_white_to_move.return_value = True
        manager = SimpleNamespace(
            puzzle_solver_enabled=False,
            puzzle_solver_always=False,
            puzzle_battle_enabled=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_turn_detector=MagicMock(
                return_value=MagicMock(detect_side_to_move=MagicMock(return_value=None))
            ),
        )

        detected = Manager.detect_puzzle_mode_from_screen(
            manager, np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertTrue(detected)
        self.assertTrue(manager._puzzle_highlight_side_to_move)
        recognizer.recognize.assert_called_once()
        self.assertIsNone(recognizer.recognize.call_args.args[1])

    def test_puzzle_battle_uses_prompt_when_highlights_are_missing(self):
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(
            "7k/8/8/8/8/8/8/KQ6", player_is_white=False
        )
        recognizer.has_last_move_highlights.return_value = False
        manager = SimpleNamespace(
            puzzle_solver_enabled=False,
            puzzle_solver_always=False,
            puzzle_battle_enabled=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_turn_detector=MagicMock(
                return_value=MagicMock(detect_side_to_move=MagicMock(return_value=False))
            ),
        )

        detected = Manager.detect_puzzle_mode_from_screen(
            manager, np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertTrue(detected)
        self.assertIs(manager._puzzle_highlight_side_to_move, False)
        self.assertIs(manager._puzzle_highlight_player_is_white, False)

    def test_puzzle_battle_does_not_guess_turn_without_prompt_or_highlights(self):
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(
            "7k/8/8/8/8/8/8/KQ6", player_is_white=True
        )
        recognizer.has_last_move_highlights.return_value = False
        manager = SimpleNamespace(
            puzzle_solver_enabled=False,
            puzzle_solver_always=False,
            puzzle_battle_enabled=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_turn_detector=MagicMock(
                return_value=MagicMock(detect_side_to_move=MagicMock(return_value=None))
            ),
        )

        detected = Manager.detect_puzzle_mode_from_screen(
            manager, np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertTrue(detected)
        self.assertIsNone(manager._puzzle_highlight_side_to_move)
        self.assertIsNone(manager._puzzle_highlight_player_is_white)

    def test_auto_mouse_can_be_toggled_while_puzzle_mode_is_active(self):
        manager = SimpleNamespace(
            puzzle_mode=True,
            auto_move=True,
            bar_update_counter=7,
        )

        Manager.checkbox_change(manager, False)

        self.assertFalse(manager.auto_move)
        self.assertEqual(manager.bar_update_counter, 0)

    @patch("bot.Manager.cv.imread")
    @patch("bot.Manager.PositionRecognizer")
    def test_puzzle_prompt_sets_orientation_and_initial_turn_without_highlights(
        self, recognizer_class, imread
    ):
        imread.return_value = np.zeros((700, 900, 3), dtype=np.uint8)
        placement = "r3r1k1/pp3ppp/2p5/8/8/5N2/PP3PPP/R3R1K1"
        recognizer_class.return_value.recognize.return_value = self.recognition(
            placement, player_is_white=False
        )
        manager = SimpleNamespace(
            board_coordinates=[(0, 0)], board_height=640, board_width=640
        )

        board, player_is_white = Manager.recognize_position_from_file(
            manager,
            "unused.png",
            requested_player_is_white=None,
            puzzle_side_to_move=False,
        )

        self.assertFalse(player_is_white)
        self.assertFalse(board.getBoard().turn)
        recognizer_class.return_value.recognize.assert_called_once()
        self.assertIs(recognizer_class.return_value.recognize.call_args.args[1], False)
        recognizer_class.infer_white_to_move.assert_not_called()

    @patch("bot.Manager.ImageDetection.has_piece_relocated", return_value=True)
    def test_full_position_confirmation_accepts_an_immediate_puzzle_reply(self, _relocated):
        board = ChessBoard()
        visible = chess.Board()
        visible.push_uci("e2e4")
        visible.push_uci("e7e5")
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(visible.board_fen())
        manager = SimpleNamespace(
            game_stopped=False,
            paused=False,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            player_is_white=True,
            field_Cords={}, field_height=80, field_width=80,
            capture_screen_array=MagicMock(
                return_value=np.zeros((640, 640, 3), dtype=np.uint8)
            ),
            position_recognizer=MagicMock(return_value=recognizer),
            logger=MagicMock(),
        )

        confirmation = Manager.confirm_puzzle_auto_move(
            manager,
            board,
            "e2e4",
            before_screen=np.zeros((640, 640, 3), dtype=np.uint8),
            timeout=1.0,
        )

        self.assertTrue(confirmation.confirmed)
        self.assertEqual(confirmation.opponent_move, "e7e5")

    @patch("bot.Manager.ImageDetection.has_piece_relocated", return_value=True)
    def test_puzzle_confirmation_rejects_a_single_transient_reply_frame(self, _relocated):
        board = ChessBoard()
        expected = board.getBoard().copy(stack=False)
        expected.push_uci("e2e4")
        replied = expected.copy(stack=False)
        replied.push_uci("e7e5")
        recognizer = MagicMock()
        recognizer.recognize.side_effect = [
            self.recognition(replied.board_fen()),
            self.recognition(board.getBoard().board_fen()),
        ]
        manager = SimpleNamespace(
            game_stopped=False,
            paused=False,
            puzzle_battle_enabled=False,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            player_is_white=True,
            field_Cords={}, field_height=80, field_width=80,
            capture_screen_array=MagicMock(
                return_value=np.zeros((640, 640, 3), dtype=np.uint8)
            ),
            position_recognizer=MagicMock(return_value=recognizer),
            logger=MagicMock(),
        )

        with patch("bot.Manager.time.monotonic", side_effect=[0.0, 0.0, 0.0, 2.0]), patch(
            "bot.Manager.time.sleep"
        ):
            confirmation = Manager.confirm_puzzle_auto_move(
                manager,
                board,
                "e2e4",
                before_screen=np.zeros((640, 640, 3), dtype=np.uint8),
                timeout=1.0,
            )

        self.assertFalse(confirmation.confirmed)
        self.assertIsNone(confirmation.opponent_move)

    @patch("bot.Manager.ImageDetection.has_piece_relocated", return_value=False)
    def test_puzzle_confirmation_rejects_stable_recognition_without_pixel_move(
        self, _relocated
    ):
        board = ChessBoard()
        expected = board.getBoard().copy(stack=False)
        expected.push_uci("e2e4")
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(expected.board_fen())
        manager = SimpleNamespace(
            game_stopped=False, paused=False, puzzle_battle_enabled=False,
            board_coordinates=[(0, 0)], board_height=640, board_width=640,
            player_is_white=True, field_Cords={}, field_height=80, field_width=80,
            capture_screen_array=MagicMock(
                return_value=np.zeros((640, 640, 3), dtype=np.uint8)
            ),
            position_recognizer=MagicMock(return_value=recognizer),
            logger=MagicMock(),
        )

        with patch("bot.Manager.time.monotonic", side_effect=[0.0, 0.0, 0.0, 2.0]), patch(
            "bot.Manager.time.sleep"
        ):
            confirmation = Manager.confirm_puzzle_auto_move(
                manager, board, "e2e4",
                before_screen=np.zeros((640, 640, 3), dtype=np.uint8),
                timeout=1.0,
            )

        self.assertFalse(confirmation.confirmed)

    def test_paused_puzzle_confirmation_is_cancelled_not_failed(self):
        manager = SimpleNamespace(game_stopped=False, paused=True)

        confirmation = Manager.confirm_puzzle_auto_move(
            manager,
            ChessBoard(),
            "e2e4",
            before_screen=np.zeros((640, 640, 3), dtype=np.uint8),
        )

        self.assertTrue(confirmation.cancelled)
        self.assertFalse(confirmation.confirmed)

    @patch("bot.Manager.ImageDetection.has_piece_relocated", return_value=True)
    def test_puzzle_confirmation_accepts_an_instant_next_battle_board(self, _relocated):
        next_puzzle = PuzzleBattlePosition(
            board=chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 0 1"),
            player_is_white=True,
        )
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(
            next_puzzle.board.board_fen()
        )
        manager = SimpleNamespace(
            game_stopped=False,
            paused=False,
            puzzle_battle_enabled=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            player_is_white=True,
            field_Cords={}, field_height=80, field_width=80,
            capture_screen_array=MagicMock(
                return_value=np.zeros((640, 640, 3), dtype=np.uint8)
            ),
            position_recognizer=MagicMock(return_value=recognizer),
            observe_puzzle_battle_position=MagicMock(return_value=next_puzzle),
            puzzle_battle_failed=MagicMock(return_value=False),
            logger=MagicMock(),
        )

        confirmation = Manager.confirm_puzzle_auto_move(
            manager,
            ChessBoard(),
            "e2e4",
            before_screen=np.zeros((640, 640, 3), dtype=np.uint8),
            timeout=1.0,
        )

        self.assertTrue(confirmation.confirmed)
        self.assertIs(confirmation.next_puzzle, next_puzzle)

    @patch("bot.Manager.ImageDetection.has_piece_relocated", return_value=True)
    def test_puzzle_confirmation_stops_on_repeated_wrong_move_feedback(self, _relocated):
        board = ChessBoard()
        expected = board.getBoard().copy(stack=False)
        expected.push_uci("e2e4")
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(expected.board_fen())
        manager = SimpleNamespace(
            game_stopped=False,
            paused=False,
            puzzle_battle_enabled=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            player_is_white=True,
            field_Cords={}, field_height=80, field_width=80,
            capture_screen_array=MagicMock(
                return_value=np.zeros((640, 640, 3), dtype=np.uint8)
            ),
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_battle_failed=MagicMock(side_effect=[False, True]),
            logger=MagicMock(),
        )

        confirmation = Manager.confirm_puzzle_auto_move(
            manager,
            board,
            "e2e4",
            before_screen=np.zeros((640, 640, 3), dtype=np.uint8),
            timeout=1.0,
        )

        self.assertFalse(confirmation.confirmed)
        self.assertTrue(confirmation.failed)

    @patch("bot.Manager.ImageDetection.has_piece_relocated", return_value=True)
    def test_correct_retry_ignores_lingering_old_failure_card(self, _relocated):
        board = ChessBoard()
        expected = board.getBoard().copy(stack=False)
        expected.push_uci("e2e4")
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(expected.board_fen())
        result_detector = MagicMock()
        result_detector.detect_result.return_value = "failed"
        manager = SimpleNamespace(
            game_stopped=False,
            paused=False,
            puzzle_battle_enabled=False,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            player_is_white=True,
            field_Cords={}, field_height=80, field_width=80,
            capture_screen_array=MagicMock(
                return_value=np.zeros((640, 640, 3), dtype=np.uint8)
            ),
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_result_detector=MagicMock(return_value=result_detector),
            puzzle_wrong_marker_visible=MagicMock(return_value=False),
            puzzle_battle_failed=MagicMock(return_value=False),
            logger=MagicMock(),
        )

        confirmation = Manager.confirm_puzzle_auto_move(
            manager,
            board,
            "e2e4",
            before_screen=np.zeros((640, 640, 3), dtype=np.uint8),
            timeout=1.0,
        )

        self.assertTrue(confirmation.confirmed)
        self.assertFalse(confirmation.failed)

    def test_fresh_failure_card_rejects_move_when_red_marker_is_missed(self):
        board = ChessBoard()
        result_detector = MagicMock()
        result_detector.detect_result.side_effect = [None, "failed"]
        manager = SimpleNamespace(
            game_stopped=False, paused=False, puzzle_battle_enabled=False,
            board_coordinates=[(0, 0)], board_height=640, board_width=640,
            player_is_white=True,
            field_Cords={}, field_height=80, field_width=80,
            capture_screen_array=MagicMock(
                return_value=np.zeros((640, 640, 3), dtype=np.uint8)
            ),
            position_recognizer=MagicMock(),
            puzzle_result_detector=MagicMock(return_value=result_detector),
            puzzle_wrong_marker_visible=MagicMock(return_value=False),
            logger=MagicMock(),
        )

        confirmation = Manager.confirm_puzzle_auto_move(
            manager, board, "e2e4",
            before_screen=np.zeros((640, 640, 3), dtype=np.uint8),
            timeout=0.5,
        )

        self.assertFalse(confirmation.confirmed)
        self.assertTrue(confirmation.failed)

    @patch("bot.Manager.ImageDetection.has_piece_relocated", return_value=True)
    def test_move_then_original_board_is_treated_as_rejected_puzzle_move(
        self, _relocated
    ):
        board = ChessBoard()
        expected = board.getBoard().copy(stack=False)
        expected.push_uci("e2e4")
        placements = [
            expected.board_fen(), expected.board_fen(),
            board.getBoard().board_fen(), board.getBoard().board_fen(),
        ]
        recognizer = MagicMock()
        recognizer.recognize.side_effect = lambda *_args: self.recognition(
            placements.pop(0) if len(placements) > 1 else placements[0]
        )
        manager = SimpleNamespace(
            game_stopped=False,
            paused=False,
            puzzle_battle_enabled=False,
            board_coordinates=[(0, 0)], board_height=640, board_width=640,
            player_is_white=True,
            field_Cords={}, field_height=80, field_width=80,
            capture_screen_array=MagicMock(
                return_value=np.zeros((640, 640, 3), dtype=np.uint8)
            ),
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_battle_failed=MagicMock(return_value=False),
            logger=MagicMock(),
        )

        confirmation = Manager.confirm_puzzle_auto_move(
            manager, board, "e2e4",
            before_screen=np.zeros((640, 640, 3), dtype=np.uint8),
            timeout=0.5,
        )

        self.assertFalse(confirmation.confirmed)
        self.assertTrue(confirmation.failed)

    @patch("bot.Manager.ImageDetection.has_piece_relocated", return_value=True)
    def test_persistent_failure_card_rejects_move_left_on_destination(
        self, _relocated
    ):
        board = ChessBoard()
        expected = board.getBoard().copy(stack=False)
        expected.push_uci("e2e4")
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(expected.board_fen())
        result_detector = MagicMock()
        result_detector.detect_result.return_value = "failed"
        manager = SimpleNamespace(
            game_stopped=False, paused=False, puzzle_battle_enabled=False,
            board_coordinates=[(0, 0)], board_height=640, board_width=640,
            player_is_white=True,
            field_Cords={}, field_height=80, field_width=80,
            capture_screen_array=MagicMock(
                return_value=np.zeros((640, 640, 3), dtype=np.uint8)
            ),
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_result_detector=MagicMock(return_value=result_detector),
            puzzle_wrong_marker_visible=MagicMock(return_value=True),
            puzzle_battle_failed=MagicMock(return_value=False),
            logger=MagicMock(),
        )

        confirmation = Manager.confirm_puzzle_auto_move(
            manager, board, "e2e4",
            before_screen=np.zeros((640, 640, 3), dtype=np.uint8),
            timeout=1.0,
        )

        self.assertFalse(confirmation.confirmed)
        self.assertTrue(confirmation.failed)

    def test_fresh_wrong_marker_wins_even_when_board_recognition_is_unreliable(self):
        board = ChessBoard()
        unreliable = self.recognition(board.getBoard().board_fen())
        unreliable = RecognitionResult(
            placement=unreliable.placement,
            confidences=(0.2,) * 64,
            minimum_confidence=0.2,
            mean_confidence=0.2,
            is_plausible=True,
            player_is_white=True,
        )
        recognizer = MagicMock()
        recognizer.recognize.return_value = unreliable
        manager = SimpleNamespace(
            game_stopped=False, paused=False, puzzle_battle_enabled=False,
            board_coordinates=[(0, 0)], board_height=640, board_width=640,
            player_is_white=True,
            field_Cords={}, field_height=80, field_width=80,
            capture_screen_array=MagicMock(
                return_value=np.zeros((640, 640, 3), dtype=np.uint8)
            ),
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_wrong_marker_visible=MagicMock(return_value=True),
            puzzle_battle_failed=MagicMock(return_value=False),
            logger=MagicMock(),
        )

        confirmation = Manager.confirm_puzzle_auto_move(
            manager, board, "e2e4",
            before_screen=np.zeros((640, 640, 3), dtype=np.uint8),
            timeout=0.2,
        )

        self.assertTrue(confirmation.failed)
        recognizer.recognize.assert_not_called()

    def test_puzzle_finishes_only_after_positive_solved_evidence(self):
        result_detector = MagicMock()
        result_detector.detect_result.return_value = "solved"
        manager = SimpleNamespace(
            puzzle_mode=True,
            _puzzle_wait_started=10.0,
            player_is_white=True,
            puzzle_result_detector=MagicMock(return_value=result_detector),
            board_coordinates=[(0, 0)],
            board_width=640,
            board_height=640,
        )
        board = ChessBoard()
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        first = Manager.puzzle_result_if_finished(
            manager, board.getBoard(), screen, now=18.1
        )
        result = Manager.puzzle_result_if_finished(
            manager, board.getBoard(), screen, now=18.2
        )

        self.assertIsNone(first)
        self.assertEqual(result.outcome, "win")
        self.assertEqual(result.reason, "puzzle_solved")
        self.assertEqual(result.source, "puzzle")

    def test_puzzle_battle_does_not_end_when_one_puzzle_is_solved(self):
        result_detector = MagicMock()
        result_detector.detect_result.return_value = "solved"
        manager = SimpleNamespace(
            puzzle_mode=True,
            puzzle_battle_enabled=True,
            _puzzle_wait_started=10.0,
            player_is_white=True,
            puzzle_result_detector=MagicMock(return_value=result_detector),
            board_coordinates=[(0, 0)],
            board_width=640,
            board_height=640,
        )

        result = Manager.puzzle_result_if_finished(
            manager,
            ChessBoard().getBoard(),
            np.zeros((640, 640, 3), dtype=np.uint8),
            now=20.0,
        )

        self.assertIsNone(result)
        result_detector.detect_result.assert_called_once()

    def test_puzzle_battle_stops_after_repeated_wrong_move_feedback(self):
        result_detector = MagicMock()
        result_detector.detect_result.return_value = "failed"
        manager = SimpleNamespace(
            puzzle_battle_enabled=True,
            _puzzle_battle_failure_hits=0,
            puzzle_result_detector=MagicMock(return_value=result_detector),
            board_coordinates=[(0, 0)],
            board_width=640,
            board_height=640,
        )
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        first = Manager.puzzle_battle_failed(manager, screen)
        second = Manager.puzzle_battle_failed(manager, screen)

        self.assertFalse(first)
        self.assertTrue(second)

    def test_puzzle_battle_accepts_new_position_only_after_two_stable_frames(self):
        placement = "7k/8/8/8/8/8/8/KQ6"
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(placement)
        recognizer.infer_white_to_move.return_value = True
        manager = SimpleNamespace(
            puzzle_battle_enabled=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_turn_detector=MagicMock(),
            _puzzle_battle_candidate=None,
            _puzzle_battle_candidate_hits=0,
            logger=MagicMock(),
        )
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        first = Manager.observe_puzzle_battle_position(
            manager, screen, chess.Board()
        )
        second = Manager.observe_puzzle_battle_position(
            manager, screen, chess.Board()
        )

        self.assertIsNone(first)
        self.assertIsInstance(second, PuzzleBattlePosition)
        self.assertEqual(second.board.board_fen(), placement)
        self.assertTrue(second.player_is_white)

    def test_puzzle_battle_transition_waits_without_turn_markers(self):
        placement = "7k/8/8/8/8/8/8/KQ6"
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(
            placement, player_is_white=True
        )
        recognizer.infer_white_to_move.return_value = None
        turn_detector = MagicMock()
        turn_detector.detect_side_to_move.return_value = None
        manager = SimpleNamespace(
            puzzle_battle_enabled=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_turn_detector=MagicMock(return_value=turn_detector),
            _puzzle_battle_candidate=None,
            _puzzle_battle_candidate_hits=0,
            logger=MagicMock(),
        )
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        first = Manager.observe_puzzle_battle_position(
            manager, screen, chess.Board()
        )
        second = Manager.observe_puzzle_battle_position(
            manager, screen, chess.Board()
        )

        self.assertIsNone(first)
        self.assertIsNone(second)
        self.assertIsNone(manager._puzzle_battle_candidate)

    def test_puzzle_battle_rechecks_sparse_board_in_prompt_orientation(self):
        wrong_orientation = "7K/k7/8/8/8/8/8/8"
        black_orientation = "8/8/8/8/8/8/7k/K7"
        recognizer = MagicMock()

        def recognize(_board_image, player_is_white):
            if player_is_white is False:
                return self.recognition(
                    black_orientation, player_is_white=False
                )
            return self.recognition(wrong_orientation, player_is_white=True)

        recognizer.recognize.side_effect = recognize
        turn_detector = MagicMock()
        turn_detector.detect_side_to_move.return_value = False
        manager = SimpleNamespace(
            puzzle_battle_enabled=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_turn_detector=MagicMock(return_value=turn_detector),
            _puzzle_battle_candidate=None,
            _puzzle_battle_candidate_hits=0,
            logger=MagicMock(),
        )
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        first = Manager.observe_puzzle_battle_position(
            manager, screen, chess.Board()
        )
        second = Manager.observe_puzzle_battle_position(
            manager, screen, chess.Board()
        )

        self.assertIsNone(first)
        self.assertIsInstance(second, PuzzleBattlePosition)
        self.assertFalse(second.player_is_white)
        self.assertEqual(second.board.board_fen(), black_orientation)
        self.assertTrue(any(call.args[1] is False for call in recognizer.recognize.call_args_list))

    def test_puzzle_battle_does_not_mistake_a_legal_reply_for_a_new_puzzle(self):
        current = chess.Board()
        after_reply = current.copy(stack=False)
        after_reply.push_uci("e2e4")
        recognizer = MagicMock()
        recognizer.recognize.return_value = self.recognition(after_reply.board_fen())
        manager = SimpleNamespace(
            puzzle_battle_enabled=True,
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            position_recognizer=MagicMock(return_value=recognizer),
            puzzle_turn_detector=MagicMock(),
            _puzzle_battle_candidate=None,
            _puzzle_battle_candidate_hits=0,
            logger=MagicMock(),
        )

        observed = Manager.observe_puzzle_battle_position(
            manager, np.zeros((640, 640, 3), dtype=np.uint8), current
        )

        self.assertIsNone(observed)
        recognizer.infer_white_to_move.assert_not_called()

    def test_activating_next_battle_puzzle_replaces_board_and_orientation(self):
        position = PuzzleBattlePosition(
            board=chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 0 1"),
            player_is_white=True,
        )
        manager = SimpleNamespace(
            board_coordinates=[(100, 50)],
            field_width=80,
            field_height=80,
            player_is_white=False,
            locked_player_is_white=False,
            player_colour_is_automatic=True,
            _puzzle_battle_candidate=("old", False),
            _puzzle_battle_candidate_hits=2,
            _puzzle_wait_started=1.0,
            _puzzle_result_signature="solved",
            _puzzle_result_hits=2,
            pending_resync=(None,),
            auto_move_failures=1,
            first_move=False,
            myturn=False,
            puzzle_battle_count=0,
            board_state_changed=SimpleNamespace(emit=MagicMock()),
            player_color_detected=SimpleNamespace(emit=MagicMock()),
            write_label=SimpleNamespace(emit=MagicMock()),
            reasoning_update=SimpleNamespace(emit=MagicMock()),
            language="en",
            logger=MagicMock(),
        )
        chess_board = ChessBoard()

        Manager.activate_puzzle_battle_position(manager, chess_board, position)

        self.assertEqual(chess_board.getBoard().board_fen(), position.board.board_fen())
        self.assertTrue(manager.player_is_white)
        self.assertTrue(manager.myturn)
        self.assertEqual(manager.field_Cords["a8"], [140, 90])
        self.assertEqual(manager.puzzle_battle_count, 1)
        self.assertIsNone(manager.pending_resync)

    def test_stable_position_without_result_message_keeps_waiting(self):
        result_detector = MagicMock()
        result_detector.detect_result.return_value = None
        manager = SimpleNamespace(
            puzzle_mode=True,
            _puzzle_wait_started=10.0,
            player_is_white=True,
            puzzle_result_detector=MagicMock(return_value=result_detector),
            board_coordinates=[(0, 0)],
            board_width=640,
            board_height=640,
        )

        result = Manager.puzzle_result_if_finished(
            manager,
            ChessBoard().getBoard(),
            np.zeros((640, 640, 3), dtype=np.uint8),
            now=100.0,
        )

        self.assertIsNone(result)

    def test_waits_until_the_puzzle_turn_prompt_is_visible(self):
        detector = MagicMock()
        detector.detect_side_to_move.side_effect = [None, False]
        manager = SimpleNamespace(
            puzzle_mode=True,
            game_stopped=False,
            board_coordinates=[(0, 0)],
            board_width=640,
            board_height=640,
            puzzle_turn_detector=MagicMock(return_value=detector),
            capture_screen_array=MagicMock(
                return_value=np.ones((700, 900, 3), dtype=np.uint8)
            ),
            write_label=SimpleNamespace(emit=MagicMock()),
        )

        with patch("bot.Manager.time.sleep"), patch(
            "bot.Manager.time.monotonic", side_effect=[0.0, 0.1]
        ):
            side, ready_screen = Manager.wait_for_puzzle_side(
                manager,
                initial_screen=np.zeros((700, 900, 3), dtype=np.uint8),
                timeout=2.0,
            )

        self.assertFalse(side)
        self.assertEqual(ready_screen[0, 0, 0], 1)
        manager.write_label.emit.assert_called()

    def test_default_puzzle_prompt_wait_is_bounded_so_ui_can_recover(self):
        timeout = inspect.signature(Manager.wait_for_puzzle_side).parameters[
            "timeout"
        ].default

        self.assertIsNotNone(timeout)
        self.assertLessEqual(timeout, 8.0)

        detector = MagicMock()
        detector.detect_side_to_move.return_value = None
        manager = SimpleNamespace(
            puzzle_mode=True,
            game_stopped=False,
            board_coordinates=[(0, 0)],
            board_width=640,
            board_height=640,
            puzzle_turn_detector=MagicMock(return_value=detector),
            capture_screen_array=MagicMock(),
            write_label=SimpleNamespace(emit=MagicMock()),
        )
        with patch("bot.Manager.time.monotonic", side_effect=[0.0, 6.0]):
            with self.assertRaisesRegex(ValueError, "side-to-move prompt"):
                Manager.wait_for_puzzle_side(
                    manager,
                    initial_screen=np.zeros((700, 900, 3), dtype=np.uint8),
                )


if __name__ == "__main__":
    unittest.main()
