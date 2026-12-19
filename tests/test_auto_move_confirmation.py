import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import chess
import numpy as np
from types import SimpleNamespace

from PyQt5.QtCore import QObject, pyqtSignal

from bot.ChessBoard import ChessBoard
from bot.GameEndDetector import GameResult
from bot.Manager import Manager
from bot.PositionRecognizer import RecognitionResult
from bot.PuzzleMode import PuzzleBattlePosition, PuzzleMoveConfirmation


class FakeParent(QObject):
    stopped = pyqtSignal()
    automatic_move_change = pyqtSignal(bool)


class FakeLogger:
    def info(self, message):
        pass

    def error(self, message):
        pass

    def warning(self, message):
        pass


class FakeEngine:
    def __init__(self):
        self.retry_calls = []

    def get_best_move(self, board):
        return "e2e4"

    def get_retry_puzzle_move(self, board, rejected_moves, retry_count=1):
        self.retry_calls.append((set(rejected_moves), retry_count))
        return "d2d4" if "e2e4" in rejected_moves else "e2e4"


class WrongColorEngine:
    def get_best_move(self, board):
        return "b6e3"


class IllegalCheckEngine:
    def get_best_move(self, board):
        return "f2h1"


class KnightPromotionEngine:
    def get_best_move(self, board):
        return "a7a8n"


class CastlingEngine:
    def get_best_move(self, board):
        return "e1g1"


class DeferredExecutor:
    def __init__(self):
        self.submissions = []

    def submit(self, function, *args):
        self.submissions.append((function, args))


class ShutdownRecorder:
    def __init__(self):
        self.calls = []

    def shutdown(self, **kwargs):
        self.calls.append(kwargs)


class AutoMoveConfirmationTests(unittest.TestCase):
    def make_manager(self):
        manager = Manager(FakeParent(), FakeLogger(), True, [(0, 0)], 80, 80, 640, 640)
        manager.field_Cords = {"e2": [100, 100], "e4": [100, 300]}
        manager.myturn = True
        manager.screen_position_matches = MagicMock(return_value=True)
        return manager

    @patch("bot.Manager.MouseControl")
    def test_failed_click_keeps_fen_and_players_turn(self, mouse_control):
        manager = self.make_manager()
        board = ChessBoard()
        original_fen = board.getFen()

        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager, "confirm_auto_move", return_value=False
        ), patch.object(
            manager, "capture_screen_array", return_value=np.zeros((640, 640, 3), dtype=np.uint8)
        ):
            result = manager.bot_Turn(FakeEngine(), board, "xxx")

        self.assertIsNone(result)
        self.assertTrue(manager.myturn)
        self.assertEqual(board.getFen(), original_fen)
        self.assertFalse(manager.game_stopped)

    @patch("bot.Manager.MouseControl")
    def test_puzzle_battle_confirmation_failures_request_recovery_without_stopping(
        self, mouse_control
    ):
        manager = self.make_manager()
        manager.puzzle_mode = True
        manager.puzzle_battle_enabled = True
        manager.auto_move_failures = 0
        board = ChessBoard()

        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager,
            "confirm_puzzle_auto_move",
            return_value=PuzzleMoveConfirmation(False),
        ), patch.object(
            manager,
            "capture_screen_array",
            return_value=np.zeros((640, 640, 3), dtype=np.uint8),
        ):
            result = manager.bot_Turn(FakeEngine(), board, "xxx")

        self.assertIsNone(result)
        self.assertFalse(manager.game_stopped)
        self.assertEqual(manager.pending_resync, (None,))
        self.assertEqual(manager.auto_move_failures, 0)

    def test_failed_puzzle_battle_resync_is_deferred_without_stopping(self):
        manager = self.make_manager()
        manager.puzzle_battle_enabled = True
        manager.pending_resync = (None,)
        manager.auto_move_failures = 2

        deferred = manager._defer_failed_puzzle_battle_resync()

        self.assertTrue(deferred)
        self.assertFalse(manager.game_stopped)
        self.assertEqual(manager.pending_resync, (None,))
        self.assertEqual(manager.auto_move_failures, 0)

    def test_battle_recovery_requires_two_exact_frames_for_unchanged_board(self):
        manager = self.make_manager()
        manager.puzzle_battle_enabled = True
        manager.player_is_white = True
        manager.pending_resync = (None,)
        board = ChessBoard()
        manager.observe_puzzle_battle_position = MagicMock(return_value=None)
        recognizer = MagicMock()
        recognizer.recognize.return_value = RecognitionResult(
            placement=board.getBoard().board_fen(),
            confidences=(0.99,) * 64,
            minimum_confidence=0.99,
            mean_confidence=0.99,
            is_plausible=True,
            player_is_white=True,
        )
        manager.position_recognizer = MagicMock(return_value=recognizer)
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        self.assertFalse(manager._recover_puzzle_battle_state(board, screen))
        self.assertTrue(manager._recover_puzzle_battle_state(board, screen))
        self.assertIsNone(manager.pending_resync)

    def test_battle_recovery_activates_new_position_with_its_orientation(self):
        manager = self.make_manager()
        manager.puzzle_battle_enabled = True
        manager.player_is_white = True
        manager.pending_resync = (None,)
        board = ChessBoard()
        new_board = chess.Board("4k3/8/8/8/8/8/8/4K3 b - - 0 1")
        manager.observe_puzzle_battle_position = MagicMock(
            return_value=PuzzleBattlePosition(new_board, False)
        )

        recovered = manager._recover_puzzle_battle_state(
            board, np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertTrue(recovered)
        self.assertFalse(manager.player_is_white)
        self.assertEqual(board.getBoard().board_fen(), new_board.board_fen())

    @patch("bot.Manager.MouseControl")
    def test_puzzle_mode_applies_an_immediate_automatic_reply(self, mouse_control):
        manager = self.make_manager()
        manager.puzzle_mode = True
        board = ChessBoard()
        opponent_moves = []
        manager.opponent_move_update.connect(opponent_moves.append)

        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager,
            "confirm_puzzle_auto_move",
            return_value=PuzzleMoveConfirmation(True, "e7e5"),
        ), patch.object(
            manager,
            "capture_screen_array",
            return_value=np.zeros((640, 640, 3), dtype=np.uint8),
        ):
            result = manager.bot_Turn(FakeEngine(), board, "xxx")

        self.assertEqual(result, "e2e4")
        self.assertEqual(board.getBoard().peek().uci(), "e7e5")
        self.assertTrue(manager.myturn)
        self.assertEqual(opponent_moves, ["e7e5"])

    @patch("bot.Manager.MouseControl")
    def test_single_puzzle_wrong_feedback_remembers_move_without_ending(self, mouse_control):
        manager = self.make_manager()
        manager.puzzle_mode = True
        manager.puzzle_battle_enabled = False
        board = ChessBoard()

        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager,
            "confirm_puzzle_auto_move",
            return_value=PuzzleMoveConfirmation(False, failed=True),
        ), patch.object(
            manager, "capture_screen_array",
            return_value=np.zeros((640, 640, 3), dtype=np.uint8),
        ):
            move = manager.bot_Turn(FakeEngine(), board, "xxx")

        self.assertIsNone(move)
        self.assertTrue(manager.game_running)
        self.assertFalse(manager._game_result_emitted)
        rejected = manager._puzzle_rejected_moves[manager._puzzle_position_key(board.getBoard())]
        self.assertEqual(rejected, {"e2e4"})
        self.assertTrue(manager._puzzle_retry_waiting)

    def test_retry_uses_board_reset_even_while_old_wrong_card_remains(self):
        manager = self.make_manager()
        manager.puzzle_mode = True
        manager._puzzle_retry_waiting = True
        manager.paused = True
        board = ChessBoard()
        detector = MagicMock()
        detector.detect_result.return_value = "failed"
        manager.puzzle_result_detector = MagicMock(return_value=detector)
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        with patch.object(manager, "capture_screen_array", return_value=screen):
            self.assertIsNone(manager.bot_Turn(FakeEngine(), board, "xxx"))
            self.assertTrue(manager._puzzle_retry_waiting)
            self.assertIsNone(manager.bot_Turn(FakeEngine(), board, "xxx"))

        self.assertFalse(manager._puzzle_retry_waiting)

    @patch("bot.Manager.MouseControl")
    def test_successful_retry_clears_rejected_move_memory(self, mouse_control):
        manager = self.make_manager()
        manager.puzzle_mode = True
        manager.field_Cords.update({"d2": [180, 100], "d4": [180, 300]})
        board = ChessBoard()
        key = manager._puzzle_position_key(board.getBoard())
        manager._puzzle_rejected_moves[key] = {"e2e4"}
        engine = FakeEngine()

        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager, "confirm_puzzle_auto_move",
            return_value=PuzzleMoveConfirmation(True, "d7d5"),
        ), patch.object(
            manager, "capture_screen_array",
            return_value=np.zeros((640, 640, 3), dtype=np.uint8),
        ):
            result = manager.bot_Turn(engine, board, "xxx")

        self.assertEqual(result, "d2d4")
        self.assertNotIn(key, manager._puzzle_rejected_moves)
        self.assertEqual(engine.retry_calls, [({"e2e4"}, 1)])

    def test_promotion_menu_coordinates_select_the_engine_piece(self):
        field_coordinates = {"a8": [100, 100], "a1": [100, 660]}
        expected_top = {"q": 100, "n": 180, "r": 260, "b": 340}
        expected_bottom = {"q": 660, "n": 580, "r": 500, "b": 420}

        for piece, expected_y in expected_top.items():
            with self.subTest(edge="top", piece=piece):
                self.assertEqual(
                    Manager.promotion_menu_coordinates(
                        f"a7a8{piece}", field_coordinates, 80, [(60, 60)], 640
                    ),
                    (100, expected_y),
                )
        for piece, expected_y in expected_bottom.items():
            with self.subTest(edge="bottom", piece=piece):
                self.assertEqual(
                    Manager.promotion_menu_coordinates(
                        f"a2a1{piece}", field_coordinates, 80, [(60, 60)], 640
                    ),
                    (100, expected_y),
                )

    def test_detects_fresh_red_wrong_marker_at_move_destination(self):
        manager = self.make_manager()
        screen = np.zeros((640, 640, 3), dtype=np.uint8)
        before = np.zeros_like(screen)
        # Chess.com's X badge is offset toward a square corner.
        import cv2 as cv
        cv.circle(screen, (130, 270), 10, (0, 0, 255), thickness=-1)

        self.assertTrue(
            manager.puzzle_wrong_marker_visible(screen, "e2e4", before)
        )
        self.assertFalse(
            manager.puzzle_wrong_marker_visible(screen, "e2e4", screen.copy())
        )

    @patch("bot.Manager.MouseControl")
    def test_unconfirmed_regular_puzzle_move_resyncs_before_retry(
        self, mouse_control
    ):
        manager = self.make_manager()
        manager.puzzle_mode = True
        manager.puzzle_battle_enabled = False
        board = ChessBoard()

        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager, "confirm_puzzle_auto_move",
            return_value=PuzzleMoveConfirmation(False),
        ), patch.object(
            manager, "capture_screen_array",
            return_value=np.zeros((640, 640, 3), dtype=np.uint8),
        ):
            result = manager.bot_Turn(FakeEngine(), board, "xxx")

        self.assertIsNone(result)
        self.assertFalse(manager.game_stopped)
        self.assertEqual(manager.auto_move_failures, 0)
        self.assertEqual(manager.pending_resync, (None,))

    @patch("bot.Manager.MouseControl")
    def test_auto_move_clicks_the_requested_promotion_piece(self, mouse_control):
        manager = self.make_manager()
        manager.field_Cords = {"a7": [100, 180], "a8": [100, 100]}
        manager.board_coordinates = [(60, 60)]
        manager.board_height = 640
        manager.field_height = 80
        board = ChessBoard("7k/P7/8/8/8/8/8/7K w - - 0 1")

        before_screen = np.zeros((700, 700, 3), dtype=np.uint8)
        menu_screen = np.full((700, 700, 3), 255, dtype=np.uint8)
        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager, "confirm_auto_move", return_value=True
        ), patch.object(
            manager,
            "capture_screen_array",
            side_effect=[before_screen, menu_screen],
        ), patch("bot.Manager.time.sleep"):
            result = manager.bot_Turn(KnightPromotionEngine(), board, "xxx")

        self.assertEqual(result, "a7a8n")
        self.assertEqual(
            [call.args for call in mouse_control.return_value.mousePos.call_args_list],
            [(100, 180), (100, 100), (100, 180)],
        )
        self.assertEqual(mouse_control.return_value.mouseClick.call_count, 3)

    def test_waits_until_the_promotion_menu_is_visible(self):
        manager = self.make_manager()
        manager.field_Cords = {"a8": [100, 100]}
        manager.board_coordinates = [(60, 60)]
        manager.board_height = 640
        manager.field_height = 80
        manager.field_width = 80
        before = np.zeros((700, 700, 3), dtype=np.uint8)
        unchanged = before.copy()
        visible = before.copy()
        visible[220:380, 60:140] = 255
        manager.capture_screen_array = MagicMock(
            side_effect=[unchanged, visible]
        )

        with patch("bot.Manager.time.sleep"):
            detected = manager.wait_for_promotion_menu(
                "a7a8n", before, timeout=0.2
            )

        self.assertTrue(detected)
        self.assertEqual(manager.capture_screen_array.call_count, 2)

    def test_underpromotion_confirmation_uses_the_promoted_board_position(self):
        manager = self.make_manager()
        board = ChessBoard("7k/P7/8/8/8/8/8/7K w - - 0 1")
        screen = np.zeros((700, 700, 3), dtype=np.uint8)
        manager.capture_screen_array = MagicMock(return_value=screen)
        manager.detect_move = MagicMock(return_value="a7a8q")
        manager.screen_position_matches = MagicMock(return_value=True)

        with patch("bot.Manager.time.sleep"):
            confirmed = manager.confirm_auto_move(
                board, "a7a8n", before_screen=screen, timeout=0.01
            )

        self.assertTrue(confirmed)
        manager.detect_move.assert_not_called()
        promoted_board = manager.screen_position_matches.call_args.args[0]
        self.assertEqual(promoted_board.piece_at(chess.A8), chess.Piece(chess.KNIGHT, chess.WHITE))

    def test_manual_puzzle_move_starts_waiting_for_the_result_card(self):
        manager = self.make_manager()
        manager.puzzle_mode = True
        manager.auto_move = False
        manager.first_move = False
        board = ChessBoard()

        with patch.object(manager, "detect_move", return_value="e2e4"), patch(
            "bot.Manager.time.monotonic", return_value=42.0
        ):
            result = manager.bot_Turn(FakeEngine(), board, "xxx")

        self.assertEqual(result, "e2e4")
        self.assertEqual(manager._puzzle_wait_started, 42.0)

    @patch("bot.Manager.MouseControl")
    def test_end_modal_during_move_delay_is_not_treated_as_resync_failure(
        self, mouse_control
    ):
        manager = self.make_manager()
        board = ChessBoard()
        screen = np.zeros((640, 640, 3), dtype=np.uint8)
        result = GameResult("loss", "checkmate", False, "overlay")
        manager.screen_position_matches = MagicMock(side_effect=[True, False])
        manager._poll_game_end_overlay = MagicMock(return_value=result)

        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager, "capture_screen_array", return_value=screen
        ):
            move = manager.bot_Turn(FakeEngine(), board, "xxx")

        self.assertIsNone(move)
        self.assertIsNone(manager.pending_resync)
        self.assertFalse(manager.game_running)
        mouse_control.assert_not_called()

    @patch("bot.Manager.MouseControl")
    def test_transient_board_frame_after_delay_is_rechecked_before_resync(
        self, mouse_control
    ):
        manager = self.make_manager()
        board = ChessBoard()
        screen = np.zeros((640, 640, 3), dtype=np.uint8)
        manager.screen_position_matches = MagicMock(
            side_effect=[True, False, True]
        )

        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager, "capture_screen_array", return_value=screen
        ), patch.object(
            manager, "confirm_auto_move", return_value=True
        ), patch.object(
            manager, "_poll_game_end_overlay", return_value=None
        ), patch("bot.Manager.time.sleep"):
            move = manager.bot_Turn(FakeEngine(), board, "xxx")

        self.assertEqual(move, "e2e4")
        self.assertIsNone(manager.pending_resync)
        self.assertEqual(manager.screen_position_matches.call_count, 3)

    @patch("bot.Manager.MouseControl")
    def test_confirmed_click_commits_move_and_changes_turn(self, mouse_control):
        manager = self.make_manager()
        board = ChessBoard()
        displayed_moves = []
        manager.bot_move_update.connect(displayed_moves.append)

        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager, "confirm_auto_move", return_value=True
        ), patch.object(
            manager, "capture_screen_array", return_value=np.zeros((640, 640, 3), dtype=np.uint8)
        ):
            result = manager.bot_Turn(FakeEngine(), board, "xxx")

        self.assertEqual(result, "e2e4")
        self.assertFalse(manager.myturn)
        self.assertEqual(board.getBoard().peek().uci(), "e2e4")
        self.assertEqual(displayed_moves, ["e2e4"])

    @patch("bot.Manager.MouseControl")
    def test_castling_changes_state_only_after_visible_confirmation(self, mouse_control):
        fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
        manager = self.make_manager()
        manager.puzzle_mode = True
        manager.field_Cords = {"e1": [100, 580], "g1": [260, 580]}
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        rejected_board = ChessBoard(fen)
        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager,
            "confirm_puzzle_auto_move",
            return_value=PuzzleMoveConfirmation(False),
        ), patch.object(manager, "capture_screen_array", return_value=screen):
            rejected = manager.bot_Turn(CastlingEngine(), rejected_board, "xxx")

        self.assertIsNone(rejected)
        self.assertEqual(rejected_board.getFen(), fen)

        manager.auto_move_failures = 0
        manager.myturn = True
        confirmed_board = ChessBoard(fen)
        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager,
            "confirm_puzzle_auto_move",
            return_value=PuzzleMoveConfirmation(True),
        ), patch.object(manager, "capture_screen_array", return_value=screen):
            confirmed = manager.bot_Turn(CastlingEngine(), confirmed_board, "xxx")

        self.assertEqual(confirmed, "e1g1")
        self.assertEqual(
            confirmed_board.getBoard().piece_at(chess.G1),
            chess.Piece(chess.KING, chess.WHITE),
        )
        self.assertEqual(
            confirmed_board.getBoard().piece_at(chess.F1),
            chess.Piece(chess.ROOK, chess.WHITE),
        )

    def test_confirmation_waits_for_expected_visible_move(self):
        manager = self.make_manager()
        board = ChessBoard()
        screen = np.zeros((640, 640, 3), dtype=np.uint8)
        manager.capture_screen_array = MagicMock(return_value=screen)
        manager.detect_move = MagicMock(side_effect=[None, "e2e4", "e2e4"])

        with patch("bot.Manager.time.sleep"), patch(
            "bot.Manager.ImageDetection.has_piece_relocated", return_value=True
        ):
            self.assertTrue(
                manager.confirm_auto_move(board, "e2e4", before_screen=screen, timeout=1.0)
            )

    def test_pause_interrupts_delay_and_resume_requests_resync(self):
        manager = self.make_manager()
        manager.lock_player_colour(True)

        manager.set_paused(True)

        self.assertTrue(manager.paused)
        self.assertFalse(manager.wait_before_auto_move())
        self.assertFalse(manager.game_stopped)
        self.assertIsNone(manager.pending_resync)

        manager.set_paused(False)

        self.assertFalse(manager.paused)
        self.assertEqual(manager.pending_resync, (True,))

    def test_automatic_colour_is_locked_after_initial_detection(self):
        manager = self.make_manager()
        self.assertTrue(manager.player_colour_is_automatic)
        manager.lock_player_colour(True)

        self.assertIs(manager.requested_player_colour(), True)

        manager.player_is_white = False
        self.assertIs(manager.requested_player_colour(), True)

    @patch("bot.Manager.MouseControl")
    def test_highlight_without_piece_relocation_does_not_change_turn(self, mouse_control):
        manager = self.make_manager()
        board = ChessBoard()
        original_fen = board.getFen()
        stale_screen = np.zeros((640, 640, 3), dtype=np.uint8)
        manager.capture_screen_array = MagicMock(return_value=stale_screen)
        manager.detect_move = MagicMock(return_value="e2e4")

        with patch.object(manager, "wait_before_auto_move", return_value=True), patch(
            "bot.Manager.time.monotonic", side_effect=[0.0, 5.0]
        ):
            result = manager.bot_Turn(FakeEngine(), board, "xxx")

        self.assertIsNone(result)
        self.assertTrue(manager.myturn)
        self.assertEqual(board.getFen(), original_fen)

    @patch("bot.Manager.MouseControl")
    def test_white_player_never_receives_move_from_black_piece(self, mouse_control):
        manager = self.make_manager()
        manager.player_is_white = True
        board = ChessBoard("4k3/8/1q6/8/8/8/8/4K3 b - - 0 1")

        with patch.object(manager, "wait_before_auto_move", return_value=True), patch.object(
            manager, "capture_screen_array", return_value=np.zeros((640, 640, 3), dtype=np.uint8)
        ):
            result = manager.bot_Turn(WrongColorEngine(), board, "xxx")

        self.assertIsNone(result)
        self.assertTrue(manager.game_stopped)
        mouse_control.assert_not_called()

    def test_manual_recommendation_resyncs_when_source_is_empty_on_screen(self):
        manager = self.make_manager()
        manager.auto_move = False
        manager.player_is_white = True
        manager.write_label = MagicMock()
        board = ChessBoard()

        with patch.object(manager, "screen_position_matches", return_value=False):
            result = manager.bot_Turn(FakeEngine(), board, "xxx")

        self.assertIsNone(result)
        self.assertEqual(manager.pending_resync, (None,))
        self.assertTrue(manager.first_move)

    def test_engine_move_that_does_not_escape_check_is_never_shown(self):
        manager = self.make_manager()
        manager.auto_move = False
        manager.player_is_white = False
        manager.write_label = MagicMock()
        board = ChessBoard(
            "5k1Q/8/8/8/8/8/5n2/4K2R b - - 0 1"
        )

        result = manager.bot_Turn(IllegalCheckEngine(), board, "xxx")

        self.assertIsNone(result)
        self.assertEqual(manager.pending_resync, (None,))
        self.assertNotIn("f2h1", " ".join(str(call) for call in manager.write_label.mock_calls))

    @patch("bot.Manager.PositionRecognizer")
    def test_opponent_move_falls_back_to_full_position_recognition(self, recognizer):
        manager = self.make_manager()
        manager.player_is_white = True
        manager.field_Cords = {}
        board = ChessBoard("4k1r1/2p3p1/7p/p1B1p2P/2P1P3/4K1P1/P1P2P2/8 b - - 0 6")
        expected = board.getBoard().copy()
        expected.push_uci("e8f7")
        recognizer.return_value.recognize.return_value = SimpleNamespace(
            placement=expected.board_fen(), is_plausible=True, minimum_confidence=0.95
        )

        move = manager.detect_move(
            board, "e7c5", screen=np.zeros((640, 640, 3), dtype=np.uint8)
        )

        self.assertEqual(move, "e8f7")

    def test_opponent_queenside_castling_is_detected_from_full_position(self):
        manager = self.make_manager()
        manager.player_is_white = True
        board = ChessBoard("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")
        expected = board.getBoard().copy(stack=False)
        expected.push_uci("e8c8")
        recognizer = MagicMock()
        recognizer.recognize.return_value = RecognitionResult(
            placement=expected.board_fen(),
            confidences=(0.99,) * 64,
            minimum_confidence=0.99,
            mean_confidence=0.99,
            is_plausible=True,
            player_is_white=True,
        )
        manager.position_recognizer = MagicMock(return_value=recognizer)

        move = manager.detect_move_from_position(
            np.zeros((640, 640, 3), dtype=np.uint8),
            board.getBoard(),
        )

        self.assertEqual(move, "e8c8")

    def test_full_position_allows_reverse_endpoints_of_previous_move(self):
        manager = self.make_manager()
        manager.player_is_white = True
        board = chess.Board("4k3/8/8/8/4r3/8/8/4K3 b - - 0 1")
        visible = board.copy(stack=False)
        visible.push_uci("e4e2")
        recognizer = MagicMock()
        recognizer.recognize.return_value = RecognitionResult(
            placement=visible.board_fen(), confidences=(0.99,) * 64,
            minimum_confidence=0.99, mean_confidence=0.99,
            is_plausible=True, player_is_white=True,
        )
        manager.position_recognizer = MagicMock(return_value=recognizer)

        move = manager.detect_move_from_position(
            np.zeros((640, 640, 3), dtype=np.uint8), board, "e2e4"
        )

        self.assertEqual(move, "e4e2")

    def test_confirmed_opponent_move_updates_separate_move_feed(self):
        manager = self.make_manager()
        board = ChessBoard()
        board.makeMove("e2e4")
        manager.detect_move = MagicMock(return_value="e7e5")
        displayed_moves = []
        manager.opponent_move_update.connect(displayed_moves.append)

        move = manager.opponent_Turn("e2e4", board)

        self.assertEqual(move, "e7e5")
        self.assertEqual(displayed_moves, ["e7e5"])

    def test_puzzle_prompt_recovers_stale_waiting_state_after_two_frames(self):
        manager = self.make_manager()
        manager.puzzle_mode = True
        manager.player_is_white = True
        manager.myturn = False
        manager.auto_move_failures = 1
        stale_board = ChessBoard()
        stale_board.makeMove("e2e4")
        visible = chess.Board()
        recognizer = MagicMock()
        recognizer.recognize.return_value = RecognitionResult(
            placement=visible.board_fen(),
            confidences=(0.99,) * 64,
            minimum_confidence=0.99,
            mean_confidence=0.99,
            is_plausible=True,
            player_is_white=True,
        )
        manager.position_recognizer = MagicMock(return_value=recognizer)
        manager.puzzle_turn_detector = MagicMock(
            return_value=MagicMock(detect_side_to_move=MagicMock(return_value=True))
        )
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        self.assertFalse(manager._sync_puzzle_turn_from_prompt(screen, stale_board))
        self.assertTrue(manager._sync_puzzle_turn_from_prompt(screen, stale_board))

        self.assertTrue(manager.myturn)
        self.assertEqual(manager.auto_move_failures, 0)
        self.assertTrue(stale_board.getBoard().turn)
        self.assertEqual(stale_board.getBoard().board_fen(), visible.board_fen())

    def test_puzzle_prompt_repairs_myturn_when_position_is_already_current(self):
        manager = self.make_manager()
        manager.puzzle_mode = True
        manager.player_is_white = True
        manager.myturn = False
        board = ChessBoard()
        recognizer = MagicMock()
        recognizer.recognize.return_value = RecognitionResult(
            placement=board.getBoard().board_fen(),
            confidences=(0.99,) * 64,
            minimum_confidence=0.99,
            mean_confidence=0.99,
            is_plausible=True,
            player_is_white=True,
        )
        manager.position_recognizer = MagicMock(return_value=recognizer)
        manager.puzzle_turn_detector = MagicMock(
            return_value=MagicMock(detect_side_to_move=MagicMock(return_value=True))
        )
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        self.assertFalse(manager._sync_puzzle_turn_from_prompt(screen, board))
        self.assertTrue(manager._sync_puzzle_turn_from_prompt(screen, board))
        self.assertTrue(manager.myturn)
        self.assertEqual(board.getBoard().castling_xfen(), "KQkq")

    def test_puzzle_prompt_repairs_turn_field_when_placement_is_already_current(self):
        manager = self.make_manager()
        manager.puzzle_mode = True
        manager.player_is_white = True
        manager.myturn = False
        manager.auto_move_failures = 1
        board = ChessBoard()
        board.board.turn = chess.BLACK
        recognizer = MagicMock()
        recognizer.recognize.return_value = RecognitionResult(
            placement=board.getBoard().board_fen(),
            confidences=(0.99,) * 64,
            minimum_confidence=0.99,
            mean_confidence=0.99,
            is_plausible=True,
            player_is_white=True,
        )
        manager.position_recognizer = MagicMock(return_value=recognizer)
        manager.puzzle_turn_detector = MagicMock(
            return_value=MagicMock(detect_side_to_move=MagicMock(return_value=True))
        )
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        self.assertFalse(manager._sync_puzzle_turn_from_prompt(screen, board))
        self.assertTrue(manager._sync_puzzle_turn_from_prompt(screen, board))
        self.assertTrue(board.getBoard().turn)
        self.assertTrue(manager.myturn)
        self.assertEqual(board.getBoard().castling_xfen(), "KQkq")

    def test_stale_prompt_cannot_flip_turn_without_recovery_evidence(self):
        manager = self.make_manager()
        manager.puzzle_mode = True
        manager.player_is_white = True
        manager.myturn = False
        board = ChessBoard()
        board.board.turn = chess.BLACK
        recognizer = MagicMock()
        recognizer.recognize.return_value = RecognitionResult(
            placement=board.getBoard().board_fen(),
            confidences=(0.99,) * 64,
            minimum_confidence=0.99,
            mean_confidence=0.99,
            is_plausible=True,
            player_is_white=True,
        )
        manager.position_recognizer = MagicMock(return_value=recognizer)
        manager.puzzle_turn_detector = MagicMock(
            return_value=MagicMock(detect_side_to_move=MagicMock(return_value=True))
        )
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        self.assertFalse(manager._sync_puzzle_turn_from_prompt(screen, board))
        self.assertFalse(manager._sync_puzzle_turn_from_prompt(screen, board))
        self.assertFalse(board.getBoard().turn)
        self.assertFalse(manager.myturn)

    def test_opponent_move_is_applied_before_background_analysis_runs(self):
        manager = self.make_manager()
        board = ChessBoard()
        board.makeMove("e2e4")
        manager.detect_move = MagicMock(return_value="e7e5")
        executor = DeferredExecutor()
        manager._opponent_analysis_executor = executor

        move = manager.opponent_Turn("e2e4", board)

        self.assertEqual(move, "e7e5")
        self.assertEqual(board.getBoard().peek().uci(), "e7e5")
        self.assertEqual(len(executor.submissions), 1)
        _, (position_before_move, queued_move) = executor.submissions[0]
        self.assertEqual(queued_move, "e7e5")
        self.assertEqual(position_before_move.turn, False)

    @patch("bot.Manager.GameEndDetector.from_screen")
    def test_end_overlay_requires_two_consecutive_frames(self, from_screen):
        manager = self.make_manager()
        result = GameResult("loss", "resignation_or_disconnect", False, "overlay")
        from_screen.return_value = result
        manager.capture_screen_array = MagicMock(
            return_value=np.zeros((640, 640, 3), dtype=np.uint8)
        )

        with patch("bot.Manager.time.monotonic", side_effect=[1.0, 2.0]):
            first = manager._poll_game_end_overlay(ChessBoard().getBoard())
            second = manager._poll_game_end_overlay(ChessBoard().getBoard())

        self.assertIsNone(first)
        self.assertEqual(second, result)

    def test_queue_game_result_emits_final_result_and_stops_loop(self):
        manager = self.make_manager()
        results = []
        manager.game_result_update.connect(results.append)
        result = GameResult("draw", "stalemate", None, "board")

        manager._queue_game_result(result)

        self.assertFalse(manager.game_running)
        self.assertEqual(results[0].outcome, "draw")

    def test_queue_game_result_teaches_selected_learning_engine_once(self):
        manager = self.make_manager()
        engine = MagicMock()
        manager.engine_manager = engine
        result = GameResult("loss", "resignation_or_disconnect", False, "overlay")

        manager._queue_game_result(result)
        manager._queue_game_result(result)

        engine.finish_game.assert_called_once_with(result)

    def test_puzzle_result_is_not_taught_as_a_completed_game(self):
        manager = self.make_manager()
        engine = MagicMock()
        manager.engine_manager = engine
        manager.puzzle_mode = True
        result = GameResult("win", "checkmate", True, "board")

        manager._queue_game_result(result)

        engine.finish_game.assert_not_called()

    def test_queue_game_result_retries_one_transient_model_save_failure(self):
        manager = self.make_manager()
        engine = MagicMock()
        learning_report = SimpleNamespace(model_version=7)
        engine.finish_game.side_effect = [OSError("busy"), learning_report]
        manager.engine_manager = engine
        result = GameResult("draw", "stalemate", None, "board")

        manager._queue_game_result(result)

        self.assertEqual(engine.finish_game.call_count, 2)
        engine.finish_game.assert_called_with(result)

    def test_game_end_cancels_analysis_without_waiting_for_worker(self):
        manager = self.make_manager()
        executor = ShutdownRecorder()
        manager._opponent_analysis_executor = executor

        manager._shutdown_opponent_analysis()

        self.assertEqual(
            executor.calls,
            [{"wait": False, "cancel_futures": True}],
        )
        self.assertIsNone(manager._opponent_analysis_executor)

    def test_shutdown_engines_force_closes_every_owned_engine_once(self):
        manager = self.make_manager()
        main_engine = MagicMock()
        rescue_engine = MagicMock()
        analysis_engine = MagicMock()
        executor = ShutdownRecorder()
        manager.engine_manager = main_engine
        manager.maia_rescue_engine = rescue_engine
        manager.adaptive_stockfish_engine = rescue_engine
        manager.opponent_analysis_engine = analysis_engine
        manager._owns_opponent_analysis_engine = True
        manager._opponent_analysis_executor = executor

        manager.shutdown_engines(force=True)
        manager.shutdown_engines(force=True)

        main_engine.close.assert_called_once_with(force=True)
        rescue_engine.close.assert_called_once_with(force=True)
        analysis_engine.close.assert_called_once_with(force=True)
        self.assertEqual(
            executor.calls,
            [{"wait": False, "cancel_futures": True}],
        )
        self.assertIsNone(manager.engine_manager)
        self.assertIsNone(manager.maia_rescue_engine)
        self.assertIsNone(manager.adaptive_stockfish_engine)
        self.assertIsNone(manager.opponent_analysis_engine)

    def test_stop_cancels_a_busy_engine_without_blocking_the_gui_caller(self):
        manager = self.make_manager()
        close_started = threading.Event()
        allow_close_to_finish = threading.Event()
        engine = MagicMock()

        def blocking_close(force=True):
            close_started.set()
            allow_close_to_finish.wait(1.0)

        engine.close.side_effect = blocking_close
        manager.engine_manager = engine

        started_at = time.monotonic()
        manager.stopped()
        elapsed = time.monotonic() - started_at

        try:
            self.assertLess(elapsed, 0.1)
            self.assertTrue(close_started.wait(0.2))
        finally:
            allow_close_to_finish.set()

    def test_engine_created_after_shutdown_is_closed_instead_of_registered(self):
        manager = self.make_manager()
        manager.game_stopped = True
        late_engine = MagicMock()

        accepted = manager._register_engine("engine_manager", late_engine)

        self.assertFalse(accepted)
        late_engine.close.assert_called_once_with(force=True)
        self.assertIsNone(manager.engine_manager)

    def test_adaptive_maia_uses_hysteresis_before_returning_from_stockfish(self):
        manager = self.make_manager()
        manager.config.maia_adaptive_stockfish = True
        rescue = MagicMock()
        rescue.evaluate_position.side_effect = [-200, -80, 0]
        manager.adaptive_stockfish_engine = rescue
        maia = FakeEngine()
        board = ChessBoard().getBoard()

        self.assertIs(manager._select_adaptive_engine(maia, board), rescue)
        self.assertIs(manager._select_adaptive_engine(maia, board), rescue)
        self.assertIs(manager._select_adaptive_engine(maia, board), maia)

    def test_adaptive_maia_is_inactive_by_default(self):
        manager = self.make_manager()
        manager.config.maia_adaptive_stockfish = False
        manager.adaptive_stockfish_engine = MagicMock()
        maia = FakeEngine()

        self.assertIs(
            manager._select_adaptive_engine(maia, ChessBoard().getBoard()),
            maia,
        )
        manager.adaptive_stockfish_engine.evaluate_position.assert_not_called()

    def test_endgame_rescue_uses_stockfish_when_enabled(self):
        manager = self.make_manager()
        manager.config.maia_adaptive_stockfish = False
        manager.config.maia_endgame_stockfish = True
        rescue = MagicMock()
        manager.adaptive_stockfish_engine = rescue
        maia = FakeEngine()
        endgame = ChessBoard("6k1/8/8/8/8/8/8/R5K1 w - - 0 1").getBoard()

        self.assertIs(manager._select_adaptive_engine(maia, endgame), rescue)
        rescue.evaluate_position.assert_not_called()

    def test_heavy_piece_middlegame_does_not_trigger_endgame_rescue(self):
        manager = self.make_manager()
        manager.config.maia_adaptive_stockfish = False
        manager.config.maia_endgame_stockfish = True
        rescue = MagicMock()
        manager.adaptive_stockfish_engine = rescue
        maia = FakeEngine()
        heavy_position = ChessBoard(
            "4k2q/8/8/8/8/8/8/Q3K2R w - - 0 1"
        ).getBoard()

        self.assertIs(manager._select_adaptive_engine(maia, heavy_position), maia)

    def test_endgame_phase_requires_queenless_or_very_low_material(self):
        manager = self.make_manager()
        queen_and_rook = ChessBoard(
            "4k2q/8/8/8/8/8/8/R3K3 w - - 0 1"
        ).getBoard()
        queen_only = ChessBoard(
            "4k2q/8/8/8/8/8/8/4K3 w - - 0 1"
        ).getBoard()

        self.assertFalse(manager._is_endgame_phase(queen_and_rook))
        self.assertTrue(manager._is_endgame_phase(queen_only))


if __name__ == "__main__":
    unittest.main()
