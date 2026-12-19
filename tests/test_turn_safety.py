import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chess
import numpy as np

from bot.Manager import Manager
from bot.PositionRecognizer import RecognitionResult


class TurnSafetyTests(unittest.TestCase):
    def make_manager(self):
        return SimpleNamespace(
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
        )

    @patch("bot.Manager.cv.imread")
    @patch("bot.Manager.PositionRecognizer")
    def test_midgame_detection_accepts_strong_overall_recognition_with_highlight_outlier(
        self, recognizer_class, imread
    ):
        imread.return_value = np.zeros((640, 640, 3), dtype=np.uint8)
        placement = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R"
        recognizer_class.return_value.recognize.return_value = RecognitionResult(
            placement=placement,
            confidences=(0.38,) + (0.96,) * 63,
            minimum_confidence=0.38,
            mean_confidence=0.95,
            is_plausible=True,
            player_is_white=True,
        )
        recognizer_class.infer_white_to_move.return_value = True

        board, player_is_white = Manager.recognize_position_from_file(
            self.make_manager(), "unused.png", requested_player_is_white=True
        )

        self.assertEqual(board.getBoard().board_fen(), placement)
        self.assertTrue(player_is_white)

    @patch("bot.Manager.cv.imread")
    @patch("bot.Manager.PositionRecognizer")
    def test_ambiguous_turn_never_assumes_it_is_the_players_turn(
        self, recognizer_class, imread
    ):
        imread.return_value = np.zeros((640, 640, 3), dtype=np.uint8)
        recognizer_class.return_value.recognize.return_value = RecognitionResult(
            placement="r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R",
            confidences=(0.99,) * 64,
            minimum_confidence=0.99,
            mean_confidence=0.99,
            is_plausible=True,
            player_is_white=True,
        )
        recognizer_class.infer_white_to_move.return_value = None

        with self.assertRaisesRegex(ValueError, "infer side to move"):
            Manager.recognize_position_from_file(
                self.make_manager(),
                "unused.png",
                requested_player_is_white=True,
            )

    def test_automatic_resync_pins_the_detected_colour_for_current_game(self):
        manager = SimpleNamespace(
            player_colour_is_automatic=True,
            player_is_white=True,
            locked_player_is_white=True,
        )

        self.assertIs(Manager.requested_player_colour(manager), True)

    @patch("bot.Manager.pyautogui.screenshot")
    def test_regular_puzzle_resync_forwards_known_player_turn_without_highlights(
        self, screenshot
    ):
        screenshot.return_value.save = Mock()
        manager = SimpleNamespace(
            turn_img="unused.png",
            recognize_position_from_file=Mock(return_value=(Mock(), False)),
        )

        Manager.recognize_current_position(
            manager,
            requested_player_is_white=False,
            fallback_white_to_move=True,
            fallback_placement="8/8/8/8/8/8/8/8",
            puzzle_side_to_move=False,
        )

        manager.recognize_position_from_file.assert_called_once_with(
            "unused.png", False, True, "8/8/8/8/8/8/8/8", False, None
        )

    @patch("bot.Manager.cv.imread")
    @patch("bot.Manager.PositionRecognizer")
    def test_resync_infers_opponent_turn_from_a_legal_position_transition(
        self, recognizer_class, imread
    ):
        imread.return_value = np.zeros((640, 640, 3), dtype=np.uint8)
        before_move = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
        after_move = before_move.copy(stack=False)
        after_move.push_uci("e2e4")
        recognizer_class.return_value.recognize.return_value = RecognitionResult(
            placement=after_move.board_fen(),
            confidences=(0.99,) * 64,
            minimum_confidence=0.99,
            mean_confidence=0.99,
            is_plausible=True,
            player_is_white=True,
        )
        recognizer_class.infer_white_to_move.return_value = None

        board, _ = Manager.recognize_position_from_file(
            self.make_manager(), "unused.png", requested_player_is_white=True,
            fallback_white_to_move=True,
            fallback_placement=before_move.board_fen(),
        )

        self.assertFalse(board.getBoard().turn)

    def test_transition_inference_preserves_castling_rights(self):
        previous = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        visible = previous.copy(stack=False)
        visible.push_uci("e1g1")

        turn = Manager._infer_turn_from_placement_transition(
            previous.board_fen(), previous.turn, visible.board_fen(), previous.fen()
        )

        self.assertIs(turn, False)

    def test_transition_inference_preserves_en_passant_rights(self):
        previous = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        visible = previous.copy(stack=False)
        visible.push_uci("e5d6")

        turn = Manager._infer_turn_from_placement_transition(
            previous.board_fen(), previous.turn, visible.board_fen(), previous.fen()
        )

        self.assertIs(turn, False)

    def test_automatic_mode_uses_locked_colour_when_matching_midgame_position(self):
        recognizer = Mock()
        def recognize(_image, requested_colour):
            return RecognitionResult(
                placement=chess.Board().board_fen(),
                confidences=(0.99,) * 64,
                minimum_confidence=0.99,
                mean_confidence=0.99,
                is_plausible=True,
                player_is_white=(False if requested_colour is None else requested_colour),
            )
        recognizer.recognize.side_effect = recognize
        logger = Mock()
        manager = SimpleNamespace(
            board_coordinates=[(0, 0)],
            board_height=640,
            board_width=640,
            player_is_white=True,
            player_colour_is_automatic=True,
            locked_player_is_white=True,
            position_recognizer=lambda: recognizer,
            logger=logger,
        )
        screen = np.zeros((640, 640, 3), dtype=np.uint8)

        self.assertTrue(
            Manager.screen_position_matches(
                manager, chess.Board(), screen=screen
            )
        )
        recognizer.recognize.assert_called_once()
        self.assertIs(recognizer.recognize.call_args.args[1], True)
        logger.warning.assert_not_called()


if __name__ == "__main__":
    unittest.main()
