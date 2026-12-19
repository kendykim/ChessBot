import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import chess

from bot.config import (
    DEFAULT_ENGINE_ELO,
    DEFAULT_V3_BASE_THINK_TIME,
    DEFAULT_V3_ELO_SWING,
    MAX_ENGINE_ELO,
    MIN_ENGINE_ELO,
)
from bot.HumanReasoning import HumanDecision, HumanReasoning
from bot.Manager import Manager


class HumanReasoningTests(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            engine_elo=2400,
            v3_base_think_time=DEFAULT_V3_BASE_THINK_TIME,
            v3_elo_swing=DEFAULT_V3_ELO_SWING,
            v3_opening_fast=True,
            v3_instant_recapture=True,
            v3_think_deep_complex=True,
            v3_human_move_diversity=True,
            v3_check_material_risk=True,
            delay_mode="human_v3",
        )
        self.reasoner = HumanReasoning(self.config)

    def test_complexity_starting_position_vs_tactical(self):
        start_board = chess.Board()
        start_complexity = self.reasoner.compute_complexity(start_board)

        # Wild tactical position with many attacks, checks, and piece tensions
        tactical_board = chess.Board("r1bqk2r/pp1n1ppp/2p1pn2/3p4/1bPP4/2NBPN2/PP3PPP/R1BQK2R w KQkq - 4 7")
        tactical_complexity = self.reasoner.compute_complexity(tactical_board)

        self.assertGreaterEqual(start_complexity, 0.0)
        self.assertLessEqual(start_complexity, 1.0)
        self.assertGreater(tactical_complexity, 0.2)

    def test_recapture_reflex_detection(self):
        # Setup board where Black plays exd4 on White's pawn
        board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/3PP3/8/PPP2PPP/RNBQKBNR b KQkq - 0 2")
        opponent_move = "d5e4"  # black captures e4
        board.push_uci(opponent_move)

        # White can recapture on e4 with Nxe4
        board_with_recapture = chess.Board("rnbqkbnr/ppp1pppp/8/8/3Pp3/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 3")
        is_recapture = self.reasoner.is_recapture(board_with_recapture, last_move=opponent_move)
        self.assertTrue(is_recapture)

        # Non-capturing opponent move should not trigger recapture
        quiet_board = chess.Board()
        quiet_board.push_uci("e2e4")
        self.assertFalse(self.reasoner.is_recapture(quiet_board, last_move="e2e4"))

    def test_recapture_requires_a_capture_in_the_move_history(self):
        board = chess.Board()
        for uci in ("e2e4", "d7d5"):
            board.push_uci(uci)
        self.assertFalse(self.reasoner.is_recapture(board, "e4d5", "d7d5"))

        board.push_uci("e4d5")
        self.assertTrue(self.reasoner.is_recapture(board, "d8d5", "e4d5"))
        self.assertFalse(self.reasoner.is_recapture(board, "g8f6", "e4d5"))

    def test_delay_opening_speedup(self):
        board = chess.Board()
        # Move 2 in opening
        delay, reason, desc, comp = self.reasoner.compute_human_delay(
            board=board,
            last_move=None,
            move_number=2,
            complexity=0.3,
        )
        self.assertEqual(reason, "opening")
        # Opening delay should be snappier than standard think time
        self.assertLess(delay, self.config.v3_base_think_time * 1.5)
        self.assertGreater(delay, 0.4)

    def test_delay_forced_response(self):
        # King in check with very few legal moves
        board = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
        delay, reason, desc, comp = self.reasoner.compute_human_delay(
            board=board,
            last_move=None,
            move_number=25,
            complexity=0.5,
        )
        self.assertIn(reason, ("forced", "check_escape"))
        self.assertLess(delay, 1.8)

    def test_delay_deep_tactical_thinking(self):
        board = chess.Board("r1bqk2r/pp1n1ppp/2p1pn2/3p4/1bPP4/2NBPN2/PP3PPP/R1BQK2R w KQkq - 4 7")
        delay, reason, desc, comp = self.reasoner.compute_human_delay(
            board=board,
            last_move=None,
            move_number=18,
            complexity=0.85,
        )
        self.assertEqual(reason, "complex")
        # Complex tactical position should prompt deeper thought
        self.assertGreater(delay, 1.5)

    def test_mood_elo_stays_within_engine_limits(self):
        board = chess.Board()
        for _ in range(50):
            effective_elo, offset, mood = self.reasoner.evaluate_mood_elo(board)
            self.assertGreaterEqual(effective_elo, MIN_ENGINE_ELO)
            self.assertLessEqual(effective_elo, MAX_ENGINE_ELO)
            self.assertIsInstance(mood, str)
            self.assertGreater(len(mood), 0)

    def test_lc0_uses_its_own_selected_elo_as_human_v3_baseline(self):
        config = SimpleNamespace(
            engine_type="lc0",
            engine_elo=3190,
            lc0_elo=2100,
            v3_elo_swing=0,
        )
        reasoner = HumanReasoning(config)

        effective_elo, offset, _ = reasoner.evaluate_mood_elo(chess.Board())

        self.assertEqual(offset, 0)
        self.assertEqual(effective_elo, 2100)

    def test_mood_relaxation_when_massively_ahead(self):
        # Massive white lead (+queen and rooks ahead)
        board = chess.Board("4k3/8/8/8/8/8/4QQQQ/4K3 w - - 0 1")
        _, offset, mood = self.reasoner.evaluate_mood_elo(board)
        # Should detect relaxed state
        self.assertIn("Thảnh thơi", mood)

    def test_full_decision_structure(self):
        board = chess.Board()
        decision = self.reasoner.evaluate_turn(board, last_move=None, move_number=1)
        self.assertIsInstance(decision, HumanDecision)
        self.assertGreater(decision.delay_seconds, 0.0)
        self.assertGreaterEqual(decision.effective_elo, MIN_ENGINE_ELO)
        self.assertLessEqual(decision.effective_elo, MAX_ENGINE_ELO)
        self.assertIsInstance(decision.mood_desc, str)
        self.assertIsInstance(decision.reason_desc, str)
        self.assertGreaterEqual(decision.complexity, 0.0)

    def test_material_risk_detects_an_undefended_queen_loss(self):
        board = chess.Board("4k3/8/6p1/8/8/8/8/3QK3 w - - 0 1")

        risk = self.reasoner.material_risk_score(board, "d1h5")

        self.assertEqual(risk, 9.0)

    def test_material_risk_allows_an_equal_trade(self):
        board = chess.Board("4k3/4q3/8/8/8/8/4Q3/4K3 w - - 0 1")

        risk = self.reasoner.material_risk_score(board, "e2e7")

        self.assertEqual(risk, 0.0)

    def test_manager_get_move_delay_uses_human_v3(self):
        manager = Manager.__new__(Manager)
        manager.config = self.config
        manager.game_stopped = False
        manager.language = "vi"
        manager.current_turn_decision = None
        manager.human_reasoning = None
        manager.logger = SimpleNamespace(info=lambda msg: None)

        board = chess.Board()
        delay = manager.get_move_delay(board, "e2e4")
        self.assertIsInstance(delay, float)
        self.assertGreater(delay, 0.3)
        self.assertLess(delay, 15.0)

    def test_main_maia_risk_level_does_not_depend_on_human_checkbox(self):
        manager = Manager.__new__(Manager)
        manager.human_reasoning = self.reasoner
        manager.maia_risk_reduction = "strict"
        engine = MagicMock()
        engine.get_human_move.return_value = "e2e4"

        move = manager._get_maia_move(engine, chess.Board())

        self.assertEqual(move, "e2e4")
        kwargs = engine.get_human_move.call_args.kwargs
        self.assertEqual(kwargs["risk_level"], "strict")
        self.assertTrue(callable(kwargs["material_risk_checker"]))


if __name__ == "__main__":
    unittest.main()
