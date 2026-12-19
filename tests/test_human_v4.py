import logging
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import chess
import chess.engine

from bot.HumanV4 import HumanV4


class HumanV4Tests(unittest.TestCase):
    def setUp(self):
        self.reasoner = SimpleNamespace(
            check_material_risk=True,
            material_risk_score=lambda _board, move: 8 if move == "g1h3" else 0,
            human_move_diversity=False,
        )
        self.group = HumanV4(SimpleNamespace(), logging.getLogger(__name__))
        self.engines = {
            name: Mock(**{"get_best_move.return_value": move})
            for name, move in zip(self.group.ENGINE_TYPES, ("d2d4", "e2e4", "g1h3", "g1h3"))
        }
        self.addCleanup(self.group.close)

    def start_group(self):
        def make_engine(_config, engine_type):
            engine = self.engines[engine_type]
            if isinstance(engine, Exception):
                raise engine
            return engine

        with patch("bot.HumanV4.create_engine_manager", side_effect=make_engine):
            self.group.start()

    def test_uses_all_engine_votes_and_limits_style_to_sound_moves(self):
        self.start_group()
        verifier = self.engines["stockfish"].compare_candidates
        verifier.return_value = {
            chess.Move.from_uci(move): chess.engine.Cp(cp)
            for move, cp in (("d2d4", 20), ("e2e4", 35), ("g1h3", -160))
        }
        board = chess.Board()
        move, voters, disagreement = self.group.choose_move(board, self.reasoner)
        self.assertEqual(move, "d2d4")
        self.assertEqual(set(voters), set(self.engines))
        self.assertEqual(disagreement, 0.5)
        for engine in self.engines.values():
            engine.get_best_move.assert_called_once()
        verifier.assert_called_once()
        self.assertEqual(board, chess.Board())

    def test_unavailable_engine_and_illegal_proposal_leave_playable_fallback(self):
        self.engines["stockfish"] = OSError("unavailable")
        self.engines["lc0"].get_best_move.return_value = "e2e5"
        self.start_group()
        move, voters, _ = self.group.choose_move(chess.Board(), self.reasoner)
        self.assertEqual(move, "d2d4")
        self.assertEqual(voters, ("maia", "kitty"))
        self.group.close(force=True)
        self.group.close(force=True)
        self.engines["kitty"].close.assert_called_once_with(force=True)
