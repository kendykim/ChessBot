import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import chess

from bot.HumanReasoning import HumanReasoning
from bot.MaiaManager import MaiaManager, discover_maia_models


class MaiaModelDiscoveryTests(unittest.TestCase):
    def test_discovers_rating_models_added_to_the_maia_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "maia-1900.pb.gz").touch()
            nested = root / "downloaded"
            nested.mkdir()
            (nested / "maia-2100.pb.gz").touch()
            (nested / "not-a-maia-model.pb.gz").touch()

            models = discover_maia_models(root)

        self.assertEqual(set(models), {1900, 2100})
        self.assertEqual(models[1900].name, "maia-1900.pb.gz")


class MaiaManagerTests(unittest.TestCase):
    @patch("bot.MaiaManager.chess.engine.SimpleEngine.popen_uci")
    def test_equal_tactical_bait_scores_do_not_compare_move_objects(self, popen):
        engine = popen.return_value
        board = chess.Board()
        engine.analyse.return_value = [
            {"pv": [chess.Move.from_uci("e2e4")]},
            {"pv": [chess.Move.from_uci("d2d4")]},
        ]
        manager = MaiaManager("lc0.exe", "maia-1900.pb.gz", 1900)

        move = manager.get_human_move(
            board,
            risk_level="default",
            tactical_bait_checker=lambda _board, _move: 0.0,
        )

        self.assertEqual(move, "e2e4")

    def test_tactical_bait_score_rewards_profitable_forced_recapture(self):
        board = chess.Board("7k/8/8/2NP1q2/8/8/8/K7 w - - 0 1")

        score = HumanReasoning().tactical_bait_score(board, "c5e6")

        self.assertGreaterEqual(score, 5.0)

    @patch("bot.MaiaManager.chess.engine.SimpleEngine.popen_uci")
    def test_advanced_reasoning_searches_more_nodes_than_default(self, popen):
        engine = MagicMock()
        engine.play.return_value.move = chess.Move.from_uci("e2e4")
        popen.return_value = engine
        manager = MaiaManager(
            "lc0.exe", "maia-1900.pb.gz", 1900, reasoning_mode="advanced"
        )

        move = manager.get_best_move(chess.Board())

        self.assertEqual(move, "e2e4")
        self.assertGreater(engine.play.call_args.args[1].nodes, 1)
        manager.close()

    @patch("bot.MaiaManager.chess.engine.SimpleEngine.popen_uci")
    def test_starts_lc0_with_weights_and_plays_one_node(self, popen):
        engine = MagicMock()
        engine.play.return_value.move = chess.Move.from_uci("e2e4")
        popen.return_value = engine

        manager = MaiaManager("lc0.exe", "maia-1900.pb.gz", 1900)
        move = manager.get_best_move(chess.Board())

        popen.assert_called_once_with([
            "lc0.exe",
            "--weights=maia-1900.pb.gz",
        ])
        limit = engine.play.call_args.args[1]
        self.assertEqual(limit.nodes, 1)
        self.assertEqual(move, "e2e4")
        self.assertEqual(manager.current_elo, 1900)
        manager.close()

    @patch("bot.MaiaManager.chess.engine.SimpleEngine.popen_uci")
    def test_maia_can_select_a_legal_castling_move(self, popen):
        engine = MagicMock()
        engine.play.return_value.move = chess.Move.from_uci("e1c1")
        popen.return_value = engine
        manager = MaiaManager("lc0.exe", "maia-1900.pb.gz", 1900)
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")

        move = manager.get_best_move(board)

        self.assertEqual(move, "e1c1")
        self.assertTrue(board.is_queenside_castling(chess.Move.from_uci(move)))
        manager.close()

    @patch("bot.MaiaManager.chess.engine.SimpleEngine.popen_uci")
    def test_human_move_uses_maia_policy_without_stockfish_multipv(self, popen):
        engine = MagicMock()
        engine.play.return_value.move = chess.Move.from_uci("d2d4")
        popen.return_value = engine
        manager = MaiaManager("lc0.exe", "maia-1900.pb.gz", 1900)

        move = manager.get_human_move(chess.Board(), allow_diversity=True)

        self.assertEqual(move, "d2d4")
        engine.analyse.assert_not_called()
        manager.close()

    @patch("bot.MaiaManager.chess.engine.SimpleEngine.popen_uci")
    def test_reduced_risk_skips_a_policy_move_that_hangs_the_queen(self, popen):
        engine = MagicMock()
        engine.analyse.return_value = [
            {"pv": [chess.Move.from_uci("d1h5")]},
            {"pv": [chess.Move.from_uci("d1a4")]},
        ]
        popen.return_value = engine
        manager = MaiaManager("lc0.exe", "maia-1900.pb.gz", 1900)
        board = chess.Board("4k3/8/6p1/8/8/8/8/3QK3 w - - 0 1")

        move = manager.get_human_move(
            board,
            risk_level="reduce",
            material_risk_checker=HumanReasoning().material_risk_score,
        )

        self.assertEqual(move, "d1a4")
        self.assertEqual(manager.last_risk_adjustment["original_move"], "d1h5")
        self.assertEqual(manager.last_risk_adjustment["selected_move"], "d1a4")
        engine.play.assert_not_called()
        manager.close()

    @patch("bot.MaiaManager.chess.engine.SimpleEngine.popen_uci")
    def test_strict_risk_checks_more_policy_candidates_than_reduce(self, popen):
        engine = MagicMock()
        engine.analyse.return_value = [
            {"pv": [chess.Move.from_uci("d1h5")]},
            {"pv": [chess.Move.from_uci("d1a4")]},
        ]
        popen.return_value = engine
        manager = MaiaManager("lc0.exe", "maia-1900.pb.gz", 1900)
        board = chess.Board("4k3/8/6p1/8/8/8/8/3QK3 w - - 0 1")

        manager.get_human_move(
            board,
            risk_level="strict",
            material_risk_checker=HumanReasoning().material_risk_score,
        )

        limit = engine.analyse.call_args.args[1]
        self.assertEqual(limit.nodes, 1)
        self.assertGreater(engine.analyse.call_args.kwargs["multipv"], 5)
        manager.close()

    @patch("bot.MaiaManager.chess.engine.SimpleEngine.popen_uci")
    def test_advanced_reasoning_deepens_risk_filtered_policy_search(self, popen):
        engine = MagicMock()
        engine.analyse.return_value = [
            {"pv": [chess.Move.from_uci("e2e4")]},
            {"pv": [chess.Move.from_uci("d2d4")]},
        ]
        popen.return_value = engine
        manager = MaiaManager(
            "lc0.exe", "maia-1900.pb.gz", 1900, reasoning_mode="advanced"
        )

        move = manager.get_human_move(
            chess.Board(),
            risk_level="strict",
            material_risk_checker=lambda _board, _move: 0.0,
        )

        self.assertEqual(move, "e2e4")
        self.assertGreater(engine.analyse.call_args.args[1].nodes, 1)
        manager.close()

    @patch("bot.MaiaManager.chess.engine.SimpleEngine.popen_uci")
    def test_advanced_style_keeps_candidates_within_search_margin(self, popen):
        engine = popen.return_value
        engine.analyse.return_value = [
            {
                "pv": [chess.Move.from_uci(uci)],
                "score": chess.engine.PovScore(score, chess.WHITE),
            }
            for uci, score in (
                ("e2e4", chess.engine.Cp(30)),
                ("d2d4", chess.engine.Cp(10)),
                ("g1h3", chess.engine.Cp(-130)),
            )
        ]
        manager = MaiaManager(
            "lc0.exe", "maia-1900.pb.gz", 1900, reasoning_mode="advanced"
        )
        self.addCleanup(manager.close)
        style = {"e2e4": 0, "d2d4": 10, "g1h3": 100}
        options = {
            "risk_level": "strict",
            "material_risk_checker": lambda _board, _move: 0,
            "style_scorer": lambda _board, move: style.get(move, 200),
        }

        self.assertEqual(manager.get_human_move(chess.Board(), **options), "d2d4")

        engine.analyse.return_value[0]["score"] = chess.engine.PovScore(
            chess.engine.Mate(3), chess.WHITE
        )
        self.assertEqual(manager.get_human_move(chess.Board(), **options), "e2e4")

    @patch("bot.MaiaManager.chess.engine.SimpleEngine.popen_uci")
    def test_strict_risk_finds_a_safe_move_outside_maia_policy_candidates(self, popen):
        engine = MagicMock()
        popen.return_value = engine
        manager = MaiaManager("lc0.exe", "maia-1900.pb.gz", 1900)
        board = chess.Board()
        safe_move = chess.Move.from_uci("e2e4")
        risky_moves = [move for move in board.legal_moves if move != safe_move][:12]
        engine.analyse.return_value = [{"pv": [move]} for move in risky_moves]

        def risk_checker(_board, move):
            return 0.0 if move == str(safe_move) else 3.0

        move = manager.get_human_move(
            board,
            risk_level="strict",
            material_risk_checker=risk_checker,
        )

        self.assertEqual(move, str(safe_move))
        self.assertEqual(manager.last_risk_adjustment["selected_risk"], 0.0)
        manager.close()

    @patch("bot.MaiaManager.chess.engine.SimpleEngine.popen_uci")
    def test_strict_risk_still_filters_when_multipv_analysis_fails(self, popen):
        engine = MagicMock()
        engine.analyse.side_effect = chess.engine.EngineError("MultiPV unavailable")
        engine.play.return_value.move = chess.Move.from_uci("g1h3")
        popen.return_value = engine
        manager = MaiaManager("lc0.exe", "maia-1900.pb.gz", 1900)
        board = chess.Board()

        move = manager.get_human_move(
            board,
            risk_level="strict",
            material_risk_checker=lambda _board, candidate: (
                0.0 if candidate == "e2e4" else 3.0
            ),
        )

        self.assertEqual(move, "e2e4")
        self.assertEqual(manager.last_risk_adjustment["original_move"], "g1h3")
        manager.close()


if __name__ == "__main__":
    unittest.main()
