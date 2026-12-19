import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import chess

from bot.StockfishManager import StockfishManager


class StockfishManagerTests(unittest.TestCase):
    @patch("bot.StockfishManager.chess.engine.SimpleEngine.popen_uci")
    def test_configures_requested_elo_limit(self, popen):
        engine = MagicMock()
        engine.options = {
            "UCI_LimitStrength": SimpleNamespace(),
            "UCI_Elo": SimpleNamespace(min=1320, max=3190),
        }
        popen.return_value = engine

        manager = StockfishManager("stockfish.exe", 1750)

        engine.configure.assert_called_once_with({
            "UCI_LimitStrength": True,
            "UCI_Elo": 1750,
        })
        manager.close()

    @patch("bot.StockfishManager.chess.engine.SimpleEngine.popen_uci")
    def test_clamps_elo_to_engine_range(self, popen):
        engine = MagicMock()
        engine.options = {
            "UCI_LimitStrength": SimpleNamespace(),
            "UCI_Elo": SimpleNamespace(min=1320, max=3190),
        }
        popen.return_value = engine

        manager = StockfishManager("stockfish.exe", 9999)

        self.assertEqual(engine.configure.call_args.args[0]["UCI_Elo"], 3190)
        manager.close()

    @patch("bot.StockfishManager.chess.engine.SimpleEngine.popen_uci")
    def test_dynamic_configure_elo(self, popen):
        engine = MagicMock()
        engine.options = {
            "UCI_LimitStrength": SimpleNamespace(),
            "UCI_Elo": SimpleNamespace(min=1320, max=3190),
        }
        popen.return_value = engine

        manager = StockfishManager("stockfish.exe", 2000)
        manager.configure_elo(2250)
        self.assertEqual(manager.current_elo, 2250)
        self.assertEqual(engine.configure.call_args.args[0]["UCI_Elo"], 2250)
        manager.close()

    @patch("bot.StockfishManager.chess.engine.SimpleEngine.popen_uci")
    def test_get_human_move_picks_from_multipv(self, popen):
        engine = MagicMock()
        engine.options = {
            "UCI_LimitStrength": SimpleNamespace(),
            "UCI_Elo": SimpleNamespace(min=1320, max=3190),
        }
        popen.return_value = engine

        import chess
        board = chess.Board()
        move1 = chess.Move.from_uci("e2e4")
        move2 = chess.Move.from_uci("d2d4")

        # Mock multipv analysis output with close scores
        info1 = {"pv": [move1], "score": chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE)}
        info2 = {"pv": [move2], "score": chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE)}
        engine.analyse.return_value = [info1, info2]

        manager = StockfishManager("stockfish.exe", 2100)
        chosen = manager.get_human_move(board, time_limit=0.1, allow_diversity=True)
        self.assertIn(chosen, ("e2e4", "d2d4"))
        manager.close()

    @patch("bot.StockfishManager.chess.engine.SimpleEngine.popen_uci")
    def test_playing_style_reranks_only_close_stockfish_candidates(self, popen):
        import chess

        engine = MagicMock()
        engine.options = {}
        popen.return_value = engine
        board = chess.Board()
        best = chess.Move.from_uci("e2e4")
        styled = chess.Move.from_uci("d2d4")
        engine.analyse.return_value = [
            {"pv": [best], "score": chess.engine.PovScore(chess.engine.Cp(40), chess.WHITE)},
            {"pv": [styled], "score": chess.engine.PovScore(chess.engine.Cp(30), chess.WHITE)},
        ]
        manager = StockfishManager("stockfish.exe", 3190, limit_strength=False)

        move = manager.get_styled_move(
            board,
            lambda _board, candidate: 10.0 if candidate == "d2d4" else 0.0,
        )

        self.assertEqual(move, "d2d4")
        manager.close()

    @patch("bot.StockfishManager.chess.engine.SimpleEngine.popen_uci")
    def test_evaluate_move_returns_loss_rank_and_restores_strength_limit(self, popen):
        import chess

        engine = MagicMock()
        engine.options = {
            "UCI_LimitStrength": SimpleNamespace(),
            "UCI_Elo": SimpleNamespace(min=1320, max=3190),
        }
        popen.return_value = engine
        board = chess.Board()
        best = chess.Move.from_uci("e2e4")
        actual = chess.Move.from_uci("d2d4")
        candidates = [
            {"pv": [best], "score": chess.engine.PovScore(chess.engine.Cp(40), chess.WHITE)},
            {"pv": [actual], "score": chess.engine.PovScore(chess.engine.Cp(15), chess.WHITE)},
        ]
        actual_info = {
            "pv": [actual],
            "score": chess.engine.PovScore(chess.engine.Cp(15), chess.WHITE),
        }
        engine.analyse.side_effect = [candidates, actual_info]
        manager = StockfishManager("stockfish.exe", 2100)

        result = manager.evaluate_move(board, "d2d4", time_limit=0.1, multipv=2)

        self.assertEqual(result.cp_loss, 25)
        self.assertEqual(result.rank, 2)
        self.assertEqual(result.best_move, "e2e4")
        self.assertEqual(result.best_vs_second_cp, 25)
        self.assertIn(
            {"UCI_LimitStrength": False},
            [call.args[0] for call in engine.configure.call_args_list],
        )
        self.assertEqual(
            engine.configure.call_args.args[0],
            {"UCI_LimitStrength": True, "UCI_Elo": 2100},
        )
        manager.close()

    @patch("bot.StockfishManager.chess.engine.SimpleEngine.popen_uci")
    def test_verified_puzzle_move_uses_bounded_analysis_and_rejects_empty_pv(
        self, popen
    ):
        import chess

        engine = MagicMock()
        engine.options = {}
        popen.return_value = engine
        engine.analyse.return_value = {
            "pv": [chess.Move.from_uci("e2e4")],
            "score": chess.engine.PovScore(chess.engine.Cp(35), chess.WHITE),
        }
        manager = StockfishManager("stockfish.exe", limit_strength=False)

        move = manager.get_verified_puzzle_move(chess.Board())

        self.assertEqual(move, "e2e4")
        self.assertEqual(engine.analyse.call_count, 2)
        limits = [call.args[1] for call in engine.analyse.call_args_list]
        self.assertEqual([limit.time for limit in limits], [0.06, 0.12])
        self.assertTrue(all(limit.depth is None for limit in limits))

        engine.analyse.return_value = {"pv": []}
        with self.assertRaisesRegex(RuntimeError, "principal variation"):
            manager.get_verified_puzzle_move(chess.Board())
        manager.close()

    @patch("bot.StockfishManager.chess.engine.SimpleEngine.popen_uci")
    def test_verified_puzzle_move_uses_bounded_tiebreaker_without_convergence(
        self, popen
    ):
        import chess

        engine = MagicMock()
        engine.options = {}
        popen.return_value = engine
        engine.analyse.side_effect = [
            {"pv": [chess.Move.from_uci("e2e4")]},
            {"pv": [chess.Move.from_uci("d2d4")]},
            {"pv": [chess.Move.from_uci("g1f3")]},
        ]
        manager = StockfishManager("stockfish.exe", limit_strength=False)

        move = manager.get_verified_puzzle_move(chess.Board())

        self.assertEqual(move, "g1f3")
        limits = [call.args[1] for call in engine.analyse.call_args_list]
        self.assertEqual([limit.time for limit in limits], [0.06, 0.12, 0.24])
        manager.close()

    @patch("bot.StockfishManager.chess.engine.SimpleEngine.popen_uci")
    def test_verified_puzzle_move_allows_castling_for_screen_confirmation(self, popen):
        import chess

        engine = MagicMock()
        engine.options = {}
        popen.return_value = engine
        castle = chess.Move.from_uci("e1g1")
        engine.analyse.return_value = {"pv": [castle]}
        manager = StockfishManager("stockfish.exe", limit_strength=False)
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")

        move = manager.get_verified_puzzle_move(board)

        self.assertEqual(move, "e1g1")
        self.assertEqual(engine.analyse.call_count, 2)
        manager.close()

    @patch("bot.StockfishManager.chess.engine.SimpleEngine.popen_uci")
    def test_retry_puzzle_move_excludes_rejected_move_and_uses_more_time(self, popen):
        import chess

        engine = MagicMock()
        engine.options = {}
        engine.analyse.return_value = {"pv": [chess.Move.from_uci("d2d4")]}
        popen.return_value = engine
        manager = StockfishManager("stockfish.exe", limit_strength=False)
        board = chess.Board()

        move = manager.get_retry_puzzle_move(board, {"e2e4"}, retry_count=1)

        self.assertEqual(move, "d2d4")
        call = engine.analyse.call_args
        self.assertGreaterEqual(call.args[1].time, 1.0)
        self.assertNotIn(chess.Move.from_uci("e2e4"), call.kwargs["root_moves"])
        manager.close()

    @patch("bot.StockfishManager.chess.engine.SimpleEngine.popen_uci")
    def test_first_puzzle_attempt_uses_all_legal_moves_and_short_budget(self, popen):
        engine = MagicMock()
        engine.options = {}
        engine.analyse.side_effect = [
            [
                {
                    "pv": [chess.Move.from_uci("e2e4")],
                    "score": chess.engine.PovScore(chess.engine.Cp(220), chess.WHITE),
                },
                {
                    "pv": [chess.Move.from_uci("d2d4")],
                    "score": chess.engine.PovScore(chess.engine.Cp(40), chess.WHITE),
                },
            ],
            {"pv": [chess.Move.from_uci("e2e4")]},
        ]
        popen.return_value = engine
        manager = StockfishManager("stockfish.exe", limit_strength=False)
        board = chess.Board()

        move = manager.get_retry_puzzle_move(board, set(), retry_count=0)

        self.assertEqual(move, "e2e4")
        call = engine.analyse.call_args
        self.assertEqual(engine.analyse.call_count, 2)
        self.assertEqual(
            [item.args[1].time for item in engine.analyse.call_args_list],
            [0.25, 0.40],
        )
        first_call = engine.analyse.call_args_list[0]
        self.assertEqual(first_call.kwargs["multipv"], 2)
        self.assertEqual(set(first_call.kwargs["root_moves"]), set(board.legal_moves))
        manager.close()

    @patch("bot.StockfishManager.chess.engine.SimpleEngine.popen_uci")
    def test_ambiguous_puzzle_position_gets_deeper_tiebreak_search(self, popen):
        engine = MagicMock()
        engine.options = {}
        engine.analyse.side_effect = [
            [
                {
                    "pv": [chess.Move.from_uci("e2e4")],
                    "score": chess.engine.PovScore(chess.engine.Cp(80), chess.WHITE),
                },
                {
                    "pv": [chess.Move.from_uci("d2d4")],
                    "score": chess.engine.PovScore(chess.engine.Cp(55), chess.WHITE),
                },
            ],
            {"pv": [chess.Move.from_uci("g1f3")]},
        ]
        popen.return_value = engine
        manager = StockfishManager("stockfish.exe", limit_strength=False)

        move = manager.get_retry_puzzle_move(chess.Board(), set(), retry_count=0)

        self.assertEqual(move, "g1f3")
        self.assertEqual(
            [item.args[1].time for item in engine.analyse.call_args_list],
            [0.25, 2.0],
        )
        manager.close()


if __name__ == "__main__":
    unittest.main()
