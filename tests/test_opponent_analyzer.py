import unittest

import chess

from bot.OpponentAnalyzer import MINIMUM_SAMPLES, MoveEvaluation, OpponentAnalyzer


class FakeAnalysisEngine:
    def __init__(self, cp_loss=10, rank=1, best_vs_second_cp=20):
        self.cp_loss = cp_loss
        self.rank = rank
        self.best_vs_second_cp = best_vs_second_cp
        self.calls = 0

    def evaluate_move(self, board, move, time_limit, multipv):
        self.calls += 1
        return MoveEvaluation(
            self.cp_loss,
            self.rank,
            "e2e4",
            self.best_vs_second_cp,
        )


class SequenceAnalysisEngine:
    def __init__(self, evaluations):
        self.evaluations = iter(evaluations)

    def evaluate_move(self, board, move, time_limit, multipv):
        cp_loss, rank = next(self.evaluations)
        return MoveEvaluation(cp_loss, rank, "e2e4", 20)


class OpponentAnalyzerTests(unittest.TestCase):
    @staticmethod
    def midgame_board():
        return chess.Board(
            "r3k2r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R3K2R w KQkq - 0 9"
        )

    def test_collects_move_quality_and_exposes_estimate_after_minimum_sample(self):
        analyzer = OpponentAnalyzer(time_limit=0.1)
        engine = FakeAnalysisEngine(cp_loss=10, rank=1)
        board = self.midgame_board()

        for _ in range(MINIMUM_SAMPLES):
            move = min(board.legal_moves, key=lambda candidate: candidate.uci())
            report = analyzer.analyze_move(engine, board, move.uci())
            board.push(move)

        self.assertTrue(report.has_enough_samples)
        self.assertEqual(report.sample_count, MINIMUM_SAMPLES)
        self.assertEqual(report.average_cp_loss, 10)
        self.assertEqual(report.top_move_rate, 1)
        self.assertGreaterEqual(report.estimated_elo, 2700)
        self.assertLess(report.elo_low, report.elo_high)
        self.assertEqual(report.confidence, "low")

    def test_estimates_elo_from_the_opponents_first_opening_move(self):
        analyzer = OpponentAnalyzer()
        engine = FakeAnalysisEngine(cp_loss=18, rank=2)

        report = analyzer.analyze_move(engine, chess.Board(), "e2e4")

        self.assertEqual(report.sample_count, 1)
        self.assertEqual(report.engine_sample_count, 0)
        self.assertIsNotNone(report.estimated_elo)
        self.assertIsNotNone(report.elo_low)
        self.assertIsNotNone(report.elo_high)
        self.assertFalse(report.informative)

    def test_elo_estimate_is_shrunk_until_enough_moves_are_observed(self):
        analyzer = OpponentAnalyzer()
        engine = FakeAnalysisEngine(cp_loss=0, rank=1)

        first = analyzer.analyze_move(engine, chess.Board(), "e2e4")
        for _ in range(11):
            later = analyzer.analyze_move(engine, chess.Board(), "e2e4")

        self.assertGreaterEqual(first.estimated_elo, 1500)
        self.assertLessEqual(first.estimated_elo, 2100)
        self.assertGreaterEqual(later.estimated_elo, 2500)
        self.assertGreater(later.estimated_elo, first.estimated_elo)

    def test_skips_positions_without_a_choice(self):
        analyzer = OpponentAnalyzer()
        engine = FakeAnalysisEngine()
        checkmated_board = chess.Board("7k/5Q2/7K/8/8/8/8/8 b - - 0 1")

        report = analyzer.analyze_move(engine, checkmated_board, "h8h7")

        self.assertFalse(report.informative)
        self.assertEqual(report.sample_count, 0)
        self.assertEqual(engine.calls, 0)

    def test_engine_likelihood_requires_a_consistent_multi_move_sample(self):
        analyzer = OpponentAnalyzer()
        engine = FakeAnalysisEngine(cp_loss=0, rank=1)
        board = self.midgame_board()

        for _ in range(20):
            report = analyzer.analyze_move(engine, board, "d2d4")

        self.assertEqual(report.engine_likelihood, "high")

    def test_perfect_minimum_sample_is_a_high_engine_signal(self):
        analyzer = OpponentAnalyzer()
        engine = FakeAnalysisEngine(cp_loss=0, rank=1)
        board = self.midgame_board()

        for _ in range(MINIMUM_SAMPLES):
            report = analyzer.analyze_move(engine, board, "d2d4")

        self.assertEqual(report.engine_likelihood, "high")

    def test_short_perfect_mechanical_turk_profile_is_not_reported_as_low(self):
        analyzer = OpponentAnalyzer()
        engine = FakeAnalysisEngine(cp_loss=0, rank=1)
        board = self.midgame_board()

        for _ in range(4):
            report = analyzer.analyze_move(engine, board, "d2d4")

        self.assertEqual(report.engine_sample_count, 4)
        self.assertIn(report.engine_likelihood, ("medium", "high"))

    def test_final_short_turk_profile_uses_the_whole_game(self):
        analyzer = OpponentAnalyzer()
        engine = FakeAnalysisEngine(cp_loss=0, rank=1)

        for _ in range(12):
            analyzer.analyze_move(engine, chess.Board(), "e2e4")

        report = analyzer.report(final=True)

        self.assertTrue(report.finalized)
        self.assertEqual(report.engine_sample_count, 12)
        self.assertEqual(report.engine_likelihood, "high")

    def test_final_turk_profile_tolerates_a_few_noisy_evaluations(self):
        analyzer = OpponentAnalyzer()
        engine = SequenceAnalysisEngine(
            [(0, 1)] * 9 + [(120, 3)] * 3
        )

        for _ in range(12):
            analyzer.analyze_move(engine, chess.Board(), "e2e4")

        report = analyzer.report(final=True)

        self.assertGreaterEqual(report.estimated_elo, 2350)
        self.assertIn(report.engine_likelihood, ("medium", "high"))

    def test_final_varied_human_profile_remains_low(self):
        analyzer = OpponentAnalyzer()
        engine = SequenceAnalysisEngine(
            [(10, 1), (25, 2), (60, 3), (110, None)] * 3
        )

        for _ in range(12):
            analyzer.analyze_move(engine, chess.Board(), "e2e4")

        report = analyzer.report(final=True)

        self.assertEqual(report.engine_likelihood, "low")

    def test_varied_high_accuracy_minimum_sample_is_a_high_engine_signal(self):
        analyzer = OpponentAnalyzer()
        engine = SequenceAnalysisEngine([
            (0, 1), (3, 1), (5, 2), (8, 1), (2, 3), (6, 1),
            (4, 2), (1, 1), (7, 1), (2, 2), (5, 1), (3, 1),
        ])
        board = self.midgame_board()

        for _ in range(MINIMUM_SAMPLES):
            move = min(board.legal_moves, key=lambda candidate: candidate.uci())
            report = analyzer.analyze_move(engine, board, move.uci())
            board.push(move)

        self.assertEqual(report.sample_count, MINIMUM_SAMPLES)
        self.assertEqual(report.engine_likelihood, "high")
        self.assertGreaterEqual(report.estimated_elo, 2550)

    def test_decisive_best_move_is_retained_as_part_of_full_game_profile(self):
        analyzer = OpponentAnalyzer()
        engine = FakeAnalysisEngine(
            cp_loss=0,
            rank=1,
            best_vs_second_cp=240,
        )

        report = analyzer.analyze_move(engine, self.midgame_board(), "d2d4")

        self.assertTrue(report.informative)
        self.assertEqual(report.sample_count, 1)

    def test_opening_moves_update_elo_but_not_engine_evidence(self):
        analyzer = OpponentAnalyzer()
        engine = FakeAnalysisEngine(cp_loss=0, rank=1)

        report = analyzer.analyze_move(engine, chess.Board(), "e2e4")

        self.assertFalse(report.informative)
        self.assertEqual(report.sample_count, 1)
        self.assertEqual(report.engine_sample_count, 0)
        self.assertIsNotNone(report.estimated_elo)
        self.assertEqual(engine.calls, 1)

    def test_engine_monitoring_continues_after_minimum_sample(self):
        analyzer = OpponentAnalyzer()
        engine = FakeAnalysisEngine(cp_loss=4, rank=1)
        board = self.midgame_board()

        for _ in range(MINIMUM_SAMPLES + 5):
            report = analyzer.analyze_move(engine, board, "d2d4")

        self.assertTrue(report.has_enough_samples)
        self.assertEqual(report.engine_sample_count, MINIMUM_SAMPLES + 5)
        self.assertEqual(report.sample_count, MINIMUM_SAMPLES + 5)
        self.assertEqual(engine.calls, MINIMUM_SAMPLES + 5)

    def test_engine_signal_never_decreases_during_the_same_game(self):
        analyzer = OpponentAnalyzer()
        strong = FakeAnalysisEngine(cp_loss=0, rank=1)
        weak = FakeAnalysisEngine(cp_loss=180, rank=None)
        board = self.midgame_board()

        for _ in range(4):
            suspicious = analyzer.analyze_move(strong, board, "d2d4")
        for _ in range(16):
            later = analyzer.analyze_move(weak, board, "d2d4")

        self.assertIn(suspicious.engine_likelihood, ("medium", "high"))
        self.assertEqual(later.engine_likelihood, suspicious.engine_likelihood)

        analyzer.reset()

        self.assertEqual(analyzer.report().engine_likelihood, "low")

    def test_resync_can_clear_samples_without_clearing_engine_suspicion(self):
        analyzer = OpponentAnalyzer()
        strong = FakeAnalysisEngine(cp_loss=0, rank=1)
        weak = FakeAnalysisEngine(cp_loss=180, rank=None)
        board = self.midgame_board()

        for _ in range(4):
            analyzer.analyze_move(strong, board, "d2d4")
        analyzer.reset(preserve_peak=True)
        report = analyzer.analyze_move(weak, board, "d2d4")

        self.assertEqual(report.sample_count, 1)
        self.assertEqual(report.engine_likelihood, "high")

    def test_reset_discards_samples_after_position_resync(self):
        analyzer = OpponentAnalyzer()
        engine = FakeAnalysisEngine()
        analyzer.analyze_move(engine, self.midgame_board(), "d2d4")

        analyzer.reset()

        self.assertEqual(analyzer.report().sample_count, 0)


if __name__ == "__main__":
    unittest.main()
