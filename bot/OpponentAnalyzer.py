from dataclasses import dataclass
from math import sqrt
from statistics import pstdev

import chess


MINIMUM_SAMPLES = 12
INITIAL_BACK_RANK = {
    square: piece
    for square, piece in chess.Board().piece_map().items()
    if piece.piece_type != chess.PAWN
}


@dataclass(frozen=True)
class MoveEvaluation:
    cp_loss: float
    rank: int | None
    best_move: str
    best_vs_second_cp: float | None = None


@dataclass(frozen=True)
class MoveQualitySample:
    cp_loss: float
    rank: int | None
    engine_informative: bool = True


@dataclass(frozen=True)
class OpponentAnalysisReport:
    sample_count: int
    estimated_elo: int | None
    elo_low: int | None
    elo_high: int | None
    confidence: str
    engine_likelihood: str
    average_cp_loss: float | None
    top_move_rate: float | None
    informative: bool = True
    engine_sample_count: int = 0
    finalized: bool = False

    @property
    def has_enough_samples(self):
        return self.engine_sample_count >= MINIMUM_SAMPLES


class OpponentAnalyzer:
    """Estimate game performance without claiming a cheat verdict or true rating."""

    def __init__(self, time_limit=0.2):
        self.time_limit = max(0.05, min(0.5, float(time_limit)))
        self._samples = []
        self._peak_engine_likelihood = "low"

    def reset(self, preserve_peak=False):
        self._samples.clear()
        if not preserve_peak:
            self._peak_engine_likelihood = "low"

    @staticmethod
    def _looks_like_opening(board):
        home_pieces = sum(
            board.piece_at(square) == piece
            for square, piece in INITIAL_BACK_RANK.items()
        )
        return len(board.piece_map()) >= 28 and home_pieces >= 10

    def analyze_move(self, engine_manager, board, move):
        legal_count = board.legal_moves.count()
        if legal_count <= 0:
            return self.report(informative=False)

        # Every observed move contributes to the provisional Elo estimate. Opening
        # theory and forced positions remain excluded from engine-like evidence,
        # because they do not distinguish human play from engine assistance.
        engine_informative = (
            not self._looks_like_opening(board)
            and legal_count > 3
        )

        evaluation = engine_manager.evaluate_move(
            board,
            move,
            time_limit=self.time_limit,
            multipv=min(3, legal_count),
        )
        self._samples.append(MoveQualitySample(
            cp_loss=max(0.0, min(1000.0, float(evaluation.cp_loss))),
            rank=evaluation.rank,
            engine_informative=engine_informative,
        ))
        return self.report(informative=engine_informative)

    def report(self, informative=True, final=False):
        count = len(self._samples)
        if not count:
            return OpponentAnalysisReport(
                sample_count=0,
                estimated_elo=None,
                elo_low=None,
                elo_high=None,
                confidence="low",
                engine_likelihood="low",
                average_cp_loss=None,
                top_move_rate=None,
                informative=informative,
                engine_sample_count=0,
                finalized=final,
            )

        losses = [sample.cp_loss for sample in self._samples]
        average_loss = sum(losses) / count
        top_move_rate = sum(sample.rank == 1 for sample in self._samples) / count
        top_three_rate = sum(
            sample.rank is not None and sample.rank <= 3 for sample in self._samples
        ) / count

        # This is a broad performance estimate for the observed sample. It is not
        # calibrated as a platform rating and should always be presented as a range.
        loss_elo = 3000.0 - 18.0 * average_loss
        rank_elo = 800.0 + 2400.0 * top_move_rate
        performance_elo = 0.7 * loss_elo + 0.3 * rank_elo
        # A tiny sample describes performance in those positions, not stable
        # playing strength. Two virtual 1500-Elo observations keep the first
        # estimate realistic; their influence fades naturally as moves arrive.
        prior_games = 2.0
        estimated_elo = round(
            (
                count * performance_elo
                + prior_games * 1500.0
            )
            / (count + prior_games)
            / 50.0
        ) * 50
        estimated_elo = int(min(3200, max(600, estimated_elo)))
        spread = pstdev(losses)
        margin = max(200, round((900.0 / sqrt(count) + spread * 2.0) / 50.0) * 50)
        elo_low = int(max(600, estimated_elo - margin))
        elo_high = int(min(3200, estimated_elo + margin))

        if count >= 30 and spread <= 45:
            confidence = "high"
        elif count >= 18 and spread <= 80:
            confidence = "medium"
        else:
            confidence = "low"

        # During a live game, opening theory is excluded to avoid premature
        # accusations. At game end, use the complete observed performance so a
        # short, engine-strength bot game still receives a meaningful verdict.
        engine_samples = (
            list(self._samples)
            if final
            else [sample for sample in self._samples if sample.engine_informative]
        )
        engine_count = len(engine_samples)
        if engine_count:
            scoring_samples = engine_samples
            if final and engine_count >= 8:
                # Screen recognition and position resync can produce a small
                # number of extreme CPL outliers. A final whole-game verdict
                # should be robust to those measurement errors, while the live
                # monitor remains deliberately conservative.
                trim_count = min(
                    engine_count - 1,
                    max(1, int(engine_count * 0.25)),
                )
                scoring_samples = sorted(
                    engine_samples,
                    key=lambda sample: sample.cp_loss,
                )[:-trim_count]
            scoring_count = len(scoring_samples)
            engine_losses = [sample.cp_loss for sample in scoring_samples]
            engine_average_loss = sum(engine_losses) / scoring_count
            engine_top_move_rate = sum(
                sample.rank == 1 for sample in scoring_samples
            ) / scoring_count
            engine_top_three_rate = sum(
                sample.rank is not None and sample.rank <= 3
                for sample in scoring_samples
            ) / scoring_count
            engine_spread = pstdev(engine_losses)
            quality = (
                0.5 * engine_top_move_rate
                + 0.25 * engine_top_three_rate
                + 0.25 * max(0.0, 1.0 - engine_average_loss / 80.0)
            )
            consistency = max(0.0, 1.0 - engine_spread / 80.0)
            signal = max(
                0.0,
                min(
                    1.0,
                    (0.8 * quality + 0.2 * consistency - 0.62) / 0.30,
                ),
            )
        else:
            signal = 0.0
        engine_likelihood = "high" if signal >= 0.7 else "medium" if signal >= 0.35 else "low"
        likelihood_rank = {"low": 0, "medium": 1, "high": 2}
        if (
            likelihood_rank[engine_likelihood]
            < likelihood_rank[self._peak_engine_likelihood]
        ):
            engine_likelihood = self._peak_engine_likelihood
        else:
            self._peak_engine_likelihood = engine_likelihood

        return OpponentAnalysisReport(
            sample_count=count,
            estimated_elo=estimated_elo,
            elo_low=elo_low,
            elo_high=elo_high,
            confidence=confidence,
            engine_likelihood=engine_likelihood,
            average_cp_loss=average_loss,
            top_move_rate=top_move_rate,
            informative=informative,
            engine_sample_count=engine_count,
            finalized=final,
        )
