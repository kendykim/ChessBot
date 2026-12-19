"""High-level engine facade."""

from __future__ import annotations

import copy
from pathlib import Path

import chess

from .evaluation import StaticEvaluator, extract_features
from .learning import LearningModel, LearningReport, OnlineLearner
from .search import SearchResult, Searcher


class KittyEngine:
    """Standalone chess engine with a stable API for CLI and UCI adapters."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        learning_rate: float = 0.025,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.model = (
            LearningModel.load(self.model_path)
            if self.model_path is not None
            else LearningModel()
        )
        self.evaluator = StaticEvaluator(self.model.weights)
        self.searcher = Searcher(self.evaluator)
        self.learner = OnlineLearner(learning_rate)
        self.last_search: SearchResult | None = None
        self._game_samples: list[tuple[float, ...]] = []
        self._last_sample_fen: str | None = None

    def start_game(self) -> None:
        """Clear transient experience while retaining the learned model."""

        self._game_samples.clear()
        self._last_sample_fen = None

    def observe_position(self, board: chess.Board) -> None:
        """Add one position to the current game's learning trace."""

        position_key = board.fen(en_passant="fen")
        if position_key == self._last_sample_fen:
            return
        self._game_samples.append(extract_features(board))
        self._last_sample_fen = position_key

    def choose_move(
        self,
        board: chess.Board,
        *,
        max_depth: int = 3,
        time_limit_ms: int | None = None,
    ) -> chess.Move:
        self.observe_position(board)
        self.last_search = self.searcher.search(
            board, max_depth=max_depth, time_limit_ms=time_limit_ms
        )
        return self.last_search.move

    def finish_game(self, result: str) -> LearningReport:
        """Learn from a standard PGN result and atomically persist the model."""

        snapshot = copy.deepcopy(self.model)
        try:
            report = self.learner.learn(self.model, self._game_samples, result)
            if self.model_path is not None:
                self.model.save(self.model_path)
        except Exception:
            # Keep both the trace and the last durable model intact so callers
            # can fix storage and retry exactly once.
            self.model = snapshot
            self.evaluator.weights = self.model.weights
            raise
        # The evaluator holds the same list, but assigning is explicit and robust
        # if a different evaluator implementation is added later.
        self.evaluator.weights = self.model.weights
        self.start_game()
        return report

    def learning_stats(self) -> dict[str, object]:
        return self.model.stats()
