"""Adapter that exposes Kitty Chess through the bot's engine-manager API."""

from pathlib import Path
import sys

import chess


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_KITTY_SOURCE = _PROJECT_ROOT / "kitty-chess_engine" / "src"
if str(_KITTY_SOURCE) not in sys.path:
    sys.path.insert(0, str(_KITTY_SOURCE))

try:
    from kitty_chess.engine import KittyEngine
except ModuleNotFoundError as error:
    if error.name == "kitty_chess":
        raise RuntimeError(
            f"Kitty Chess source was not found at {_KITTY_SOURCE}"
        ) from error
    raise RuntimeError(
        f"Kitty Chess dependency is missing: {error.name}"
    ) from error


class KittyManager:
    """Run the in-process learning engine and translate bot game results."""

    def __init__(self, model_path, depth=3, learning_enabled=True):
        self.model_path = str(model_path)
        self.depth = min(8, max(1, int(depth)))
        self.learning_enabled = bool(learning_enabled)
        self.engine = KittyEngine(model_path=self.model_path)
        self.engine.start_game()
        self._has_experience = False

    def get_best_move(self, board, time_limit=0.5):
        if self.engine is None:
            raise RuntimeError("Kitty engine is closed")
        move = self.engine.choose_move(
            board,
            max_depth=self.depth,
            time_limit_ms=max(10, round(float(time_limit) * 1000)),
        )
        self._has_experience = True
        return move.uci()

    def observe_position(self, board):
        """Record a synchronized position even before Kitty gets a turn."""

        if self.engine is None:
            raise RuntimeError("Kitty engine is closed")
        self.engine.observe_position(board)
        self._has_experience = True

    def get_human_move(self, board, time_limit=0.4, allow_diversity=True):
        return self.get_best_move(board, time_limit)

    def evaluate_position(self, board, colour, time_limit=0.12):
        if self.engine is None:
            raise RuntimeError("Kitty engine is closed")
        score = self.engine.evaluator.evaluate_white(board)
        return score if colour == chess.WHITE else -score

    def finish_game(self, game_result):
        """Learn once from a bot ``GameResult``; return the learning report."""

        if self.engine is None:
            return None
        if not self.learning_enabled or not self._has_experience:
            self.engine.start_game()
            self._has_experience = False
            return None
        winner_is_white = getattr(game_result, "winner_is_white", None)
        pgn_result = (
            "1/2-1/2"
            if winner_is_white is None
            else "1-0" if winner_is_white else "0-1"
        )
        report = self.engine.finish_game(pgn_result)
        self._has_experience = False
        return report

    def learning_stats(self):
        if self.engine is None:
            return None
        return self.engine.learning_stats()

    def close(self, force=False):
        if self.engine is not None:
            self.engine.start_game()
            self.engine = None
        self._has_experience = False
