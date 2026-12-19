import chess.engine

from .config import MAX_LC0_ELO, MIN_LC0_ELO


class Lc0Manager:
    """Run a regular LC0 network with an Elo-shaped search budget.

    LC0 does not expose Stockfish's ``UCI_LimitStrength``/``UCI_Elo``
    options. The selected Elo is therefore translated to an exponential node
    budget: every 600 Elo multiplies the search by ten.
    """

    def __init__(self, lc0_path, weights_path, elo=2600):
        self.lc0_path = str(lc0_path)
        self.weights_path = str(weights_path)
        self.current_elo = MIN_LC0_ELO
        self.search_nodes = 1
        self.last_risk_adjustment = None
        self.engine = chess.engine.SimpleEngine.popen_uci([
            self.lc0_path,
            f"--weights={self.weights_path}",
        ])
        self.configure_elo(elo)

    @staticmethod
    def elo_to_nodes(elo):
        bounded = min(MAX_LC0_ELO, max(MIN_LC0_ELO, int(elo)))
        return max(1, int(round(10 ** ((bounded - MIN_LC0_ELO) / 600.0))))

    def configure_elo(self, elo):
        """Update the approximate strength used by subsequent searches."""
        self.current_elo = min(MAX_LC0_ELO, max(MIN_LC0_ELO, int(elo)))
        self.search_nodes = self.elo_to_nodes(self.current_elo)

    @staticmethod
    def _score_cp(info, colour):
        score = info.get("score") if info else None
        if score is None:
            return None
        return score.pov(colour).score(mate_score=10000)

    def get_best_move(self, board, time_limit=0.5):
        if self.engine is None:
            raise RuntimeError("LC0 engine is closed")
        result = self.engine.play(
            board,
            chess.engine.Limit(
                time=max(0.05, float(time_limit)),
                nodes=self.search_nodes,
            ),
        )
        if result.move is None:
            raise RuntimeError("LC0 did not return a move")
        return str(result.move)

    def get_human_move(self, board, time_limit=0.4, allow_diversity=True):
        return self.get_best_move(board, time_limit)

    def get_styled_move(
        self, board, style_scorer, time_limit=0.5, multipv=5, max_cp_loss=80
    ):
        """Choose a personality-compatible move among close LC0 candidates."""
        if self.engine is None:
            raise RuntimeError("LC0 engine is closed")
        if style_scorer is None:
            return self.get_best_move(board, time_limit)
        candidate_count = min(max(1, int(multipv)), board.legal_moves.count())
        try:
            analysis = self.engine.analyse(
                board,
                chess.engine.Limit(
                    time=max(0.05, float(time_limit)),
                    nodes=self.search_nodes,
                ),
                multipv=candidate_count,
            )
            if isinstance(analysis, dict):
                analysis = [analysis]
            candidates = []
            for index, info in enumerate(analysis or []):
                pv = info.get("pv") or []
                cp = self._score_cp(info, board.turn)
                if pv and cp is not None:
                    candidates.append((index, pv[0], cp))
            if not candidates:
                return self.get_best_move(board, time_limit)
            best_cp = candidates[0][2]
            eligible = [
                item for item in candidates if best_cp - item[2] <= max_cp_loss
            ]
            _, move, _ = max(
                eligible,
                key=lambda item: (
                    float(style_scorer(board, str(item[1])))
                    - (best_cp - item[2]) / 35.0
                    - item[0] * 0.15
                ),
            )
            return str(move)
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError, OSError):
            return self.get_best_move(board, time_limit)

    def evaluate_position(self, board, colour, time_limit=0.12):
        """Return centipawns from ``colour``'s point of view for rescue logic."""
        if self.engine is None:
            raise RuntimeError("LC0 engine is closed")
        info = self.engine.analyse(
            board,
            chess.engine.Limit(
                time=max(0.05, float(time_limit)),
                nodes=max(128, self.search_nodes),
            ),
        )
        score = self._score_cp(info, colour)
        if score is None:
            raise RuntimeError("LC0 returned no position score")
        return int(score)

    def close(self, force=False):
        if self.engine is not None:
            try:
                if force:
                    self.engine.close()
                else:
                    self.engine.quit()
            finally:
                self.engine = None
