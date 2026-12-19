import random
import chess.engine

from .OpponentAnalyzer import MoveEvaluation

class StockfishManager:

    PUZZLE_SEARCH_TIMES = (0.06, 0.12)
    PUZZLE_TIEBREAK_TIME = 0.24
    PUZZLE_CANDIDATE_TIME = 0.25
    PUZZLE_VERIFY_TIME = 0.40

    def __init__(self, stockfish_path_name, elo=3190, limit_strength=True):
        self.engine = chess.engine.SimpleEngine.popen_uci(stockfish_path_name)
        self.current_elo = int(elo)
        self.limit_strength = bool(limit_strength)
        options = self.engine.options
        if self.limit_strength and "UCI_LimitStrength" in options and "UCI_Elo" in options:
            elo_option = options["UCI_Elo"]
            bounded_elo = min(elo_option.max, max(elo_option.min, int(elo)))
            self.current_elo = bounded_elo
            self.engine.configure({
                "UCI_LimitStrength": True,
                "UCI_Elo": bounded_elo,
            })

    def configure_elo(self, elo):
        """Dynamically update engine Elo strength for the current turn."""
        if self.engine is None:
            return
        options = self.engine.options
        if "UCI_LimitStrength" in options and "UCI_Elo" in options:
            elo_option = options["UCI_Elo"]
            bounded_elo = min(elo_option.max, max(elo_option.min, int(elo)))
            self.current_elo = bounded_elo
            self.engine.configure({
                "UCI_LimitStrength": True,
                "UCI_Elo": bounded_elo,
            })

    @staticmethod
    def _score_cp(info, colour):
        score = info.get("score") if info else None
        if score is None:
            return None
        return score.pov(colour).score(mate_score=10000)

    def compare_candidates(self, board, moves, time_limit):
        """Score proposals in one full-strength MultiPV search."""
        options = self.engine.options
        analysis = self.engine.analyse(
            board,
            chess.engine.Limit(time=time_limit),
            root_moves=moves,
            multipv=len(moves),
            options={"UCI_LimitStrength": False} if "UCI_LimitStrength" in options else {},
        )
        return {
            entry["pv"][0]: entry["score"].pov(board.turn)
            for entry in analysis
            if entry.get("pv") and entry.get("score") is not None
            and entry["pv"][0] in moves
        }

    def evaluate_position(self, board, colour, time_limit=0.12):
        """Return centipawns from ``colour``'s point of view."""
        if self.engine is None:
            raise RuntimeError("Stockfish engine is closed")
        info = self.engine.analyse(
            board,
            chess.engine.Limit(time=max(0.05, float(time_limit))),
        )
        score = self._score_cp(info, colour)
        if score is None:
            raise RuntimeError("Stockfish returned no position score")
        return int(score)

    def evaluate_move(self, board, move, time_limit=0.2, multipv=3):
        """Compare a legal move with full-strength engine candidates."""
        if self.engine is None:
            raise RuntimeError("Stockfish engine is closed")
        move = chess.Move.from_uci(str(move))
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move for analysis: {move}")

        legal_count = board.legal_moves.count()
        candidate_count = max(1, min(int(multipv), legal_count))
        temporarily_unlimited = (
            self.limit_strength
            and "UCI_LimitStrength" in self.engine.options
            and "UCI_Elo" in self.engine.options
        )
        if temporarily_unlimited:
            self.engine.configure({"UCI_LimitStrength": False})

        try:
            candidates = self.engine.analyse(
                board,
                chess.engine.Limit(time=max(0.05, float(time_limit))),
                multipv=candidate_count,
            )
            if isinstance(candidates, dict):
                candidates = [candidates]
            mover = board.turn
            best_cp = self._score_cp(candidates[0], mover) if candidates else None
            rank = None
            actual_cp = None
            for index, info in enumerate(candidates, start=1):
                pv = info.get("pv") or []
                if pv and pv[0] == move:
                    rank = index
                    actual_cp = self._score_cp(info, mover)
                    break
            if actual_cp is None:
                actual = self.engine.analyse(
                    board,
                    chess.engine.Limit(time=max(0.05, float(time_limit))),
                    root_moves=[move],
                )
                actual_cp = self._score_cp(actual, mover)
            if best_cp is None or actual_cp is None:
                raise RuntimeError("Stockfish returned no comparable score")

            second_cp = self._score_cp(candidates[1], mover) if len(candidates) > 1 else None
            return MoveEvaluation(
                cp_loss=max(0, best_cp - actual_cp),
                rank=rank,
                best_move=str((candidates[0].get("pv") or [None])[0]),
                best_vs_second_cp=(
                    max(0, best_cp - second_cp) if second_cp is not None else None
                ),
            )
        finally:
            if temporarily_unlimited and self.engine is not None:
                self.engine.configure({
                    "UCI_LimitStrength": True,
                    "UCI_Elo": self.current_elo,
                })

    def get_best_move(self, board, time_limit=0.5):
        if self.engine is None:
            raise RuntimeError("Stockfish engine is closed")
        return str(self.engine.play(board, chess.engine.Limit(time=time_limit)).move)

    def _analyse_puzzle_move(self, board, time_limit):
        info = self.engine.analyse(
            board,
            chess.engine.Limit(time=max(0.01, float(time_limit))),
        )
        pv = info.get("pv") if info else None
        if not pv:
            raise RuntimeError("Stockfish returned no principal variation")
        move = pv[0]
        if move not in board.legal_moves:
            raise RuntimeError(f"Stockfish returned an illegal puzzle move: {move}")
        return move

    def get_verified_puzzle_move(self, board):
        """Return a strong puzzle move using short Stockfish time limits."""
        if self.engine is None:
            raise RuntimeError("Stockfish engine is closed")
        selected_moves = [
            self._analyse_puzzle_move(board, time_limit)
            for time_limit in self.PUZZLE_SEARCH_TIMES
        ]
        if len(set(selected_moves)) == 1:
            return str(selected_moves[0])

        # Only ambiguous positions pay for a third search. Its larger bounded
        # budget is the strongest available answer and avoids an unbounded
        # depth search stalling the whole real-time Battle.
        return str(self._analyse_puzzle_move(board, self.PUZZLE_TIEBREAK_TIME))

    def get_retry_puzzle_move(self, board, rejected_moves, retry_count=1):
        """Search longer while excluding moves Chess.com already marked wrong."""
        if self.engine is None:
            raise RuntimeError("Stockfish engine is closed")
        rejected = {str(move).lower() for move in (rejected_moves or ())}
        candidates = [
            move for move in board.legal_moves if move.uci().lower() not in rejected
        ]
        if not candidates:
            raise RuntimeError("No legal puzzle moves remain after rejected moves")
        def analyse(time_limit):
            info = self.engine.analyse(
                board,
                chess.engine.Limit(time=time_limit),
                root_moves=candidates,
            )
            pv = info.get("pv") if info else None
            if not pv or pv[0] not in candidates:
                raise RuntimeError("Stockfish returned no valid retry puzzle move")
            return pv[0]

        retry_count = max(0, int(retry_count))
        if retry_count == 0:
            # One short MultiPV pass is faster than two sequential searches and
            # also tells us whether the best move is clearly separated from the
            # runner-up. Only ambiguous positions pay for the deep tie-break.
            candidate_count = min(2, len(candidates))
            infos = self.engine.analyse(
                board,
                chess.engine.Limit(time=self.PUZZLE_CANDIDATE_TIME),
                root_moves=candidates,
                multipv=candidate_count,
            )
            if isinstance(infos, dict):
                infos = [infos]
            if not infos:
                raise RuntimeError("Stockfish returned no puzzle candidates")
            top_pv = infos[0].get("pv") or []
            if not top_pv or top_pv[0] not in candidates:
                raise RuntimeError("Stockfish returned no valid puzzle move")
            if len(infos) == 1:
                return top_pv[0].uci()
            first_score = self._score_cp(infos[0], board.turn)
            second_score = self._score_cp(infos[1], board.turn)
            if (
                first_score is not None
                and second_score is not None
                and first_score - second_score >= 120
            ):
                # The verifier must search longer than the candidate pass;
                # a shorter pass mostly repeats the same cached shallow PV.
                verified_move = analyse(self.PUZZLE_VERIFY_TIME)
                if verified_move == top_pv[0]:
                    return top_pv[0].uci()
            return analyse(2.0).uci()

        return analyse(min(4.0, 0.75 + 0.75 * retry_count)).uci()

    def get_styled_move(
        self, board, style_scorer, time_limit=0.5, multipv=5, max_cp_loss=80
    ):
        """Choose by personality among strong Stockfish candidates."""
        if self.engine is None:
            raise RuntimeError("Stockfish engine is closed")
        if style_scorer is None:
            return self.get_best_move(board, time_limit)
        candidate_count = min(max(1, int(multipv)), board.legal_moves.count())
        try:
            analysis = self.engine.analyse(
                board,
                chess.engine.Limit(time=max(0.05, float(time_limit))),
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

    def get_human_move(self, board, time_limit=0.4, allow_diversity=True):
        """Select a realistic human move, occasionally choosing close second options."""
        if self.engine is None:
            raise RuntimeError("Stockfish engine is closed")
        if not allow_diversity or self.current_elo >= 2850:
            return self.get_best_move(board, time_limit)
        try:
            analysis = self.engine.analyse(
                board,
                chess.engine.Limit(time=min(0.35, time_limit)),
                multipv=min(3, len(list(board.legal_moves))),
            )
            if not analysis:
                return self.get_best_move(board, time_limit)

            pvs = []
            for entry in analysis:
                pv = entry.get("pv")
                score = entry.get("score")
                if pv and score:
                    pvs.append((pv[0], score))

            if len(pvs) <= 1:
                return str(pvs[0][0]) if pvs else self.get_best_move(board, time_limit)

            best_move, best_score = pvs[0]
            second_move, second_score = pvs[1]

            best_cp = best_score.pov(board.turn).score(mate_score=10000)
            second_cp = second_score.pov(board.turn).score(mate_score=10000)

            # If the 2nd best move is very close (< 35 centipawns), human may naturally choose it (~25% of the time)
            if best_cp is not None and second_cp is not None:
                diff = best_cp - second_cp
                if 0 <= diff <= 35 and random.random() < 0.25:
                    return str(second_move)

            return str(best_move)
        except Exception:
            return self.get_best_move(board, time_limit)

    def close(self, force=False):
        if self.engine is not None:
            try:
                if force:
                    self.engine.close()
                else:
                    self.engine.quit()
            finally:
                self.engine = None

        
