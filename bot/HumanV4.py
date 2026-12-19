from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import math
import random

import chess

from .EngineFactory import create_engine_manager


class HumanV4:
    ENGINE_TYPES = ("maia", "stockfish", "lc0", "kitty")
    MAX_LOSS_CP = 50

    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self._lock = Lock()
        self._closed = False
        self._engines = {}

    def start(self):
        with ThreadPoolExecutor(max_workers=len(self.ENGINE_TYPES)) as pool:
            list(pool.map(self._start_engine, self.ENGINE_TYPES))
        if not self._snapshot():
            raise RuntimeError("Human V4 could not start any chess engine")

    def _start_engine(self, name):
        try:
            engine = create_engine_manager(self.config, engine_type=name)
        except Exception as error:
            self.logger.warning(f"Human V4 unavailable engine {name}: {error}")
            return
        with self._lock:
            if not self._closed:
                self._engines[name] = engine
                return
        engine.close(force=True)

    def _snapshot(self):
        with self._lock:
            return dict(self._engines)

    def close(self, force=False):
        with self._lock:
            self._closed = True
            engines = list(self._engines.values())
            self._engines.clear()
        for engine in engines:
            try:
                engine.close(force=force)
            except Exception as error:
                self.logger.warning(f"Human V4 engine cleanup failed: {error}")

    def observe_position(self, board):
        kitty = self._snapshot().get("kitty")
        if kitty is not None:
            kitty.observe_position(board)

    def finish_game(self, result):
        kitty = self._snapshot().get("kitty")
        return kitty.finish_game(result) if kitty is not None else None

    def choose_move(self, board, reasoner, style_scorer=None):
        """Return a move, responding engines, and disagreement in [0, 1]."""
        legal = set(board.legal_moves)
        engines = self._snapshot()
        if len(legal) == 1:
            return next(iter(legal)).uci(), tuple(engines), 0.0
        if not legal or not engines:
            raise RuntimeError("Human V4 has no legal move or active engine")

        def propose(name):
            try:
                proposal = engines[name].get_best_move(board.copy(), time_limit=0.35)
                move = chess.Move.from_uci(proposal)
                if move in legal:
                    return move
                self.logger.warning(f"Human V4 ignored illegal {name} move: {proposal}")
            except Exception as error:
                self.logger.warning(f"Human V4 proposal failed for {name}: {error}")
            return None

        names = [name for name in self.ENGINE_TYPES if name in engines]
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            votes = {
                name: move for name, move in zip(names, pool.map(propose, names))
                if move is not None
            }
        if not votes:
            raise RuntimeError("Human V4 received no legal proposals")
        moves = list(dict.fromkeys(votes.values()))
        agreement = {move: list(votes.values()).count(move) for move in moves}
        disagreement = 1 - max(agreement.values()) / len(votes)
        for move in moves:
            after = board.copy(stack=False)
            after.push(move)
            if after.is_checkmate():
                return move.uci(), tuple(votes), disagreement

        scores = {}
        if "stockfish" in engines and len(moves) > 1:
            try:
                scores = engines["stockfish"].compare_candidates(board, moves, 0.25)
            except Exception as error:
                self.logger.warning(f"Human V4 candidate verification failed: {error}")

        if scores:
            cp = {move: score.score(mate_score=10000) for move, score in scores.items()}
            best = max(scores, key=scores.get)
            if scores[best].is_mate():
                return best.uci(), tuple(votes), disagreement
            moves = [
                move for move in moves if move in cp
                and not scores[move].is_mate()
                and cp[best] - cp[move] <= self.MAX_LOSS_CP
            ]
            loss = {move: cp[best] - cp[move] for move in moves}
        else:
            loss = dict.fromkeys(moves, 0)
            if reasoner.check_material_risk:
                risks = {move: reasoner.material_risk_score(board, move.uci()) for move in moves}
                lowest_risk = min(risks.values())
                moves = [move for move in moves if risks[move] == lowest_risk]

        weights = []
        for move in moves:
            style = style_scorer(board, move.uci()) if style_scorer else 0.0
            maia_preference = 1.1 if votes.get("maia") == move else 0.0
            weights.append(
                math.exp(min(1.0, max(-1.0, style)) + maia_preference - loss[move] / 24)
                * agreement[move]
            )
        if reasoner.human_move_diversity:
            move = random.choices(moves, weights=weights, k=1)[0]
        else:
            move = max(zip(moves, weights), key=lambda item: item[1])[0]
        return move.uci(), tuple(votes), disagreement
