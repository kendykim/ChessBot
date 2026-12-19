"""Universal Chess Interface adapter for Kitty Chess Engine."""

from __future__ import annotations

import sys
from typing import TextIO

import chess

from .engine import KittyEngine
from .search import MATE_SCORE


class UCIController:
    """Stateful, testable UCI command processor."""

    def __init__(self, engine: KittyEngine) -> None:
        self.engine = engine
        self.board = chess.Board()
        self.learning_enabled = True
        self.should_quit = False
        self._game_finished = False

    def handle(self, command: str) -> list[str]:
        command = command.strip()
        if not command:
            return []
        tokens = command.split()
        name = tokens[0].lower()
        try:
            if name == "uci":
                return [
                    "id name Kitty Learning 0.1.0",
                    "id author Kitty Chess Project",
                    "option name Learning type check default true",
                    "uciok",
                ]
            if name == "isready":
                return ["readyok"]
            if name == "ucinewgame":
                self._learn_finished_position(self.board)
                self.board.reset()
                self.engine.start_game()
                self._game_finished = False
                return []
            if name == "position":
                self._set_position(tokens[1:])
                learned = self._learn_finished_position(self.board)
                return [learned] if learned is not None else []
            if name == "go":
                return self._go(tokens[1:])
            if name == "setoption":
                self._set_option(tokens[1:])
                return []
            if name in {"gameover", "learn"}:
                if len(tokens) != 2:
                    raise ValueError("usage: gameover 1-0|0-1|1/2-1/2")
                if self._game_finished:
                    version = self.engine.learning_stats()["model_version"]
                    return [f"info string game already learned model_version {version}"]
                if not self.learning_enabled:
                    self.engine.start_game()
                    self._game_finished = True
                    return ["info string learning disabled; game discarded"]
                report = self.engine.finish_game(tokens[1])
                self._game_finished = True
                return [
                    "info string learned "
                    f"model_version {report.model_version} samples {report.samples} "
                    f"mean_error {report.mean_absolute_error:.2f}"
                ]
            if name == "quit":
                self.should_quit = True
                return []
            if name in {"stop", "ponderhit"}:
                return []
            return [f"info string unknown command: {name}"]
        except (OSError, ValueError, IndexError) as exc:
            return [f"info string error: {exc}"]

    def _set_position(self, tokens: list[str]) -> None:
        if not tokens:
            raise ValueError("position requires startpos or fen")
        move_marker: int | None = None
        if tokens[0] == "startpos":
            self.board = chess.Board()
            if len(tokens) > 1:
                if tokens[1] != "moves":
                    raise ValueError("expected 'moves' after startpos")
                move_marker = 2
        elif tokens[0] == "fen":
            try:
                moves_index = tokens.index("moves")
            except ValueError:
                moves_index = len(tokens)
            fen = " ".join(tokens[1:moves_index])
            self.board = chess.Board(fen)
            move_marker = moves_index + 1 if moves_index < len(tokens) else None
        else:
            raise ValueError("position requires startpos or fen")

        if move_marker is not None:
            for move_text in tokens[move_marker:]:
                move = chess.Move.from_uci(move_text)
                if move not in self.board.legal_moves:
                    raise ValueError(f"illegal move in position: {move_text}")
                self.board.push(move)
        if self._game_finished and not self.board.is_game_over(claim_draw=True):
            self.engine.start_game()
            self._game_finished = False

    def _go(self, tokens: list[str]) -> list[str]:
        depth = self._integer_after(tokens, "depth", default=4)
        movetime = self._integer_after(tokens, "movetime", default=None)
        if movetime is None:
            remaining_name = "wtime" if self.board.turn == chess.WHITE else "btime"
            increment_name = "winc" if self.board.turn == chess.WHITE else "binc"
            remaining = self._integer_after(tokens, remaining_name, default=None)
            increment = self._integer_after(tokens, increment_name, default=0) or 0
            if remaining is not None:
                movetime = max(10, min(remaining // 25 + increment // 2, remaining // 2))

        move = self.engine.choose_move(
            self.board, max_depth=depth, time_limit_ms=movetime
        )
        result = self.engine.last_search
        assert result is not None
        score = result.score
        if abs(score) >= MATE_SCORE - 100:
            distance_plies = MATE_SCORE - abs(score)
            mate_moves = max(1, (distance_plies + 1) // 2)
            score_text = f"mate {mate_moves if score > 0 else -mate_moves}"
        else:
            score_text = f"cp {score}"
        responses = [
            f"info depth {result.depth} score {score_text} nodes {result.nodes} "
            f"time {result.elapsed_ms}"
        ]
        resulting_board = self.board.copy(stack=False)
        resulting_board.push(move)
        learned = self._learn_finished_position(resulting_board)
        if learned is not None:
            responses.append(learned)
        responses.append(f"bestmove {move.uci()}")
        return responses

    def _learn_finished_position(self, board: chess.Board) -> str | None:
        if self._game_finished or not self.learning_enabled:
            return None
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            return None
        self.engine.observe_position(board)
        try:
            report = self.engine.finish_game(outcome.result())
        except OSError as exc:
            return f"info string learning error: {exc}"
        self._game_finished = True
        return (
            "info string auto-learned finished position "
            f"model_version {report.model_version} samples {report.samples}"
        )

    def _set_option(self, tokens: list[str]) -> None:
        lowered = [token.lower() for token in tokens]
        if lowered[:2] != ["name", "learning"]:
            return
        if "value" not in lowered:
            raise ValueError("Learning option needs a value")
        value = lowered[lowered.index("value") + 1]
        if value not in {"true", "false"}:
            raise ValueError("Learning value must be true or false")
        self.learning_enabled = value == "true"

    @staticmethod
    def _integer_after(
        tokens: list[str], name: str, *, default: int | None
    ) -> int | None:
        if name not in tokens:
            return default
        index = tokens.index(name)
        value = int(tokens[index + 1])
        if value < 0:
            raise ValueError(f"{name} cannot be negative")
        return value


def run_uci(engine: KittyEngine, input_stream: TextIO = sys.stdin, output_stream: TextIO = sys.stdout) -> None:
    controller = UCIController(engine)
    for line in input_stream:
        for response in controller.handle(line):
            print(response, file=output_stream, flush=True)
        if controller.should_quit:
            break
