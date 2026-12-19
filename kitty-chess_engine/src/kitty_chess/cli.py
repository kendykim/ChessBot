"""Command-line entry points for playing, training, inspecting, and UCI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import chess

from .engine import KittyEngine
from .selfplay import play_self_game
from .uci import run_uci


def _default_model_path() -> Path:
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "pyproject.toml").exists():
        return source_root / "data" / "kitty_model.json"
    if sys.platform == "win32" and os.getenv("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "KittyChess" / "kitty_model.json"
    configured_data_root = os.getenv("XDG_DATA_HOME")
    data_root = (
        Path(configured_data_root)
        if configured_data_root
        else Path.home() / ".local" / "share"
    )
    return data_root / "kitty-chess" / "kitty_model.json"


DEFAULT_MODEL_PATH = _default_model_path()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kitty-chess",
        description="Kitty Chess: engine Python độc lập có học online sau mỗi ván.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"đường dẫn model học (mặc định: {DEFAULT_MODEL_PATH})",
    )
    subparsers = parser.add_subparsers(dest="command")

    play = subparsers.add_parser("play", help="chơi trực tiếp trong terminal")
    play.add_argument("--color", choices=("white", "black"), default="white")
    play.add_argument("--depth", type=int, default=3)
    play.add_argument("--time-ms", type=int, default=None)

    uci = subparsers.add_parser("uci", help="chạy giao thức UCI cho GUI")
    uci.set_defaults(command="uci")

    selfplay = subparsers.add_parser("selfplay", help="tự đấu và học sau mỗi ván")
    selfplay.add_argument("--games", type=int, default=1)
    selfplay.add_argument("--depth", type=int, default=2)
    selfplay.add_argument("--time-ms", type=int, default=None)
    selfplay.add_argument("--max-plies", type=int, default=300)
    selfplay.add_argument("--opening-random-plies", type=int, default=4)
    selfplay.add_argument("--seed", type=int, default=None)

    subparsers.add_parser("stats", help="xem thống kê và trọng số đã học")
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_console_encoding()
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "play"
    try:
        engine = KittyEngine(model_path=args.model)
        if command == "uci":
            run_uci(engine)
            return 0
        if command == "selfplay":
            return _selfplay(engine, args)
        if command == "stats":
            print(json.dumps(engine.learning_stats(), indent=2, ensure_ascii=False))
            return 0
        return _play_human(engine, args.color, args.depth, args.time_ms)
    except (OSError, ValueError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 2


def _configure_console_encoding() -> None:
    """Keep Vietnamese CLI text usable on legacy Windows code pages."""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _selfplay(engine: KittyEngine, args: argparse.Namespace) -> int:
    if args.games < 1:
        raise ValueError("--games phải ít nhất là 1")
    for game_index in range(args.games):
        seed = None if args.seed is None else args.seed + game_index
        result = play_self_game(
            engine,
            depth=args.depth,
            time_limit_ms=args.time_ms,
            max_plies=args.max_plies,
            opening_random_plies=args.opening_random_plies,
            seed=seed,
        )
        learning_text = (
            f"model v{result.learning.model_version}"
            if result.learning is not None
            else "không học (ván chưa kết thúc)"
        )
        print(
            f"Ván {game_index + 1}/{args.games}: {result.result} "
            f"({result.termination}, {result.plies} ply) -> "
            f"{learning_text}"
        )
    return 0


def _play_human(
    engine: KittyEngine, color_name: str, depth: int, time_limit_ms: int | None
) -> int:
    human_color = chess.WHITE if color_name == "white" else chess.BLACK
    board = chess.Board()
    engine.start_game()
    print("Nhập nước theo SAN (e4, Nf3) hoặc UCI (e2e4). Gõ 'resign' hoặc 'draw'.")

    while not board.is_game_over(claim_draw=True):
        print("\n" + str(board) + "\n")
        engine.observe_position(board)
        if board.turn == human_color:
            try:
                text = input("Nước của bạn: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nVán chưa kết thúc; không cập nhật model.")
                return 130
            if text.lower() == "resign":
                result = "0-1" if human_color == chess.WHITE else "1-0"
                report = engine.finish_game(result)
                print(f"Bạn xin thua. Model đã cập nhật lên v{report.model_version}.")
                return 0
            if text.lower() == "draw":
                report = engine.finish_game("1/2-1/2")
                print(f"Ván hòa. Model đã cập nhật lên v{report.model_version}.")
                return 0
            move = _parse_human_move(board, text)
            if move is None:
                print("Nước không hợp lệ, hãy thử lại.")
                continue
        else:
            move = engine.choose_move(
                board, max_depth=depth, time_limit_ms=time_limit_ms
            )
            search = engine.last_search
            assert search is not None
            print(
                f"Kitty đi {board.san(move)} "
                f"(depth={search.depth}, score={search.score}, nodes={search.nodes})"
            )
        board.push(move)

    print("\n" + str(board))
    outcome = board.outcome(claim_draw=True)
    assert outcome is not None
    result = outcome.result()
    report = engine.finish_game(result)
    print(
        f"Kết quả {result} ({outcome.termination.name.lower()}). "
        f"Model đã cập nhật lên v{report.model_version}."
    )
    return 0


def _parse_human_move(board: chess.Board, text: str) -> chess.Move | None:
    try:
        move = board.parse_san(text)
    except ValueError:
        try:
            move = chess.Move.from_uci(text.lower())
        except ValueError:
            return None
    return move if move in board.legal_moves else None
