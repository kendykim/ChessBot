import re
from pathlib import Path

import chess.engine


MAIA_MODEL_PATTERN = re.compile(r"^maia-(\d+)\.pb\.gz$", re.IGNORECASE)
RISK_PROFILES = {
    "reduce": {"candidates": 5, "tolerance": 1.0},
    "strict": {"candidates": 12, "tolerance": 0.0},
}
MAIA_REASONING_PROFILES = {
    "default": {"move_nodes": 1, "policy_nodes": 1},
    "advanced": {"move_nodes": 2000, "policy_nodes": 256},
}


def discover_maia_models(directory):
    """Return available Maia ratings mapped to their weight files."""
    root = Path(directory)
    if not root.is_dir():
        return {}

    models = {}
    for path in sorted(root.rglob("*.pb.gz")):
        match = MAIA_MODEL_PATTERN.match(path.name)
        if match:
            models.setdefault(int(match.group(1)), path)
    return models


class MaiaManager:
    """Run a Maia weights file through LC0's UCI interface."""

    MAX_STYLE_LOSS_CP = 60

    def __init__(self, lc0_path, weights_path, elo, reasoning_mode="default"):
        self.lc0_path = str(lc0_path)
        self.weights_path = str(weights_path)
        self.current_elo = int(elo)
        selected_reasoning = str(reasoning_mode).lower()
        self.reasoning_mode = (
            selected_reasoning
            if selected_reasoning in MAIA_REASONING_PROFILES
            else "default"
        )
        self.last_risk_adjustment = None
        self.engine = chess.engine.SimpleEngine.popen_uci([
            self.lc0_path,
            f"--weights={self.weights_path}",
        ])

    def get_best_move(self, board, time_limit=0.5):
        """Return Maia's move using the configured policy/search budget."""
        if self.engine is None:
            raise RuntimeError("Maia engine is closed")
        nodes = MAIA_REASONING_PROFILES[self.reasoning_mode]["move_nodes"]
        result = self.engine.play(board, chess.engine.Limit(nodes=nodes))
        if result.move is None:
            raise RuntimeError("Maia did not return a move")
        return str(result.move)

    def get_human_move(
        self,
        board,
        time_limit=0.4,
        allow_diversity=True,
        risk_level="default",
        material_risk_checker=None,
        tactical_bait_checker=None,
        style_scorer=None,
    ):
        """Use Maia's policy with optional material and search-score filters."""
        self.last_risk_adjustment = None
        profile = RISK_PROFILES.get(str(risk_level).lower())
        if (
            (profile is None or material_risk_checker is None)
            and tactical_bait_checker is None
            and style_scorer is None
        ):
            return self.get_best_move(board, time_limit)

        legal_moves = list(board.legal_moves)
        candidate_count = min(
            profile["candidates"] if profile is not None else 12,
            len(legal_moves),
        )
        if candidate_count <= 1:
            return self.get_best_move(board, time_limit)
        try:
            analysis = self.engine.analyse(
                board,
                chess.engine.Limit(
                    nodes=MAIA_REASONING_PROFILES[self.reasoning_mode]["policy_nodes"]
                ),
                multipv=candidate_count,
            )
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError, OSError):
            if str(risk_level).lower() != "strict":
                return self.get_best_move(board, time_limit)
            analysis = []

        if isinstance(analysis, dict):
            analysis = [analysis]
        candidates = []
        search_scores = {}
        for entry in analysis or []:
            pv = entry.get("pv") or []
            if pv and pv[0] in board.legal_moves and pv[0] not in candidates:
                candidates.append(pv[0])
                score = entry.get("score")
                if self.reasoning_mode == "advanced" and score is not None:
                    search_scores[pv[0]] = score.pov(board.turn).score(mate_score=10000)
        if not candidates:
            policy_move = chess.Move.from_uci(self.get_best_move(board, time_limit))
            if policy_move in legal_moves:
                candidates.append(policy_move)
        if str(risk_level).lower() == "strict":
            # Preserve Maia's policy ordering, but never let the MultiPV limit hide
            # a safe legal move from the strongest risk-reduction setting.
            candidates.extend(move for move in legal_moves if move not in candidates)
        if not candidates:
            return self.get_best_move(board, time_limit)

        original_move = candidates[0]
        scored = [
            (
                move,
                float(material_risk_checker(board, str(move)))
                if profile is not None and material_risk_checker is not None
                else 0.0,
            )
            for move in candidates
        ]
        original_risk = scored[0][1]
        if search_scores:
            best_score = max(search_scores.values())
            # Keep proven mates and move quality ahead of stylistic preferences.
            scored = [
                (move, risk)
                for move, risk in scored
                if move in search_scores
                and best_score - search_scores[move] <= self.MAX_STYLE_LOSS_CP
                and (best_score < 9000 or search_scores[move] >= 9000)
            ]

        selected_move, selected_risk = min(scored, key=lambda item: item[1])
        if profile is not None:
            for move, risk in scored:
                if risk <= profile["tolerance"]:
                    selected_move, selected_risk = move, risk
                    break

        if tactical_bait_checker is not None:
            bait_moves = [
                (float(tactical_bait_checker(board, str(move))), move, risk)
                for move, risk in scored
                if profile is None or risk <= profile["tolerance"]
            ]
            bait_score, bait_move, bait_risk = max(
                bait_moves,
                key=lambda item: item[0],
                default=(0.0, None, 0.0),
            )
            if bait_score > 0.0 and bait_move is not None:
                selected_move, selected_risk = bait_move, bait_risk

        if style_scorer is not None:
            eligible = [
                (index, move, risk)
                for index, (move, risk) in enumerate(scored)
                if profile is None or risk <= profile["tolerance"]
            ]
            if eligible:
                _, selected_move, selected_risk = max(
                    eligible,
                    key=lambda item: (
                        float(style_scorer(board, str(item[1]))) - item[0] * 0.35
                    ),
                )

        if selected_move != original_move and selected_risk < original_risk:
            self.last_risk_adjustment = {
                "original_move": str(original_move),
                "original_risk": original_risk,
                "selected_move": str(selected_move),
                "selected_risk": selected_risk,
            }
        return str(selected_move)

    def close(self, force=False):
        if self.engine is not None:
            try:
                if force:
                    self.engine.close()
                else:
                    self.engine.quit()
            finally:
                self.engine = None
