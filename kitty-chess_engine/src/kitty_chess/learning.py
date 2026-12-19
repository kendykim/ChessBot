"""Bounded online learning and durable model storage."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from .evaluation import DEFAULT_WEIGHTS, FEATURE_NAMES, WEIGHT_BOUNDS


MODEL_SCHEMA_VERSION = 1


@dataclass
class LearningModel:
    weights: list[float] = field(default_factory=lambda: list(DEFAULT_WEIGHTS))
    games_played: int = 0
    model_version: int = 0
    white_wins: int = 0
    black_wins: int = 0
    draws: int = 0

    @classmethod
    def load(cls, path: Path) -> "LearningModel":
        if not path.exists():
            return cls()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read learning model {path}: {exc}") from exc

        if payload.get("schema_version") != MODEL_SCHEMA_VERSION:
            raise ValueError(f"unsupported model schema in {path}")
        if tuple(payload.get("feature_names", ())) != FEATURE_NAMES:
            raise ValueError(f"model features do not match this engine version: {path}")
        weights = payload.get("weights")
        if not isinstance(weights, list) or len(weights) != len(FEATURE_NAMES):
            raise ValueError(f"invalid model weights in {path}")
        if not all(
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            for value in weights
        ):
            raise ValueError(f"model contains a non-finite weight: {path}")

        for value, (low, high) in zip(weights, WEIGHT_BOUNDS):
            if not low <= float(value) <= high:
                raise ValueError(f"model weight is outside safe bounds: {path}")

        counter_names = (
            "games_played",
            "model_version",
            "white_wins",
            "black_wins",
            "draws",
        )
        counters: dict[str, int] = {}
        for name in counter_names:
            value = payload.get(name, 0)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"invalid {name} in model: {path}")
            counters[name] = value
        if counters["white_wins"] + counters["black_wins"] + counters["draws"] != counters["games_played"]:
            raise ValueError(f"model outcome counters do not add up: {path}")

        return cls(
            weights=[float(value) for value in weights],
            games_played=counters["games_played"],
            model_version=counters["model_version"],
            white_wins=counters["white_wins"],
            black_wins=counters["black_wins"],
            draws=counters["draws"],
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": MODEL_SCHEMA_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "weights": [round(value, 6) for value in self.weights],
            "games_played": self.games_played,
            "model_version": self.model_version,
            "white_wins": self.white_wins,
            "black_wins": self.black_wins,
            "draws": self.draws,
        }
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                json.dump(payload, temporary, indent=2, ensure_ascii=False)
                temporary.write("\n")
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def stats(self) -> dict[str, Any]:
        return {
            "games_played": self.games_played,
            "model_version": self.model_version,
            "white_wins": self.white_wins,
            "black_wins": self.black_wins,
            "draws": self.draws,
            "weights": dict(zip(FEATURE_NAMES, self.weights)),
        }


@dataclass(frozen=True)
class LearningReport:
    games_played: int
    model_version: int
    samples: int
    mean_absolute_error: float
    largest_weight_change: float


class OnlineLearner:
    """Conservative outcome learning over white-centric position features."""

    # These bounds prevent a single unusual game from destroying chess basics.
    def __init__(self, learning_rate: float = 0.025) -> None:
        if not 0.0 < learning_rate <= 0.2:
            raise ValueError("learning_rate must be in (0, 0.2]")
        self.learning_rate = learning_rate

    def learn(
        self,
        model: LearningModel,
        samples: list[tuple[float, ...]],
        result: str,
    ) -> LearningReport:
        outcome = self._parse_result(result)
        previous = model.weights.copy()
        absolute_errors: list[float] = []
        target = outcome * 700.0
        sample_count = len(samples)

        for index, features in enumerate(samples):
            prediction = sum(
                weight * feature for weight, feature in zip(model.weights, features)
            )
            error = max(-500.0, min(500.0, target - prediction))
            absolute_errors.append(abs(error))
            recency = 0.985 ** (sample_count - index - 1)
            norm = 1.0 + sum(feature * feature for feature in features)
            step = self.learning_rate * recency * error / norm
            for feature_index, feature in enumerate(features):
                low, high = WEIGHT_BOUNDS[feature_index]
                updated = model.weights[feature_index] + step * feature
                model.weights[feature_index] = max(low, min(high, updated))

        model.games_played += 1
        model.model_version += 1
        if outcome > 0:
            model.white_wins += 1
        elif outcome < 0:
            model.black_wins += 1
        else:
            model.draws += 1

        largest_change = max(
            (abs(after - before) for after, before in zip(model.weights, previous)),
            default=0.0,
        )
        mean_error = sum(absolute_errors) / len(absolute_errors) if absolute_errors else 0.0
        return LearningReport(
            games_played=model.games_played,
            model_version=model.model_version,
            samples=sample_count,
            mean_absolute_error=mean_error,
            largest_weight_change=largest_change,
        )

    @staticmethod
    def _parse_result(result: str) -> float:
        outcomes = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0, "draw": 0.0}
        try:
            return outcomes[result.strip().lower()]
        except KeyError as exc:
            raise ValueError("result must be 1-0, 0-1, or 1/2-1/2") from exc
