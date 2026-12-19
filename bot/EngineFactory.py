from pathlib import Path

from .Lc0Manager import Lc0Manager
from .MaiaManager import MaiaManager, discover_maia_models
from .StockfishManager import StockfishManager


# Lazy so a damaged optional Kitty folder cannot break legacy engine modes.
KittyManager = None


class EngineConfigurationError(RuntimeError):
    def __init__(self, translation_key, **context):
        self.translation_key = translation_key
        self.context = context
        super().__init__(self._english_message())

    def _english_message(self):
        if self.translation_key == "lc0_executable_missing":
            return (
                f"lc0.exe was not found at: {self.context['path']}. "
                "Select the standalone LC0 executable in Settings."
            )
        if self.translation_key == "lc0_weights_missing":
            return (
                f"LC0 weights were not found at: {self.context['path']}. "
                "Select an LC0 network in Settings."
            )
        if self.translation_key == "maia_lc0_missing":
            return (
                f"lc0.exe was not found at: {self.context['path']}. "
                "Download LC0 for Windows and select it in Settings."
            )
        return (
            f"Maia {self.context['elo']} Elo was not found in "
            f"{self.context['path']}. Available models: "
            f"{self.context['available']}."
        )


def create_engine_manager(config, engine_type=None):
    """Create the configured chess engine behind the common manager API."""
    engine_type = engine_type or getattr(config, "engine_type", "stockfish")
    if engine_type == "kitty":
        manager_class = KittyManager
        if manager_class is None:
            from .KittyManager import KittyManager as manager_class
        return manager_class(
            config.kitty_model_path,
            depth=config.kitty_depth,
            learning_enabled=config.kitty_learning,
        )
    if engine_type == "lc0":
        return _create_lc0_manager(config)
    if engine_type != "maia":
        return StockfishManager(config.stockfish_path_name, config.engine_elo)

    lc0_path = Path(config.maia_lc0_path)
    if not lc0_path.is_file():
        raise EngineConfigurationError("maia_lc0_missing", path=str(lc0_path))

    models = discover_maia_models(config.maia_models_path)
    weights_path = models.get(int(config.maia_elo))
    if weights_path is None:
        available = ", ".join(str(rating) for rating in sorted(models)) or "none"
        raise EngineConfigurationError(
            "maia_model_missing",
            elo=config.maia_elo,
            path=config.maia_models_path,
            available=available,
        )

    return MaiaManager(
        str(lc0_path),
        str(weights_path),
        int(config.maia_elo),
        reasoning_mode=getattr(config, "maia_reasoning_mode", "default"),
    )


def _create_lc0_manager(config):
    executable = Path(config.lc0_path)
    if not executable.is_file():
        raise EngineConfigurationError(
            "lc0_executable_missing", path=str(executable)
        )
    weights = Path(config.lc0_weights_path)
    if not weights.is_file():
        raise EngineConfigurationError("lc0_weights_missing", path=str(weights))
    return Lc0Manager(str(executable), str(weights), int(config.lc0_elo))


def create_rescue_engine_manager(config):
    """Create the engine selected to rescue Maia in difficult positions."""
    if getattr(config, "maia_rescue_engine", "stockfish") == "lc0":
        return _create_lc0_manager(config)
    return StockfishManager(
        config.stockfish_path_name,
        limit_strength=False,
    )


def create_puzzle_engine_manager(config):
    """Create the deterministic full-strength engine used by Puzzle Battle."""
    return StockfishManager(
        config.stockfish_path_name,
        limit_strength=False,
    )
