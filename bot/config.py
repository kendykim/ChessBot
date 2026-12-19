import configparser
from pathlib import Path

from .theme import DEFAULT_THEME, normalize_theme_mode


CONFIG_FILE = Path("config.cfg")
STOCKFISH_DIRECTORY = Path("stockfish_path")
MAIA_DIRECTORY = Path("maia-chess_path")
LC0_DIRECTORY = Path("lc0_path")
KITTY_DIRECTORY = Path("kitty-chess_engine")
DEFAULT_ENGINE_TYPE = "stockfish"
ENGINE_TYPES = ("stockfish", "maia", "lc0", "kitty")
DEFAULT_KITTY_MODEL_PATH = str(KITTY_DIRECTORY / "data" / "kitty_model.json")
DEFAULT_KITTY_DEPTH = 3
MIN_KITTY_DEPTH = 1
MAX_KITTY_DEPTH = 8
DEFAULT_KITTY_LEARNING = True
DEFAULT_LC0_PATH = str(LC0_DIRECTORY / "lc0.exe")
DEFAULT_LC0_WEIGHTS_PATH = str(LC0_DIRECTORY / "network.pb.gz")
DEFAULT_LC0_ELO = 2600
MIN_LC0_ELO = 800
MAX_LC0_ELO = 3200
DEFAULT_MAIA_LC0_PATH = str(MAIA_DIRECTORY / "lc0.exe")
DEFAULT_MAIA_MODELS_PATH = str(MAIA_DIRECTORY / "maia_weights")
DEFAULT_MAIA_ELO = 1900
DEFAULT_MAIA_REASONING_MODE = "default"
MAIA_REASONING_MODES = ("default", "advanced")
DEFAULT_MOVE_DELAY = 0.8
DEFAULT_RANDOM_DELAY = False
DEFAULT_RANDOM_DELAY_MIN = 0.4
DEFAULT_RANDOM_DELAY_MAX = 1.2
DEFAULT_DELAY_MODE = "fixed"
DEFAULT_SMART_NORMAL_MIN = 0.8
DEFAULT_SMART_NORMAL_MAX = 2.0
DEFAULT_SMART_URGENT_MIN = 0.1
DEFAULT_SMART_URGENT_MAX = 0.5
DEFAULT_SMART_FORCED_MAX_MOVES = 3
DEFAULT_V3_BASE_THINK_TIME = 2.8
DEFAULT_V3_ELO_SWING = 150
DEFAULT_V3_OPENING_FAST = True
DEFAULT_V3_INSTANT_RECAPTURE = True
DEFAULT_V3_THINK_DEEP_COMPLEX = True
DEFAULT_V3_HUMAN_MOVE_DIVERSITY = True
DEFAULT_V3_CHECK_MATERIAL_RISK = True
DEFAULT_V4_MOUSE_MODE = "click"
DEFAULT_V4_MOUSE_SPEED = 850
MIN_V4_MOUSE_SPEED = 100
MAX_V4_MOUSE_SPEED = 5000
DEFAULT_V4_MOUSE_WAYPOINTS = "0.30:0.12, 0.70:0.08"
DEFAULT_ENGINE_ELO = 3190
MIN_ENGINE_ELO = 1320
MAX_ENGINE_ELO = 3190
DEFAULT_PLAYER_COLOR = "auto"
DEFAULT_MAIA_RISK_REDUCTION = "default"
DEFAULT_MAIA_AVOID_BAD_TRADES = True
DEFAULT_MAIA_TACTICAL_BAIT = False
DEFAULT_MAIA_ADAPTIVE_STOCKFISH = False
DEFAULT_MAIA_ENDGAME_STOCKFISH = False
DEFAULT_MAIA_RESCUE_ENGINE = "stockfish"
DEFAULT_MAIA_RODENT_STYLE = "default"
MAIA_RISK_REDUCTION_LEVELS = ("default", "reduce", "strict")
DEFAULT_OPPONENT_ANALYSIS_ENABLED = False
DEFAULT_OPPONENT_ANALYSIS_TIME_LIMIT = 0.2
DEFAULT_PUZZLE_SOLVER_ENABLED = False
DEFAULT_PUZZLE_SOLVER_ALWAYS = False
DEFAULT_PUZZLE_BATTLE_ENABLED = False


def _bounded_float(config, option, default):
    try:
        return min(30.0, max(0.0, config.getfloat("gameplay", option, fallback=default)))
    except ValueError:
        return default


def _safe_boolean(config, option, default):
    try:
        return config.getboolean("gameplay", option, fallback=default)
    except ValueError:
        return default


def parse_mouse_waypoints(text):
    """Read progress along the move and perpendicular offset at each waypoint."""
    points = []
    previous = 0.0
    for entry in text.split(",") if text.strip() else ():
        progress, offset = map(float, entry.split(":"))
        if not previous < progress < 1 or not -0.5 <= offset <= 0.5:
            raise ValueError("Mouse waypoints must have increasing progress and valid offsets")
        points.append((progress, offset))
        previous = progress
    return points


class Config:
    def __init__(self):
        config = configparser.ConfigParser()
        config.read(CONFIG_FILE, encoding="utf-8")
        configured_path = config.get("stockfish", "path", fallback="").strip()
        path = Path(configured_path) if configured_path else STOCKFISH_DIRECTORY
        if configured_path and not path.is_absolute():
            path = STOCKFISH_DIRECTORY / path
        self.stockfish_path_name = str(path)
        self.engine_type = config.get(
            "engine", "type", fallback=DEFAULT_ENGINE_TYPE
        ).lower()
        if self.engine_type not in ENGINE_TYPES:
            self.engine_type = DEFAULT_ENGINE_TYPE
        self.kitty_model_path = config.get(
            "kitty", "model_path", fallback=DEFAULT_KITTY_MODEL_PATH
        ).strip() or DEFAULT_KITTY_MODEL_PATH
        try:
            self.kitty_depth = min(
                MAX_KITTY_DEPTH,
                max(
                    MIN_KITTY_DEPTH,
                    config.getint("kitty", "depth", fallback=DEFAULT_KITTY_DEPTH),
                ),
            )
        except ValueError:
            self.kitty_depth = DEFAULT_KITTY_DEPTH
        try:
            self.kitty_learning = config.getboolean(
                "kitty", "learning", fallback=DEFAULT_KITTY_LEARNING
            )
        except ValueError:
            self.kitty_learning = DEFAULT_KITTY_LEARNING
        self.lc0_path = config.get(
            "lc0", "path", fallback=DEFAULT_LC0_PATH
        ).strip() or DEFAULT_LC0_PATH
        self.lc0_weights_path = config.get(
            "lc0", "weights_path", fallback=DEFAULT_LC0_WEIGHTS_PATH
        ).strip() or DEFAULT_LC0_WEIGHTS_PATH
        try:
            self.lc0_elo = min(
                MAX_LC0_ELO,
                max(MIN_LC0_ELO, config.getint("lc0", "elo", fallback=DEFAULT_LC0_ELO)),
            )
        except ValueError:
            self.lc0_elo = DEFAULT_LC0_ELO
        self.maia_lc0_path = config.get(
            "maia", "lc0_path", fallback=DEFAULT_MAIA_LC0_PATH
        ).strip() or DEFAULT_MAIA_LC0_PATH
        self.maia_models_path = config.get(
            "maia", "models_path", fallback=DEFAULT_MAIA_MODELS_PATH
        ).strip() or DEFAULT_MAIA_MODELS_PATH
        try:
            self.maia_elo = max(
                1, config.getint("maia", "elo", fallback=DEFAULT_MAIA_ELO)
            )
        except ValueError:
            self.maia_elo = DEFAULT_MAIA_ELO
        self.maia_reasoning_mode = config.get(
            "maia", "reasoning_mode", fallback=DEFAULT_MAIA_REASONING_MODE
        ).lower()
        if self.maia_reasoning_mode not in MAIA_REASONING_MODES:
            self.maia_reasoning_mode = DEFAULT_MAIA_REASONING_MODE
        self.language = config.get("general", "language", fallback="vi").lower()
        if self.language not in ("vi", "en"):
            self.language = "vi"
        self.theme = normalize_theme_mode(
            config.get("general", "theme", fallback=DEFAULT_THEME)
        )
        self.player_color = config.get(
            "gameplay", "player_color", fallback=DEFAULT_PLAYER_COLOR
        ).lower()
        if self.player_color not in ("auto", "white", "black"):
            self.player_color = DEFAULT_PLAYER_COLOR
        self.puzzle_solver_enabled = _safe_boolean(
            config, "puzzle_solver_enabled", DEFAULT_PUZZLE_SOLVER_ENABLED
        )
        self.puzzle_solver_always = _safe_boolean(
            config, "puzzle_solver_always", DEFAULT_PUZZLE_SOLVER_ALWAYS
        )
        self.puzzle_battle_enabled = _safe_boolean(
            config, "puzzle_battle_enabled", DEFAULT_PUZZLE_BATTLE_ENABLED
        )
        self.move_delay = _bounded_float(config, "move_delay", DEFAULT_MOVE_DELAY)
        self.random_delay = _safe_boolean(config, "random_delay", DEFAULT_RANDOM_DELAY)
        self.random_delay_min = _bounded_float(
            config, "random_delay_min", DEFAULT_RANDOM_DELAY_MIN
        )
        self.random_delay_max = _bounded_float(
            config, "random_delay_max", DEFAULT_RANDOM_DELAY_MAX
        )
        if self.random_delay_min > self.random_delay_max:
            self.random_delay_min, self.random_delay_max = (
                self.random_delay_max,
                self.random_delay_min,
            )
        fallback_mode = "random" if self.random_delay else DEFAULT_DELAY_MODE
        self.delay_mode = config.get("gameplay", "delay_mode", fallback=fallback_mode).lower()
        if self.delay_mode not in ("fixed", "random", "smart", "human_v3", "human_v4"):
            self.delay_mode = fallback_mode
        self.v4_mouse_mode = config.get("mouse", "mode", fallback=DEFAULT_V4_MOUSE_MODE)
        if self.v4_mouse_mode not in ("click", "drag"):
            self.v4_mouse_mode = DEFAULT_V4_MOUSE_MODE
        try:
            speed = config.getint("mouse", "speed_px_s", fallback=DEFAULT_V4_MOUSE_SPEED)
        except ValueError:
            speed = DEFAULT_V4_MOUSE_SPEED
        self.v4_mouse_speed = min(MAX_V4_MOUSE_SPEED, max(MIN_V4_MOUSE_SPEED, speed))
        self.v4_mouse_waypoints = config.get(
            "mouse", "waypoints", fallback=DEFAULT_V4_MOUSE_WAYPOINTS, raw=True
        )
        try:
            parse_mouse_waypoints(self.v4_mouse_waypoints)
        except ValueError:
            self.v4_mouse_waypoints = DEFAULT_V4_MOUSE_WAYPOINTS
        self.smart_normal_min = _bounded_float(config, "smart_normal_min", DEFAULT_SMART_NORMAL_MIN)
        self.smart_normal_max = _bounded_float(config, "smart_normal_max", DEFAULT_SMART_NORMAL_MAX)
        self.smart_urgent_min = _bounded_float(config, "smart_urgent_min", DEFAULT_SMART_URGENT_MIN)
        self.smart_urgent_max = _bounded_float(config, "smart_urgent_max", DEFAULT_SMART_URGENT_MAX)
        if self.smart_normal_min > self.smart_normal_max:
            self.smart_normal_min, self.smart_normal_max = self.smart_normal_max, self.smart_normal_min
        if self.smart_urgent_min > self.smart_urgent_max:
            self.smart_urgent_min, self.smart_urgent_max = self.smart_urgent_max, self.smart_urgent_min
        try:
            self.smart_forced_max_moves = min(
                20,
                max(1, config.getint("gameplay", "smart_forced_max_moves", fallback=DEFAULT_SMART_FORCED_MAX_MOVES)),
            )
        except ValueError:
            self.smart_forced_max_moves = DEFAULT_SMART_FORCED_MAX_MOVES
        self.smart_speed_in_check = _safe_boolean(config, "smart_speed_in_check", True)
        self.smart_speed_forced = _safe_boolean(config, "smart_speed_forced", True)
        self.smart_speed_capture = _safe_boolean(config, "smart_speed_capture", True)
        self.smart_speed_gives_check = _safe_boolean(config, "smart_speed_gives_check", True)
        self.v3_base_think_time = _bounded_float(
            config, "v3_base_think_time", DEFAULT_V3_BASE_THINK_TIME
        )
        try:
            self.v3_elo_swing = min(
                500,
                max(0, config.getint("gameplay", "v3_elo_swing", fallback=DEFAULT_V3_ELO_SWING)),
            )
        except ValueError:
            self.v3_elo_swing = DEFAULT_V3_ELO_SWING
        self.v3_opening_fast = _safe_boolean(
            config, "v3_opening_fast", DEFAULT_V3_OPENING_FAST
        )
        self.v3_instant_recapture = _safe_boolean(
            config, "v3_instant_recapture", DEFAULT_V3_INSTANT_RECAPTURE
        )
        self.v3_think_deep_complex = _safe_boolean(
            config, "v3_think_deep_complex", DEFAULT_V3_THINK_DEEP_COMPLEX
        )
        self.v3_human_move_diversity = _safe_boolean(
            config, "v3_human_move_diversity", DEFAULT_V3_HUMAN_MOVE_DIVERSITY
        )
        self.v3_check_material_risk = _safe_boolean(
            config, "v3_check_material_risk", DEFAULT_V3_CHECK_MATERIAL_RISK
        )
        self.maia_risk_reduction = config.get(
            "gameplay",
            "maia_risk_reduction",
            fallback=DEFAULT_MAIA_RISK_REDUCTION,
        ).lower()
        if self.maia_risk_reduction not in MAIA_RISK_REDUCTION_LEVELS:
            self.maia_risk_reduction = DEFAULT_MAIA_RISK_REDUCTION
        self.maia_avoid_bad_trades = _safe_boolean(
            config, "maia_avoid_bad_trades", DEFAULT_MAIA_AVOID_BAD_TRADES
        )
        self.maia_tactical_bait = _safe_boolean(
            config, "maia_tactical_bait", DEFAULT_MAIA_TACTICAL_BAIT
        )
        self.maia_adaptive_stockfish = _safe_boolean(
            config, "maia_adaptive_stockfish", DEFAULT_MAIA_ADAPTIVE_STOCKFISH
        )
        self.maia_endgame_stockfish = _safe_boolean(
            config, "maia_endgame_stockfish", DEFAULT_MAIA_ENDGAME_STOCKFISH
        )
        self.maia_rescue_engine = config.get(
            "gameplay", "maia_rescue_engine", fallback=DEFAULT_MAIA_RESCUE_ENGINE
        ).strip().lower()
        if self.maia_rescue_engine not in ("stockfish", "lc0"):
            self.maia_rescue_engine = DEFAULT_MAIA_RESCUE_ENGINE
        self.maia_rodent_style = config.get(
            "gameplay", "maia_rodent_style", fallback=DEFAULT_MAIA_RODENT_STYLE
        ).strip().lower() or DEFAULT_MAIA_RODENT_STYLE
        try:
            self.engine_elo = min(
                MAX_ENGINE_ELO,
                max(MIN_ENGINE_ELO, config.getint("engine", "elo", fallback=DEFAULT_ENGINE_ELO)),
            )
        except ValueError:
            self.engine_elo = DEFAULT_ENGINE_ELO
        try:
            self.opponent_analysis_enabled = config.getboolean(
                "opponent_analysis",
                "enabled",
                fallback=DEFAULT_OPPONENT_ANALYSIS_ENABLED,
            )
        except ValueError:
            self.opponent_analysis_enabled = DEFAULT_OPPONENT_ANALYSIS_ENABLED
        try:
            self.opponent_analysis_time_limit = min(
                0.5,
                max(
                    0.05,
                    config.getfloat(
                        "opponent_analysis",
                        "time_limit",
                        fallback=DEFAULT_OPPONENT_ANALYSIS_TIME_LIMIT,
                    ),
                ),
            )
        except ValueError:
            self.opponent_analysis_time_limit = DEFAULT_OPPONENT_ANALYSIS_TIME_LIMIT

    @staticmethod
    def save(
        stockfish_path,
        language,
        move_delay=DEFAULT_MOVE_DELAY,
        random_delay=DEFAULT_RANDOM_DELAY,
        random_delay_min=DEFAULT_RANDOM_DELAY_MIN,
        random_delay_max=DEFAULT_RANDOM_DELAY_MAX,
        delay_mode=None,
        smart_normal_min=DEFAULT_SMART_NORMAL_MIN,
        smart_normal_max=DEFAULT_SMART_NORMAL_MAX,
        smart_urgent_min=DEFAULT_SMART_URGENT_MIN,
        smart_urgent_max=DEFAULT_SMART_URGENT_MAX,
        smart_forced_max_moves=DEFAULT_SMART_FORCED_MAX_MOVES,
        smart_speed_in_check=True,
        smart_speed_forced=True,
        smart_speed_capture=True,
        smart_speed_gives_check=True,
        engine_elo=DEFAULT_ENGINE_ELO,
        player_color=DEFAULT_PLAYER_COLOR,
        v3_base_think_time=DEFAULT_V3_BASE_THINK_TIME,
        v3_elo_swing=DEFAULT_V3_ELO_SWING,
        v3_opening_fast=DEFAULT_V3_OPENING_FAST,
        v3_instant_recapture=DEFAULT_V3_INSTANT_RECAPTURE,
        v3_think_deep_complex=DEFAULT_V3_THINK_DEEP_COMPLEX,
        v3_human_move_diversity=DEFAULT_V3_HUMAN_MOVE_DIVERSITY,
        v3_check_material_risk=DEFAULT_V3_CHECK_MATERIAL_RISK,
        maia_risk_reduction=DEFAULT_MAIA_RISK_REDUCTION,
        maia_avoid_bad_trades=DEFAULT_MAIA_AVOID_BAD_TRADES,
        maia_tactical_bait=DEFAULT_MAIA_TACTICAL_BAIT,
        maia_adaptive_stockfish=DEFAULT_MAIA_ADAPTIVE_STOCKFISH,
        maia_endgame_stockfish=DEFAULT_MAIA_ENDGAME_STOCKFISH,
        maia_rodent_style=DEFAULT_MAIA_RODENT_STYLE,
        engine_type=DEFAULT_ENGINE_TYPE,
        maia_lc0_path=DEFAULT_MAIA_LC0_PATH,
        maia_models_path=DEFAULT_MAIA_MODELS_PATH,
        maia_elo=DEFAULT_MAIA_ELO,
        maia_reasoning_mode=DEFAULT_MAIA_REASONING_MODE,
        opponent_analysis_enabled=DEFAULT_OPPONENT_ANALYSIS_ENABLED,
        opponent_analysis_time_limit=DEFAULT_OPPONENT_ANALYSIS_TIME_LIMIT,
        lc0_path=DEFAULT_LC0_PATH,
        lc0_weights_path=DEFAULT_LC0_WEIGHTS_PATH,
        lc0_elo=DEFAULT_LC0_ELO,
        maia_rescue_engine=DEFAULT_MAIA_RESCUE_ENGINE,
        kitty_model_path=DEFAULT_KITTY_MODEL_PATH,
        kitty_depth=DEFAULT_KITTY_DEPTH,
        kitty_learning=DEFAULT_KITTY_LEARNING,
        puzzle_solver_enabled=DEFAULT_PUZZLE_SOLVER_ENABLED,
        puzzle_solver_always=DEFAULT_PUZZLE_SOLVER_ALWAYS,
        puzzle_battle_enabled=DEFAULT_PUZZLE_BATTLE_ENABLED,
        theme=DEFAULT_THEME,
        v4_mouse_mode=None,
        v4_mouse_speed=None,
        v4_mouse_waypoints=None,
    ):
        config = configparser.ConfigParser()
        config.read(CONFIG_FILE, encoding="utf-8")
        if not config.has_section("stockfish"):
            config.add_section("stockfish")
        if not config.has_section("general"):
            config.add_section("general")
        if not config.has_section("gameplay"):
            config.add_section("gameplay")
        if not config.has_section("engine"):
            config.add_section("engine")
        if not config.has_section("maia"):
            config.add_section("maia")
        if not config.has_section("lc0"):
            config.add_section("lc0")
        if not config.has_section("opponent_analysis"):
            config.add_section("opponent_analysis")
        if not config.has_section("kitty"):
            config.add_section("kitty")

        path = Path(stockfish_path.strip())
        if path.is_absolute():
            try:
                path = path.resolve().relative_to(STOCKFISH_DIRECTORY.resolve())
            except (ValueError, OSError):
                pass
        elif path.parts and path.parts[0].lower() == STOCKFISH_DIRECTORY.name.lower():
            path = Path(*path.parts[1:])

        config.set("stockfish", "path", str(path))
        config.set("general", "language", language if language in ("vi", "en") else "vi")
        config.set("general", "theme", normalize_theme_mode(theme))
        delay = min(30.0, max(0.0, float(move_delay)))
        delay_min = min(30.0, max(0.0, float(random_delay_min)))
        delay_max = min(30.0, max(0.0, float(random_delay_max)))
        if delay_min > delay_max:
            delay_min, delay_max = delay_max, delay_min
        config.set("gameplay", "move_delay", str(delay))
        config.set("gameplay", "random_delay", str(bool(random_delay)).lower())
        config.set("gameplay", "random_delay_min", str(delay_min))
        config.set("gameplay", "random_delay_max", str(delay_max))
        selected_color = str(player_color).lower()
        if selected_color not in ("auto", "white", "black"):
            selected_color = DEFAULT_PLAYER_COLOR
        config.set("gameplay", "player_color", selected_color)
        config.set(
            "gameplay",
            "puzzle_solver_enabled",
            str(bool(puzzle_solver_enabled)).lower(),
        )
        config.set(
            "gameplay",
            "puzzle_solver_always",
            str(bool(puzzle_solver_always)).lower(),
        )
        config.set(
            "gameplay",
            "puzzle_battle_enabled",
            str(bool(puzzle_battle_enabled)).lower(),
        )
        selected_mode = delay_mode or ("random" if random_delay else "fixed")
        if selected_mode not in ("fixed", "random", "smart", "human_v3", "human_v4"):
            selected_mode = "fixed"
        normal_min, normal_max = sorted((
            min(30.0, max(0.0, float(smart_normal_min))),
            min(30.0, max(0.0, float(smart_normal_max))),
        ))
        urgent_min, urgent_max = sorted((
            min(30.0, max(0.0, float(smart_urgent_min))),
            min(30.0, max(0.0, float(smart_urgent_max))),
        ))
        config.set("gameplay", "delay_mode", selected_mode)
        config.set("gameplay", "smart_normal_min", str(normal_min))
        config.set("gameplay", "smart_normal_max", str(normal_max))
        config.set("gameplay", "smart_urgent_min", str(urgent_min))
        config.set("gameplay", "smart_urgent_max", str(urgent_max))
        config.set("gameplay", "smart_forced_max_moves", str(min(20, max(1, int(smart_forced_max_moves)))))
        config.set("gameplay", "smart_speed_in_check", str(bool(smart_speed_in_check)).lower())
        config.set("gameplay", "smart_speed_forced", str(bool(smart_speed_forced)).lower())
        config.set("gameplay", "smart_speed_capture", str(bool(smart_speed_capture)).lower())
        config.set("gameplay", "smart_speed_gives_check", str(bool(smart_speed_gives_check)).lower())
        config.set("gameplay", "v3_base_think_time", str(min(30.0, max(0.1, float(v3_base_think_time)))))
        config.set("gameplay", "v3_elo_swing", str(min(500, max(0, int(v3_elo_swing)))))
        config.set("gameplay", "v3_opening_fast", str(bool(v3_opening_fast)).lower())
        config.set("gameplay", "v3_instant_recapture", str(bool(v3_instant_recapture)).lower())
        config.set("gameplay", "v3_think_deep_complex", str(bool(v3_think_deep_complex)).lower())
        config.set("gameplay", "v3_human_move_diversity", str(bool(v3_human_move_diversity)).lower())
        config.set("gameplay", "v3_check_material_risk", str(bool(v3_check_material_risk)).lower())
        selected_risk_reduction = str(maia_risk_reduction).lower()
        if selected_risk_reduction not in MAIA_RISK_REDUCTION_LEVELS:
            selected_risk_reduction = DEFAULT_MAIA_RISK_REDUCTION
        config.set("gameplay", "maia_risk_reduction", selected_risk_reduction)
        config.set("gameplay", "maia_avoid_bad_trades", str(bool(maia_avoid_bad_trades)).lower())
        config.set("gameplay", "maia_tactical_bait", str(bool(maia_tactical_bait)).lower())
        config.set("gameplay", "maia_adaptive_stockfish", str(bool(maia_adaptive_stockfish)).lower())
        config.set("gameplay", "maia_endgame_stockfish", str(bool(maia_endgame_stockfish)).lower())
        selected_rescue_engine = str(maia_rescue_engine).strip().lower()
        if selected_rescue_engine not in ("stockfish", "lc0"):
            selected_rescue_engine = DEFAULT_MAIA_RESCUE_ENGINE
        config.set("gameplay", "maia_rescue_engine", selected_rescue_engine)
        config.set("gameplay", "maia_rodent_style", str(maia_rodent_style).strip().lower() or DEFAULT_MAIA_RODENT_STYLE)
        config.set(
            "engine",
            "elo",
            str(min(MAX_ENGINE_ELO, max(MIN_ENGINE_ELO, int(engine_elo)))),
        )
        selected_engine = str(engine_type).lower()
        if selected_engine not in ENGINE_TYPES:
            selected_engine = DEFAULT_ENGINE_TYPE
        config.set("engine", "type", selected_engine)
        config.set(
            "kitty",
            "model_path",
            str(kitty_model_path).strip() or DEFAULT_KITTY_MODEL_PATH,
        )
        config.set(
            "kitty",
            "depth",
            str(min(MAX_KITTY_DEPTH, max(MIN_KITTY_DEPTH, int(kitty_depth)))),
        )
        config.set("kitty", "learning", str(bool(kitty_learning)).lower())
        config.set("lc0", "path", str(lc0_path).strip() or DEFAULT_LC0_PATH)
        config.set(
            "lc0",
            "weights_path",
            str(lc0_weights_path).strip() or DEFAULT_LC0_WEIGHTS_PATH,
        )
        config.set(
            "lc0",
            "elo",
            str(min(MAX_LC0_ELO, max(MIN_LC0_ELO, int(lc0_elo)))),
        )
        config.set("maia", "lc0_path", str(maia_lc0_path).strip())
        config.set("maia", "models_path", str(maia_models_path).strip())
        config.set("maia", "elo", str(max(1, int(maia_elo))))
        selected_reasoning = str(maia_reasoning_mode).lower()
        if selected_reasoning not in MAIA_REASONING_MODES:
            selected_reasoning = DEFAULT_MAIA_REASONING_MODE
        config.set("maia", "reasoning_mode", selected_reasoning)
        config.set(
            "opponent_analysis",
            "enabled",
            str(bool(opponent_analysis_enabled)).lower(),
        )
        config.set(
            "opponent_analysis",
            "time_limit",
            str(min(0.5, max(0.05, float(opponent_analysis_time_limit)))),
        )
        mouse_options = {
            "mode": v4_mouse_mode,
            "speed_px_s": v4_mouse_speed,
            "waypoints": v4_mouse_waypoints,
        }
        if any(value is not None for value in mouse_options.values()):
            if not config.has_section("mouse"):
                config.add_section("mouse")
            for option, value in mouse_options.items():
                if value is not None:
                    config.set("mouse", option, str(value))
        with CONFIG_FILE.open("w", encoding="utf-8") as config_file:
            config.write(config_file)

    @staticmethod
    def save_maia_risk_reduction(level):
        selected_level = str(level).lower()
        if selected_level not in MAIA_RISK_REDUCTION_LEVELS:
            selected_level = DEFAULT_MAIA_RISK_REDUCTION
        config = configparser.ConfigParser()
        config.read(CONFIG_FILE, encoding="utf-8")
        if not config.has_section("gameplay"):
            config.add_section("gameplay")
        config.set("gameplay", "maia_risk_reduction", selected_level)
        with CONFIG_FILE.open("w", encoding="utf-8") as config_file:
            config.write(config_file)
        return selected_level

    @staticmethod
    def save_maia_rodent_style(style):
        selected_style = str(style).strip().lower() or DEFAULT_MAIA_RODENT_STYLE
        config = configparser.ConfigParser()
        config.read(CONFIG_FILE, encoding="utf-8")
        if not config.has_section("gameplay"):
            config.add_section("gameplay")
        config.set("gameplay", "maia_rodent_style", selected_style)
        with CONFIG_FILE.open("w", encoding="utf-8") as config_file:
            config.write(config_file)
        return selected_style

    @staticmethod
    def save_engine_type(engine_type):
        selected_engine = str(engine_type).lower()
        if selected_engine not in ENGINE_TYPES:
            selected_engine = DEFAULT_ENGINE_TYPE
        config = configparser.ConfigParser()
        config.read(CONFIG_FILE, encoding="utf-8")
        if not config.has_section("engine"):
            config.add_section("engine")
        config.set("engine", "type", selected_engine)
        with CONFIG_FILE.open("w", encoding="utf-8") as config_file:
            config.write(config_file)
        return selected_engine
