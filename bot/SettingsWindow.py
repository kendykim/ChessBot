from pathlib import Path

from PyQt5.QtCore import QEvent, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QValidator
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .config import (
    Config,
    DEFAULT_DELAY_MODE,
    DEFAULT_ENGINE_ELO,
    DEFAULT_ENGINE_TYPE,
    DEFAULT_KITTY_DEPTH,
    DEFAULT_KITTY_LEARNING,
    DEFAULT_KITTY_MODEL_PATH,
    DEFAULT_LC0_ELO,
    DEFAULT_LC0_PATH,
    DEFAULT_LC0_WEIGHTS_PATH,
    DEFAULT_MAIA_ELO,
    DEFAULT_MAIA_AVOID_BAD_TRADES,
    DEFAULT_MAIA_ADAPTIVE_STOCKFISH,
    DEFAULT_MAIA_ENDGAME_STOCKFISH,
    DEFAULT_MAIA_RODENT_STYLE,
    DEFAULT_MAIA_LC0_PATH,
    DEFAULT_MAIA_MODELS_PATH,
    DEFAULT_MAIA_REASONING_MODE,
    DEFAULT_MAIA_RISK_REDUCTION,
    DEFAULT_MAIA_TACTICAL_BAIT,
    DEFAULT_MOVE_DELAY,
    DEFAULT_OPPONENT_ANALYSIS_ENABLED,
    DEFAULT_PUZZLE_BATTLE_ENABLED,
    DEFAULT_PUZZLE_SOLVER_ENABLED,
    DEFAULT_PUZZLE_SOLVER_ALWAYS,
    DEFAULT_RANDOM_DELAY_MAX,
    DEFAULT_RANDOM_DELAY_MIN,
    DEFAULT_SMART_FORCED_MAX_MOVES,
    DEFAULT_SMART_NORMAL_MAX,
    DEFAULT_SMART_NORMAL_MIN,
    DEFAULT_SMART_URGENT_MAX,
    DEFAULT_SMART_URGENT_MIN,
    DEFAULT_V3_BASE_THINK_TIME,
    DEFAULT_V3_CHECK_MATERIAL_RISK,
    DEFAULT_V3_ELO_SWING,
    DEFAULT_V3_HUMAN_MOVE_DIVERSITY,
    DEFAULT_V3_INSTANT_RECAPTURE,
    DEFAULT_V3_OPENING_FAST,
    DEFAULT_V3_THINK_DEEP_COMPLEX,
    DEFAULT_V4_MOUSE_MODE,
    DEFAULT_V4_MOUSE_SPEED,
    DEFAULT_V4_MOUSE_WAYPOINTS,
    MAX_ENGINE_ELO,
    MAX_LC0_ELO,
    MAX_KITTY_DEPTH,
    MIN_ENGINE_ELO,
    MIN_LC0_ELO,
    MIN_KITTY_DEPTH,
    MIN_V4_MOUSE_SPEED,
    MAX_V4_MOUSE_SPEED,
    DEFAULT_MAIA_RESCUE_ENGINE,
    parse_mouse_waypoints,
)
from .MaiaManager import discover_maia_models
from .RodentStyle import discover_rodent_styles
from .theme import (
    DEFAULT_THEME,
    THEME_MODES,
    ThemeController,
    apply_native_title_bar,
    apply_theme_palette,
    settings_window_stylesheet,
)


class ClampedEloSpinBox(QSpinBox):
    """Accept any integer input, then clamp it to the configured range."""

    def validate(self, text, position):
        value_text = text
        if self.prefix() and value_text.startswith(self.prefix()):
            value_text = value_text[len(self.prefix()):]
        if self.suffix() and value_text.endswith(self.suffix()):
            value_text = value_text[:-len(self.suffix())]
        value_text = value_text.strip()
        if value_text in ("", "+", "-"):
            return QValidator.Intermediate, text, position
        try:
            int(value_text)
        except ValueError:
            return QValidator.Invalid, text, position
        return QValidator.Acceptable, text, position

    def valueFromText(self, text):
        value_text = text
        if self.prefix() and value_text.startswith(self.prefix()):
            value_text = value_text[len(self.prefix()):]
        if self.suffix() and value_text.endswith(self.suffix()):
            value_text = value_text[:-len(self.suffix())]
        try:
            value = int(value_text.strip())
        except ValueError:
            value = self.value()
        return min(self.maximum(), max(self.minimum(), value))


class ContentSizedStackedWidget(QStackedWidget):
    """A stacked page that occupies only the current page's content height."""

    _RELAYOUT_EVENTS = {
        QEvent.ApplicationFontChange,
        QEvent.FontChange,
        QEvent.LayoutRequest,
        QEvent.StyleChange,
    }
    _SCREEN_CHANGE_EVENT = getattr(QEvent, "ScreenChangeInternal", None)
    if _SCREEN_CHANGE_EVENT is not None:
        _RELAYOUT_EVENTS.add(_SCREEN_CHANGE_EVENT)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._fit_pending = False
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.currentChanged.connect(self.fit_to_current_page)

    def addWidget(self, widget):
        index = super().addWidget(widget)
        widget.installEventFilter(self)
        return index

    def sizeHint(self):
        page = self.currentWidget()
        return page.sizeHint() if page is not None else super().sizeHint()

    def minimumSizeHint(self):
        page = self.currentWidget()
        return page.minimumSizeHint() if page is not None else super().minimumSizeHint()

    def eventFilter(self, watched, event):
        if watched is self.currentWidget() and event.type() in self._RELAYOUT_EVENTS:
            self._schedule_fit()
        return super().eventFilter(watched, event)

    def event(self, event):
        result = super().event(event)
        if event.type() in self._RELAYOUT_EVENTS:
            self._schedule_fit()
        return result

    def _schedule_fit(self):
        if not self._fit_pending:
            self._fit_pending = True
            QTimer.singleShot(0, self._run_scheduled_fit)

    def _run_scheduled_fit(self):
        self._fit_pending = False
        self.fit_to_current_page()

    def fit_to_current_page(self, *_args):
        page = self.currentWidget()
        if page is None:
            return
        page.ensurePolished()
        if page.layout() is not None:
            page.layout().invalidate()
            page.layout().activate()
        target_height = max(
            page.sizeHint().height(),
            page.minimumSizeHint().height(),
        )
        target_height = max(0, target_height)
        if self.minimumHeight() == target_height and self.maximumHeight() == target_height:
            return
        self.setFixedHeight(target_height)
        self.updateGeometry()
        parent = self.parentWidget()
        if parent is not None and parent.layout() is not None:
            parent.layout().invalidate()
            parent.layout().activate()


class SettingsWindow(QMainWindow):
    settings_saved = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.config = Config()
        self.theme_controller = ThemeController(self.apply_theme, parent=self)
        self.build_ui()
        self.load_settings()
        self.connect_signals()
        self.theme_controller.set_mode(self.config.theme)

    def _local_text(self, vietnamese, english):
        return vietnamese if self.config.language == "vi" else english

    def build_ui(self):
        self.setObjectName("settingsWindow")
        self.setWindowTitle(self._local_text("Cài đặt Chess Bot", "Chess Bot settings"))
        self.setMinimumSize(700, 640)
        self.resize(820, 780)

        self.centralwidget = QWidget(self)
        self.centralwidget.setObjectName("centralwidget")
        self.setCentralWidget(self.centralwidget)

        root = QVBoxLayout(self.centralwidget)
        root.setContentsMargins(28, 24, 28, 22)
        root.setSpacing(18)

        title = QLabel(self._local_text("Cài đặt bot", "Bot settings"))
        title.setObjectName("pageTitle")
        subtitle = QLabel(self._local_text(
            "Chọn engine, màu quân và cách bot phân bổ thời gian suy nghĩ.",
            "Choose the engine, player color, and how the bot allocates thinking time.",
        ))
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        scroll = QScrollArea(self.centralwidget)
        scroll.setObjectName("settingsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        self.settings_content = content
        content.setObjectName("scrollContent")
        content.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 4, 8, 8)
        content_layout.setSpacing(16)

        self.engine_section = self.build_engine_section()
        self.game_section = self.build_game_section()
        self.timing_section = self.build_timing_section()
        content_layout.addWidget(self.engine_section)
        content_layout.addWidget(self.game_section)
        content_layout.addWidget(self.timing_section)
        content_layout.addStretch(1)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.b_defaults = QPushButton(
            self._local_text("Khôi phục mặc định", "Restore defaults")
        )
        self.b_defaults.setObjectName("secondaryButton")
        self.b_cancel = QPushButton(self._local_text("Hủy", "Cancel"))
        self.b_cancel.setObjectName("secondaryButton")
        self.b_ok = QPushButton(self._local_text("Lưu thay đổi", "Save changes"))
        self.b_ok.setObjectName("primaryButton")
        self.b_defaults.setFixedWidth(160)
        self.b_cancel.setFixedWidth(96)
        self.b_ok.setFixedWidth(140)
        actions.addWidget(self.b_defaults)
        actions.addStretch(1)
        actions.addWidget(self.b_cancel)
        actions.addWidget(self.b_ok)
        root.addLayout(actions)

    def create_section(self, title, description):
        group = QGroupBox(title)
        group.setObjectName("settingsCard")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(20, 24, 20, 20)
        layout.setSpacing(14)
        hint = QLabel(description)
        hint.setObjectName("sectionHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return group, layout

    def create_form(self):
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(22)
        form.setVerticalSpacing(12)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        return form

    def path_field(self, line_edit, button):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(line_edit, 1)
        layout.addWidget(button)
        return row

    def build_engine_section(self):
        section, layout = self.create_section(
            self._local_text("Engine nước đi", "Move engine"),
            self._local_text(
                "Stockfish ưu tiên sức mạnh; Maia có thể mô phỏng người chơi hoặc tìm kiếm sâu hơn.",
                "Stockfish prioritizes strength; Maia can model human choices or search deeper.",
            ),
        )
        form = self.create_form()
        self.combo_engine_type = QComboBox()
        self.combo_engine_type.addItem("Stockfish", "stockfish")
        self.combo_engine_type.addItem("Maia Chess", "maia")
        self.combo_engine_type.addItem("Lc0", "lc0")
        self.combo_engine_type.addItem("Kitty Chess", "kitty")
        form.addRow(self._local_text("Engine", "Engine"), self.combo_engine_type)
        self.combo_maia_rodent_style = QComboBox()
        self.combo_maia_rodent_style.addItem(
            self._local_text("Mặc định engine", "Engine default"), "default"
        )
        self.combo_maia_rodent_style.addItem(
            self._local_text("Tùy hứng theo thế cờ", "Situational improvisation"),
            "improvisational",
        )
        for style_name in discover_rodent_styles():
            if style_name == "default":
                continue
            self.combo_maia_rodent_style.addItem(style_name.title(), style_name)
        self.combo_maia_rodent_style.setToolTip(self._local_text(
            "Áp dụng phong cách Rodent IV cho Stockfish, Lc0 và Maia.",
            "Apply a Rodent IV playing style to Stockfish, Lc0, and Maia.",
        ))
        form.addRow(
            self._local_text("Phong cách chơi", "Playing style"),
            self.combo_maia_rodent_style,
        )
        layout.addLayout(form)

        self.engine_stack = ContentSizedStackedWidget()

        stockfish_page = QWidget()
        stockfish_form = self.create_form()
        stockfish_page.setLayout(stockfish_form)
        self.lineEdit_stockfishpath = QLineEdit()
        self.lineEdit_stockfishpath.setPlaceholderText("stockfish_path/stockfish.exe")
        self.b_browse = QPushButton(self._local_text("Duyệt", "Browse"))
        self.b_browse.setObjectName("browseButton")
        stockfish_form.addRow(
            self._local_text("Tệp thực thi", "Executable"),
            self.path_field(self.lineEdit_stockfishpath, self.b_browse),
        )
        self.spin_engine_elo = ClampedEloSpinBox()
        self.spin_engine_elo.setRange(MIN_ENGINE_ELO, MAX_ENGINE_ELO)
        self.spin_engine_elo.setSingleStep(10)
        self.spin_engine_elo.setSuffix(" Elo")
        self.spin_engine_elo.setToolTip(self._local_text(
            f"Giá trị được giới hạn tự động trong khoảng {MIN_ENGINE_ELO}–{MAX_ENGINE_ELO} Elo.",
            f"Values are automatically limited to {MIN_ENGINE_ELO}–{MAX_ENGINE_ELO} Elo.",
        ))
        stockfish_form.addRow(
            self._local_text("Giới hạn sức mạnh", "Strength limit"),
            self.spin_engine_elo,
        )

        lc0_page = QWidget()
        lc0_form = self.create_form()
        lc0_page.setLayout(lc0_form)
        self.lineEdit_lc0_path = QLineEdit()
        self.lineEdit_lc0_path.setPlaceholderText("lc0_path/lc0.exe")
        self.b_browse_lc0 = QPushButton(self._local_text("Duyệt", "Browse"))
        self.b_browse_lc0.setObjectName("browseButton")
        lc0_form.addRow(
            self._local_text("Tệp thực thi", "Executable"),
            self.path_field(self.lineEdit_lc0_path, self.b_browse_lc0),
        )
        self.lineEdit_lc0_weights = QLineEdit()
        self.lineEdit_lc0_weights.setPlaceholderText("lc0_path/network.pb.gz")
        self.b_browse_lc0_weights = QPushButton(
            self._local_text("Duyệt", "Browse")
        )
        self.b_browse_lc0_weights.setObjectName("browseButton")
        lc0_form.addRow(
            self._local_text("Mạng trọng số", "Weights network"),
            self.path_field(self.lineEdit_lc0_weights, self.b_browse_lc0_weights),
        )
        self.spin_lc0_elo = ClampedEloSpinBox()
        self.spin_lc0_elo.setRange(MIN_LC0_ELO, MAX_LC0_ELO)
        self.spin_lc0_elo.setSingleStep(50)
        self.spin_lc0_elo.setSuffix(" Elo")
        self.spin_lc0_elo.setToolTip(self._local_text(
            "Elo Lc0 là mức xấp xỉ, được điều chỉnh bằng ngân sách node tìm kiếm.",
            "LC0 Elo is approximate and is controlled through its search-node budget.",
        ))
        lc0_form.addRow(
            self._local_text("Sức mạnh xấp xỉ", "Approximate strength"),
            self.spin_lc0_elo,
        )

        maia_page = QWidget()
        maia_form = self.create_form()
        maia_page.setLayout(maia_form)
        self.lineEdit_maia_lc0 = QLineEdit()
        self.lineEdit_maia_lc0.setPlaceholderText("maia-chess_path/lc0.exe")
        self.b_browse_maia_lc0 = QPushButton(self._local_text("Duyệt", "Browse"))
        self.b_browse_maia_lc0.setObjectName("browseButton")
        maia_form.addRow(
            self._local_text("Tệp LC0", "LC0 executable"),
            self.path_field(self.lineEdit_maia_lc0, self.b_browse_maia_lc0),
        )
        self.lineEdit_maia_models = QLineEdit()
        self.lineEdit_maia_models.setPlaceholderText("maia-chess_path/maia_weights")
        self.b_browse_maia_models = QPushButton(self._local_text("Duyệt", "Browse"))
        self.b_browse_maia_models.setObjectName("browseButton")
        maia_form.addRow(
            self._local_text("Thư mục model", "Models folder"),
            self.path_field(self.lineEdit_maia_models, self.b_browse_maia_models),
        )
        self.combo_maia_elo = QComboBox()
        maia_form.addRow(self._local_text("Model Elo", "Elo model"), self.combo_maia_elo)
        self.combo_maia_reasoning = QComboBox()
        self.combo_maia_reasoning.addItems((
            self._local_text("Mặc định", "Default"),
            self._local_text("Nâng cao", "Advanced"),
        ))
        self.combo_maia_reasoning.setToolTip(self._local_text(
            "Nâng cao cho LC0 tìm kiếm sâu hơn để chọn nước chính xác hơn, nhưng sẽ dùng thêm thời gian và CPU.",
            "Advanced lets LC0 search deeper for stronger moves, using more time and CPU.",
        ))
        maia_form.addRow(
            self._local_text("Suy luận Maia", "Maia reasoning"),
            self.combo_maia_reasoning,
        )
        self.combo_maia_risk = QComboBox()
        self.combo_maia_risk.addItems((
            self._local_text("Mặc định (không giảm)", "Default (no reduction)"),
            self._local_text("Giảm (vẫn có thể có rủi ro)", "Reduce (some risk remains)"),
            self._local_text(
                "Giảm triệt để (rủi ro hiếm)",
                "Strict reduction (risk is rare)",
            ),
        ))
        self.combo_maia_risk.setToolTip(self._local_text(
            "Lọc các nước Maia có nguy cơ mất quân mà không đổi lấy lợi thế lớn hơn.",
            "Filter Maia moves that risk material without gaining a greater advantage.",
        ))
        maia_form.addRow(
            self._local_text("Giảm rủi ro", "Risk reduction"),
            self.combo_maia_risk,
        )
        self.check_maia_avoid_bad_trades = QCheckBox(self._local_text(
            "Hạn chế thí/đổi quân bất lợi", "Avoid unfavorable sacrifices/trades"
        ))
        self.check_maia_avoid_bad_trades.setToolTip(self._local_text(
            "Tránh đổi quân nếu đối thủ có thể ăn lại và mình bị thiệt vật chất.",
            "Avoid trades when the opponent can recapture for a material gain.",
        ))
        maia_form.addRow("", self.check_maia_avoid_bad_trades)
        self.check_maia_tactical_bait = QCheckBox(self._local_text(
            "Tìm đòn dụ quân có lợi", "Find profitable tactical bait"
        ))
        self.check_maia_tactical_bait.setToolTip(self._local_text(
            "Ưu tiên đòn dụ đối thủ ăn quân khi có thể ăn lại quân giá trị cao hơn.",
            "Prefer bait that can be recaptured to win more valuable material.",
        ))
        maia_form.addRow("", self.check_maia_tactical_bait)
        self.combo_maia_rescue_engine = QComboBox()
        self.combo_maia_rescue_engine.addItem("Stockfish", "stockfish")
        self.combo_maia_rescue_engine.addItem("Lc0", "lc0")
        self.combo_maia_rescue_engine.setToolTip(self._local_text(
            "Chọn engine sẽ thay Maia khi chức năng cứu nguy được kích hoạt.",
            "Choose the engine that replaces Maia when rescue is activated.",
        ))
        maia_form.addRow(
            self._local_text("Engine cứu nguy", "Rescue engine"),
            self.combo_maia_rescue_engine,
        )
        self.check_maia_adaptive_stockfish = QCheckBox(self._local_text(
            "Dùng engine cứu nguy khi Maia gặp bất lợi",
            "Use rescue engine when Maia is disadvantaged",
        ))
        self.check_maia_adaptive_stockfish.setToolTip(self._local_text(
            "Tạm chuyển sang engine đã chọn khi thế cờ bất lợi rõ rệt và tự trở về Maia sau khi ổn định.",
            "Temporarily switch to the selected engine in a clearly worse position and return to Maia after recovery.",
        ))
        maia_form.addRow("", self.check_maia_adaptive_stockfish)
        self.check_maia_endgame_stockfish = QCheckBox(self._local_text(
            "Ưu tiên engine cứu nguy ở cuối trận", "Prefer rescue engine in the endgame"
        ))
        self.check_maia_endgame_stockfish.setToolTip(self._local_text(
            "Dùng engine đã chọn khi bàn cờ còn ít quân mạnh để xử lý cuối trận chính xác hơn.",
            "Use the selected engine when few major and minor pieces remain for more precise endgame play.",
        ))
        maia_form.addRow("", self.check_maia_endgame_stockfish)

        kitty_page = QWidget()
        kitty_form = self.create_form()
        kitty_page.setLayout(kitty_form)
        self.lineEdit_kitty_model = QLineEdit()
        self.lineEdit_kitty_model.setPlaceholderText(
            "kitty-chess_engine/data/kitty_model.json"
        )
        self.b_browse_kitty_model = QPushButton(
            self._local_text("Duyệt", "Browse")
        )
        self.b_browse_kitty_model.setObjectName("browseButton")
        kitty_form.addRow(
            self._local_text("Model tự học", "Learning model"),
            self.path_field(self.lineEdit_kitty_model, self.b_browse_kitty_model),
        )
        self.spin_kitty_depth = QSpinBox()
        self.spin_kitty_depth.setRange(MIN_KITTY_DEPTH, MAX_KITTY_DEPTH)
        self.spin_kitty_depth.setToolTip(self._local_text(
            "Depth cao hơn chơi mạnh hơn nhưng cần nhiều thời gian hơn.",
            "Higher depth plays stronger but needs more time.",
        ))
        kitty_form.addRow(
            self._local_text("Độ sâu tìm kiếm", "Search depth"),
            self.spin_kitty_depth,
        )
        self.check_kitty_learning = QCheckBox(self._local_text(
            "Học và cập nhật model sau mỗi ván hoàn tất",
            "Learn and update the model after each completed game",
        ))
        kitty_form.addRow("", self.check_kitty_learning)

        self.engine_stack.addWidget(stockfish_page)
        self.engine_stack.addWidget(maia_page)
        self.engine_stack.addWidget(lc0_page)
        self.engine_stack.addWidget(kitty_page)
        layout.addWidget(self.engine_stack)
        return section

    def build_game_section(self):
        section, layout = self.create_section(
            self._local_text("Ván cờ", "Game"),
            self._local_text(
                "Các thiết lập dùng để đồng bộ giao diện và hướng bàn cờ.",
                "Settings used to synchronize the interface and board orientation.",
            ),
        )
        form = self.create_form()
        self.combo_player_color = QComboBox()
        self.combo_player_color.addItems((
            self._local_text("Tự động nhận diện", "Detect automatically"),
            self._local_text("Trắng", "White"),
            self._local_text("Đen", "Black"),
        ))
        form.addRow(self._local_text("Màu quân của bạn", "Your color"), self.combo_player_color)
        self.combo_language = QComboBox()
        self.combo_language.addItems(("Tiếng Việt", "English"))
        form.addRow(self._local_text("Ngôn ngữ", "Language"), self.combo_language)
        self.combo_theme = QComboBox()
        theme_labels = {
            "system": self._local_text("Theo hệ thống", "System"),
            "light": self._local_text("Sáng", "Light"),
            "dark": self._local_text("Tối", "Dark"),
        }
        for theme_mode in THEME_MODES:
            self.combo_theme.addItem(theme_labels[theme_mode], theme_mode)
        self.combo_theme.setToolTip(self._local_text(
            "Chế độ Hệ thống tự động theo giao diện Windows.",
            "System mode automatically follows the Windows appearance.",
        ))
        form.addRow(self._local_text("Giao diện", "Theme"), self.combo_theme)
        self.check_opponent_analysis = QCheckBox(self._local_text(
            "Phân tích thực lực và dấu hiệu engine của đối thủ",
            "Estimate opponent strength and engine-like play",
        ))
        self.check_opponent_analysis.setToolTip(self._local_text(
            "Chỉ là ước lượng thống kê; không phải kết luận gian lận.",
            "Statistical estimate only; this is not a cheating verdict.",
        ))
        form.addRow(
            self._local_text("Phân tích đối thủ", "Opponent analysis"),
            self.check_opponent_analysis,
        )
        self.check_puzzle_solver = QCheckBox(self._local_text(
            "Tự động nhận diện và giải thế cờ",
            "Automatically detect and solve puzzles",
        ))
        self.check_puzzle_solver.setToolTip(self._local_text(
            "Khi bật: bàn cờ không có ô highlight được xem là thế cờ; bàn cờ có highlight vẫn chơi bình thường. Tự động điều khiển chuột là tùy chọn độc lập.",
            "When enabled, a board without highlighted squares is treated as a puzzle; highlighted boards remain normal games. Automatic mouse control stays independent.",
        ))
        form.addRow(
            self._local_text("Giải thế cờ", "Puzzle solver"),
            self.check_puzzle_solver,
        )
        self.check_puzzle_solver_always = QCheckBox(self._local_text(
            "Luôn giải thế cờ, kể cả khi có highlight",
            "Always solve as a puzzle, even with highlights",
        ))
        self.check_puzzle_solver_always.setToolTip(self._local_text(
            "Bỏ qua quy tắc phân loại ván thường khi bàn cờ đã có highlight.",
            "Treat highlighted boards as puzzles instead of normal games.",
        ))
        form.addRow(
            self._local_text("Chế độ puzzle bắt buộc", "Forced puzzle mode"),
            self.check_puzzle_solver_always,
        )
        self.check_puzzle_battle = QCheckBox(self._local_text(
            "Puzzle Battle: tự động chuyển sang thế cờ kế tiếp",
            "Puzzle Battle: continue through changing puzzles",
        ))
        self.check_puzzle_battle.setToolTip(self._local_text(
            "Dùng Stockfish đủ sức mạnh, xác minh hai khung hình và tự đổi màu/hướng cho từng thế cờ mới.",
            "Use full-strength Stockfish, verify two frames, and update colour/orientation for every new puzzle.",
        ))
        form.addRow("Puzzle Battle", self.check_puzzle_battle)
        layout.addLayout(form)
        return section

    def build_timing_section(self):
        section, layout = self.create_section(
            self._local_text("Thời gian suy nghĩ", "Thinking time"),
            self._local_text(
                "Chỉ các tùy chọn của chế độ đang chọn được hiển thị.",
                "Only options for the selected mode are shown.",
            ),
        )
        form = self.create_form()
        self.combo_delay_mode = QComboBox()
        self.combo_delay_mode.addItems((
            self._local_text("Cố định", "Fixed"),
            self._local_text("Ngẫu nhiên", "Random"),
            self._local_text("Thông minh", "Smart"),
            self._local_text("Suy luận người chơi", "Human reasoning"),
            "Human V4",
        ))
        form.addRow(self._local_text("Chế độ", "Mode"), self.combo_delay_mode)
        layout.addLayout(form)

        self.delay_stack = ContentSizedStackedWidget()
        self.delay_stack.addWidget(self.build_fixed_page())
        self.delay_stack.addWidget(self.build_random_page())
        self.delay_stack.addWidget(self.build_smart_page())
        self.delay_stack.addWidget(self.build_human_page())
        layout.addWidget(self.delay_stack)
        self.v4_mouse_options = self.build_v4_mouse_options()
        layout.addWidget(self.v4_mouse_options)
        return section

    def build_v4_mouse_options(self):
        group = QGroupBox(self._local_text("Chuột khi tự động đi quân", "Mouse for automatic moves"))
        form = self.create_form()
        group.setLayout(form)
        self.combo_v4_mouse_mode = QComboBox()
        self.combo_v4_mouse_mode.addItem(self._local_text("Nhấp hai ô", "Click source and destination"), "click")
        self.combo_v4_mouse_mode.addItem(self._local_text("Kéo thả", "Drag and drop"), "drag")
        self.spin_v4_mouse_speed = QSpinBox()
        self.spin_v4_mouse_speed.setRange(MIN_V4_MOUSE_SPEED, MAX_V4_MOUSE_SPEED)
        self.spin_v4_mouse_speed.setSuffix(" px/s")
        self.edit_v4_mouse_waypoints = QLineEdit()
        self.edit_v4_mouse_waypoints.setPlaceholderText(DEFAULT_V4_MOUSE_WAYPOINTS)
        self.edit_v4_mouse_waypoints.setToolTip(self._local_text(
            "Mỗi điểm có dạng tiến_độ:độ_lệch. Tiến độ tăng từ 0 đến 1. "
            "Độ lệch nằm trong khoảng -0.5 đến 0.5. Để trống để kéo thẳng.",
            "Enter progress:offset pairs. Progress increases from 0 to 1. "
            "Offset ranges from -0.5 to 0.5. Leave blank to drag straight.",
        ))
        form.addRow(self._local_text("Thao tác", "Action"), self.combo_v4_mouse_mode)
        form.addRow(self._local_text("Tốc độ kéo", "Drag speed"), self.spin_v4_mouse_speed)
        form.addRow(self._local_text("Điểm trung gian khi kéo", "Drag waypoints"), self.edit_v4_mouse_waypoints)
        return group

    def build_fixed_page(self):
        page = QWidget()
        form = self.create_form()
        page.setLayout(form)
        self.spin_move_delay = self.create_delay_spinbox()
        form.addRow(self._local_text("Chờ trước khi đi", "Delay before move"), self.spin_move_delay)
        return page

    def build_random_page(self):
        page = QWidget()
        form = self.create_form()
        page.setLayout(form)
        self.spin_random_min = self.create_delay_spinbox()
        self.spin_random_max = self.create_delay_spinbox()
        form.addRow(self._local_text("Thời gian tối thiểu", "Minimum delay"), self.spin_random_min)
        form.addRow(self._local_text("Thời gian tối đa", "Maximum delay"), self.spin_random_max)
        return page

    def build_smart_page(self):
        page = QWidget()
        form = self.create_form()
        page.setLayout(form)
        self.spin_smart_normal_min = self.create_delay_spinbox()
        self.spin_smart_normal_max = self.create_delay_spinbox()
        self.spin_smart_urgent_min = self.create_delay_spinbox()
        self.spin_smart_urgent_max = self.create_delay_spinbox()
        self.spin_forced_moves = QSpinBox()
        self.spin_forced_moves.setRange(1, 20)
        form.addRow(self._local_text("Bình thường — tối thiểu", "Normal — minimum"), self.spin_smart_normal_min)
        form.addRow(self._local_text("Bình thường — tối đa", "Normal — maximum"), self.spin_smart_normal_max)
        form.addRow(self._local_text("Cấp bách — tối thiểu", "Urgent — minimum"), self.spin_smart_urgent_min)
        form.addRow(self._local_text("Cấp bách — tối đa", "Urgent — maximum"), self.spin_smart_urgent_max)
        form.addRow(self._local_text("Ngưỡng ít nước hợp lệ", "Few-legal-moves threshold"), self.spin_forced_moves)

        checks = QWidget()
        checks_layout = QVBoxLayout(checks)
        checks_layout.setContentsMargins(0, 4, 0, 0)
        checks_layout.setSpacing(8)
        self.check_speed_in_check = QCheckBox(self._local_text("Nhanh khi đang bị chiếu", "Move faster while in check"))
        self.check_speed_forced = QCheckBox(self._local_text("Nhanh khi có rất ít nước hợp lệ", "Move faster with few legal moves"))
        self.check_speed_capture = QCheckBox(self._local_text("Nhanh khi bắt quân", "Move faster on captures"))
        self.check_speed_gives_check = QCheckBox(self._local_text("Nhanh khi nước đi chiếu đối thủ", "Move faster when giving check"))
        for checkbox in (
            self.check_speed_in_check,
            self.check_speed_forced,
            self.check_speed_capture,
            self.check_speed_gives_check,
        ):
            checkbox.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            checks_layout.addWidget(checkbox)
        form.addRow(self._local_text("Ưu tiên phản xạ", "Fast reactions"), checks)
        return page

    def build_human_page(self):
        page = QWidget()
        form = self.create_form()
        page.setLayout(form)
        self.spin_v3_base_time = self.create_delay_spinbox()
        self.spin_v3_elo_swing = QSpinBox()
        self.spin_v3_elo_swing.setRange(0, 500)
        self.spin_v3_elo_swing.setSingleStep(10)
        self.spin_v3_elo_swing.setSuffix(" Elo")
        form.addRow(self._local_text("Thời gian cơ bản", "Base thinking time"), self.spin_v3_base_time)
        form.addRow(self._local_text("Biên độ phong độ", "Form variation"), self.spin_v3_elo_swing)
        self.label_v3_elo_swing = form.labelForField(self.spin_v3_elo_swing)

        checks = QWidget()
        checks_layout = QVBoxLayout(checks)
        checks_layout.setContentsMargins(0, 4, 0, 0)
        checks_layout.setSpacing(8)
        self.check_v3_opening_fast = QCheckBox(self._local_text("Đi nhanh trong khai cuộc (nước 1–7)", "Play openings quickly (moves 1–7)"))
        self.check_v3_instant_recapture = QCheckBox(self._local_text("Phản xạ bắt lại quân", "Use instant recapture reflex"))
        self.check_v3_think_deep_complex = QCheckBox(self._local_text("Suy nghĩ lâu hơn ở thế cờ phức tạp", "Think longer in complex positions"))
        self.check_v3_human_move_diversity = QCheckBox(self._local_text("Đa dạng nước đi gần tương đương", "Vary between similarly rated moves"))
        self.check_v3_material_risk = QCheckBox(self._local_text(
            "Kiểm tra nước đi có nguy cơ mất quân mà không đổi lấy lợi thế lớn hơn",
            "Check whether a move risks losing material without a greater gain",
        ))
        for checkbox in (
            self.check_v3_opening_fast,
            self.check_v3_instant_recapture,
            self.check_v3_think_deep_complex,
            self.check_v3_human_move_diversity,
            self.check_v3_material_risk,
        ):
            checkbox.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            checks_layout.addWidget(checkbox)
        form.addRow(self._local_text("Hành vi", "Behavior"), checks)
        return page

    def create_delay_spinbox(self):
        spinbox = QDoubleSpinBox()
        spinbox.setRange(0.0, 30.0)
        spinbox.setDecimals(1)
        spinbox.setSingleStep(0.1)
        spinbox.setSuffix(" s")
        return spinbox

    def load_settings(self):
        self.lineEdit_stockfishpath.setText(self.config.stockfish_path_name)
        self.combo_engine_type.setCurrentIndex(max(
            0, self.combo_engine_type.findData(self.config.engine_type)
        ))
        self.lineEdit_lc0_path.setText(self.config.lc0_path)
        self.lineEdit_lc0_weights.setText(self.config.lc0_weights_path)
        self.spin_lc0_elo.setValue(self.config.lc0_elo)
        self.lineEdit_kitty_model.setText(self.config.kitty_model_path)
        self.spin_kitty_depth.setValue(self.config.kitty_depth)
        self.check_kitty_learning.setChecked(self.config.kitty_learning)
        self.lineEdit_maia_lc0.setText(self.config.maia_lc0_path)
        self.lineEdit_maia_models.setText(self.config.maia_models_path)
        self.refresh_maia_models(self.config.maia_elo)
        self.combo_maia_reasoning.setCurrentIndex(
            1 if self.config.maia_reasoning_mode == "advanced" else 0
        )
        style_index = self.combo_maia_rodent_style.findData(self.config.maia_rodent_style)
        self.combo_maia_rodent_style.setCurrentIndex(max(0, style_index))
        self.combo_maia_risk.setCurrentIndex(
            {"default": 0, "reduce": 1, "strict": 2}.get(
                self.config.maia_risk_reduction, 0
            )
        )
        self.check_maia_avoid_bad_trades.setChecked(self.config.maia_avoid_bad_trades)
        self.check_maia_tactical_bait.setChecked(self.config.maia_tactical_bait)
        self.check_maia_adaptive_stockfish.setChecked(self.config.maia_adaptive_stockfish)
        self.check_maia_endgame_stockfish.setChecked(self.config.maia_endgame_stockfish)
        self.combo_maia_rescue_engine.setCurrentIndex(max(
            0,
            self.combo_maia_rescue_engine.findData(self.config.maia_rescue_engine),
        ))
        self.combo_language.setCurrentIndex(0 if self.config.language == "vi" else 1)
        self.combo_theme.setCurrentIndex(max(
            0, self.combo_theme.findData(self.config.theme)
        ))
        self.combo_player_color.setCurrentIndex({"auto": 0, "white": 1, "black": 2}[self.config.player_color])
        self.spin_engine_elo.setValue(self.config.engine_elo)
        self.spin_move_delay.setValue(self.config.move_delay)
        self.spin_random_min.setValue(self.config.random_delay_min)
        self.spin_random_max.setValue(self.config.random_delay_max)
        self.combo_delay_mode.setCurrentIndex({"fixed": 0, "random": 1, "smart": 2, "human_v3": 3, "human_v4": 4}.get(self.config.delay_mode, 0))
        self.spin_smart_normal_min.setValue(self.config.smart_normal_min)
        self.spin_smart_normal_max.setValue(self.config.smart_normal_max)
        self.spin_smart_urgent_min.setValue(self.config.smart_urgent_min)
        self.spin_smart_urgent_max.setValue(self.config.smart_urgent_max)
        self.spin_forced_moves.setValue(self.config.smart_forced_max_moves)
        self.check_speed_in_check.setChecked(self.config.smart_speed_in_check)
        self.check_speed_forced.setChecked(self.config.smart_speed_forced)
        self.check_speed_capture.setChecked(self.config.smart_speed_capture)
        self.check_speed_gives_check.setChecked(self.config.smart_speed_gives_check)
        self.spin_v3_base_time.setValue(self.config.v3_base_think_time)
        self.spin_v3_elo_swing.setValue(self.config.v3_elo_swing)
        self.check_v3_opening_fast.setChecked(self.config.v3_opening_fast)
        self.check_v3_instant_recapture.setChecked(self.config.v3_instant_recapture)
        self.check_v3_think_deep_complex.setChecked(self.config.v3_think_deep_complex)
        self.check_v3_human_move_diversity.setChecked(self.config.v3_human_move_diversity)
        self.check_v3_material_risk.setChecked(self.config.v3_check_material_risk)
        self.combo_v4_mouse_mode.setCurrentIndex(self.combo_v4_mouse_mode.findData(self.config.v4_mouse_mode))
        self.spin_v4_mouse_speed.setValue(self.config.v4_mouse_speed)
        self.edit_v4_mouse_waypoints.setText(self.config.v4_mouse_waypoints)
        self.check_opponent_analysis.setChecked(self.config.opponent_analysis_enabled)
        self.check_puzzle_solver.setChecked(self.config.puzzle_solver_enabled)
        self.check_puzzle_solver_always.setChecked(self.config.puzzle_solver_always)
        self.check_puzzle_battle.setChecked(self.config.puzzle_battle_enabled)
        self.update_delay_controls(self.combo_delay_mode.currentIndex())
        self.update_engine_controls(self.combo_engine_type.currentIndex())

    def connect_signals(self):
        self.b_browse.clicked.connect(self.choose_stockfish)
        self.b_browse_lc0.clicked.connect(self.choose_lc0)
        self.b_browse_lc0_weights.clicked.connect(self.choose_lc0_weights)
        self.b_browse_maia_lc0.clicked.connect(self.choose_maia_lc0)
        self.b_browse_maia_models.clicked.connect(self.choose_maia_models)
        self.b_browse_kitty_model.clicked.connect(self.choose_kitty_model)
        self.b_ok.clicked.connect(self.save_settings)
        self.b_cancel.clicked.connect(self.close)
        self.b_defaults.clicked.connect(self.restore_defaults)
        self.combo_delay_mode.currentIndexChanged.connect(self.update_delay_controls)
        self.combo_engine_type.currentIndexChanged.connect(self.update_engine_controls)
        self.combo_theme.currentIndexChanged.connect(self.preview_theme)

    def preview_theme(self):
        self.theme_controller.set_mode(self.combo_theme.currentData())

    def apply_theme(self, effective_theme):
        self.setStyleSheet("")
        apply_theme_palette(self, effective_theme)
        self.setStyleSheet(settings_window_stylesheet(effective_theme))
        apply_native_title_bar(self, effective_theme)
        QTimer.singleShot(0, self._fit_dynamic_pages)

    def _fit_dynamic_pages(self):
        self.engine_stack.fit_to_current_page()
        self.delay_stack.fit_to_current_page()

    def update_delay_controls(self, mode_index):
        self.label_v3_elo_swing.setVisible(mode_index != 4)
        self.spin_v3_elo_swing.setVisible(mode_index != 4)
        self.v4_mouse_options.setVisible(mode_index == 4)
        self.delay_stack.setCurrentIndex(min(mode_index, 3))
        self.delay_stack.fit_to_current_page()

    def update_engine_controls(self, engine_index):
        if self.combo_engine_type.itemData(engine_index) == "maia":
            self.refresh_maia_models(self.combo_maia_elo.currentData())
        self.engine_stack.setCurrentIndex(engine_index)

    def refresh_maia_models(self, selected_elo=None):
        models = discover_maia_models(self.lineEdit_maia_models.text())
        requested = int(selected_elo or DEFAULT_MAIA_ELO)
        ratings = sorted(models)
        if requested not in ratings:
            ratings.append(requested)
            ratings.sort()
        self.combo_maia_elo.clear()
        for rating in ratings:
            suffix = "" if rating in models else self._local_text(" (chưa có file)", " (file missing)")
            self.combo_maia_elo.addItem(f"{rating} Elo{suffix}", rating)
        self.combo_maia_elo.setCurrentIndex(max(0, self.combo_maia_elo.findData(requested)))

    def restore_defaults(self):
        self.combo_delay_mode.setCurrentIndex({"fixed": 0, "random": 1, "smart": 2, "human_v3": 3}[DEFAULT_DELAY_MODE])
        self.spin_move_delay.setValue(DEFAULT_MOVE_DELAY)
        self.spin_engine_elo.setValue(DEFAULT_ENGINE_ELO)
        self.combo_engine_type.setCurrentIndex(max(
            0, self.combo_engine_type.findData(DEFAULT_ENGINE_TYPE)
        ))
        self.lineEdit_lc0_path.setText(DEFAULT_LC0_PATH)
        self.lineEdit_lc0_weights.setText(DEFAULT_LC0_WEIGHTS_PATH)
        self.spin_lc0_elo.setValue(DEFAULT_LC0_ELO)
        self.lineEdit_kitty_model.setText(DEFAULT_KITTY_MODEL_PATH)
        self.spin_kitty_depth.setValue(DEFAULT_KITTY_DEPTH)
        self.check_kitty_learning.setChecked(DEFAULT_KITTY_LEARNING)
        self.lineEdit_maia_lc0.setText(DEFAULT_MAIA_LC0_PATH)
        self.lineEdit_maia_models.setText(DEFAULT_MAIA_MODELS_PATH)
        self.refresh_maia_models(DEFAULT_MAIA_ELO)
        self.combo_maia_reasoning.setCurrentIndex(
            1 if DEFAULT_MAIA_REASONING_MODE == "advanced" else 0
        )
        self.combo_maia_rodent_style.setCurrentIndex(
            max(0, self.combo_maia_rodent_style.findData(DEFAULT_MAIA_RODENT_STYLE))
        )
        self.combo_maia_risk.setCurrentIndex(
            {"default": 0, "reduce": 1, "strict": 2}[DEFAULT_MAIA_RISK_REDUCTION]
        )
        self.check_maia_avoid_bad_trades.setChecked(DEFAULT_MAIA_AVOID_BAD_TRADES)
        self.check_maia_tactical_bait.setChecked(DEFAULT_MAIA_TACTICAL_BAIT)
        self.check_maia_adaptive_stockfish.setChecked(DEFAULT_MAIA_ADAPTIVE_STOCKFISH)
        self.check_maia_endgame_stockfish.setChecked(DEFAULT_MAIA_ENDGAME_STOCKFISH)
        self.combo_maia_rescue_engine.setCurrentIndex(max(
            0,
            self.combo_maia_rescue_engine.findData(DEFAULT_MAIA_RESCUE_ENGINE),
        ))
        self.spin_random_min.setValue(DEFAULT_RANDOM_DELAY_MIN)
        self.spin_random_max.setValue(DEFAULT_RANDOM_DELAY_MAX)
        self.spin_smart_normal_min.setValue(DEFAULT_SMART_NORMAL_MIN)
        self.spin_smart_normal_max.setValue(DEFAULT_SMART_NORMAL_MAX)
        self.spin_smart_urgent_min.setValue(DEFAULT_SMART_URGENT_MIN)
        self.spin_smart_urgent_max.setValue(DEFAULT_SMART_URGENT_MAX)
        self.spin_forced_moves.setValue(DEFAULT_SMART_FORCED_MAX_MOVES)
        self.check_speed_in_check.setChecked(True)
        self.check_speed_forced.setChecked(True)
        self.check_speed_capture.setChecked(True)
        self.check_speed_gives_check.setChecked(True)
        self.spin_v3_base_time.setValue(DEFAULT_V3_BASE_THINK_TIME)
        self.spin_v3_elo_swing.setValue(DEFAULT_V3_ELO_SWING)
        self.combo_v4_mouse_mode.setCurrentIndex(self.combo_v4_mouse_mode.findData(DEFAULT_V4_MOUSE_MODE))
        self.spin_v4_mouse_speed.setValue(DEFAULT_V4_MOUSE_SPEED)
        self.edit_v4_mouse_waypoints.setText(DEFAULT_V4_MOUSE_WAYPOINTS)
        self.check_v3_opening_fast.setChecked(DEFAULT_V3_OPENING_FAST)
        self.check_v3_instant_recapture.setChecked(DEFAULT_V3_INSTANT_RECAPTURE)
        self.check_v3_think_deep_complex.setChecked(DEFAULT_V3_THINK_DEEP_COMPLEX)
        self.check_v3_human_move_diversity.setChecked(DEFAULT_V3_HUMAN_MOVE_DIVERSITY)
        self.check_v3_material_risk.setChecked(DEFAULT_V3_CHECK_MATERIAL_RISK)
        self.check_opponent_analysis.setChecked(DEFAULT_OPPONENT_ANALYSIS_ENABLED)
        self.check_puzzle_solver.setChecked(DEFAULT_PUZZLE_SOLVER_ENABLED)
        self.check_puzzle_solver_always.setChecked(DEFAULT_PUZZLE_SOLVER_ALWAYS)
        self.check_puzzle_battle.setChecked(DEFAULT_PUZZLE_BATTLE_ENABLED)
        self.combo_player_color.setCurrentIndex(0)
        self.combo_theme.setCurrentIndex(self.combo_theme.findData(DEFAULT_THEME))

    def choose_stockfish(self):
        current = Path(self.lineEdit_stockfishpath.text())
        path, _ = QFileDialog.getOpenFileName(
            self,
            self._local_text("Chọn Stockfish", "Select Stockfish"),
            str(current.parent if current.parent.exists() else Path.cwd()),
            self._local_text("Ứng dụng (*.exe);;Tất cả tệp (*)", "Applications (*.exe);;All files (*)"),
        )
        if path:
            self.lineEdit_stockfishpath.setText(path)

    def choose_maia_lc0(self):
        current = Path(self.lineEdit_maia_lc0.text())
        path, _ = QFileDialog.getOpenFileName(
            self,
            self._local_text("Chọn lc0.exe", "Select lc0.exe"),
            str(current.parent if current.parent.exists() else Path.cwd()),
            self._local_text("Ứng dụng (*.exe);;Tất cả tệp (*)", "Applications (*.exe);;All files (*)"),
        )
        if path:
            self.lineEdit_maia_lc0.setText(path)

    def choose_lc0(self):
        current = Path(self.lineEdit_lc0_path.text())
        path, _ = QFileDialog.getOpenFileName(
            self,
            self._local_text("Chọn lc0.exe độc lập", "Select standalone lc0.exe"),
            str(current.parent if current.parent.exists() else Path.cwd()),
            self._local_text("Ứng dụng (*.exe);;Tất cả tệp (*)", "Applications (*.exe);;All files (*)"),
        )
        if path:
            self.lineEdit_lc0_path.setText(path)

    def choose_lc0_weights(self):
        current = Path(self.lineEdit_lc0_weights.text())
        path, _ = QFileDialog.getOpenFileName(
            self,
            self._local_text("Chọn mạng trọng số Lc0", "Select LC0 weights network"),
            str(current.parent if current.parent.exists() else Path.cwd()),
            self._local_text("Mạng Lc0 (*.pb.gz *.onnx);;Tất cả tệp (*)", "LC0 networks (*.pb.gz *.onnx);;All files (*)"),
        )
        if path:
            self.lineEdit_lc0_weights.setText(path)

    def choose_maia_models(self):
        current = Path(self.lineEdit_maia_models.text())
        path = QFileDialog.getExistingDirectory(
            self,
            self._local_text("Chọn thư mục model Maia", "Select Maia models folder"),
            str(current if current.is_dir() else Path.cwd()),
        )
        if path:
            self.lineEdit_maia_models.setText(path)
            self.refresh_maia_models(self.combo_maia_elo.currentData())

    def choose_kitty_model(self):
        current = Path(self.lineEdit_kitty_model.text() or DEFAULT_KITTY_MODEL_PATH)
        path, _ = QFileDialog.getSaveFileName(
            self,
            self._local_text("Chọn model Kitty", "Select Kitty model"),
            str(current),
            "JSON model (*.json);;All files (*)",
        )
        if path:
            self.lineEdit_kitty_model.setText(path)

    def save_settings(self):
        waypoints = self.edit_v4_mouse_waypoints.text().strip()
        try:
            parse_mouse_waypoints(waypoints)
        except ValueError:
            QMessageBox.warning(
                self,
                self._local_text("Điểm trung gian không hợp lệ", "Invalid drag waypoints"),
                self._local_text(
                    "Nhập theo mẫu 0.30:0.12, 0.70:0.08 hoặc để trống để kéo thẳng.",
                    "Use the format 0.30:0.12, 0.70:0.08 or leave blank to drag straight.",
                ),
            )
            self.edit_v4_mouse_waypoints.setFocus()
            return
        self.spin_v4_mouse_speed.interpretText()
        self.spin_engine_elo.interpretText()
        self.spin_lc0_elo.interpretText()
        language = "vi" if self.combo_language.currentIndex() == 0 else "en"
        delay_min, delay_max = sorted((self.spin_random_min.value(), self.spin_random_max.value()))
        self.spin_random_min.setValue(delay_min)
        self.spin_random_max.setValue(delay_max)
        delay_mode_keys = ("fixed", "random", "smart", "human_v3", "human_v4")
        Config.save(
            self.lineEdit_stockfishpath.text(),
            language,
            self.spin_move_delay.value(),
            self.combo_delay_mode.currentIndex() == 1,
            delay_min,
            delay_max,
            delay_mode_keys[self.combo_delay_mode.currentIndex()],
            self.spin_smart_normal_min.value(),
            self.spin_smart_normal_max.value(),
            self.spin_smart_urgent_min.value(),
            self.spin_smart_urgent_max.value(),
            self.spin_forced_moves.value(),
            self.check_speed_in_check.isChecked(),
            self.check_speed_forced.isChecked(),
            self.check_speed_capture.isChecked(),
            self.check_speed_gives_check.isChecked(),
            self.spin_engine_elo.value(),
            ("auto", "white", "black")[self.combo_player_color.currentIndex()],
            v3_base_think_time=self.spin_v3_base_time.value(),
            v3_elo_swing=self.spin_v3_elo_swing.value(),
            v3_opening_fast=self.check_v3_opening_fast.isChecked(),
            v3_instant_recapture=self.check_v3_instant_recapture.isChecked(),
            v3_think_deep_complex=self.check_v3_think_deep_complex.isChecked(),
            v3_human_move_diversity=self.check_v3_human_move_diversity.isChecked(),
            v3_check_material_risk=self.check_v3_material_risk.isChecked(),
            maia_risk_reduction=("default", "reduce", "strict")[
                self.combo_maia_risk.currentIndex()
            ],
            maia_avoid_bad_trades=self.check_maia_avoid_bad_trades.isChecked(),
            maia_tactical_bait=self.check_maia_tactical_bait.isChecked(),
            maia_adaptive_stockfish=self.check_maia_adaptive_stockfish.isChecked(),
            maia_endgame_stockfish=self.check_maia_endgame_stockfish.isChecked(),
            maia_rescue_engine=(
                self.combo_maia_rescue_engine.currentData()
                or DEFAULT_MAIA_RESCUE_ENGINE
            ),
            engine_type=self.combo_engine_type.currentData() or DEFAULT_ENGINE_TYPE,
            lc0_path=self.lineEdit_lc0_path.text(),
            lc0_weights_path=self.lineEdit_lc0_weights.text(),
            lc0_elo=self.spin_lc0_elo.value(),
            maia_lc0_path=self.lineEdit_maia_lc0.text(),
            maia_models_path=self.lineEdit_maia_models.text(),
            maia_elo=self.combo_maia_elo.currentData() or DEFAULT_MAIA_ELO,
            maia_reasoning_mode=("default", "advanced")[
                self.combo_maia_reasoning.currentIndex()
            ],
            maia_rodent_style=(
                self.combo_maia_rodent_style.currentData() or DEFAULT_MAIA_RODENT_STYLE
            ),
            opponent_analysis_enabled=self.check_opponent_analysis.isChecked(),
            puzzle_solver_enabled=self.check_puzzle_solver.isChecked(),
            puzzle_solver_always=self.check_puzzle_solver_always.isChecked(),
            puzzle_battle_enabled=self.check_puzzle_battle.isChecked(),
            opponent_analysis_time_limit=self.config.opponent_analysis_time_limit,
            kitty_model_path=self.lineEdit_kitty_model.text(),
            kitty_depth=self.spin_kitty_depth.value(),
            kitty_learning=self.check_kitty_learning.isChecked(),
            theme=self.combo_theme.currentData() or DEFAULT_THEME,
            v4_mouse_mode=self.combo_v4_mouse_mode.currentData(),
            v4_mouse_speed=self.spin_v4_mouse_speed.value(),
            v4_mouse_waypoints=waypoints,
        )
        self.settings_saved.emit()
        self.close()
