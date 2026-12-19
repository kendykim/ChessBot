import sys
from pathlib import Path

from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import QApplication, QWidget


DEFAULT_THEME = "system"
THEME_MODES = ("system", "light", "dark")
THEME_ASSET_DIRECTORY = Path(__file__).resolve().parent.parent / "gui"
CHECKMARK_PATH = THEME_ASSET_DIRECTORY / "checkmark.svg"


def normalize_theme_mode(mode):
    selected = str(mode or "").strip().lower()
    return selected if selected in THEME_MODES else DEFAULT_THEME


def system_theme():
    """Return the current OS app theme without changing the Qt palette."""
    if sys.platform == "win32":
        try:
            import winreg

            key_path = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
                apps_use_light_theme, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            return "light" if int(apps_use_light_theme) else "dark"
        except (OSError, ValueError, TypeError):
            pass

    app = QApplication.instance()
    if app is not None:
        color = app.palette().color(QPalette.Window)
        return "dark" if color.lightness() < 128 else "light"
    return "light"


def resolve_theme(mode):
    selected = normalize_theme_mode(mode)
    return system_theme() if selected == "system" else selected


class ThemeController:
    """Apply a theme and keep System mode synchronized with the OS."""

    def __init__(self, apply_theme, parent=None, interval_ms=1500):
        self._apply_theme = apply_theme
        self._mode = DEFAULT_THEME
        self._effective_theme = None
        self._timer = QTimer(parent)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self.refresh)

    @property
    def mode(self):
        return self._mode

    @property
    def effective_theme(self):
        return self._effective_theme

    def set_mode(self, mode):
        self._mode = normalize_theme_mode(mode)
        if self._mode == "system":
            self._timer.start()
        else:
            self._timer.stop()
        self.refresh(force=True)

    def refresh(self, force=False):
        effective = resolve_theme(self._mode)
        if force or effective != self._effective_theme:
            self._effective_theme = effective
            self._apply_theme(effective)

    def stop(self):
        self._timer.stop()


def apply_native_title_bar(widget, theme):
    """Ask Windows to match the native title bar to the selected theme."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        enabled = ctypes.c_int(1 if theme == "dark" else 0)
        hwnd = int(widget.winId())
        for attribute in (20, 19):
            result = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd,
                attribute,
                ctypes.byref(enabled),
                ctypes.sizeof(enabled),
            )
            if result == 0:
                break
    except (AttributeError, OSError, TypeError, ValueError):
        pass


LIGHT = {
    "window_bg": "#efeee8",
    "text": "#20241f",
    "panel": "#fcfbf8",
    "border": "#d6d4cb",
    "field": "#f5f4ef",
    "field_border": "#dfddd4",
    "heading": "#20251f",
    "muted": "#74786f",
    "workspace": "#e9e7df",
    "workspace_text": "#757970",
    "surface": "#f4f3ee",
    "surface_alt": "#f1f2ec",
    "metric": "#fcfbf8",
    "divider": "#e4e3dc",
    "metric_text": "#40463e",
    "card": "#ffffff",
    "input": "#ffffff",
    "input_text": "#292e27",
    "input_border": "#cfcdc4",
    "button_bg": "#ffffff",
    "button_border": "#c3c1b8",
    "button_text": "#292e27",
    "hover": "#f2f1eb",
    "pressed": "#e7e5de",
    "disabled_bg": "#eceae4",
    "disabled_text": "#9a9e96",
    "accent": "#52733f",
    "accent_text": "#436236",
    "accent_hover": "#466535",
    "accent_pressed": "#3e5a30",
    "accent_soft": "#eef2e9",
    "accent_border": "#cbd6c3",
    "selection": "#e6ecdf",
    "progress_bg": "#dddcd5",
    "success": "#52713a",
    "danger_text": "#b42318",
    "danger_bg": "#fff1f0",
    "danger_border": "#f0b8b3",
    "overlay": "#e7e6e0",
    "overlay_border": "#c9c7be",
    "overlay_text": "#20241f",
    "overlay_muted": "#62675f",
    "overlay_surface": "#f7f6f1",
}

DARK = {
    "window_bg": "#171a17",
    "text": "#e7ebe4",
    "panel": "#20241f",
    "border": "#3a4038",
    "field": "#262b25",
    "field_border": "#41483f",
    "heading": "#f2f5ef",
    "muted": "#a5ada1",
    "workspace": "#151815",
    "workspace_text": "#aab1a6",
    "surface": "#272c26",
    "surface_alt": "#242a23",
    "metric": "#1c201c",
    "divider": "#3a4038",
    "metric_text": "#e2e7df",
    "card": "#191d19",
    "input": "#191d19",
    "input_text": "#edf1ea",
    "input_border": "#495047",
    "button_bg": "#293029",
    "button_border": "#566053",
    "button_text": "#f1f4ef",
    "hover": "#30362f",
    "pressed": "#3a4238",
    "disabled_bg": "#242824",
    "disabled_text": "#737a71",
    "accent": "#719957",
    "accent_text": "#a8d28b",
    "accent_hover": "#80a963",
    "accent_pressed": "#64894d",
    "accent_soft": "#30452a",
    "accent_border": "#719957",
    "selection": "#3a4d31",
    "progress_bg": "#343a33",
    "success": "#8fbd72",
    "danger_text": "#ff9b91",
    "danger_bg": "#3a2220",
    "danger_border": "#7a403b",
    "overlay": "#292d28",
    "overlay_border": "#4b5248",
    "overlay_text": "#ffffff",
    "overlay_muted": "#cbd0c7",
    "overlay_surface": "#363b34",
}


def theme_color(theme, name):
    palette = DARK if theme == "dark" else LIGHT
    return palette[name]


def theme_palette(theme):
    colors = DARK if theme == "dark" else LIGHT
    palette = QPalette()
    role_colors = {
        QPalette.Window: colors["window_bg"],
        QPalette.WindowText: colors["text"],
        QPalette.Base: colors["input"],
        QPalette.AlternateBase: colors["field"],
        QPalette.Text: colors["input_text"],
        QPalette.Button: colors["button_bg"],
        QPalette.ButtonText: colors["button_text"],
        QPalette.Highlight: colors["accent"],
        QPalette.HighlightedText: "#ffffff",
        QPalette.ToolTipBase: colors["panel"],
        QPalette.ToolTipText: colors["text"],
    }
    for role, color in role_colors.items():
        palette.setColor(QPalette.Active, role, QColor(color))
        palette.setColor(QPalette.Inactive, role, QColor(color))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        palette.setColor(QPalette.Disabled, role, QColor(colors["disabled_text"]))
    palette.setColor(
        QPalette.Disabled, QPalette.Button, QColor(colors["disabled_bg"])
    )
    palette.setColor(
        QPalette.Disabled, QPalette.Base, QColor(colors["disabled_bg"])
    )
    return palette


def apply_theme_palette(widget, theme):
    """Override palettes embedded by Qt Designer and native widget styles."""
    palette = theme_palette(theme)
    widget.setPalette(palette)
    for child in widget.findChildren(QWidget):
        child.setPalette(palette)


def _render(template, theme):
    palette = DARK if theme == "dark" else LIGHT
    result = template
    # Tokens such as $input and $input_text overlap. Replace the longest first.
    for name in sorted(palette, key=len, reverse=True):
        value = palette[name]
        result = result.replace(f"${name}", value)
    asset_paths = {
        "checkmark": CHECKMARK_PATH,
        "chevron_down": THEME_ASSET_DIRECTORY / f"chevron-down-{theme}.svg",
        "chevron_up": THEME_ASSET_DIRECTORY / f"chevron-up-{theme}.svg",
    }
    for name, path in asset_paths.items():
        # Qt 5 stylesheets on Windows load absolute forward-slash paths, but do
        # not reliably load equivalent file:/// URIs for SVG subcontrols.
        result = result.replace(f"${name}", path.as_posix())
    return result


_SCROLLBAR_STYLESHEET = """
        QScrollBar:vertical {
            width: 12px; margin: 2px; background: $field;
            border: none; border-radius: 6px;
        }
        QScrollBar:horizontal {
            height: 12px; margin: 2px; background: $field;
            border: none; border-radius: 6px;
        }
        QScrollBar::handle:vertical {
            min-height: 34px; background: $button_border;
            border: 2px solid $field; border-radius: 5px;
        }
        QScrollBar::handle:horizontal {
            min-width: 34px; background: $button_border;
            border: 2px solid $field; border-radius: 5px;
        }
        QScrollBar::handle:hover { background: $muted; }
        QScrollBar::handle:pressed { background: $accent; }
        QScrollBar::add-page, QScrollBar::sub-page {
            background: transparent; border: none;
        }
        QScrollBar::add-line, QScrollBar::sub-line {
            width: 0; height: 0; background: transparent; border: none;
        }
        QScrollBar::up-arrow, QScrollBar::down-arrow,
        QScrollBar::left-arrow, QScrollBar::right-arrow {
            width: 0; height: 0; background: transparent;
        }
        QAbstractScrollArea::corner { background: $field; border: none; }
"""


def main_window_stylesheet(theme):
    return _render("""
        QMainWindow, QWidget#centralwidget {
            background: $window_bg; color: $text; font-family: "Segoe UI";
        }
        QFrame#boardPanel, QFrame#controlPanel {
            background: $panel; border: 1px solid $border; border-radius: 14px;
        }
        QFrame#controlHeader, QFrame#secondaryActions, QFrame#boardWorkspace,
        QFrame#playerStyleRow { border: none; background: transparent; }
        QFrame#selectorField {
            background: $field; border: 1px solid $field_border; border-radius: 8px;
        }
        QLabel#boardHeading, QLabel#panelHeading {
            color: $heading; font-size: 17px; font-weight: 700;
        }
        QLabel#panelSubtitle { color: $muted; font-size: 11px; font-weight: 500; }
        QLabel#label_image {
            background: $workspace; color: $workspace_text; border: 1px solid $field_border;
            border-radius: 10px; font-size: 14px; font-weight: 600;
        }
        QFrame#activityPanel {
            background: $surface; border: 1px solid $field_border; border-radius: 9px;
        }
        QFrame#opponentAnalysisPanel {
            background: $surface_alt; border: 1px solid $field_border; border-radius: 10px;
        }
        QFrame#eloMetric, QFrame#engineMetric, QFrame#statusMetric {
            background: $metric; border: none; border-radius: 6px;
        }
        QFrame#engineStatusDivider { background: $divider; border: none; }
        QLabel#metricCaption { color: $muted; font-size: 9px; font-weight: 600; }
        QLabel#metricValue {
            color: $metric_text; font-family: "Cascadia Mono"; font-size: 13px; font-weight: 700;
        }
        QLabel#metricNote { color: $muted; font-size: 9px; font-weight: 500; }
        QLabel#metricValue[level="slate"] { color: #8f9890; }
        QLabel#metricValue[level="blue"] { color: #70a2c8; }
        QLabel#metricValue[level="green"] { color: #82b66d; }
        QLabel#metricValue[level="amber"] { color: #d8a45e; }
        QLabel#metricValue[level="red"] { color: #de7770; }
        QFrame#opponentMoveCard, QFrame#botMoveCard {
            background: $card; border: 1px solid $field_border; border-radius: 7px;
        }
        QFrame#botMoveCard { border-left: 3px solid $accent; }
        QLabel#sectionTitle { color: $heading; font-size: 13px; font-weight: 700; }
        QLabel#fieldCaption, QLabel#moveCaption {
            color: $muted; font-size: 10px; font-weight: 600;
        }
        QLabel#moveValue {
            color: $heading; font-family: "Cascadia Mono"; font-size: 19px; font-weight: 700;
        }
        QLabel#boardStatusValue { color: $text; font-size: 12px; font-weight: 600; }
        QLabel#reasoningValue { color: #82ad69; font-size: 12px; font-weight: 600; }
        QLabel#label_board_found {
            color: $muted; background: $field; border-radius: 6px; padding: 5px 8px;
            font-size: 12px; font-weight: 600;
        }
        QLabel#playerState { color: $muted; font-size: 11px; }
        QLabel#fieldLabel { color: $text; font-size: 11px; font-weight: 600; }
        QLabel#labelElo {
            color: $accent_text; background: $accent_soft; border: 1px solid $accent_border;
            border-radius: 8px; padding: 5px 10px; font-size: 13px; font-weight: 700;
        }
        QCheckBox { color: $text; spacing: 9px; font-size: 13px; font-weight: 600; }
        QCheckBox:disabled { color: $disabled_text; }
        QCheckBox::indicator {
            width: 16px; height: 16px; border: 2px solid $input_border;
            border-radius: 4px; background: $input;
        }
        QCheckBox::indicator:hover { border-color: $accent; }
        QCheckBox::indicator:checked {
            background: $accent; border-color: $accent; image: url("$checkmark");
        }
        QCheckBox::indicator:unchecked:disabled {
            background: $disabled_bg; border-color: $border;
        }
        QCheckBox::indicator:checked:disabled {
            background: $disabled_text; border-color: $disabled_text; image: url("$checkmark");
        }
        QComboBox {
            min-height: 32px; padding: 0 10px; background: $input; color: $input_text;
            border: 1px solid $input_border; border-radius: 7px; font-size: 12px;
        }
        QComboBox:hover { border-color: $muted; }
        QComboBox:focus { border: 2px solid $accent; }
        QComboBox:disabled { color: $disabled_text; background: $disabled_bg; border-color: $border; }
        QComboBox QAbstractItemView {
            background: $input; color: $input_text; border: 1px solid $input_border;
            selection-background-color: $selection; selection-color: $input_text; padding: 4px;
        }
        QComboBox::drop-down {
            subcontrol-origin: padding; subcontrol-position: top right;
            width: 25px; background: $field; border-left: 1px solid $field_border;
            border-top-right-radius: 6px; border-bottom-right-radius: 6px;
        }
        QComboBox::down-arrow { image: url("$chevron_down"); width: 11px; height: 7px; }
        QPushButton {
            min-height: 38px; padding: 0 12px; background: $button_bg; color: $button_text;
            border: 1px solid $button_border; border-radius: 7px; font-size: 13px; font-weight: 600;
        }
        QPushButton:hover { background: $hover; border-color: $muted; }
        QPushButton:pressed { background: $pressed; padding-top: 1px; }
        QPushButton:focus { border: 2px solid $accent; }
        QPushButton:disabled { color: $disabled_text; background: $disabled_bg; border-color: $border; }
        QPushButton#b_start { background: $accent; color: #ffffff; border-color: $accent; font-size: 14px; font-weight: 700; }
        QPushButton#b_start:hover { background: $accent_hover; border-color: $accent_hover; }
        QPushButton#b_start:pressed { background: $accent_pressed; }
        QPushButton#b_Settings { background: $button_bg; }
        QPushButton#b_checkDetection {
            min-height: 30px; color: $muted; background: transparent; border-color: $border; font-size: 12px;
        }
        QProgressBar { background: $progress_bg; border: none; border-radius: 3px; }
        QProgressBar::chunk { background: $accent; border-radius: 3px; }
        QFrame#gameResultOverlay { background: $overlay; border: 1px solid $overlay_border; border-radius: 12px; }
        QLabel#resultKicker { color: $overlay_muted; font-size: 9px; font-weight: 700; }
        QLabel#resultTitle { color: $overlay_text; font-size: 23px; font-weight: 700; }
        QLabel#resultReason { color: $overlay_muted; font-size: 12px; font-weight: 500; }
        QLabel#resultAnalysis {
            color: $overlay_text; background: $overlay_surface; border: none; border-radius: 7px;
            padding: 10px; font-size: 11px; font-weight: 600;
        }
        QPushButton#resultCloseButton {
            background: #6f9f49; color: #ffffff; border: none; border-radius: 7px; font-weight: 700;
        }
        QPushButton#resultCloseButton:hover { background: #7cad55; }
    """ + _SCROLLBAR_STYLESHEET, theme)


def settings_window_stylesheet(theme):
    return _render("""
        QMainWindow#settingsWindow, QWidget#centralwidget {
            background: $window_bg; color: $text; font-family: "Segoe UI"; font-size: 13px;
        }
        QLabel { color: $text; }
        QLabel#pageTitle { font-size: 26px; font-weight: 700; color: $heading; }
        QLabel#pageSubtitle, QLabel#sectionHint { color: $muted; }
        QLabel#pageSubtitle { font-size: 14px; }
        QScrollArea#settingsScroll, QWidget#scrollContent { background: transparent; }
        QScrollArea#settingsScroll QWidget#qt_scrollarea_viewport,
        QStackedWidget, QStackedWidget > QWidget { background: transparent; }
        QGroupBox#settingsCard {
            background: $panel; border: 1px solid $border; border-radius: 10px;
            margin-top: 12px; font-size: 15px; font-weight: 600; color: $heading;
        }
        QGroupBox#settingsCard::title {
            subcontrol-origin: margin; left: 16px; padding: 0 7px; background: $panel;
        }
        QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {
            min-height: 36px; padding: 0 10px; background: $input; color: $input_text;
            border: 1px solid $input_border; border-radius: 6px; selection-background-color: $accent;
        }
        QComboBox QAbstractItemView {
            background: $input; color: $input_text; border: 1px solid $input_border;
            selection-background-color: $selection; selection-color: $input_text;
        }
        QComboBox::drop-down {
            subcontrol-origin: padding; subcontrol-position: top right;
            width: 27px; background: $field; border-left: 1px solid $field_border;
            border-top-right-radius: 5px; border-bottom-right-radius: 5px;
        }
        QComboBox::down-arrow { image: url("$chevron_down"); width: 11px; height: 7px; }
        QSpinBox::up-button, QDoubleSpinBox::up-button,
        QSpinBox::down-button, QDoubleSpinBox::down-button {
            width: 24px; background: $field; border-left: 1px solid $field_border;
        }
        QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
            image: url("$chevron_up"); width: 10px; height: 6px;
        }
        QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
            image: url("$chevron_down"); width: 10px; height: 6px;
        }
        QLineEdit:hover, QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover { border-color: $muted; }
        QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus { border: 2px solid $accent; }
        QCheckBox { color: $text; spacing: 9px; min-height: 22px; }
        QCheckBox:disabled { color: $disabled_text; }
        QCheckBox::indicator {
            width: 17px; height: 17px; border: 2px solid $input_border;
            border-radius: 4px; background: $input;
        }
        QCheckBox::indicator:hover { border-color: $accent; }
        QCheckBox::indicator:checked {
            background: $accent; border-color: $accent; image: url("$checkmark");
        }
        QCheckBox::indicator:unchecked:disabled {
            background: $disabled_bg; border-color: $border;
        }
        QCheckBox::indicator:checked:disabled {
            background: $disabled_text; border-color: $disabled_text; image: url("$checkmark");
        }
        QPushButton {
            min-height: 38px; padding: 0 16px; border-radius: 7px;
            border: 1px solid $button_border; background: $button_bg; color: $button_text; font-weight: 600;
        }
        QPushButton:disabled { color: $disabled_text; background: $disabled_bg; border-color: $border; }
        QPushButton:hover { background: $hover; border-color: $muted; }
        QPushButton:pressed { background: $pressed; padding-top: 1px; }
        QPushButton:focus { border: 2px solid $accent; }
        QPushButton#primaryButton { min-width: 124px; background: $accent; color: #ffffff; border-color: $accent; }
        QPushButton#primaryButton:hover { background: $accent_hover; }
        QPushButton#browseButton { min-width: 76px; padding: 0 12px; }
    """ + _SCROLLBAR_STYLESHEET, theme)
