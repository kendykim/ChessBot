> [!WARNING]
> **Fair Play and account closure**
>
> Do not use this bot in any way that violates the [Chess.com Fair Play Policy](https://www.chess.com/legal/fair-play). Using engine suggestions or automated moves against other players can lead to **permanent account closure**, even if you enter the suggested moves yourself.
>
> You are solely responsible for how you use this software and for the consequences of your actions. The author accepts no responsibility for account restrictions, bans, or losses resulting from your misuse of the bot.

<h1 align="center">
  <img src="./ico/logo.png" alt="Chess.com Bot logo" width="120" height="120">
  <br>
  Chess.com Bot
</h1>

A Windows desktop application for experimenting with chess engines and computer vision. It reads a visible chessboard from the screen, reconstructs the position, and displays a move from the selected engine. Use it only in environments that explicitly permit engine assistance and automation.

## Features

- **Board recognition** combines OpenCV board detection with piece recognition across all 64 squares. The app tracks move highlights and checks the resulting position.
- **Move suggestions** highlight the engine's choice on screen. Optional mouse control lets the app execute moves in permitted test environments.
- **Engine selection** lets you compare Stockfish, Lc0, Maia Chess, and the included Kitty Chess engine from one interface.
- **Local learning** lets Kitty update a persistent model from completed games. You can adjust search depth and turn learning off.
- **Puzzle recognition** identifies the side to move, follows automatic replies, and checks for a result before marking a puzzle complete.
- **Desktop preferences** include English and Vietnamese interface options and System, Light, and Dark themes.

## Quick start

Use Windows with Python 3.11 or newer. Python 3.11 is the tested version. Open PowerShell in the project root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m bot
```

If you use a newer Python version, replace `-3.11` with your installed version. For subsequent launches, run only the last command.

### First run with Kitty Chess

1. Select **Kitty Chess** in the main window. Its source is included, so you can start without downloading an external engine.
2. Open **Settings** and turn off **Automatic mouse control** to preview suggestions without clicking.
3. Open a permitted practice position and keep the entire board visible. Select **Detect board** and verify the detected area.
4. Select **Start** to see the suggested move. Select **Stop** before moving or resizing the board, then detect it again.

If the board automatically promotes pawns to queens, disable **Always Promote to Queen** to allow the engine to choose a rook, bishop, or knight.

## Engine setup

Only Kitty ships with this repository. Install the executable and model files for any other engine you want to use.

| Engine | What you need | Configuration |
| --- | --- | --- |
| [Kitty Chess](./kitty-chess_engine/README.md) | Included Python source | Choose a model path, search depth, and whether to learn from completed games. |
| [Stockfish](https://stockfishchess.org/download/) | A Windows executable compatible with your CPU | Place it in `stockfish_path/` and set `path` under `[stockfish]` in `config.cfg` to the full executable path. |
| [Lc0](https://lczero.org/) | `lc0.exe` and a compatible `.pb.gz` or `.onnx` network | Select both files and an approximate Elo in **Settings**. |
| [Maia Chess](https://maiachess.com/) | `lc0.exe` and Maia weights for the desired rating | Select the executable and choose a detected Elo model in **Settings**. |

### Kitty learning

Kitty saves its model to `kitty-chess_engine/data/kitty_model.json` by default. When learning is enabled, Kitty records a completed game once, after it detects a win, loss, or draw. It skips unfinished games and puzzle attempts. Run only one process per model file to avoid conflicting writes.

### Lc0 and Maia

The two modes can share an executable but keep separate settings. Standalone Lc0 translates the selected Elo into a search budget. Treat the rating as an estimate.

For Maia, the default executable location is `maia-chess_path/lc0.exe`. Save weights in `maia-chess_path/maia_weights/` using names such as `maia-1900.pb.gz`. Maia uses a single search node. If you enable rescue options for difficult positions or endgames, configure the selected rescue engine separately.

## Puzzle modes

Use these features only for authorized testing. Do not use them to compete against other players or influence rankings.

- **Solve puzzle** uses the visible turn prompt when there is no previous move highlight. Keep the prompt and board visible during detection.
- **Always solve as a puzzle, even with highlights** uses the highlighted move to infer whose turn it is.
- **Puzzle Battle** uses Stockfish independently of the main engine selection. It checks the board before each click and waits for a stable position before switching puzzles. This mode requires a separate Stockfish installation.

A slow reply does not count as a solved puzzle. The solver waits for a terminal position or explicit result feedback.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Board detection fails or highlights appear offset | Uncover all four corners, keep the window still, and run **Detect board** again. |
| No Maia ratings appear | Check the weights directory and filename pattern. Confirm that the LC0 executable is also available. |
| The app suggests moves without clicking | This is expected when **Automatic mouse control** is off. |
| Kitty does not update its model | Check that learning is enabled, the model path is writable, and the game ended with a recognized result. |

Local preferences are stored in `config.cfg`. To change the window appearance, open **Settings > Game > Theme**. **System** follows the Windows app theme.

[Watch the project demo](https://youtu.be/zQnOsjwwWNM)
