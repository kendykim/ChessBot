# Kitty Chess Engine

Kitty Chess là một engine cờ vua Python độc lập. Nó **không gọi Stockfish, Maia,
hay engine có sẵn**. Thư viện `python-chess` chỉ chịu trách nhiệm về luật cờ và
sinh nước hợp lệ; tìm kiếm, đánh giá và học online nằm hoàn toàn trong thư mục
này.

## Engine làm được gì?

- Chơi cờ bằng iterative deepening + negamax + alpha-beta.
- Sắp xếp nước bắt quân, chiếu và phong cấp để tìm kiếm hiệu quả hơn.
- Chạy trực tiếp trong terminal hoặc qua giao thức UCI.
- Tự đấu để tạo kinh nghiệm mới.
- Sau mỗi ván có kết quả, cập nhật bộ đánh giá tuyến tính và lưu vào
  `data/kitty_model.json`.
- Ghi model theo cách nguyên tử, có schema/version và giới hạn trọng số để một
  ván bất thường không phá hỏng kiến thức cờ cơ bản.

“Tự phát triển” ở đây nghĩa là model đánh giá được cập nhật từ các vị trí thực
tế và kết quả ván đấu. Engine không tự sửa source code. Cách này kiểm soát được,
có thể test, sao lưu và so sánh qua từng `model_version`. Việc model học sau mỗi
ván **không đồng nghĩa mọi ván đơn lẻ chắc chắn làm Elo tăng**; muốn đánh giá
chất lượng cần chạy một tập trận benchmark giữa các version.

## Cài đặt

Yêu cầu Python 3.10 trở lên.

```powershell
cd D:\Chess.com-bot-master\kitty-chess_engine
python -m pip install -r requirements.txt
```

Không bắt buộc cài package: mọi lệnh dưới đây có thể chạy thẳng bằng `run.py`.
Nếu muốn có command `kitty-chess`, dùng:

```powershell
python -m pip install -e .
```

## Chơi với engine

Bạn cầm Trắng (mặc định):

```powershell
python run.py play --color white --depth 3
```

Bạn cầm Đen, mỗi nước engine tối đa 1 giây:

```powershell
python run.py play --color black --depth 8 --time-ms 1000
```

Nhập nước theo SAN (`e4`, `Nf3`, `O-O`) hoặc UCI (`e2e4`). Có thể gõ `resign`
hoặc `draw`; khi ván có kết quả, model được cập nhật ngay.

## Tự đấu và học

Chạy 10 ván tự đấu:

```powershell
python run.py selfplay --games 10 --depth 2 --max-plies 240 --seed 42
```

Một số nước khai cuộc đầu được chọn từ nhóm ứng viên hợp lý bằng seed để tạo dữ
liệu đa dạng. Sau từng ván hoàn tất, terminal in phiên bản model mới. Dùng depth lớn hơn
sẽ chơi tốt hơn nhưng chậm hơn. Nếu ván chạm `--max-plies` mà luật cờ chưa kết
thúc ván, Kitty đánh dấu `*` và **không học** để tránh gán nhãn hòa giả.

Xem trạng thái đã học:

```powershell
python run.py stats
```

Dùng model ở vị trí khác:

```powershell
python run.py --model D:\models\kitty-a.json selfplay --games 5
```

## Kết nối GUI qua UCI

Lệnh engine cho GUI:

```powershell
python D:\Chess.com-bot-master\kitty-chess_engine\run.py uci
```

Các lệnh UCI chuẩn được hỗ trợ: `uci`, `isready`, `ucinewgame`, `position`,
`go depth N`, `go movetime N`, đồng hồ `wtime/btime/winc/binc`, `setoption` và
`quit`.

Kitty tự học nếu tự tìm thấy nước kết thúc ván, hoặc GUI gửi một `position` đã
chiếu hết/hòa theo luật. Chuẩn UCI không có lệnh bắt buộc báo kết quả do xin thua
hay đồng ý hòa, nên cho các trường hợp không thể suy ra từ bàn cờ, Kitty thêm lệnh:

```text
gameover 1-0
gameover 0-1
gameover 1/2-1/2
```

Nếu GUI kết thúc do xin thua/đồng ý hòa mà không gửi lệnh này, engine vẫn chơi
bình thường nhưng không thể học vì không có nhãn kết quả. Gửi lại `gameover` sau
khi Kitty đã tự học không làm tăng version lần hai. Có thể tắt học bằng
`setoption name Learning value false`.

## Model học như thế nào?

Mỗi vị trí được biến thành các đặc trưng nhìn từ phía Trắng:

- chênh lệch tốt, mã, tượng, xe, hậu;
- cặp tượng;
- tốt thông và tốt cô lập;
- độ cơ động;
- lượt đi.

Khi ván kết thúc, outcome learning so sánh đánh giá ở các vị trí với kết quả
cuối, ưu tiên các vị trí gần cuối ván hơn, rồi cập nhật trọng số bằng bước học
nhỏ. Các trọng số quân cơ bản bị chặn trong miền hợp lý. JSON lưu số ván, số
thắng theo màu, số hòa, version và toàn bộ trọng số.

Nên sao lưu `data/kitty_model.json` định kỳ. Muốn học lại từ đầu, hãy đổi sang
một đường dẫn model mới hoặc di chuyển file cũ ra nơi khác.

Chỉ nên cho một tiến trình ghi vào cùng một file model tại một thời điểm. Mỗi
lần ghi dùng file tạm riêng và thay thế nguyên tử, nhưng hai tiến trình huấn luyện
đồng thời vẫn có thể khiến bản ghi sau ghi đè bản ghi trước. Khi cài thành wheel,
model mặc định chuyển sang thư mục dữ liệu người dùng thay vì thư mục Python chỉ
đọc; khi chạy source bằng `run.py`, nó vẫn nằm trong `data/` như trên.

## Kiểm thử

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests -v
```

Test công khai kiểm tra ba năng lực chính: tìm chiếu hết, model học và tải lại,
UCI tìm nước/học kết quả, và tự đấu kết thúc an toàn.

## Cấu trúc

```text
kitty-chess_engine/
├── data/                    model phát sinh khi chạy
├── src/kitty_chess/
│   ├── engine.py            facade công khai
│   ├── evaluation.py        đặc trưng và đánh giá
│   ├── learning.py          online learning + persistence
│   ├── search.py            cây tìm kiếm alpha-beta
│   ├── selfplay.py          sinh ván tự đấu
│   ├── uci.py               giao thức UCI
│   └── cli.py               terminal/commands
├── tests/
├── pyproject.toml
└── run.py
```
