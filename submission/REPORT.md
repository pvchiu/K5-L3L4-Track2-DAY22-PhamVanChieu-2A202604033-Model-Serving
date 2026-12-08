# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: [Phạm Văn Chiêu - 2A202604033, 1 người] · Máy: Windows 11, Intel Core i7-12650H, NVIDIA GeForce RTX 3060 Laptop GPU (6 GiB VRAM), RAM 16 GB · Engine: llama.cpp b12977 (`1579b0254`)
Model: Qwen3-0.6B-Q4_K_M và Qwen3-8B-Q4_K_M (đối chiếu KV); Qwen3-8B-Q4_K_M (đo thứ tự prompt) · Ngày đo: 08/12/2026

## Khuyến nghị

Với prompt có phần system và định nghĩa tool lặp lại, dùng bố cục A: đặt phần cố định trước mốc thời gian và câu hỏi. Sweep Qwen3-8B-Q4_K_M chưa tìm được mức tải đạt SLO trong dải đã đo. Bản quant và số slot phục vụ vẫn chờ kết quả gate và phép đo ở tải thấp hơn.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | Chưa tìm thấy trong dải đã đo | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | Mặc định của đề |

## 1 · KV calculator

Với K và V cùng kiểu dữ liệu, công thức là `byte/token = 2 × số layer × số KV head × head_dim × byte/phần tử`. Hệ số 2 tính cả K lẫn V. Với `f16`, mỗi phần tử chiếm 2 byte; với `q8_0`, mỗi khối 32 phần tử chiếm 34 byte, kể cả hệ số scale. Dung lượng KV được tính bằng cách nhân số byte/token với số ô ngữ cảnh.

| Cấu hình | Byte/token (f16) | KV tại 4.096 token (MiB) |
|---|---:|---:|
| Qwen3-0.6B | 114.688 | 448 |
| Qwen3-1.7B | 114.688 | 448 |
| Qwen3-4B | 147.456 | 576 |
| Qwen3-8B | 147.456 | 576 |
| Qwen3-14B | 163.840 | 640 |

Đối chiếu với `llama-server` ở cùng `-c 4096 -np 1`:

| Model | Kiểu KV | Tính (MiB) | Server báo (MiB) | Sai lệch |
|---|---|---:|---:|---:|
| Qwen3-0.6B-Q4_K_M | f16 | 448 | 448 | 0% |
| Qwen3-8B-Q4_K_M | f16 | 576 | 576 | 0% |
| Qwen3-8B-Q4_K_M | q8_0 | 306 | 306 | 0% |

Cả ba trường hợp khớp vì server cấp đúng 4.096 ô ngữ cảnh và phép tính dùng đúng số byte cho từng kiểu KV. Với Qwen3-8B, đổi kiểu KV từ `f16` sang `q8_0` giảm 270 MiB (46,9%) mà không đổi bản lượng tử hóa trọng số Q4_K_M. Nguồn: [kết quả KV](../results/kv.json) và [log đối chiếu Qwen3-0.6B](../results/logs/kv-Qwen3-0.6B-Q4_K_M-f16.log).

## 2 · Thứ tự prompt

**Dự đoán:** Tôi dự đoán với `--cache-reuse 0`, A có TTFT trung vị thấp hơn B vì A đặt phần system và định nghĩa tool cố định ở đầu prompt, nên có thể tái sử dụng KV cache cho phần này giữa các lượt. Ở B, mốc thời gian thay đổi ngay gần đầu prompt làm phần tiền tố khớp ngắn đi.

Tôi dự đoán bật `--cache-reuse 256` chỉ cải thiện ít TTFT trung vị của B so với `--cache-reuse 0`: tùy chọn này có thể tái sử dụng các đoạn token trùng đủ dài, nhưng không khôi phục được tiền tố cố định như ở A.

**Kết quả:** Qwen3-8B-Q4_K_M, `-c 8192 -np 1`, 20 lượt đo cho mỗi biến thể, không tính lượt khởi động.

| Biến thể | TTFT trung vị (ms) | `prompt_n` trung vị (token) | `cache_n` trung vị (token) |
|---|---:|---:|---:|
| A · reuse 0 | 192 | 42,5 | 2.990 |
| B · reuse 0 | 2.818 | 3.018,5 | 14 |
| B · reuse 256 | 2.818 | 3.018,5 | 14 |

**Đối chiếu với dự đoán:** Đúng như dự đoán, TTFT trung vị của A thấp hơn B khoảng **14,7 lần**. A lấy 2.990 token từ cache và chỉ tính lại khoảng 42 token; ở B, mốc thời gian thay đổi gần đầu prompt nên cả hai biến thể chỉ lấy 14 token từ cache và phải tính lại khoảng 3.018 token. Dự đoán B cải thiện nhẹ khi bật `--cache-reuse 256` không được xác nhận: TTFT của cả hai biến thể B đều là 2.818 ms khi làm tròn đến mili giây, và số token tái sử dụng không đổi. Nguồn: [kết quả đo thứ tự prompt](../results/prompt_order.json).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng đã ghi trước khi đo trong [gate.json](./gate.json): mean KLD ≤ 0,05; same-top ≥ 90%; điểm tiếng Việt giảm không quá 5 **điểm phần trăm**. Các ngưỡng này giới hạn sai lệch phân phối so với BF16, đồng thời kiểm tra mức giữ nguyên dự đoán hàng đầu và chất lượng trên bộ câu hỏi tiếng Việt.

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO đã chốt trước khi đo là TTFT p95 ≤ 2 giây và ITL ≤ 100 ms. Phép đo dùng Qwen3-8B-Q4_K_M với `-np 1 2 4`, tải Poisson open-loop, 20 request mỗi mức tải và 32 token đầu ra mỗi request. Q4_K_M đang chờ đối chiếu quality gate ở Task 3.

| Slot | Tải đưa vào (req/s) | TTFT p95 (s) | ITL p50 (ms) | ITL p95 (ms) | Goodput (req/s) | Lỗi |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,225 | 3,72 | 65 | 80 | 0,132 | 0 |
| 1 | 0,338 | 5,50 | 66 | 74 | 0,145 | 0 |
| 2 | 0,225 | 4,05 | 121 | 163 | 0,055 | 0 |
| 2 | 0,338 | 4,33 | 95 | 112 | 0,161 | 0 |
| 2 | 0,450 | 10,28 | 110 | 166 | 0,000 | 0 |
| 4 | 0,225 | 3,11 | 169 | 327 | 0,032 | 0 |
| 4 | 0,338 | 22,25 | 255 | 314 | 0,000 | 2 |

Ngay ở 0,225 req/s, TTFT p95 của cả ba cấu hình vượt 2 giây. ITL p95 tại cùng mức tải tăng từ 80 lên 163 rồi 327 ms khi tăng từ 1 lên 2 rồi 4 slot. Cả ba `knee_rate` đều là `null`. Starter dừng sớm khi TTFT p95 vượt 5 giây, nên ba cấu hình lần lượt chỉ có 2, 3 và 2 mức tải. Cần đo thêm ở tải thấp hơn để tìm knee và có ít nhất bốn mức tải mỗi cấu hình. [Số đo sweep](../results/sweep.json)

![Knee](../results/sweep.svg)

## Giới hạn

Thí nghiệm thứ tự prompt dùng Qwen3-8B, một slot và 20 lượt cho mỗi biến thể trên cùng một máy; không nên ngoại suy mức giảm TTFT sang model khác hay tải đồng thời. Phép đối chiếu KV chỉ tính dung lượng KV cache, không tính trọng số model hoặc các bộ đệm khác.
