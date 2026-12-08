# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Phạm Văn Chiêu - 2A202604033 (1 người) · Máy: Windows 11, Intel Core i7-12650H, NVIDIA GeForce RTX 3060 Laptop GPU (6 GiB VRAM), RAM 16 GB · Engine: llama.cpp b12977 (`1579b0254`)
Model: Qwen3-8B (đối chiếu KV), Qwen3-8B-Q4_K_M (thứ tự prompt), Qwen3-0.6B (quant và sweep cuối) · Ngày đo: 08–09/12/2026

## Khuyến nghị

Khuyến nghị llama.cpp b12977, Qwen3-0.6B-Q8_0 và 1 slot, với phần system và tool cố định ở đầu prompt. Bản Q8_0 qua gate. Tại knee 7,106 req/s, TTFT p95 là 0,900 s, ITL p95 là 5,6 ms và goodput đạt 5,070 req/s.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 7,106 | `results/sweep.json` |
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
| Qwen3-8B-Q4_K_M | f16 | 576 | 576 | 0% |
| Qwen3-8B-Q4_K_M | q8_0 | 306 | 306 | 0% |

Hai phép đối chiếu khớp vì server cấp đúng 4.096 ô ngữ cảnh và phép tính dùng đúng số byte cho từng kiểu KV. Với Qwen3-8B, đổi kiểu KV từ `f16` sang `q8_0` giảm 270 MiB (46,9%) mà không đổi bản lượng tử hóa trọng số Q4_K_M. [Kết quả KV](../results/kv.json)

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

Task 3 dùng Qwen3-0.6B vì chưa có base logits 8B của giảng viên. Base được tạo từ BF16 0.6B với 8 chunk × 512 token. BF16 cũng là mốc điểm tiếng Việt. `llama-bench` lặp 5 lần cho mỗi bản, tốc độ dưới đây là trung bình ± độ lệch chuẩn.

| Model Qwen3-0.6B | GiB | tg128 (token/s) | pp512 (token/s) | Mean KLD | Same-top | Tỉ lệ PPL | Tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Q4_K_M | 0,37 | 322,0 ± 3,1 | 16.138 ± 156,5 | 0,0579 | 85,93% | 1,0386 | 16/30 | Trượt |
| Q8_0 | 0,60 | 271,6 ± 0,6 | 17.423 ± 331,5 | 0,0014 | 97,79% | 0,9980 | 22/30 | Qua |
| BF16 | 1,12 | 165,3 ± 1,1 | 11.711 ± 392,2 | 0,0000 | 100,00% | 1,0000 | 22/30 | Qua |

Q4_K_M decode nhanh hơn Q8_0 khoảng 18,6%, nhưng trượt cửa phân phối và giảm 20 điểm phần trăm tiếng Việt so với BF16. Q8_0 giữ nguyên điểm tiếng Việt và qua cả hai cửa đã đo. Cả hai bản quant prefill nhanh hơn BF16 trong lần đo này, với Q8_0 dẫn đầu. Kết quả gate chỉ áp dụng cho 0.6B. [Số đo quant](../results/quant.json)

![Quant ladder](../results/quant.svg)

## 4 · Knee

Sweep cuối dùng Qwen3-0.6B-Q8_0, tải Poisson open-loop với cùng seed, warm-up mọi slot, 20 request mỗi mức và 32 token đầu ra. SLO đã chốt là TTFT p95 ≤ 2 giây và ITL ≤ 100 ms.

| Slot | Tải đưa vào (req/s) | TTFT p95 (s) | ITL p95 (ms) | Goodput (req/s) | Hàng chờ ổn định |
|---:|---:|---:|---:|---:|:---:|
| 1 | 2,842 | 0,283 | 5,6 | 2,768 | Có |
| 1 | 4,264 | 0,382 | 5,5 | 4,077 | Có |
| 1 | 5,685 | 0,548 | 5,6 | 4,800 | Có |
| 1 | 7,106 | 0,900 | 5,6 | 5,070 | Có |
| 1 | 8,527 | 1,176 | 5,6 | 5,276 | Không |
| 1 | 11,370 | 1,670 | 5,6 | 5,379 | Không |
| 2 | 2,842 | 0,429 | 7,7 | 2,752 | Có |
| 2 | 4,264 | 0,683 | 15,9 | 3,600 | Có |
| 2 | 5,685 | 1,327 | 14,2 | 3,874 | Không |
| 2 | 7,106 | 2,540 | 7,8 | 2,502 | Không |
| 4 | 2,842 | 0,232 | 15,9 | 2,756 | Có |
| 4 | 4,264 | 1,651 | 15,5 | 3,071 | Có |
| 4 | 5,685 | 1,896 | 11,4 | 3,203 | Không |
| 4 | 7,106 | 2,540 | 30,5 | 2,425 | Không |

Knee của 1, 2 và 4 slot lần lượt là 7,106, 4,264 và 4,264 req/s. Tại cùng tải 4,264 req/s, ITL p95 lần lượt là 5,5, 15,9 và 15,5 ms. Thêm slot làm ITL tăng so với 1 slot và hàng chờ mất ổn định ở mức tải thấp hơn. Với 1 slot, hai mức cao hơn 7,106 req/s vẫn có TTFT p95 dưới 2 giây nhưng hàng chờ tăng, nên dùng goodput 5,070 req/s tại knee để khuyến nghị. [Số đo sweep](../results/sweep.json)

![Knee](../results/sweep.svg)

## Giới hạn

Thí nghiệm thứ tự prompt dùng Qwen3-8B, một slot và 20 lượt cho mỗi biến thể trên cùng một máy; không nên ngoại suy mức giảm TTFT sang model khác hay tải đồng thời. Phép đối chiếu KV chỉ tính dung lượng KV cache, không tính trọng số model hoặc các bộ đệm khác.

Gate và knee của cấu hình khuyến nghị áp dụng cho Qwen3-0.6B. Chưa xác nhận gate cho 8B vì thiếu base logits 8B. Mỗi mức sweep có 20 request và dùng tiền tố chung đã warm-up.
