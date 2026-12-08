# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

**Sinh viên** Hoàng Quốc Anh - 2A202603707

**Máy** Windows 11 x64, AMD Ryzen 9 7945HX, 39,7 GiB RAM hệ thống, NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB VRAM, driver 596.21)

**Engine** llama.cpp b12977 (1579b0254), Vulkan · Python 3.13.4

**Model** Qwen3-0.6B (tier `smoke`) · **Ngày đo** 08/12/2026

Chọn tier `smoke` do quá trình tải Qwen3-8B bị ngắt và tier này cho phép tự tạo base logits BF16 trên máy.

Lệnh tái lập bốn task từ PowerShell ở thư mục gốc repo, chạy lần lượt.

```powershell
$env:PYTHONUTF8 = '1'
$env:LLAMA_BIN_DIR = (Resolve-Path 'models/.llama.cpp/b12977').Path
python steps/1_kv.py --model models/Qwen3-0.6B-Q4_K_M.gguf --config data/configs/Qwen3-0.6B.json --ctx 4096 --cache-types f16 q8_0 --port 8795
python steps/2_prompt_order.py --model models/Qwen3-0.6B-Q4_K_M.gguf --turns 20 --variants A:0 B:0 B:256 --n-predict 8 --port 8795
python steps/3_quant.py --models models/Qwen3-0.6B-Q4_K_M.gguf models/Qwen3-0.6B-Q8_0.gguf models/Qwen3-0.6B-BF16.gguf --kld-base models/Qwen3-0.6B-base.kld --ctx 512 --chunks 8 --repeats 5 --reference models/Qwen3-0.6B-BF16.gguf --port 8795
python steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --np 1 2 4 --rates 2.5 3.25 4 4.5 5 5.5 6.3 7.6 --n 40 --n-predict 32 --prefix shared --seed 22 --slo-ttft 2 --slo-itl 0.1 --port 8795
```

## Khuyến nghị

Dùng llama.cpp b12977 (Vulkan) với `Qwen3-0.6B-Q8_0.gguf`, `-np 1` và bố cục A đặt khối cố định đầu prompt. Q8_0 qua cả hai cửa gate với 23/30 task LogiX đúng. Trong ba cấu hình slot, một slot có goodput cao nhất tại knee 6,30 req/s, đạt **5,21 req/s**, TTFT p95 **0,98 s** và ITL p95 **5,59 ms**.

Với workload đã đo, có thể bắt đầu ở 5,50 req/s để có dư địa trước knee. Ở mức này, một slot đạt goodput 5,11 req/s, TTFT p95 0,52 s và ITL p95 5,59 ms.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-0.6B-Q8_0.gguf` · qua gate | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 6,30 | `results/sweep.json` |
| Goodput tại knee (req/s) | 5,21 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | Mặc định của đề |

## 1 · KV calculator

Với attention chuẩn, mỗi token giữ một vector K và một vector V cho mỗi KV head trong mỗi layer. Công thức là `byte/token = 2 × layer × KV head × head_dim × byte/phần tử`. Với `f16`, mỗi phần tử chiếm 2 byte. Bộ nhớ KV theo MiB bằng `byte/token × số cell / 2^20`.

| Config Qwen3 | Layer | KV head | Head dim | Byte/token f16 | MiB tại 4.096 cell |
|---|---:|---:|---:|---:|---:|
| 0.6B | 28 | 8 | 128 | 114.688 | 448 |
| 1.7B | 28 | 8 | 128 | 114.688 | 448 |
| 4B | 36 | 8 | 128 | 147.456 | 576 |
| 8B | 36 | 8 | 128 | 147.456 | 576 |
| 14B | 40 | 8 | 128 | 163.840 | 640 |

Đối chiếu với `Qwen3-0.6B-Q4_K_M.gguf`, `-c 4096`, `-np 1`. Server báo đúng 4.096 cell ở cả hai lần. Số dưới đây lấy từ lượt cấp phát thực trong log verbose.

| Kiểu K và V | Byte/token | Tính (MiB) | Server (MiB) | Lệch |
|---|---:|---:|---:|---:|
| `f16` | 114.688 | 448,00 | 448,00 | 0,00% |
| `q8_0` | 60.928 | 238,00 | 238,00 | 0,00% |

`q8_0` dùng 34 byte cho mỗi block 32 phần tử, gồm 32 giá trị int8 và một scale f16. KV giảm 210 MiB, tức 46,88%, ở cùng context. Cả hai lần đều đạt sai lệch tối đa 2% của đề. Bản weights Q4_K_M được giữ cố định trong hai lần đối chiếu.

## 2 · Thứ tự prompt

Trước khi đo, tôi dự đoán A có TTFT trung vị thấp nhất vì system và các tool schema tạo tiền tố chung giữa các lượt, nên `cache_n` cao và `prompt_n` thấp. B thay giờ ở đầu nên tiền tố khớp ngắn. Tôi dự đoán B với reuse 256 vẫn gần B với reuse 0 vì token giờ mới chặn khớp phần sau.

Đo `Qwen3-0.6B-Q4_K_M.gguf` ở `-c 8192`, `-np 1`, tối đa 8 token đầu ra. Mỗi biến thể chạy cùng 20 lượt sau một lượt warm-up riêng. A đặt system và tool schema ở đầu. Hai biến thể B đặt giờ lên đầu và giữ nguyên bố cục khi đổi mức reuse.

| Biến thể | Lượt đo | TTFT trung vị (ms) | `cache_n` trung vị | `prompt_n` trung vị |
|---|---:|---:|---:|---:|
| A · reuse 0 | 20 | 13,97 | 2.990 | 42,5 |
| B · reuse 0 | 20 | 294,55 | 14 | 3.018,5 |
| B · reuse 256 | 20 | 259,23 | 14 | 3.018,5 |

A có TTFT trung vị khoảng 14 ms, thấp nhất như dự đoán. TTFT trung vị của B với reuse 0 cao gấp 21,08 lần A. A tái dùng khoảng 2.990 token và chỉ phải prefill 42,5 token ở trung vị. Hai biến thể B đều chỉ tái dùng 14 token ở trung vị và phải prefill 3.018,5 token. Với b12977, cơ chế reuse có thể bỏ đoạn thừa trong cache khi lịch sử bị cắt. Trong B, token giờ mới xuất hiện sớm chặn khớp phần theo sau.

B với reuse 256 có TTFT trung vị thấp hơn B với reuse 0 khoảng 12,0%, đồng thời hai bộ đếm token trùng nhau. Kết quả này chưa cho thấy reuse 256 phục hồi phần tiền tố cố định. Lượt đo đầu của A mất 662,38 ms dù lấy 2.992 token từ cache. Lượt này vẫn được giữ trong dữ liệu và biểu đồ. Chưa xác định được nguyên nhân từ log hiện có.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Trước khi đo, tôi ghi các ngưỡng vào `submission/gate.json` gồm mean KLD ≤ 0,05, trùng top-1 ≥ 90% và tụt điểm tiếng Việt ≤ 5 điểm phần trăm. Hai ngưỡng đầu giới hạn sai lệch phân phối và dự đoán top-1. Ngưỡng cuối cho phép tụt tối đa một câu trên bộ 30 task LogiX.

Tôi tạo `models/Qwen3-0.6B-base.kld` cục bộ bằng `llama-perplexity` b12977 từ `Qwen3-0.6B-BF16.gguf` (Unsloth) và `data/logix/kld_text.txt` với 8 chunk × 512 token.

`llama-bench` đo `pp512` (prefill) và `tg128` (decode) trên RTX 4060, 5 lần lặp mỗi phép. Cửa 3 chấm đủ 30 task LogiX theo đáp án cố định, dùng BF16 làm tham chiếu và không ghi nhận lỗi request. Số dương ở cột tụt điểm nghĩa là thấp hơn BF16. Cửa 2 là phần tùy chọn của lab.

| Bản | GiB | `pp512` token/s (mean ± SD) | `tg128` token/s (mean ± SD) | Mean KLD | Same-top | PPL / PPL BF16 | LogiX | Tụt (điểm %) | Cửa 1 / Cửa 3 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Qwen3-0.6B-Q4_K_M.gguf` | 0,369 | 16.379,4 ± 131,5 | 350,8 ± 2,5 | 0,057264 | 85,735% | 1,040403 | 16/30 | +16,67 | Trượt / Trượt | Trượt |
| `Qwen3-0.6B-Q8_0.gguf` | 0,596 | 13.380,4 ± 5.167,4 | 273,8 ± 9,9 | 0,000782 | 97,304% | 0,999254 | 23/30 | −6,67 | Qua / Qua | Qua |
| `Qwen3-0.6B-BF16.gguf` | 1,116 | 9.757,7 ± 3.748,1 | 165,8 ± 4,6 | 0,000000 | 99,951% | 1,000002 | 21/30 | 0,00 | Qua / Qua | Qua |

So với BF16, Q8_0 decode nhanh hơn 65,1% và giảm 46,6% dung lượng weights trên đĩa. Prefill trung bình cũng cao hơn BF16 trong lần đo này. Độ lệch chuẩn prefill của Q8_0 và BF16 đều khoảng 38% trung bình, nên mức tăng prefill kém chắc chắn hơn mức tăng decode.

Q4_K_M decode nhanh hơn Q8_0 28,1% nhưng trượt cả hai cửa. KLD 0,057264 vượt 0,05, same-top 85,735% dưới 90% và bản này mất 5 câu so với BF16, tương đương 16,67 điểm phần trăm. Q8_0 đạt 23/30, cao hơn BF16 hai câu trên tập này. Chênh lệch hai câu chưa đủ để kết luận Q8_0 có chất lượng tổng quát cao hơn BF16.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Dùng `Qwen3-0.6B-Q8_0.gguf` cho cả ba cấu hình `-np 1/2/4`. Sau lượt thăm dò 20 request mỗi mức với rate tự chọn, tôi đo xác nhận 40 request mỗi mức trên cùng lưới rate. Tải đến theo Poisson open-loop, dùng seed 22 để giữ cùng dạng chuỗi đến khi đổi rate. Mỗi request dùng prefix chung, sinh 32 token với `ignore_eos`. Mỗi cấu hình có hai đợt warm-up đủ slot và tổng context bằng `4.096 × -np`. Giữ SLO đã ghi trước khi đo là TTFT p95 ≤ 2 s và ITL ≤ 100 ms.

| Rate đến (req/s) | TTFT p95 với `-np 1` (s) | TTFT p95 với `-np 2` (s) | TTFT p95 với `-np 4` (s) |
|---:|---:|---:|---:|
| 2,50 | 0,20 | 0,22 | 0,15 |
| 3,25 | 0,29 | 0,50 | 0,28 |
| 4,00 | 0,32 | 0,52 | 0,37 |
| 4,50 | 0,35 | 0,64 | 0,42 |
| 5,00 | 0,38 | 0,80 | 0,70 |
| 5,50 | 0,52 | 0,95 | 0,60 |
| **6,30** | **0,98** | **1,53** | **1,28** |
| 7,60 | 1,83 † | 2,48 † | 2,29 † |

Starter lấy knee là mức tải cao nhất đạt TTFT p95, hoàn thành đủ request và còn ổn định trước mức vi phạm đầu tiên. Dấu † đánh dấu điểm mất ổn định theo chỉ báo hàng chờ của starter. Ở 7,60 req/s, một slot vẫn đạt TTFT p95 1,83 s nhưng chỉ hoàn thành khoảng 5,34 req/s và bị loại khỏi knee vì hàng chờ tăng. Hai và bốn slot còn vượt cả ngưỡng TTFT tại mức này.

| `-np` | Tổng context | Knee (req/s) | TTFT p95 tại knee (s) | ITL p50 / p95 tại knee (ms) | Goodput tại knee (req/s) | Đạt cả hai ngưỡng |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 4.096 | **6,30** | **0,98** | **5,27 / 5,59** | **5,21** | 40/40 |
| 2 | 8.192 | 6,30 | 1,53 | 7,57 / 8,12 | 4,80 | 40/40 |
| 4 | 16.384 | 6,30 | 1,28 | 14,75 / 23,41 | 4,95 | 40/40 |

Goodput đếm request đạt cả ngưỡng TTFT và ITL trên mỗi giây. Các phân vị ITL tính trên ITL trung bình của từng request. Tại cùng mức 4,00 req/s, ITL p50 tăng từ 5,29 ms lên 7,50 ms và 13,95 ms khi tăng từ một lên hai và bốn slot. Cả ba cùng đạt knee 6,30 trên lưới đã đo. Một slot dùng context ít nhất và tại knee cho TTFT p95 thấp nhất cùng goodput cao nhất, nên được chọn.

![Knee](../results/sweep.svg)

## Giới hạn

Kết quả áp dụng cho Qwen3-0.6B và một máy RTX 4060 chạy Vulkan. Model 8B có kích cỡ weights và KV khác. Task 2 đo mỗi biến thể một đợt 20 lượt theo thứ tự A, B:0, B:256. Mỗi đợt warm-up một lượt và vẫn có ngoại lệ TTFT đầu đợt A. Task 3 có 5 lần lặp tốc độ, độ dao động prefill cao ở Q8_0 và BF16. Gate chỉ khảo sát 8 chunk văn bản và 30 task LogiX, nên độ bao phủ chất lượng còn hẹp.

Sweep dùng 40 request mỗi điểm, một seed và các rate rời rạc, nên knee là mốc đã quan sát theo quy tắc hữu hạn của starter. Giá trị 6,30 req/s là tốc độ gửi vào. Với một slot, goodput quan sát tại đó là 5,21 req/s. Tải thực có thể gồm prefix lạnh, độ dài đầu ra khác 32 token hoặc các đợt dồn request kéo dài. Các yếu tố đó có thể đổi cả knee và kết quả so sánh slot.
