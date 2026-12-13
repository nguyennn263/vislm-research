# Kế hoạch: H-Net trên Qwen3.5-0.8B-Base cho tiếng Việt

Nhánh `hnet-qwen`. Cách chạy xem [`README.md`](README.md). Testbed BLT-Qwen để so sánh nằm ở
[`experiments/blt_qwen/`](../blt_qwen/README.md).

## 1. Đi thẳng vào vấn đề

Hướng của anh hướng dẫn: *"Đánh thẳng luôn vấn đề bộ ngữ liệu tiếng Việt và transfer từ model
đã tốt."* Áp vào đây như sau:

- **Transfer từ model đã tốt.** Không train model byte từ đầu ở quy mô nhỏ nữa (các arm A/B/C
  cũ ở `phases/phase-2-small-train.md`). Thân Qwen3.5-0.8B-Base đã pretrain được giữ nguyên;
  chỉ thay **lớp vào/ra** (bảng embedding token và lm_head) bằng một lớp đọc và viết byte.
- **Ngữ liệu tiếng Việt.** Mọi arm train trên cùng bộ FineWeb2-vi, cùng số byte. Mọi arm đo trên
  cùng 500 văn bản giữ lại (`vislm/eval_bpb.py`). Câu hỏi là tiếng Việt cụ thể: chữ có dấu
  chiếm 2–3 byte UTF-8, và các âm tiết cách nhau bằng dấu cách.

**Câu hỏi nghiên cứu.** Khi chuyển Qwen sang đọc byte tiếng Việt, ranh giới chunk *học được*
(H-Net) có thu hẹp khoảng cách bpb với Qwen gốc nhiều hơn ranh giới *đặt sẵn* không? Có hai
kiểu ranh giới đặt sẵn: entropy (BLT) và âm tiết.

## 2. Đang ở đâu

| | bpb (500 văn bản) | byte / đơn vị | ghi chú |
|---|---|---|---|
| Qwen3.5-0.8B-Base gốc (BPE) | **0.892** | 4.89 byte/token | mốc cần đuổi |
| BLT-Qwen, entropy, bước 10k | 0.968 (+8.5%) | 5.15 byte/patch | 7.1% chỗ cắt nằm giữa một chữ có dấu |

Ba nhóm yếu tố, theo yêu cầu của anh hướng dẫn:

- **Đã chắc:**
  - BLT-Qwen đúng causal (có 14 test).
  - bpb được đo trên cùng văn bản với Qwen gốc.
  - Cách cắt theo entropy có cắt giữa chữ.
- **Đang giả định (giữ cố định ở mọi arm):**
  - Thân Qwen đọc xuyên ranh giới văn bản trong một hàng.
  - Mọi arm dùng cùng LR và cùng số bước.
  - Một seed.
- **Còn mở (kế hoạch này trả lời):**
  - Kém 8.5% là do cách cắt, do lớp encoder/decoder, hay chỉ do train chưa đủ?

## 3. Giả thuyết

Làm theo đúng Phụ lục F của paper H-Net: chưng cất một model token có sẵn (Llama 3.2 3B) thành
model byte. Ở đây thay Llama bằng Qwen3.5-0.8B-Base.

- **H-a (chính).** Công thức Phụ lục F (thân Qwen đóng băng, router được kéo về đầu token Qwen)
  cho bpb gần Qwen gốc hơn BLT-Qwen.
- **H-b (đối chứng).** Tiếng Việt viết cách nhau từng âm tiết, nên có thể cắt theo âm tiết là
  đủ, không cần bám đầu token Qwen.

## 4. Các arm

| Arm | Là gì | Lệnh |
|---|---|---|
| **Q** | Qwen gốc, BPE | đã có: 0.892 |
| **B-ent** | BLT-Qwen, entropy | đã có: 0.968 @10k |
| **B-ws** | BLT-Qwen, cắt theo âm tiết | `blt_qwen35_08b.yaml patching.mode=whitespace` |
| **H-F** | **Phụ lục F**: thân Qwen đóng băng, encoder/decoder 4+4 lớp Mamba-2, MLP adapter 8192, loss = next-byte + BCE về đầu token Qwen (×1) + L2 về embedding token Qwen (×0.02) | `hnet_qwen35_08b.yaml` |
| **H-ws** | Như H-F nhưng ranh giới cố định theo âm tiết, không router (giống "H-Net (space)" trong paper) | `hnet.fixed_boundaries=whitespace` |

**Theo paper / repo gốc (goombalab/hnet @ 3673fe1):** router, chunk, EMA lúc ghép lại (kernel
Mamba-2), STE, `residual_proj` fp32 khởi tạo 0, khởi tạo trọng số, lớp Mamba-2 (d_state 128,
d_conv 4, expand 2), adapter SwiGLU, lịch LR kiểu WSD (10% warmup, 20% cuối giảm).

**Không theo được hoặc paper không nói:**
- data: paper 189 tỷ byte, ở đây khoảng 0.65 tỷ (10k bước × 64k byte);
- LR: Phụ lục F không cho, dùng 4e-4 như phần byte của BLT-Qwen;
- encoder/decoder rộng 1024 (bằng thân Qwen). Phụ lục F dùng 1536 quanh thân 3072, còn các model
  train từ đầu của paper dùng 1024;
- quy tắc cắt theo dấu cách: bản gốc cắt giữa chữ có dấu, nên dùng bản đã sửa cho tiếng Việt;
- thân Qwen đọc xuyên ranh giới văn bản trong một hàng, giống BLT-Qwen.

**Lưu ý khi so:** B-ent và B-ws train cả thân Qwen, còn H-F và H-ws đóng băng thân. So H với B là
so hai công thức transfer, không chỉ so cách cắt. So H-F với H-ws mới là chỉ khác cách cắt.

## 5. Đo gì

1. **bpb trên 500 văn bản**, tính khoảng tin cậy bootstrap theo văn bản (bootstrap chưa viết,
   xem bước 6.4).
2. **Số byte/chunk** và **tốc độ** (giây/bước, bộ nhớ đỉnh). Paper nói H-Net train chậm tới
   khoảng 2 lần.
3. **Ranh giới rơi vào đâu:**
   - % chỗ cắt nằm giữa một ký tự UTF-8;
   - % đầu âm tiết trùng đầu chunk;
   - % trùng đầu token Qwen.

   Chạy lại script probe đã dùng cho BLT-Qwen.
4. **Probe dấu thanh và độ bền:** 987 cặp dấu thanh, văn bản mất dấu và văn bản lỗi chính tả,
   cùng script với BLT-Qwen. Lưu ý đây là phép thử tự thiết kế.

## 6. Các bước

1. **Code theo Phụ lục F** (nhánh này). Test: `tests/test_hnet_qwen.py`. Các test của model cần
   GPU + `mamba_ssm`, nên chạy trên RTX.
2. **Smoke trên RTX** (`profile=rtx_smoke`, 40 bước): loss giảm, không NaN, đo bộ nhớ và tốc độ.
3. **Chạy thật 10k bước:** B-ws (đang chạy) → H-F → H-ws (`run_rtx_10k.sh`).
4. **Đọc kết quả:** bootstrap CI cho bpb theo văn bản, bảng các arm, probe ranh giới và dấu
   thanh/độ bền.

Bản đầu (2026-11-08, đã bỏ) tự chế nhiều chỗ: Gated DeltaNet thay Mamba-2, hệ số scale thay
adapter, train cả thân Qwen, ratio loss thay BCE. Smoke Kaggle của bản đó nằm ở
`runs/2026_11_08_hnet_qwen_{smoke,short}_kaggle_t4/`, chỉ để tham khảo.

## 7. Tiêu chí đi tiếp / dừng

So tại bước 10k, chỉ tính chênh lệch khi khoảng tin cậy không chồng nhau:

- **H-F tốt hơn B-ent** → công thức Phụ lục F transfer tốt hơn BLT. Đi tiếp: train dài hơn.
- **H-F ≈ H-ws** → cắt theo âm tiết là đủ cho tiếng Việt, không cần bám token Qwen.
- **Mọi arm byte vẫn kém Q > 5% và loss đã phẳng** → ở quy mô này nên giữ BPE. Đây cũng là kết
  quả hợp lệ.

## 8. Rủi ro đã biết

- **Data ít hơn paper khoảng 300 lần.** Kết quả 10k bước chỉ nói về giai đoạn đầu.
- **Một seed.** Probe tự thiết kế.
- **bpb của BPE** tính theo cách chuẩn hơi cao hơn thật (paper H-Net cũng nêu), tức Q trông tệ
  hơn thực tế một chút.
