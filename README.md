# vislm-research

Nghiên cứu model ngôn ngữ nhỏ cho tiếng Việt, hiện tập trung vào đọc byte thay cho tokenizer:
BLT và H-Net gắn lên thân Qwen3.5-0.8B-Base.

| Dự án | Ở đâu | Trạng thái |
|---|---|---|
| H-Net trên Qwen3.5 | [`experiments/hnet_qwen/`](experiments/hnet_qwen/README.md) | đang làm |
| BLT trên Qwen3.5 | [`experiments/blt_qwen/`](experiments/blt_qwen/README.md) | xong 10k bước, dùng làm mốc so sánh |

## Cài đặt

Chỉ chạy trên Linux x86_64 có GPU (Kaggle T4, máy RTX). Môi trường quản lý bằng
[uv](https://docs.astral.sh/uv/); `uv.lock` ghim mọi phiên bản nên ai cài cũng ra cùng một bộ.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # nếu chưa có uv
uv sync --extra kernels --group dev                # tạo .venv: Python 3.13, torch 2.10+cu130, transformers, fla, mamba-ssm
source .venv/bin/activate
```

- `--extra kernels`: kernel GPU cho Gated DeltaNet (thân Qwen3.5) và Mamba-2 (encoder/decoder H-Net),
  cài từ wheel build sẵn, không phải compile.
- `--group dev`: `pytest`, `ruff`.
- Thêm thư viện: `uv add <tên>` (hoặc `uv add --group dev <tên>`), rồi commit cả `pyproject.toml` và `uv.lock`.

Trên Kaggle không dùng `uv sync`: script sync xuất `uv.lock` ra `requirements-kaggle.txt` và các kernel
`pip install` file đó (xem [Kaggle](#kaggle)).

## Chạy thử

```bash
pytest                                   # test với model tí hon; test cần CUDA tự bỏ qua nếu không có GPU
ruff check . && ruff format --check .
python -m vislm.train_blt_qwen experiments/hnet_qwen/configs/hnet_qwen35_08b.yaml profile=rtx_smoke \
    dataset=data/prepared/fw2_2gb run_dir=runs/smoke_hnet
```

Dữ liệu: `python setup/download_prepare_data.py --target-gb 2 --out-dir data/prepared/fw2_2gb`
(FineWeb2 tiếng Việt). Lệnh train đầy đủ của từng dự án nằm trong README của dự án đó.

## Cấu trúc repo

```
vislm/              thư viện lõi: model (backbones/), dữ liệu byte, eval bpb, trainer
experiments/<dự án>/ configs/, kaggle/ (notebook dạng .py), script chạy, README, PLAN
tests/              test pytest cho model và trainer
setup/              tải dữ liệu/tokenizer, đẩy code lên Kaggle, build kernel
docs/               kế hoạch tổng (plans/, phases/), ghi chú research
archive/            thí nghiệm pillar cũ, giữ để tra cứu, không còn chạy
data/               dữ liệu, không commit
runs/<ngày_tên>/    mỗi lần chạy: config.yaml + metrics.jsonl được commit; checkpoint thì không
```

## Kaggle

```bash
uv tool install kaggle                                   # Kaggle CLI >= 2.x
bash setup/sync_kaggle_code_dataset.sh                   # đẩy code + requirements-kaggle.txt lên dataset vislm-research-code
python setup/build_kaggle_kernel.py experiments/hnet_qwen/kaggle/hnet_t4_probe.py --slug <slug> --out /tmp/k
kaggle kernels push -p /tmp/k --accelerator NvidiaTeslaT4
```

Tài khoản Kaggle mặc định là `nguyennn263`; dùng tài khoản khác thì đặt
`KAGGLE_CONFIG_DIR=<thư mục chứa kaggle.json>` và `KAGGLE_OWNER=<username>`.

## Làm chung

Quy ước branch, commit, dữ liệu và run: xem [`CONTRIBUTING.md`](CONTRIBUTING.md).
