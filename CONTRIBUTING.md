# Quy ước làm chung

## Branch và PR

- Không commit thẳng lên `main`. Mỗi việc một branch (`<tên>/<việc>`, ví dụ `phat/gdn-encoder`),
  merge qua PR.
- Trước khi mở PR: `ruff check . && ruff format --check . && pytest`.
- Commit message tiếng Anh, một dòng nói commit làm gì.

## Môi trường

- Chỉ dùng `uv`. Thêm hoặc đổi thư viện bằng `uv add` / `uv remove`, commit cả `pyproject.toml`
  và `uv.lock` trong cùng commit. Không `pip install` tay vào `.venv`.
- Phiên bản torch, mamba-ssm, causal-conv1d ghim theo nhau (wheel build sẵn chỉ có tới torch 2.10).
  Muốn nâng torch thì phải đổi cả hai URL wheel trong `pyproject.toml`.

## Dữ liệu, key, checkpoint

- Không commit: `data/`, checkpoint, `kaggle.json`, token Hugging Face hay bất kỳ key nào.
- Đường dẫn và tài khoản riêng của từng máy đặt qua biến môi trường, không ghi cứng trong code:
  `KAGGLE_OWNER`, `KAGGLE_CONFIG_DIR`, `VISLM_ENV_SH` (file env riêng của máy RTX, nếu có).

## Run

- Mỗi lần chạy một `run_dir` dưới `runs/`, đặt tên `YYYY_MM_DD_<dự án>_<mô tả>_<máy>`.
- Commit `config.yaml`, `metrics.jsonl` và tóm tắt kết quả của run; checkpoint và log nặng đã bị
  `.gitignore` chặn.
- Không train trên máy cá nhân; dùng Kaggle hoặc máy RTX.

## Thêm một dự án mới

Tạo `experiments/<tên>/` gồm `README.md` (chạy thế nào), `PLAN.md` (giả thuyết, tiêu chí),
`configs/`, `kaggle/` nếu chạy trên Kaggle. Code dùng chung đặt vào `vislm/`, kèm test trong `tests/`.
