# H-Net trên Qwen3.5-0.8B-Base

Nhánh `hnet-qwen`. Kế hoạch, giả thuyết và tiêu chí đi tiếp ở [`PLAN.md`](PLAN.md).

Làm theo Phụ lục F của paper H-Net (arXiv:2507.07955): chưng cất model token có sẵn thành model
byte, thân model gốc đóng băng. Code port từ [goombalab/hnet](https://github.com/goombalab/hnet)
@ `3673fe1` (giấy phép MIT).

- Model: `vislm/backbones/models/hnet_qwen.py`
- Module chunking, Mamba-2, adapter, loss phụ: `vislm/backbones/modules/hnet_layers.py`
- Trainer: `vislm/train_blt_qwen.py` (task `hnet_qwen`, dùng chung với BLT-Qwen)
- Nhãn từ tokenizer Qwen (đầu token, id token cho loss L2): `vislm/byte_data.py`, `load_teacher_streams`
- Test: `tests/test_hnet_qwen.py`

Cần GPU và `mamba_ssm` + `causal_conv1d` (lớp Mamba-2 và kernel EMA lúc ghép lại).

## Chạy (RTX 3090)

```bash
# test
python -m pytest tests/test_hnet_qwen.py -q

# smoke 40 bước
python -m vislm.train_blt_qwen experiments/hnet_qwen/configs/hnet_qwen35_08b.yaml profile=rtx_smoke \
    dataset=data/prepared/fw2_2gb run_dir=runs/smoke_hnet

# các arm 10k bước, lần lượt (lần đầu dựng file nhãn *.starts_*.u8 và *.embids_*.i32 cạnh cache byte)
bash experiments/hnet_qwen/run_rtx_10k.sh            # H-F rồi H-ws
```

`metrics.jsonl` ghi thêm `boundary_bce`, `embed_l2` và `mean_patch_bytes` (với H-Net là số byte
trung bình mỗi chunk). Cột `bpb` chỉ tính loss next-byte, không cộng loss phụ.
