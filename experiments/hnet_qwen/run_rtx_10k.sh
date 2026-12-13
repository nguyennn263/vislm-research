#!/bin/bash
# RTX 3090: the arms of experiments/hnet_qwen/PLAN.md, one after another (one GPU). Same data,
# 10k steps and 64k bytes/step as the B-ent run (Quoc/run_blt_long.sh -> runs/blt_qwen_fw2_2gb).
#   bash experiments/hnet_qwen/run_rtx_10k.sh            # H-F then H-ws
#   bash experiments/hnet_qwen/run_rtx_10k.sh Bws HF     # a subset, in this order
# A failed arm is logged and the next one starts. Re-running skips arms whose run_dir has a
# "done" event; an interrupted arm resumes from its latest.pt.
# Environment: VISLM_ENV_SH if set (e.g. a per-machine env.sh), else the repo's uv venv (`uv sync --extra kernels`).
if [ -n "${VISLM_ENV_SH:-}" ]; then source "$VISLM_ENV_SH"; else source .venv/bin/activate; fi
D=data/prepared/fw2_2gb
BLT="experiments/blt_qwen/configs/blt_qwen35_08b.yaml profile=rtx24gb dataset=$D train.max_steps=10000 train.warmup_steps=500 train.eval_every=500 train.save_every=500 train.log_every=10"
HNET="experiments/hnet_qwen/configs/hnet_qwen35_08b.yaml profile=rtx24gb dataset=$D"

run_arm() {
  local name=$1 run_dir=$2; shift 2
  if grep -qs '"event": "done"' $run_dir/metrics.jsonl; then echo "== $name: already done"; return; fi
  local resume=""
  [ -f $run_dir/checkpoints/latest.pt ] && resume="resume_from=$run_dir/checkpoints/latest.pt"
  echo "== $name start $(date -Is)"
  python -m vislm.train_blt_qwen "$@" run_dir=$run_dir $resume \
    && echo "== $name done $(date -Is)" || echo "== $name FAILED $(date -Is)"
}

ARMS=${@:-HF Hws}
for a in $ARMS; do
  case $a in
    Bws) run_arm B-ws runs/blt_qwen_ws_fw2_2gb   $BLT patching.mode=whitespace ;;
    HF)  run_arm H-F  runs/hnet_qwen_HF_fw2_2gb  $HNET ;;
    Hws) run_arm H-ws runs/hnet_qwen_Hws_fw2_2gb $HNET hnet.fixed_boundaries=whitespace ;;
    *) echo "unknown arm $a" ;;
  esac
done
echo ALL_DONE
