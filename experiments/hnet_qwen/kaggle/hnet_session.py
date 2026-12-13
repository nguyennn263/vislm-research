# %% [markdown]
# # H-Net-on-Qwen (paper App. F): one Kaggle session of a 10k-step arm
#
# One arm of experiments/hnet_qwen/PLAN.md on both GPUs of a T4 x2 (torchrun, DDP), resumed from
# the checkpoint dataset of the previous session if one is mounted, trained until shortly
# before Kaggle's 12h limit (train.max_hours), then saved to /kaggle/working/runs/<arm>.
# Data + teacher labels come from this account's vislm-hnet-data kernel (kernel_sources).
# experiments/hnet_qwen/kaggle/chain.py sets ARM, pushes one session after another and moves
# the checkpoint between accounts. Built with setup/build_kaggle_kernel.py.

# %%
ARM = "HF"  # set by chain.py
OVERRIDES = {"HF": [], "Hws": ["hnet.fixed_boundaries=whitespace"]}[ARM]
SESSION_HOURS = 11.5  # wall clock this kernel may use, of Kaggle's 12h

# %%
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

T_START = time.time()
W = "/kaggle/working"
print(sys.version)
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)

CODE_DIR = next(p for p in glob.glob("/kaggle/input/**/vislm-research-code", recursive=True)
                if os.path.isdir(os.path.join(p, "vislm")))
DATA = next(p for p in glob.glob("/kaggle/input/**/fw2_2gb_hub", recursive=True) if os.path.isdir(p))
CKPT_IN = next(iter(glob.glob(f"/kaggle/input/**/vislm-hnet-ckpt-{ARM.lower()}", recursive=True)), None)
# CKPT = the uploaded runs/ folder; Kaggle unpacks it with or without the runs/ prefix
CKPT = next((p.removesuffix(f"/{ARM}/checkpoints/latest.pt") for p in
             glob.glob(f"{CKPT_IN}/**/{ARM}/checkpoints/latest.pt", recursive=True)), None) if CKPT_IN else None
assert CKPT_IN is None or CKPT, f"no {ARM}/checkpoints/latest.pt under {CKPT_IN}"
os.environ["PYTHONPATH"] = CODE_DIR
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
CFG = f"{CODE_DIR}/experiments/hnet_qwen/configs/hnet_qwen35_08b.yaml"
import yaml  # noqa: E402

MAX_STEPS = yaml.safe_load(open(CFG))["train"]["max_steps"]
print("CODE_DIR:", CODE_DIR, "DATA:", DATA, "CKPT:", CKPT, "max_steps:", MAX_STEPS)

RESULTS = {}


def sh(name, cmd, env=None, timeout_min=30, log=None):
    """Run a command, stream its output (or append it to `log`), record rc + wall time.
    Killed after timeout_min (rc -9) so one stuck step cannot burn the GPU quota."""
    print(f"\n===== {name}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    out = open(log, "a") if log else subprocess.PIPE
    p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, text=True, cwd=W,
                         env={**os.environ, **(env or {})})
    timer = threading.Timer(timeout_min * 60, p.kill)
    timer.start()
    tail = []
    if not log:
        for line in p.stdout:
            print(line, end="", flush=True)
            tail = (tail + [line.rstrip()])[-15:]
    rc = p.wait()
    timer.cancel()
    if log:
        out.close()
        tail = open(log).read().splitlines()[-15:]
        print("\n".join(tail))
    RESULTS[name] = {"rc": rc, "seconds": round(time.time() - t0, 1)}
    if rc != 0:
        RESULTS[name]["tail"] = tail
    print(f"===== {name}: rc={rc} in {RESULTS[name]['seconds']}s", flush=True)
    return rc

# %%
# mamba_ssm / causal_conv1d publish prebuilt CUDA wheels up to torch 2.10 (cu13); their setup.py
# downloads the matching one. Pin torch 2.10 instead of compiling for the image's torch.
import torch  # noqa: E402

PIP = [sys.executable, "-m", "pip", "install", "-q"]
if not torch.__version__.startswith("2.10."):
    sh("pip_torch", PIP + ["torch==2.10.*", "--index-url", "https://download.pytorch.org/whl/cu130"], timeout_min=20)
    # the image's torchvision/torchaudio are built for its torch; transformers imports torchvision if present
    sh("pip_rm_vision", [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchvision", "torchaudio"])
sh("pip_transformers", PIP + ["-r", f"{CODE_DIR}/requirements-blt-qwen.txt"])
sh("pip_fla", PIP + ["--no-deps", "flash-linear-attention", "fla-core", "einops"])
sh("pip_build_deps", PIP + ["ninja", "packaging", "wheel", "setuptools"])
sh("pip_mamba", PIP + ["--no-build-isolation", "--no-deps", "causal-conv1d==1.7.0", "mamba-ssm==2.3.2.post1"],
   timeout_min=60)
VERSIONS = subprocess.run([sys.executable, "-c", (
    "import torch, transformers, mamba_ssm, causal_conv1d; "
    "print(torch.__version__, transformers.__version__, mamba_ssm.__version__, causal_conv1d.__version__)")],
    capture_output=True, text=True).stdout.split()
print("torch, transformers, mamba_ssm, causal_conv1d:", VERSIONS)

# %% [markdown]
# ## Qwen-BPE reference on the same docs (H-F chain, first session)

# %%
os.makedirs(f"{W}/runs", exist_ok=True)
QB = "runs/qwen_baseline_fw2_2gb_hub.json"
if CKPT and os.path.exists(f"{CKPT}/{os.path.basename(QB)}"):
    shutil.copy(f"{CKPT}/{os.path.basename(QB)}", f"{W}/{QB}")
elif ARM == "HF":
    sh("qwen_baseline", [sys.executable, "-m", "vislm.eval_bpb", "--dataset", DATA, "--out", f"{W}/{QB}"],
       timeout_min=60)

# %% [markdown]
# ## The arm on all GPUs, until the session budget runs out

# %%
# leave ~35 min after the training loop: final save, val + doc eval, Kaggle's output upload
max_hours = round(SESSION_HOURS - (time.time() - T_START) / 3600 - 0.6, 2)
print("train.max_hours =", max_hours)
run_dir = f"{W}/runs/{ARM}"
os.makedirs(run_dir, exist_ok=True)
resume, done = [], False
if CKPT:
    for f in ("metrics.jsonl", "train.log"):  # the trainer appends to metrics.jsonl on resume
        if os.path.exists(f"{CKPT}/{ARM}/{f}"):
            shutil.copy(f"{CKPT}/{ARM}/{f}", f"{run_dir}/{f}")
    rows = [json.loads(line) for line in open(f"{run_dir}/metrics.jsonl")]
    done = any(r.get("event") == "done" and r["steps"] >= MAX_STEPS for r in rows)
    resume = [f"resume_from={CKPT}/{ARM}/checkpoints/latest.pt"]
if done:
    print(f"{ARM}: already finished")
else:
    sh(ARM, [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={torch.cuda.device_count()}",
             "-m", "vislm.train_blt_qwen", CFG, "profile=rtx24gb", f"dataset={DATA}", f"run_dir={run_dir}",
             f"train.max_hours={max_hours}", *OVERRIDES, *resume],
       timeout_min=SESSION_HOURS * 60, log=f"{run_dir}/train.log")

# %%
rows = [json.loads(line) for line in open(f"{run_dir}/metrics.jsonl")] if os.path.exists(f"{run_dir}/metrics.jsonl") else []
steps = [r for r in rows if "loss" in r and "step" in r]
summary = {"versions": VERSIONS, "commands": RESULTS, "session_hours": round((time.time() - T_START) / 3600, 2),
           "last_step": steps[-1] if steps else None, "events": [r for r in rows if "event" in r or "eval_step" in r][-6:]}
with open(f"{W}/summary.json", "w") as f:
    json.dump(summary, f, indent=1)
print(json.dumps(summary, indent=1))
