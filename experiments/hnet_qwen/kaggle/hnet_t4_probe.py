# %% [markdown]
# # H-Net-on-Qwen (paper App. F): Kaggle T4 probe
#
# The RTX box is unreachable, so the 10k-step arms move to Kaggle. Before that: install
# mamba_ssm + causal_conv1d (prebuilt wheels need torch 2.10), run tests/test_hnet_qwen.py on
# the T4, time the teacher-label build, and measure s/step + memory of H-F and H-ws with the
# real config, one arm per GPU at the same time. Not a result run.
# Built with setup/build_kaggle_kernel.py.

# %%
import glob
import json
import os
import subprocess
import sys
import threading
import time

W = "/kaggle/working"
TMP = "/tmp/vislm"
os.makedirs(TMP, exist_ok=True)
print(sys.version)
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
print(subprocess.run(["df", "-h", "/kaggle/working", "/tmp"], capture_output=True, text=True).stdout)
print(subprocess.run("nvcc --version | tail -2; free -g; nproc", shell=True, capture_output=True, text=True).stdout)

CODE_DIR = next(p for p in glob.glob("/kaggle/input/**/vislm-research-code", recursive=True)
                if os.path.isdir(os.path.join(p, "vislm")))
os.environ["PYTHONPATH"] = CODE_DIR
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
CFG = f"{CODE_DIR}/experiments/hnet_qwen/configs/hnet_qwen35_08b.yaml"
print("CODE_DIR:", CODE_DIR)

RESULTS = {}


def sh(name, cmd, env=None, timeout_min=30, log=None):
    """Run a command, stream its output (or write it to `log`), record rc + wall time.
    Killed after timeout_min (rc -9) so one stuck step cannot burn the GPU quota."""
    print(f"\n===== {name}: {cmd if isinstance(cmd, str) else ' '.join(cmd)}", flush=True)
    t0 = time.time()
    out = open(log, "w") if log else subprocess.PIPE
    p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, text=True, cwd=W, shell=isinstance(cmd, str),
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

print("image torch", torch.__version__, torch.version.cuda)
PIP = [sys.executable, "-m", "pip", "install", "-q"]
if not torch.__version__.startswith("2.10."):
    sh("pip_torch", PIP + ["torch==2.10.*", "--index-url", "https://download.pytorch.org/whl/cu130"], timeout_min=20)
    # the image's torchvision/torchaudio are built for its torch; transformers imports torchvision if present
    sh("pip_rm_vision", [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchvision", "torchaudio"])
sh("pip_transformers", PIP + ["-r", f"{CODE_DIR}/requirements-blt-qwen.txt"])
# Gated DeltaNet kernels (pure Triton). --no-deps so pip never swaps the CUDA torch.
sh("pip_fla", PIP + ["--no-deps", "flash-linear-attention", "fla-core", "einops"])
sh("pip_build_deps", PIP + ["ninja", "packaging", "wheel", "setuptools"])
sh("pip_mamba", PIP + ["--no-build-isolation", "--no-deps", "causal-conv1d==1.7.0", "mamba-ssm==2.3.2.post1"],
   timeout_min=60)
VERSIONS = subprocess.run([sys.executable, "-c", (
    "import torch, transformers, mamba_ssm, causal_conv1d, importlib.util as u; "
    "print(torch.__version__, transformers.__version__, mamba_ssm.__version__, causal_conv1d.__version__, "
    "bool(u.find_spec('fla')))")], capture_output=True, text=True)
print("torch, transformers, mamba_ssm, causal_conv1d, fla:", VERSIONS.stdout, VERSIONS.stderr[-2000:])

# %%
sh("pytest", [sys.executable, "-m", "pytest", f"{CODE_DIR}/tests/test_hnet_qwen.py", "-q", "-p", "no:cacheprovider",
              "--rootdir", W])

# %% [markdown]
# ## Data: 0.1 GB of FineWeb2-vi, byte stream + Qwen teacher labels (timed, to size the real build)

# %%
DATA = f"{TMP}/data/fineweb2_vi"
sh("data", [sys.executable, f"{CODE_DIR}/setup/download_prepare_data.py", "--target-gb", "0.1", "--out-dir", DATA],
   timeout_min=20)
sh("byte_stream", [sys.executable, "-c", f"from vislm.byte_data import load_byte_stream; print(len(load_byte_stream('{DATA}')))"])
sh("teacher_streams", [sys.executable, "-c", (
    f"from vislm.byte_data import load_teacher_streams; s, e = load_teacher_streams('{DATA}', 'Qwen/Qwen3.5-0.8B-Base'); "
    "print(len(s), s.sum(), len(s) / max(int(s.sum()), 1))")])

# %% [markdown]
# ## Real config, 12 steps: H-F on GPU 0 and H-ws on GPU 1 at the same time

# %%
PROBE = ["profile=rtx_smoke", f"dataset={DATA}", "train.max_steps=12", "train.eval_every=0", "train.log_every=1"]
ARMS = {"HF": [], "Hws": ["hnet.fixed_boundaries=whitespace"]}
threads = []
for gpu, (arm, extra) in enumerate(ARMS.items()):
    cmd = [sys.executable, "-m", "vislm.train_blt_qwen", CFG, *PROBE, *extra, f"run_dir={W}/runs/probe_{arm}"]
    threads.append(threading.Thread(target=sh, args=(f"probe_{arm}", cmd),
                                    kwargs={"env": {"CUDA_VISIBLE_DEVICES": str(gpu)}, "timeout_min": 45,
                                            "log": f"{W}/probe_{arm}.log"}))
for th in threads:
    th.start()
for th in threads:
    th.join()

# %% [markdown]
# ## H-F on both GPUs (torchrun, DDP): same 12 steps, losses must match the one-GPU run above

# %%
sh("probe_HF_ddp", [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "-m", "vislm.train_blt_qwen",
                    CFG, *PROBE, f"run_dir={W}/runs/probe_HF_ddp"], timeout_min=45, log=f"{W}/probe_HF_ddp.log")
one = [json.loads(l) for l in open(f"{W}/runs/probe_HF/metrics.jsonl") if '"loss"' in l]
two = [json.loads(l) for l in open(f"{W}/runs/probe_HF_ddp/metrics.jsonl") if '"loss"' in l]
for a, b in zip(one, two):
    print(a["step"], round(a["loss"], 4), round(b["loss"], 4), round(a["grad_norm"], 4), round(b["grad_norm"], 4))

# %%
def read_metrics(run_dir):
    path = f"{run_dir}/metrics.jsonl"
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path)]
    steps = [r for r in rows if "step" in r and "loss" in r]
    out = {k: v for r in rows if r.get("event") in ("start", "done", "final_eval") for k, v in r.items() if k != "event"}
    out.update({f"doc_{k}": v for r in rows if r.get("event") == "final_doc_eval" for k, v in r.items() if k != "event"})
    if len(steps) > 3:
        out["s_per_step_after_3"] = round((steps[-1]["elapsed_s"] - steps[2]["elapsed_s"]) / (len(steps) - 3), 2)
        out.update(first=steps[0], last=steps[-1])
    return out


summary = {"versions": VERSIONS.stdout.split(), "commands": RESULTS,
           "runs": {os.path.basename(d): read_metrics(d) for d in sorted(glob.glob(f"{W}/runs/*"))}}
with open(f"{W}/summary.json", "w") as f:
    json.dump(summary, f, indent=1)
print(json.dumps(summary, indent=1))
