# %% [markdown]
# # H-Net-on-Qwen: training data for the Kaggle runs (CPU kernel)
#
# 2 GB of FineWeb2-vi from the Hub (setup/download_prepare_data.py), the BLT byte stream and the
# Qwen teacher labels (token starts + embedding ids, vislm/byte_data.py), all written to
# /kaggle/working so the GPU session kernels of the same account mount them via kernel_sources
# instead of rebuilding them every 12h session.
# The RTX runs used data/prepared/fw2_2gb, a filtered FineWeb2 copy on that box; this is the
# unfiltered Hub version of the same config (vie_Latn), so Kaggle numbers are compared among
# themselves and with Qwen-BPE on these docs.
# Built with setup/build_kaggle_kernel.py --no-gpu.

# %%
import glob
import os
import subprocess
import sys
import time

W = "/kaggle/working"
CODE_DIR = next(p for p in glob.glob("/kaggle/input/**/vislm-research-code", recursive=True)
                if os.path.isdir(os.path.join(p, "vislm")))
os.environ["PYTHONPATH"] = CODE_DIR
DATA = f"{W}/fw2_2gb_hub"


def sh(cmd):
    print("=====", " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=W)
    print(f"===== done in {time.time() - t0:.0f}s", flush=True)


# pinned stack from uv.lock, exported by setup/sync_kaggle_code_dataset.sh
sh([sys.executable, "-m", "pip", "install", "-q", "-r", f"{CODE_DIR}/requirements-kaggle.txt",
    "--extra-index-url", "https://download.pytorch.org/whl/cu130"])
sh([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchvision", "torchaudio"])
sh([sys.executable, f"{CODE_DIR}/setup/download_prepare_data.py", "--target-gb", "2", "--out-dir", DATA])
sh([sys.executable, "-c", (
    "from vislm.byte_data import load_byte_stream, load_teacher_streams; "
    f"b = load_byte_stream('{DATA}'); s, e = load_teacher_streams('{DATA}', 'Qwen/Qwen3.5-0.8B-Base'); "
    "assert len(b) == len(s) == len(e); print(len(b), 'bytes,', len(s) / int(s.sum()), 'B/token')")])
print(subprocess.run(["du", "-sh", DATA], capture_output=True, text=True).stdout)
