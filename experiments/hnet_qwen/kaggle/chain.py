"""Run an H-Net 10k-step arm on Kaggle as a chain of 12h sessions, moving between accounts.

Session k of arm A runs experiments/hnet_qwen/kaggle/hnet_session.py (ARM=A, DDP on the T4 x2)
as the kernel <acct>/vislm-hnet-<a>. When it ends, its output (metrics, logs,
checkpoints/latest.pt) is downloaded to OUT/<A>/session_<k>/, uploaded to the next account as
the dataset <acct>/vislm-hnet-ckpt-<a>, and session k+1 resumes from it. The arms run as
separate processes; an account can host one session of each at the same time (2 x 12h of its
30h weekly GPU quota). Accounts whose push is refused for quota are skipped.
Each account needs its code dataset (setup/sync_kaggle_code_dataset.sh) and a finished
vislm-hnet-data kernel (hnet_data.py) first: --prepare does both.

    python experiments/hnet_qwen/kaggle/chain.py --prepare 1 2 3       # code + data kernels on these keys
    python experiments/hnet_qwen/kaggle/chain.py --arm HF --accounts 1 2 4 8
    python experiments/hnet_qwen/kaggle/chain.py --arm Hws --accounts 1 2 4 8

An account listed twice hosts two sessions of the arm (its weekly quota allowing).

Keys are data/kaggle-key/kaggle<N>.json. State lives in OUT/<A>/chain_state.json, so a re-run
picks up where it stopped (e.g. after the Mac slept).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
KEYS = os.path.join(REPO, "data", "kaggle-key")
KAGGLE = os.path.join(REPO, ".venv-qwen", "bin", "kaggle")
PY = os.path.join(REPO, ".venv-qwen", "bin", "python")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(REPO, "runs", "2026_11_10_hnet_qwen_kaggle_t4")
MAX_STEPS = 10000
DATA_SLUG = "vislm-hnet-data"


def log(*a):
    print(time.strftime("%m-%d %H:%M"), *a, flush=True)


def cfg_dir(acct: int) -> str:
    d = os.path.expanduser(f"~/.kaggle/vislm_accounts/{acct}")  # keys stay out of the repo
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, "kaggle.json")
    if not os.path.exists(dst):
        shutil.copy(os.path.join(KEYS, f"kaggle{acct}.json"), dst)
        os.chmod(dst, 0o600)
    return d


def owner(acct: int) -> str:
    return json.load(open(os.path.join(KEYS, f"kaggle{acct}.json")))["username"]


def kg(acct: int, *args, check=True) -> str:
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True,
                       env={**os.environ, "KAGGLE_CONFIG_DIR": cfg_dir(acct)})
    out = r.stdout + r.stderr
    if check and (r.returncode != 0 or "error" in out.lower()):
        raise RuntimeError(f"kaggle {' '.join(args)} (acct {acct}): {out[-500:]}")
    return out


def status(acct: int, slug: str) -> str:
    s = kg(acct, "kernels", "status", f"{owner(acct)}/{slug}", check=False)
    for k in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED"):
        if k in s:
            return k
    return s.strip()[-200:]


def wait_kernel(acct: int, slug: str, poll_s: int = 300) -> str:
    """Wait for a final status. An unknown answer (the Mac losing its network, or no such kernel)
    means poll again; only an hour of them in a row is returned as is."""
    unknown = 0
    while (s := status(acct, slug)) not in ("COMPLETE", "ERROR", "CANCEL"):
        unknown = 0 if s in ("RUNNING", "QUEUED") else unknown + 1
        if unknown * poll_s >= 3600:
            return s
        time.sleep(poll_s)
    return s


def push(acct: int, script: str, slug: str, no_gpu=False, datasets=(), kernels=(), replace=None):
    d = os.path.join(OUT, ".work", f"{slug}_{acct}")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    if replace:  # e.g. ARM = "HF" -> ARM = "Hws"
        src = open(script).read()
        for old, new in replace.items():
            assert src.count(old) == 1, old
            src = src.replace(old, new)
        script = os.path.join(d, "script.py")
        open(script, "w").write(src)
    cmd = [PY, os.path.join(REPO, "setup", "build_kaggle_kernel.py"), script, "--slug", slug, "--out", d,
           "--owner", owner(acct)]
    cmd += ["--no-gpu"] if no_gpu else []
    for x in datasets:
        cmd += ["--dataset", x]
    for x in kernels:
        cmd += ["--kernel-source", x]
    subprocess.run(cmd, check=True, capture_output=True)
    if replace:
        os.remove(script)
    args = ["kernels", "push", "-p", d] + ([] if no_gpu else ["--accelerator", "NvidiaTeslaT4"])
    log(f"push {slug} on {acct} ({owner(acct)}):", kg(acct, *args).strip().splitlines()[-1])


def wait_dataset(acct: int, ref: str, tries: int = 60):
    """A just-created dataset answers 403 for a while before it is processed."""
    for _ in range(tries):
        s = kg(acct, "datasets", "status", ref, check=False)
        if "ready" in s:
            return
        if "error" in s.lower() and "403" not in s:
            raise RuntimeError(f"dataset {ref}: {s}")
        time.sleep(30)
    raise RuntimeError(f"dataset {ref} not ready after {tries * 30}s")


def prepare(accts):
    for a in accts:
        try:
            prepare_one(a)
        except Exception as e:  # keep going with the other accounts
            log(f"acct {a} ({owner(a)}): prepare FAILED: {str(e).splitlines()[0][:300]}")


def prepare_one(a: int):
    env = {**os.environ, "KAGGLE_CONFIG_DIR": cfg_dir(a), "KAGGLE_OWNER": owner(a), "KAGGLE": KAGGLE}
    subprocess.run(["bash", "setup/sync_kaggle_code_dataset.sh"], cwd=REPO, env=env, check=True, capture_output=True)
    wait_dataset(a, f"{owner(a)}/vislm-research-code")
    if status(a, DATA_SLUG) not in ("COMPLETE", "RUNNING", "QUEUED"):
        push(a, os.path.join(HERE, "hnet_data.py"), DATA_SLUG, no_gpu=True)
    log(f"acct {a} ({owner(a)}): code synced, data kernel {status(a, DATA_SLUG)}")


def upload_ckpt(acct: int, arm: str, src: str) -> str:
    """src = a downloaded session output; ship runs/<arm>/{metrics.jsonl,train.log,checkpoints/latest.pt}
    and the Qwen-BPE baseline as <acct>/vislm-hnet-ckpt-<arm>."""
    slug = f"vislm-hnet-ckpt-{arm.lower()}"
    d = os.path.join(OUT, ".work", f"{slug}_{acct}")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, "runs", arm, "checkpoints"))
    for f in os.listdir(os.path.join(src, "runs")):
        if f.endswith(".json"):
            shutil.copy(os.path.join(src, "runs", f), os.path.join(d, "runs", f))
    for f in ("metrics.jsonl", "train.log", "checkpoints/latest.pt"):
        if os.path.exists(os.path.join(src, "runs", arm, f)):
            os.link(os.path.join(src, "runs", arm, f), os.path.join(d, "runs", arm, f))
    ref = f"{owner(acct)}/{slug}"
    json.dump({"title": slug, "id": ref, "licenses": [{"name": "CC0-1.0"}]},
              open(os.path.join(d, "dataset-metadata.json"), "w"))
    if "runs" in kg(acct, "datasets", "files", ref, check=False):
        kg(acct, "datasets", "version", "-p", d, "-m", f"from {os.path.basename(src)}", "--dir-mode", "tar")
    else:
        kg(acct, "datasets", "create", "-p", d, "--dir-mode", "tar")
    wait_dataset(acct, ref)
    log(f"uploaded {src} -> {ref}")
    return ref


def finished(src: str, arm: str) -> bool:
    p = os.path.join(src, "runs", arm, "metrics.jsonl")
    return os.path.exists(p) and any(
        r.get("event") == "done" and r["steps"] >= MAX_STEPS for r in map(json.loads, open(p)))


def retry(f, tries: int = 6, wait_s: int = 600):
    """Retry f() through network/API hiccups; quota errors go straight to the caller."""
    for i in range(tries):
        try:
            return f()
        except (RuntimeError, OSError, subprocess.SubprocessError) as e:
            if "quota" in str(e).lower() or i == tries - 1:
                raise
            log(f"retrying after: {str(e).splitlines()[0][:200]}")
            time.sleep(wait_s)


def has_ckpt(sess, arm: str) -> bool:
    return os.path.exists(os.path.join(sess.get("output", ""), "runs", arm, "checkpoints", "latest.pt"))


def steps(sess, arm: str) -> int:
    """Last logged training step of a downloaded session (its metrics.jsonl carries the earlier ones)."""
    p = os.path.join(sess.get("output", ""), "runs", arm, "metrics.jsonl")
    if not os.path.exists(p):
        return -1
    return max((r["step"] for r in map(json.loads, open(p)) if "step" in r and "event" not in r), default=-1)


def chain(arm: str, accts) -> int:
    """Keep pushing sessions until the arm is done or no account can take one. A session that ends
    without a checkpoint is retried on the next account from the last good one (2 in a row: stop)."""
    out = os.path.join(OUT, arm)
    os.makedirs(out, exist_ok=True)
    state_p = os.path.join(out, "chain_state.json")
    st = json.load(open(state_p)) if os.path.exists(state_p) else {"sessions": [], "skipped": []}
    save = lambda: json.dump(st, open(state_p, "w"), indent=1)  # noqa: E731
    slug = f"vislm-hnet-{arm.lower()}"
    while True:
        k = len(st["sessions"])
        cur = st["sessions"][-1] if st["sessions"] else None
        if cur and cur["state"] == "pushed":
            s = wait_kernel(cur["acct"], slug)
            dst = os.path.join(out, f"session_{k - 1}")
            for _ in range(6):  # the download can die with the network
                shutil.rmtree(dst, ignore_errors=True)
                kg(cur["acct"], "kernels", "output", f"{owner(cur['acct'])}/{slug}", "-p", dst, check=False)
                if s != "COMPLETE" or os.path.exists(os.path.join(dst, "runs", arm, "checkpoints", "latest.pt")):
                    break
                time.sleep(600)
            cur.update(state=s, output=dst, ended=time.strftime("%Y-%m-%d %H:%M"))
            save()
            log(f"{arm} session {k - 1} on {cur['acct']}: {s}, step {steps(cur, arm)}")
            if has_ckpt(cur, arm) and steps(cur, arm) <= cur.get("from_step", -1):
                log(f"{arm}: session {k - 1} did not resume from step {cur['from_step']}; stopping")
                return 1
            continue
        if cur and not has_ckpt(cur, arm):
            log(f"{arm} session {k - 1} ended {cur['state']} without a checkpoint: see {cur['output']}")
            if len(st["sessions"]) >= 2 and not has_ckpt(st["sessions"][-2], arm):
                log(f"{arm}: two sessions in a row failed; stopping")
                return 1
        good = max((s for s in st["sessions"] if has_ckpt(s, arm)), key=lambda s: steps(s, arm), default=None)
        if good and finished(good["output"], arm):
            log(f"{arm}: done")
            return 0
        left = {a: accts.count(a) for a in accts}  # an account listed twice hosts two sessions
        for s in st["sessions"]:
            left[s["acct"]] = left.get(s["acct"], 0) - 1
        todo = [a for a in left if left[a] > 0 and a not in st["skipped"]]
        if not todo:
            log(f"{arm}: out of accounts")
            return 1
        acct = todo[0]
        if wait_kernel(acct, DATA_SLUG, 120) != "COMPLETE":
            log(f"{arm}: data kernel on {acct} not complete, skipping the account")
            st["skipped"].append(acct)
            save()
            continue
        try:
            datasets = [retry(lambda: upload_ckpt(acct, arm, good["output"]))] if good else []
            retry(lambda: push(acct, os.path.join(HERE, "hnet_session.py"), slug, datasets=datasets,
                 kernels=[f"{owner(acct)}/{DATA_SLUG}"], replace={'ARM = "HF"': f'ARM = "{arm}"'}))
        except RuntimeError as e:
            if "quota" not in str(e).lower():
                raise
            log(f"{arm}: acct {acct} out of GPU quota, skipping")
            st["skipped"].append(acct)
            save()
            continue
        st["sessions"].append({"acct": acct, "owner": owner(acct), "state": "pushed",
                               "pushed": time.strftime("%Y-%m-%d %H:%M"),
                               "from_step": steps(good, arm) if good else -1})
        save()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", type=int, nargs="*")
    ap.add_argument("--arm", choices=["HF", "Hws"])
    ap.add_argument("--accounts", type=int, nargs="*")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.prepare:
        prepare(a.prepare)
    if a.arm:
        sys.exit(chain(a.arm, a.accounts))


if __name__ == "__main__":
    main()
