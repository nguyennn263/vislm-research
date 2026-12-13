"""Byte stream for the BLT-on-Qwen testbed: prepared shards (vislm/data.py) -> one flat
uint16 array of BLT byte ids (each document = BOS + utf-8 bytes + 4 + EOS), cached as a
memmap next to the shards so a 5GB run on the RTX box does not need 10GB of RAM.

Batches are random windows drawn from a generator seeded by (seed, step): resuming at
step s replays exactly the batches a non-interrupted run would have seen from s on.

load_teacher_streams builds two streams aligned byte-for-byte with the byte stream, from a
byte-level BPE tokenizer (the teacher's), for H-Net's App. F losses
(vislm/backbones/models/hnet_qwen.py):
  starts  uint8  1 where a byte starts a token (BOS/EOS count as starts) -> boundary BCE;
  emb_ids int32  id of the token the byte belongs to, of the previous token when the byte
                 starts a token, -1 where there is none (BOS, first token of a document)
                 -> embedding-matching L2.
"""
import os
from typing import Iterator, List, Optional, Tuple

import numpy as np
import torch

from vislm.backbones.modules.blt_layers import BOS_ID, EOS_ID, OFFSET
from vislm.data import iter_texts, shard_paths


def _cache_path(data_dir: str, cache_dir: Optional[str]) -> str:
    stamp = sum(os.path.getsize(p) for p in shard_paths(data_dir))
    return os.path.join(cache_dir or data_dir, f"blt_bytes_{stamp}.u16")


def load_byte_stream(data_dir: str, cache_dir: Optional[str] = None) -> np.ndarray:
    path = _cache_path(data_dir, cache_dir)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            for text in iter_texts(data_dir):
                b = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.uint16) + OFFSET
                np.concatenate([[BOS_ID], b, [EOS_ID]]).astype(np.uint16).tofile(f)
        os.replace(tmp, path)
    return np.memmap(path, dtype=np.uint16, mode="r")


def split_stream(stream: np.ndarray, val_fraction: float) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Held-out val = the last val_fraction of the stream (deterministic, as vislm/train.py)."""
    if not val_fraction:
        return stream, None
    cut = int(len(stream) * (1 - val_fraction))
    return stream[:cut], stream[cut:]


def _to_batch(windows, device) -> Tuple[torch.Tensor, torch.Tensor]:
    t = torch.from_numpy(np.stack(windows).astype(np.int64))
    return t[:, :-1].to(device, non_blocking=True), t[:, 1:].to(device, non_blocking=True)


def train_window_starts(stream_len: int, seq_len: int, batch_size: int, seed: int, step: int) -> np.ndarray:
    rng = np.random.default_rng([seed, step])
    return rng.integers(0, stream_len - seq_len - 1, size=batch_size)


def train_batch(stream: np.ndarray, seq_len: int, batch_size: int, seed: int, step: int, device):
    starts = train_window_starts(len(stream), seq_len, batch_size, seed, step)
    return _to_batch([stream[s : s + seq_len + 1] for s in starts], device)


def train_aux_batch(aux: np.ndarray, seq_len: int, batch_size: int, seed: int, step: int, device) -> torch.Tensor:
    """The rows of an aligned per-byte stream (e.g. token starts) for the inputs x of
    train_batch(stream, ...) at the same (seed, step); aux must be as long as stream."""
    starts = train_window_starts(len(aux), seq_len, batch_size, seed, step)
    t = torch.from_numpy(np.stack([aux[s : s + seq_len] for s in starts]).astype(np.int64))
    return t.to(device, non_blocking=True)


def bpe_token_bytes(texts: List[str], tokenizer) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Per text, (starts uint8, ids int32) over its UTF-8 bytes: 1 where a token of `tokenizer`
    starts, and the id of the token each byte belongs to. Byte-level BPE (GPT-2 byte-to-unicode
    alphabet, as Qwen's): each character of a token string stands for exactly one byte."""
    out = []
    for text, ids in zip(texts, tokenizer(texts, add_special_tokens=False)["input_ids"]):
        lengths = [len(t) for t in tokenizer.convert_ids_to_tokens(ids)]
        n = len(text.encode("utf-8"))
        if sum(lengths) != n:
            raise ValueError(f"token byte lengths sum to {sum(lengths)}, text has {n} bytes - "
                             "not a byte-level BPE tokenizer?")
        starts = np.zeros(n, dtype=np.uint8)
        if n:
            starts[np.cumsum([0] + lengths[:-1])] = 1
        out.append((starts, np.repeat(np.asarray(ids, dtype=np.int32), lengths)))
    return out


def teacher_doc_streams(starts: np.ndarray, ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One document's (starts, emb_ids) laid out like the byte stream: BOS + bytes + EOS."""
    s = np.concatenate([[1], starts, [1]]).astype(np.uint8)
    own = np.concatenate([[-1], ids, [-1]]).astype(np.int32)
    prev = np.concatenate([[-1], own[:-1]]).astype(np.int32)
    return s, np.where(s == 1, prev, own).astype(np.int32)


def load_teacher_streams(data_dir: str, tokenizer_name: str, cache_dir: Optional[str] = None,
                         batch_docs: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """(starts uint8, emb_ids int32) memmaps aligned with load_byte_stream(data_dir, cache_dir)."""
    from transformers import AutoTokenizer

    tag = tokenizer_name.replace("/", "_")
    base = _cache_path(data_dir, cache_dir)
    paths = base.replace(".u16", f".starts_{tag}.u8"), base.replace(".u16", f".embids_{tag}.i32")
    if not all(os.path.exists(p) for p in paths):
        tok = AutoTokenizer.from_pretrained(tokenizer_name)
        tmps = [p + ".tmp" for p in paths]

        def flush(fs, texts):
            for starts, ids in bpe_token_bytes(texts, tok):
                s, e = teacher_doc_streams(starts, ids)
                s.tofile(fs[0])
                e.tofile(fs[1])

        with open(tmps[0], "wb") as f0, open(tmps[1], "wb") as f1:
            buf = []
            for text in iter_texts(data_dir):
                buf.append(text)
                if len(buf) == batch_docs:
                    flush((f0, f1), buf)
                    buf = []
            if buf:
                flush((f0, f1), buf)
        for tmp, p in zip(tmps, paths):
            os.replace(tmp, p)
    return np.memmap(paths[0], dtype=np.uint8, mode="r"), np.memmap(paths[1], dtype=np.int32, mode="r")


def val_batches(stream: np.ndarray, seq_len: int, batch_size: int, max_batches: int, device) -> Iterator:
    n_windows = (len(stream) - 1) // seq_len
    for b in range(min(max_batches, n_windows // batch_size)):
        idx = range(b * batch_size, (b + 1) * batch_size)
        yield _to_batch([stream[i * seq_len : i * seq_len + seq_len + 1] for i in idx], device)
