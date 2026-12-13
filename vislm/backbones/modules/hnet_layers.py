"""H-Net dynamic chunking (Hwang, Wang, Gu, 2025, arXiv:2507.07955) for the H-Net-on-Qwen
testbed (vislm/backbones/models/hnet_qwen.py).

Ported from goombalab/hnet @ 3673fe1 (MIT): hnet/modules/dc.py (RoutingModule, ChunkLayer,
DeChunkLayer), hnet/models/hnet.py (STE), hnet/modules/isotropic.py + block.py (the "m4"
encoder/decoder), hnet/modules/mlp.py (SwiGLU). The reference is named next to each piece.
The two auxiliary losses are the paper's App. F (distilling a token-level model). Needs
mamba_ssm (GPU) for the Mamba-2 layers and the dechunk EMA kernel.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# --- Routing (dc.RoutingModule) ------------------------------------------------------------
@dataclass
class RoutingOutput:
    boundary_prob: torch.Tensor   # [bs, L]  p_t
    boundary_mask: torch.Tensor   # [bs, L]  b_t (True = byte t starts a chunk)
    selected_probs: torch.Tensor  # [bs, L]  c_t = p_t if b_t else 1 - p_t


class RoutingModule(nn.Module):
    """p_t = (1 - cos(W_q h_{t-1}, W_k h_t)) / 2, p_0 = 1, b_t = argmax(1 - p_t, p_t) (ties go
    to "no boundary"). W_q, W_k start as identity."""

    def __init__(self, d_model: int):
        super().__init__()
        self.q_proj_layer = nn.Linear(d_model, d_model, bias=False)
        self.k_proj_layer = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            self.q_proj_layer.weight.copy_(torch.eye(d_model))
            self.k_proj_layer.weight.copy_(torch.eye(d_model))
        self.q_proj_layer.weight._no_reinit = True
        self.k_proj_layer.weight._no_reinit = True

    def forward(self, h: torch.Tensor) -> RoutingOutput:
        cos = torch.einsum(
            "bld,bld->bl",
            F.normalize(self.q_proj_layer(h[:, :-1]), dim=-1),
            F.normalize(self.k_proj_layer(h[:, 1:]), dim=-1),
        )
        p = torch.clamp((1 - cos) / 2, min=0.0, max=1.0)
        p = F.pad(p, (1, 0), value=1.0)
        mask = torch.stack((1 - p, p), dim=-1).argmax(-1) == 1
        selected = torch.where(mask, p, 1 - p)
        return RoutingOutput(p, mask, selected)


def fixed_route(boundary_mask: torch.Tensor) -> RoutingOutput:
    """Externally given boundaries (arm H-ws, the paper's "H-Net (space)" baseline): p = b, so
    the EMA passes each chunk through unchanged and STE(c) = 1. No router."""
    p = boundary_mask.float()
    return RoutingOutput(p, boundary_mask, torch.ones_like(p))


def boundary_mask_from_lengths(patch_lengths: torch.Tensor, seq_len: int) -> torch.Tensor:
    """[bs, P] right-zero-padded patch lengths (include_next_token=False) -> [bs, L] mask
    with True at every patch start."""
    starts = torch.cat([patch_lengths.new_zeros(patch_lengths.shape[0], 1), patch_lengths.cumsum(-1)[:, :-1]], -1)
    mask = torch.zeros(patch_lengths.shape[0], seq_len + 1, dtype=torch.bool, device=patch_lengths.device)
    mask.scatter_(1, starts.clamp(max=seq_len), True)
    return mask[:, :seq_len]


# --- Chunk / dechunk (dc.ChunkLayer, dc.DeChunkLayer, unpacked "mask" mode) -----------------
def _boundary_order(mask: torch.Tensor) -> torch.Tensor:
    L = mask.shape[1]
    key = torch.arange(L, device=mask.device).unsqueeze(0) + (~mask).long() * L
    return torch.argsort(key, dim=1)


def chunk(h: torch.Tensor, mask: torch.Tensor):
    """[bs, L, D] -> the states at boundary positions [bs, M, D] (right-padded) and the
    [bs, M] validity mask."""
    n = mask.sum(-1)
    m = int(n.max())
    idx = _boundary_order(mask)[:, :m]
    out = torch.gather(h, 1, idx.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
    valid = torch.arange(m, device=h.device).unsqueeze(0) < n.unsqueeze(-1)
    return out, valid


def dechunk(z: torch.Tensor, route: RoutingOutput, block_size: int = 256, headdim: int = 32) -> torch.Tensor:
    """EMA zbar_j = P_j z_j + (1 - P_j) zbar_{j-1} over chunks (Mamba-2 chunk-scan kernel with
    dt = -log(1 - P), A = -1, B = P, C = 1, in bf16 as the reference), then every byte gets the
    smoothed state of the chunk it belongs to."""
    from einops import rearrange, repeat
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

    mask = route.boundary_mask
    bsz, m, d = z.shape
    p = torch.clamp(route.boundary_prob.float(), min=1e-4, max=1 - 1e-4)
    p = torch.gather(p, 1, _boundary_order(mask)[:, :m])
    dt = torch.log(1 / (1 - p)).to(torch.bfloat16)
    x = (z / dt[..., None]).to(torch.bfloat16)
    A = -torch.ones(d // headdim, device=z.device, dtype=torch.float32)
    b = p.to(torch.bfloat16)
    out = mamba_chunk_scan_combined(
        rearrange(x, "b l (h p) -> b l h p", p=headdim),
        repeat(dt, "b l -> b l h", h=d // headdim),
        A,
        rearrange(b, "b l -> b l 1 1"),
        rearrange(torch.ones_like(b), "b l -> b l 1 1"),
        chunk_size=block_size,
    )
    out = rearrange(out, "b l h p -> b l (h p)")
    plug_back = mask.long().cumsum(-1) - 1
    return torch.gather(out, 1, plug_back.unsqueeze(-1).expand(-1, -1, d)).to(z.dtype)


class _STE(torch.autograd.Function):
    """hnet.STE: forward 1, backward identity."""

    @staticmethod
    def forward(ctx, x):
        return torch.ones_like(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


def ste(x: torch.Tensor) -> torch.Tensor:
    return _STE.apply(x)


# --- Auxiliary losses of App. F --------------------------------------------------------------
def boundary_bce(route: RoutingOutput, token_starts: torch.Tensor) -> torch.Tensor:
    """App. F loss 1: BCE between p_t and "byte t starts a token of the teacher's tokenizer",
    weight 1 (same as the next-byte loss)."""
    p = torch.clamp(route.boundary_prob.float(), min=1e-4, max=1 - 1e-4)
    y = token_starts.float()
    # written out: F.binary_cross_entropy refuses to run under autocast
    return -(y * p.log() + (1 - y) * (1 - p).log()).mean()


def embedding_match_loss(z_in: torch.Tensor, boundary_mask: torch.Tensor, target_ids: torch.Tensor,
                         embed: nn.Embedding) -> torch.Tensor:
    """App. F loss 2: L2 between the post-adapter state passed into the main network at byte t
    and the teacher's embedding of the token byte t belongs to (of the previous token when t
    starts a token; target_ids holds that id, -1 = no target). Weight 0.02 in the paper.
    z_in [bs, M, D] are the chunk states in order, boundary_mask [bs, L], target_ids [bs, L]."""
    m = z_in.shape[1]
    ids = torch.gather(target_ids, 1, _boundary_order(boundary_mask)[:, :m])
    n = boundary_mask.sum(-1, keepdim=True)
    keep = (torch.arange(m, device=ids.device).unsqueeze(0) < n) & (ids >= 0)
    if not keep.any():
        return z_in.sum() * 0
    target = embed(ids[keep]).float()
    return F.mse_loss(z_in[keep].float(), target)


# --- Encoder / decoder: Isotropic "m4" (isotropic.py, block.py) --------------------------------
class _Mamba2Block(nn.Module):
    """block.Block with arch "m": pre-norm RMSNorm + Mamba-2 mixer, no MLP, residual in fp32."""

    def __init__(self, d_model: int, layer_idx: int, d_state: int = 128, d_conv: int = 4,
                 expand: int = 2, chunk_size: int = 256):
        super().__init__()
        from mamba_ssm.modules.mamba2 import Mamba2

        self.norm1 = nn.RMSNorm(d_model, eps=1e-5)
        self.mixer = Mamba2(d_model, d_state=d_state, d_conv=d_conv, expand=expand,
                            chunk_size=chunk_size, layer_idx=layer_idx)

    def forward(self, x):
        return x.float() + self.mixer(self.norm1(x))


class Isotropic(nn.Module):
    """n Mamba-2 layers + a final RMSNorm ("norm balance", paper §2.3). ssm_cfg of the
    reference configs: d_state 128, d_conv 4, expand 2, chunk_size 256."""

    def __init__(self, d_model: int, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList(_Mamba2Block(d_model, i) for i in range(n_layers))
        self.rmsnorm = nn.RMSNorm(d_model, eps=1e-5)
        self.height = n_layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.rmsnorm(x)


class SwiGLU(nn.Module):
    """mlp.SwiGLU (d_intermediate rounded up to a multiple of 128, no bias). Used as the App. F
    adapters before and after the main network."""

    def __init__(self, d_model: int, d_intermediate: int, multiple_of: int = 128):
        super().__init__()
        d_intermediate = (d_intermediate + multiple_of - 1) // multiple_of * multiple_of
        self.fc1 = nn.Linear(d_model, 2 * d_intermediate, bias=False)
        self.fc2 = nn.Linear(d_intermediate, d_model, bias=False)

    def forward(self, x):
        y, gate = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * y)


def init_outer_weights(modules, n_residuals: int, initializer_range: float = 0.02) -> None:
    """HNet._init_weights for the outer stage: every Linear ~ N(0, 0.02) except out_proj/fc2
    ~ N(0, 0.02 / sqrt(n_residuals)); weights marked _no_reinit are kept."""
    for module in modules:
        for name, m in module.named_modules():
            if isinstance(m, nn.Linear) and not getattr(m.weight, "_no_reinit", False):
                residual_out = "out_proj" in name or "fc2" in name
                std = initializer_range / n_residuals ** 0.5 if residual_out else initializer_range
                nn.init.normal_(m.weight, mean=0.0, std=std)
