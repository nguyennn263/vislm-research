"""1-stage H-Net around a frozen pretrained Qwen3.5 body: the distillation recipe of the H-Net
paper's App. F (Hwang, Wang, Gu, 2025, arXiv:2507.07955), with Qwen3.5-0.8B-Base in place of
Llama 3.2 3B. Code follows goombalab/hnet @ 3673fe1 (hnet/models/hnet.py, 1-stage):

    bytes -> embedding -> encoder (4 Mamba-2 layers) -> h
    router(h) -> p_t, b_t;  residual = residual_proj(h)                  (fp32, zero init)
    chunk: h[b] -> MLP adapter -> Qwen3.5 decoder layers + final norm (frozen) -> MLP adapter
    dechunk: EMA over chunks with p, back to bytes
    out * STE(c) + residual -> decoder (4 Mamba-2 layers) -> Linear(d, 260)

App. F: "frozen main network initialized from the backbone of Llama 3.2 3B (base) ... 4 Mamba-2
layers without MLPs for both the encoder and decoder ... MLP adapters with hidden dimension
8192 after chunking and right before dechunking". Training losses: next-byte CE + BCE of the
router towards the teacher's token starts (weight 1) + L2 of the post-adapter chunk states to
the teacher's token embeddings (weight 0.02); those two live in hnet_layers.

Encoder/decoder width = Qwen hidden size (1024): the App. F model had 1536 around a 3072 body;
the paper's from-scratch models use 1024 outside. The teacher embedding table is kept, frozen,
only as the target of the L2 loss. p_t depends on h_{t-1}, h_t only, so logits at t depend on
bytes <= t (tests/test_hnet_qwen.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from vislm.backbones.models.blt_qwen import QWEN_BASE, QwenLatentTransformer
from vislm.backbones.modules.blt_layers import BYTE_VOCAB_SIZE, PAD_ID
from vislm.backbones.modules.hnet_layers import (
    Isotropic,
    RoutingModule,
    RoutingOutput,
    SwiGLU,
    chunk,
    dechunk,
    fixed_route,
    init_outer_weights,
    ste,
)


@dataclass
class HNetQwenConfig:
    qwen_name_or_path: str = QWEN_BASE
    n_layers_encoder: int = 4     # "m4"
    n_layers_decoder: int = 4     # "m4"
    adapter_hidden: int = 8192    # App. F


@dataclass
class HNetOutput:
    logits: torch.Tensor          # [bs, L, 260] fp32
    loss: Optional[torch.Tensor]  # next-byte CE (nats)
    route: RoutingOutput
    z_in: torch.Tensor            # [bs, M, D] post-adapter chunk states fed to the main network


class HNetQwen(nn.Module):
    def __init__(self, cfg: HNetQwenConfig, global_model: QwenLatentTransformer,
                 teacher_embed: Optional[nn.Embedding] = None):
        super().__init__()
        self.cfg = cfg
        d = global_model.hidden_size
        self.embeddings = nn.Embedding(BYTE_VOCAB_SIZE, d)
        self.encoder = Isotropic(d, cfg.n_layers_encoder)
        self.routing_module = RoutingModule(d)
        self.residual_proj = nn.Linear(d, d)  # hnet.py: nn.Linear(d, d, dtype=float32), bias kept
        self.adapter_in = SwiGLU(d, cfg.adapter_hidden)
        self.global_model = global_model
        self.adapter_out = SwiGLU(d, cfg.adapter_hidden)
        self.decoder = Isotropic(d, cfg.n_layers_decoder)
        self.lm_head = nn.Linear(d, BYTE_VOCAB_SIZE, bias=False)
        self.teacher_embed = teacher_embed
        if teacher_embed is not None:
            teacher_embed.requires_grad_(False)

        # HNetForCausalLM.init_weights + HNet._init_weights (stage 0: n_residuals = 4 + 4).
        # The adapters are not in the reference code; they get the same Linear rule.
        nn.init.normal_(self.lm_head.weight, std=0.02)
        nn.init.normal_(self.embeddings.weight, std=1.0)
        nn.init.zeros_(self.residual_proj.weight)
        self.residual_proj.weight._no_reinit = True
        init_outer_weights([self.encoder, self.decoder, self.adapter_in, self.adapter_out],
                           n_residuals=self.encoder.height + self.decoder.height)

    @classmethod
    def from_qwen_pretrained(cls, cfg: Optional[HNetQwenConfig] = None, **qwen_kwargs) -> "HNetQwen":
        from transformers import Qwen3_5ForCausalLM

        cfg = cfg or HNetQwenConfig()
        lm = Qwen3_5ForCausalLM.from_pretrained(cfg.qwen_name_or_path, **qwen_kwargs)
        embed = lm.model.embed_tokens  # QwenLatentTransformer drops it from the body
        return cls(cfg, QwenLatentTransformer(lm.model), teacher_embed=embed)

    def forward(self, tokens: torch.Tensor, targets: Optional[torch.Tensor] = None,
                boundary_mask: Optional[torch.Tensor] = None) -> HNetOutput:
        """tokens: [bs, L] byte ids (OFFSET'd). boundary_mask [bs, L] replaces the router with
        fixed cut points (arm H-ws); it must be causal itself."""
        h = self.encoder(self.embeddings(tokens))
        with torch.autocast(h.device.type, enabled=False):  # "do the residual in fp32"
            residual = self.residual_proj(h.float())
        route = self.routing_module(h) if boundary_mask is None else fixed_route(boundary_mask)

        z, _ = chunk(h, route.boundary_mask)
        z_in = self.adapter_in(z)
        z = self.adapter_out(self.global_model(z_in))
        z = dechunk(z, route)

        out = (z.float() * ste(route.selected_probs).unsqueeze(-1) + residual).to(h.dtype)
        logits = self.lm_head(self.decoder(out)).float()

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=PAD_ID)
        return HNetOutput(logits, loss, route, z_in)

    @staticmethod
    def bits_per_byte(loss_nats: torch.Tensor) -> torch.Tensor:
        return loss_nats / math.log(2)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
