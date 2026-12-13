"""Checks for the H-Net-on-Qwen testbed (vislm/backbones/models/hnet_qwen.py, paper App. F)
against the reference semantics of goombalab/hnet @ 3673fe1. Tiny random Qwen3.5 body.
The model tests need CUDA + mamba_ssm (Mamba-2 layers, dechunk kernel); the rest run anywhere.

    PYTHONPATH=. python -m pytest tests/test_hnet_qwen.py -q
"""
import importlib.util

import numpy as np
import pytest
import torch

from vislm.backbones.modules.blt_layers import encode_bytes
from vislm.backbones.modules.hnet_layers import (
    RoutingModule,
    RoutingOutput,
    boundary_bce,
    boundary_mask_from_lengths,
    chunk,
    embedding_match_loss,
    ste,
)
from vislm.byte_data import teacher_doc_streams
from vislm.lr_schedule import get_lr_wsd

GPU = torch.cuda.is_available() and importlib.util.find_spec("mamba_ssm") is not None
needs_gpu = pytest.mark.skipif(not GPU, reason="needs CUDA + mamba_ssm")
TEXT = "Hà Nội là thủ đô của Việt Nam. Người dân nơi đây rất hiếu khách và cần cù."
ATOL = 2e-2  # the dechunk EMA runs in bf16, as in the reference


def tiny_qwen_config(hidden: int = 64):
    from transformers import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        vocab_size=8, hidden_size=hidden, intermediate_size=128, num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=4, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 0], "mrope_interleaved": True},
    )


def tiny_model(seed: int = 0):
    from vislm.backbones.models.blt_qwen import QwenLatentTransformer
    from vislm.backbones.models.hnet_qwen import HNetQwen, HNetQwenConfig

    torch.manual_seed(seed)
    model = HNetQwen(HNetQwenConfig(n_layers_encoder=2, n_layers_decoder=2, adapter_hidden=128),
                     QwenLatentTransformer.from_config(tiny_qwen_config()), teacher_embed=torch.nn.Embedding(8, 64))
    model.global_model.requires_grad_(False)  # App. F: frozen main network
    with torch.no_grad():  # zero-init residual would hide the main-network path from the tests
        model.residual_proj.weight.normal_(std=0.02)
    return model.cuda().eval()


def tokens_of(text: str = TEXT, device="cuda") -> torch.Tensor:
    return torch.tensor([encode_bytes(text, add_eos=False)], device=device)


def route_from(p: torch.Tensor) -> RoutingOutput:
    mask = p > 0.5
    return RoutingOutput(p, mask, torch.where(mask, p, 1 - p))


# --- pieces that run anywhere ---------------------------------------------------------------
def test_router_identity_init_first_forced():
    r = RoutingModule(4)
    h = torch.tensor([[[1.0, 0, 0, 0], [1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, -1.0, 0, 0]]])
    out = r(h)
    # identical neighbours -> p = 0; orthogonal -> 0.5 (tie: not a boundary); opposite -> 1
    assert torch.allclose(out.boundary_prob[0], torch.tensor([1.0, 0.0, 0.5, 1.0]))
    assert out.boundary_mask[0].tolist() == [True, False, False, True]


def test_chunk_keeps_boundary_states_in_order():
    mask = torch.tensor([[True, False, True, False, False, True], [True, True, False, False, False, False]])
    z, valid = chunk(torch.arange(12, dtype=torch.float32).view(2, 6, 1), mask)
    assert z[0, :, 0].tolist() == [0, 2, 5] and valid.tolist() == [[True] * 3, [True, True, False]]


def test_ste_is_one_forward_identity_backward():
    c = torch.tensor([0.6, 0.9, 0.51], requires_grad=True)
    v = torch.tensor([2.0, -1.0, 3.0])
    out = ste(c) * v
    assert torch.equal(out.detach(), v)
    out.sum().backward()
    assert torch.equal(c.grad, v)


def test_boundary_bce_matches_torch():
    p = torch.tensor([[1.0, 0.2, 0.7, 0.5]])
    y = torch.tensor([[1, 0, 1, 0]])
    ref = torch.nn.functional.binary_cross_entropy(p.clamp(1e-4, 1 - 1e-4), y.float())
    assert torch.allclose(boundary_bce(route_from(p), y), ref)


def test_embedding_match_uses_boundary_positions_and_skips_missing_targets():
    embed = torch.nn.Embedding(5, 3)
    mask = torch.tensor([[True, False, True, True]])
    ids = torch.tensor([[-1, 4, 2, 3]])            # first chunk has no target
    z_in = torch.randn(1, 3, 3)
    expected = torch.nn.functional.mse_loss(z_in[0, 1:], embed(torch.tensor([2, 3])))
    assert torch.allclose(embedding_match_loss(z_in, mask, ids, embed), expected)


def test_teacher_streams_layout():
    """Tokens [ab][c] -> BOS a b c EOS: starts 1 1 0 1 1; embedding target = own token, or the
    previous token at a token start; none at BOS and at the first token."""
    s, e = teacher_doc_streams(np.array([1, 0, 1], np.uint8), np.array([7, 7, 9], np.int32))
    assert s.tolist() == [1, 1, 0, 1, 1]
    assert e.tolist() == [-1, -1, 7, 7, 9]


def test_wsd_schedule():
    lr = [get_lr_wsd(s, 100) for s in range(100)]
    assert lr[0] == 0.1 and lr[9] == 1.0 and lr[79] == 1.0
    assert lr[80] == 1.0 and 0 < lr[99] < 0.25 and all(a >= b for a, b in zip(lr[80:], lr[81:]))


def test_fixed_whitespace_boundaries_are_syllable_starts():
    from vislm.backbones.modules.blt_patcher import whitespace_patch_lengths

    x = tokens_of("Ông ấy nói tiếng Việt.", device="cpu")
    mask = boundary_mask_from_lengths(whitespace_patch_lengths(x, include_next_token=False), x.shape[1])
    raw = bytes(b - 4 for b in x[0, 1:].tolist())
    starts = [i - 1 for i in mask[0].nonzero().flatten().tolist() if i > 0]
    pieces = [raw[s:e].decode("utf-8") for s, e in zip(starts, starts[1:] + [len(raw)])]
    assert mask[0, 0] and pieces == ["Ông ", "ấy ", "nói ", "tiếng ", "Việt."]


# --- GPU: dechunk kernel and the full model -------------------------------------------------
@needs_gpu
def test_dechunk_matches_ema_recurrence_and_plugs_back():
    from vislm.backbones.modules.hnet_layers import dechunk

    torch.manual_seed(0)
    mask = torch.tensor([[True, False, True, True, False, True, False, False]], device="cuda")
    p = torch.where(mask, torch.rand(1, 8, device="cuda") * 0.5 + 0.5, torch.rand(1, 8, device="cuda") * 0.5)
    p[0, 0] = 1.0
    z = torch.randn(1, 4, 64, device="cuda")
    out = dechunk(z, route_from(p))
    P = p[mask].clamp(1e-4, 1 - 1e-4)
    prev, ref = torch.zeros(64, device="cuda"), []
    for j in range(4):
        prev = P[j] * z[0, j] + (1 - P[j]) * prev
        ref.append(prev)
    ref = torch.stack(ref)[mask[0].long().cumsum(-1) - 1]
    assert torch.allclose(out[0], ref, atol=ATOL, rtol=2e-2)


@needs_gpu
def test_logits_are_causal():
    model = tiny_model()
    x = tokens_of()
    with torch.no_grad():
        base = model(x).logits
        for p in (5, 20, 40):
            y = x.clone()
            y[0, p + 1 :] = torch.randint(4, 260, (y.shape[1] - p - 1,), device="cuda")
            assert torch.allclose(model(y).logits[0, : p + 1], base[0, : p + 1], atol=ATOL), p


@needs_gpu
def test_batch_rows_are_independent():
    model = tiny_model()
    a, b = tokens_of(), tokens_of(TEXT[::-1])
    n = min(a.shape[1], b.shape[1])
    with torch.no_grad():
        out = model(torch.cat([a[:, :n], b[:, :n]])).logits
        for i, row in enumerate((a[:, :n], b[:, :n])):
            assert torch.allclose(out[i], model(row).logits[0], atol=ATOL)


@needs_gpu
def test_gradients_reach_byte_modules_not_frozen_body():
    model = tiny_model().train()
    x = tokens_of()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x[:, :-1], targets=x[:, 1:])
        starts = torch.zeros_like(x[:, :-1])
        starts[:, ::5] = 1
        ids = torch.randint(0, 8, x[:, :-1].shape, device="cuda")
        loss = (out.loss + boundary_bce(out.route, starts)
                + 0.02 * embedding_match_loss(out.z_in, out.route.boundary_mask, ids, model.teacher_embed))
    loss.backward()
    params = dict(model.named_parameters())
    for name in ("routing_module.q_proj_layer.weight", "embeddings.weight", "encoder.layers.0.mixer.in_proj.weight",
                 "adapter_in.fc1.weight", "adapter_out.fc2.weight", "residual_proj.weight", "lm_head.weight"):
        g = params[name].grad
        assert g is not None and g.abs().sum() > 0, name
    assert all(p.grad is None for n, p in params.items() if n.startswith(("global_model.", "teacher_embed.")))


@needs_gpu
@pytest.mark.parametrize("text", ["a", "ab"])
def test_short_inputs(text):
    # length >= 2: causal_conv1d (the reference's Mamba-2 path) rejects a length-1 row
    model = tiny_model()
    with torch.no_grad():
        out = model(tokens_of(text))
    assert out.logits.shape[1] == len(text.encode()) + 1 and out.route.boundary_mask[0, 0]


@needs_gpu
def test_fixed_boundaries_replace_router_and_stay_causal():
    from vislm.backbones.modules.blt_patcher import whitespace_patch_lengths

    model = tiny_model()
    fixed = lambda t: boundary_mask_from_lengths(whitespace_patch_lengths(t, include_next_token=False), t.shape[1])  # noqa: E731
    x = tokens_of()
    with torch.no_grad():
        out = model(x, boundary_mask=fixed(x))
        assert torch.equal(out.route.boundary_mask, fixed(x))
        for p in (5, 30):
            y = x.clone()
            y[0, p + 1 :] = 32 + 4  # all spaces after p: different cut points after p
            got = model(y, boundary_mask=fixed(y)).logits[0, : p + 1]
            assert torch.allclose(got, out.logits[0, : p + 1], atol=ATOL), p
