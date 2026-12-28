#!/usr/bin/env python3
"""DASH + DMTP + DFly2 + SlimSpec Streaming Tier C Trainer for RTX 4080 SUPER (VRAM-guarded).

Implements:
1. Exact 1-to-1 `CHNCFEAT` v1 teacher-conditioned training matching live Blackwell `record_dash_draft`:
   - Real frozen Heretic `tok_embeddings.weight` on CPU (`embed_va` parity)
   - Real native MTP `h_mtp [3072]` + `T1` (DMTP dual-anchor initiation)
   - Real target DFly2 DSA KV latents `[3, L, 544]` (layers `[1, 4, 7]`, sliced `[:, :A, :]` per anchor)
   - Real target DASH GDP recurrent states `S [3, 24, 64, 128]` (layers `[7, 18, 30]`, post-`(A-1)`)
   - Exact DASH top-64 renormalized KL/CE loss (`arXiv:2612.38234` §3.2) over full 262,144 vocab
     without materializing `[B, K, 262K]`, with exponential slot decay `w_k = exp(-k/7)`.
2. Muon (2D backbone matrices, 5-step Newton-Schulz, momentum 0.95) + AdamW (1D / SlimSpec head).
3. Strict `sub05` RTX 4080 SUPER VRAM safety guard (`nvidia-smi` free check, never OOMs desktop/client).
4. Rolling-shard streaming (`--stream-dir` + `--delete-consumed` + `--resume`) for 150M-token Tier C
   within `< 100 GiB` active disk, plus held-out validation (`val_loss`, per-slot `s2..s15` `top1/top5`,
   per-domain + overall exact simulated greedy acceptance length `tau_dmtp_e2e` & `tau_draft_only`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .model_dash_dmtp import (
        DashDmtpConfig,
        DashDmtpDraftModel,
        SlimSpecLmHead,
        dequantize_dsa_kv_rows,
    )
    from .pack_dash_nvfp4 import pack_checkpoint_to_dashbin, verify_dashbin_file
    from .teacher_dump_client import (
        FLAG_ALL,
        ChncFeatRecord,
        TeacherFeatureShardReader,
        encode_synthetic_chncfeat,
        parse_chncfeat,
    )
except ImportError:
    from model_dash_dmtp import (
        DashDmtpConfig,
        DashDmtpDraftModel,
        SlimSpecLmHead,
        dequantize_dsa_kv_rows,
    )
    from pack_dash_nvfp4 import pack_checkpoint_to_dashbin, verify_dashbin_file
    from teacher_dump_client import (
        FLAG_ALL,
        ChncFeatRecord,
        TeacherFeatureShardReader,
        encode_synthetic_chncfeat,
        parse_chncfeat,
    )


# ---------------------------------------------------------------------------
# Strict `sub05` VRAM Safety Guard
# ---------------------------------------------------------------------------
def query_gpu_vram_mib() -> Tuple[int, int, int]:
    """Return `(free_mib, used_mib, total_mib)` via `nvidia-smi`."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        line = out.splitlines()[0]
        free_m, used_m, tot_m = (int(x.strip()) for x in line.split(","))
        return free_m, used_m, tot_m
    except Exception:
        return 0, 0, 0


def apply_vram_safety_guard(
    device: torch.device,
    batch_size: int,
    grad_accum: int,
    min_headroom_mib: int = 1024,
) -> Tuple[int, int, int]:
    """Check `nvidia-smi` free VRAM and cap PyTorch memory/batch so `sub05` NEVER OOMs."""
    if device.type != "cuda":
        return batch_size, grad_accum, 32768
    free_m, used_m, tot_m = query_gpu_vram_mib()
    print(
        f"[vram-guard] sub05 GPU: free={free_m} MiB, used={used_m} MiB, total={tot_m} MiB",
        flush=True,
    )
    if tot_m <= 0:
        return batch_size, grad_accum, 16384

    if free_m < 3800:
        raise RuntimeError(
            f"[vram-guard] ABORT: only {free_m} MiB free VRAM (< 3800 MiB safe minimum for training)!"
        )

    eff_batch = batch_size * grad_accum
    vocab_chunk = 65536
    if free_m < 6500:
        # Tight VRAM mode (e.g. nfa-dev-client active using ~7-10 GiB -> ~4.5-6.0 GiB free)
        new_bs = 1
        new_ga = max(1, eff_batch)
        vocab_chunk = 32768
        cap_mib = max(3600, free_m - min_headroom_mib)
        frac = min(0.88, max(0.22, cap_mib / float(tot_m)))
        torch.cuda.set_per_process_memory_fraction(frac, device=device.index or 0)
        print(
            f"[vram-guard] TIGHT mode (free={free_m} MiB < 6500 MiB): "
            f"cap={cap_mib} MiB (frac={frac:.3f}), batch_size={new_bs}, grad_accum={new_ga}, vocab_chunk={vocab_chunk}",
            flush=True,
        )
        return new_bs, new_ga, vocab_chunk

    cap_mib = max(6000, free_m - min_headroom_mib)
    frac = min(0.90, cap_mib / float(tot_m))
    torch.cuda.set_per_process_memory_fraction(frac, device=device)
    print(
        f"[vram-guard] STANDARD mode (free={free_m} MiB): "
        f"cap={cap_mib} MiB (frac={frac:.3f}), batch_size={batch_size}, grad_accum={grad_accum}",
        flush=True,
    )
    return batch_size, grad_accum, vocab_chunk


# ---------------------------------------------------------------------------
# Unbiased BF16 Stochastic Rounding + Moonlight-Scaled Muon + AdamW-BF16-SR
# ---------------------------------------------------------------------------
@torch.no_grad()
def bf16_stochastic_copy_(dst_bf16: torch.Tensor, src_f32: torch.Tensor, chunk_elems: int = 4_194_304) -> None:
    """Exact unbiased IEEE-754 BF16 stochastic rounding in 16 MiB chunks (0 persistent VRAM, <32 MiB peak!)."""
    if dst_bf16.dtype != torch.bfloat16:
        dst_bf16.copy_(src_f32.to(dst_bf16.dtype))
        return
    dst_flat = dst_bf16.view(-1)
    src_flat = src_f32.contiguous().view(-1)
    n = src_flat.numel()
    for s in range(0, n, chunk_elems):
        e = min(s + chunk_elems, n)
        xi = src_flat[s:e].view(torch.int32)
        rand = torch.randint(0, 1 << 16, xi.shape, device=xi.device, dtype=torch.int32)
        sign = xi & (-2147483648)
        mag = xi & 0x7FFFFFFF
        is_finite = mag < 0x7F800000
        mag_sr = ((mag + rand) & 0x7FFF0000).clamp(max=0x7F7F0000)
        out_i32 = torch.where(is_finite, sign | mag_sr, xi)
        dst_flat[s:e].copy_(out_i32.view(torch.float32).to(torch.bfloat16))


@torch.no_grad()
def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz iteration with (a=2.0, b=-1.5, c=0.5) (DASH / DFly2 / Soft-MTP)."""
    assert g.ndim == 2
    a, b, c = 2.0, -1.5, 0.5
    x = g.to(torch.bfloat16)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x


class Muon(torch.optim.Optimizer):
    """Muon optimizer for 2D hidden matrices (Moonlight RMS scaling + unbiased BF16 SR)."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 1e-4,
        ns_steps: int = 5,
        nesterov: bool = True,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            nesterov=nesterov,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            nesterov = group["nesterov"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                u = g.add(buf, alpha=beta) if nesterov else buf
                p.grad = None
                del g
                orth = zeropower_via_newtonschulz5(u, steps=ns_steps).float()
                del u
                # Exact Moonlight / DASH RMS-matched scaling: elementwise RMS(orth * scale) == 0.2
                scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                pf = p.float()
                if wd != 0.0:
                    pf.mul_(1.0 - lr * wd)
                pf.add_(orth, alpha=-lr * scale)
                del orth
                bf16_stochastic_copy_(p, pf)
                del pf
        return loss


class AdamWBF16SR(torch.optim.Optimizer):
    """Memory-lean AdamW with unbiased BF16 stochastic rounding (0 underflow, 0 FP32 master copy)."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 5e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                p.grad = None
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16 if p.dtype == torch.bfloat16 else torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.bfloat16 if p.dtype == torch.bfloat16 else torch.float32)
                state["step"] += 1
                step = state["step"]

                m = state["exp_avg"].float().mul_(b1).add_(g, alpha=1.0 - b1)
                v = state["exp_avg_sq"].float().mul_(b2).addcmul_(g, g, value=1.0 - b2)
                bf16_stochastic_copy_(state["exp_avg"], m)
                bf16_stochastic_copy_(state["exp_avg_sq"], v)

                bc1 = 1.0 - b1**step
                bc2 = 1.0 - b2**step
                step_size = lr / bc1
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)

                pf = p.float()
                if wd != 0.0 and p.ndim >= 2:
                    pf.mul_(1.0 - lr * wd)
                pf.addcdiv_(m, denom, value=-step_size)
                bf16_stochastic_copy_(p, pf)
        return loss


# ---------------------------------------------------------------------------
# Zero-Logit-Materialization Chunked Losses (Soft-MTP & DASH Top-64 KL)
# ---------------------------------------------------------------------------
def chunked_linear_ce(
    h: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_tokens: int = 128,
) -> torch.Tensor:
    """Exact cross-entropy `CE(h @ weight.T, targets)` in token chunks (no [N, 262K] blowup)."""
    h_flat = h.reshape(-1, h.shape[-1])
    t_flat = targets.reshape(-1).long()
    n = h_flat.shape[0]
    total_loss = torch.zeros((), device=h.device, dtype=torch.float32)
    for start in range(0, n, chunk_tokens):
        end = min(start + chunk_tokens, n)
        logits = F.linear(h_flat[start:end].float(), weight.float())
        total_loss = total_loss + F.cross_entropy(logits, t_flat[start:end], reduction="sum")
    return total_loss / max(1, n)


def soft_mtp_kl_loss(
    teacher_h0: torch.Tensor,
    draft_h_list: List[torch.Tensor],
    targets: torch.Tensor,
    shared_lm_head_weight: torch.Tensor,
    slot_weights: Optional[List[float]] = None,
    chunk_tokens: int = 128,
) -> torch.Tensor:
    """Soft-MTP (arXiv:2610.38331 Alg. 1): Zero-logit-materialization exact KL distillation."""
    bsz, seq_t, _ = teacher_h0.shape
    num_k = len(draft_h_list)
    if slot_weights is None:
        slot_weights = [math.exp(-k / 7.0) for k in range(1, num_k + 1)]
        norm = sum(slot_weights)
        slot_weights = [w / norm for w in slot_weights]

    loss_draft = torch.zeros((), device=teacher_h0.device, dtype=torch.float32)
    h0_aug = teacher_h0.detach().clone()
    for idx, hk in enumerate(draft_h_list):
        k = idx + 1
        wk = slot_weights[idx]
        loss_draft = loss_draft + wk * chunked_linear_ce(
            hk, shared_lm_head_weight, targets[:, k:], chunk_tokens=chunk_tokens
        )
        sk = wk * (seq_t / (seq_t - k))
        pad_left = torch.zeros(bsz, k, hk.shape[-1], device=hk.device, dtype=hk.dtype)
        delta_k = torch.cat([pad_left, sk * (hk.detach() - hk)], dim=1)
        h0_aug = h0_aug + delta_k

    loss_ntp = chunked_linear_ce(h0_aug, shared_lm_head_weight, targets, chunk_tokens=chunk_tokens)
    return loss_ntp + loss_draft


@torch.no_grad()
def quantize_lm_head_per_row_i8(w_bf16: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact per-row symmetric INT8 quantization matching live NemoChonk `lm_head` (`769 MiB` VRAM)."""
    v, d = w_bf16.shape
    w_i8 = torch.empty((v, d), dtype=torch.int8, device=device)
    w_sc = torch.empty((v,), dtype=torch.float32, device=device)
    chunk = 32768
    for s in range(0, v, chunk):
        e = min(s + chunk, v)
        wf = w_bf16[s:e].to(device=device, dtype=torch.float32)
        amax = wf.abs().amax(dim=-1).clamp(min=1e-8)
        sc = amax / 127.0
        q = torch.clamp(torch.round(wf / sc.unsqueeze(-1)), -127, 127).to(torch.int8)
        w_i8[s:e] = q
        w_sc[s:e] = sc
    return w_i8, w_sc


def _dequant_lm_chunk(
    w_lm_head: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    start: int,
    end: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    wc = w_lm_head[start:end]
    if w_scale is None:
        return wc.to(dtype)
    return (wc.to(dtype) * w_scale[start:end].to(dtype).unsqueeze(-1))


class _FrozenExactTop64KLFn(torch.autograd.Function):
    """Exact full-262K top-64 KL/CE loss against a FROZEN `[V, d]` BF16 or INT8 lm_head (0 act VRAM)."""

    @staticmethod
    def forward(
        ctx,
        h_draft: torch.Tensor,             # [B, K, d]
        w_lm_head: torch.Tensor,           # [V, d] frozen (bf16/fp32/int8)
        w_scale: Optional[torch.Tensor],   # [V] f32 if int8 else None
        top64_ids: torch.Tensor,           # [B, K, 64] int32/int64
        top64_logits: torch.Tensor,        # [B, K, 64] f16/f32
        slot_decay_tau: float,
        temperature: float,
        vocab_chunk: int,
    ) -> torch.Tensor:
        bsz, k_slots, d = h_draft.shape
        vocab_size = w_lm_head.shape[0]
        comp_dtype = torch.bfloat16 if w_scale is not None else w_lm_head.dtype
        h_mat = h_draft.detach().reshape(-1, d).to(comp_dtype)  # [N, d]
        h_f32 = h_draft.detach().float()  # [B, K, d]

        # 1. Exact full-vocab logsumexp in chunks
        lse = None
        for start in range(0, vocab_size, vocab_chunk):
            end = min(start + vocab_chunk, vocab_size)
            wc = _dequant_lm_chunk(w_lm_head, w_scale, start, end, comp_dtype)
            logits_c = F.linear(h_mat, wc).float()  # [N, C]
            lse_c = torch.logsumexp(logits_c, dim=-1)
            lse = lse_c if lse is None else torch.logaddexp(lse, lse_c)
        assert lse is not None
        lse_bk = lse.view(bsz, k_slots)  # [B, K]

        # 2. Exact teacher top-64 target term
        safe_ids = top64_ids.long().clamp(0, vocab_size - 1)
        w_top = F.embedding(safe_ids, w_lm_head).float()  # [B, K, 64, d]
        if w_scale is not None:
            sc_top = F.embedding(safe_ids, w_scale.unsqueeze(-1)).float()  # [B, K, 64, 1]
            w_top = w_top * sc_top
        s_top = torch.einsum("bkd,bkcd->bkc", h_f32, w_top)  # [B, K, 64]
        tl = torch.nan_to_num(top64_logits.float(), nan=-1e4, neginf=-1e4, posinf=1e4).clamp(min=-1e4)
        p_t = F.softmax(tl / temperature, dim=-1)  # [B, K, 64]

        ce_per_slot = lse_bk - (p_t * s_top).sum(dim=-1)  # [B, K]
        slot_idx = torch.arange(k_slots, device=h_draft.device, dtype=torch.float32)
        w_slot = torch.exp(-slot_idx / slot_decay_tau)
        w_slot = w_slot / w_slot.sum()
        loss = (ce_per_slot.mean(dim=0) * w_slot).sum()

        e_teacher = torch.einsum("bkc,bkcd->bkd", p_t, w_top).reshape(-1, d)  # [N, d] fp32

        ctx.save_for_backward(h_mat, w_lm_head, w_scale, lse, e_teacher, w_slot)
        ctx.bsz = bsz
        ctx.k_slots = k_slots
        ctx.vocab_chunk = vocab_chunk
        ctx.orig_dtype = h_draft.dtype
        ctx.comp_dtype = comp_dtype
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        h_mat, w_lm_head, w_scale, lse, e_teacher, w_slot = ctx.saved_tensors
        bsz, k_slots = ctx.bsz, ctx.k_slots
        vocab_chunk = ctx.vocab_chunk
        vocab_size, d = w_lm_head.shape
        comp_dtype = ctx.comp_dtype

        e_student = torch.zeros((h_mat.shape[0], d), device=h_mat.device, dtype=torch.float32)
        for start in range(0, vocab_size, vocab_chunk):
            end = min(start + vocab_chunk, vocab_size)
            wc = _dequant_lm_chunk(w_lm_head, w_scale, start, end, comp_dtype)
            logits_c = F.linear(h_mat, wc).float()  # [N, C]
            probs_c = torch.exp(logits_c - lse.unsqueeze(-1)).to(comp_dtype)  # [N, C]
            e_student.add_((probs_c @ wc).float())

        grad_h = (e_student - e_teacher).view(bsz, k_slots, d)
        scale = (grad_output.float() * w_slot / float(bsz)).view(1, k_slots, 1)
        grad_h = (grad_h * scale).to(ctx.orig_dtype)
        return grad_h, None, None, None, None, None, None, None


def frozen_exact_top64_kl_loss(
    h_draft: torch.Tensor,
    w_lm_head: torch.Tensor,
    top64_ids: torch.Tensor,
    top64_logits: torch.Tensor,
    slot_decay_tau: float = 7.0,
    temperature: float = 1.0,
    vocab_chunk: int = 32768,
    w_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return _FrozenExactTop64KLFn.apply(
        h_draft, w_lm_head, w_scale, top64_ids, top64_logits, slot_decay_tau, temperature, vocab_chunk
    )


@torch.no_grad()
def exact_lm_head_topk(
    h_draft: torch.Tensor,
    w_lm_head: torch.Tensor,
    k: int = 5,
    vocab_chunk: int = 32768,
    w_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chunked exact top-k over frozen `[V, d]` BF16 or INT8 lm_head without materializing `[N, 262K]`."""
    orig_shape = h_draft.shape[:-1]
    comp_dtype = torch.bfloat16 if w_scale is not None else w_lm_head.dtype
    h_flat = h_draft.reshape(-1, h_draft.shape[-1]).to(comp_dtype)
    vocab_size = w_lm_head.shape[0]
    best_vals = None
    best_ids = None
    for start in range(0, vocab_size, vocab_chunk):
        end = min(start + vocab_chunk, vocab_size)
        wc = _dequant_lm_chunk(w_lm_head, w_scale, start, end, comp_dtype)
        logits_c = F.linear(h_flat, wc).float()
        ck = min(k, end - start)
        v_c, i_c = torch.topk(logits_c, k=ck, dim=-1)
        i_c = i_c + start
        if best_vals is None:
            best_vals, best_ids = v_c, i_c
        else:
            cat_v = torch.cat([best_vals, v_c], dim=-1)
            cat_i = torch.cat([best_ids, i_c], dim=-1)
            top_v, top_pos = torch.topk(cat_v, k=k, dim=-1)
            best_vals = top_v
            best_ids = torch.gather(cat_i, -1, top_pos)
    assert best_vals is not None and best_ids is not None
    return best_vals.view(*orig_shape, k), best_ids.view(*orig_shape, k)


def dash_top64_ce_loss(
    h_draft: torch.Tensor,
    slim_head: SlimSpecLmHead,
    top64_ids: torch.Tensor,
    top64_logits: torch.Tensor,
    slot_decay_tau: float = 7.0,
    temperature: float = 1.0,
    vocab_chunk: int = 16384,
) -> torch.Tensor:
    """DASH (arXiv:2612.38234 §3.2) Top-64 renormalized KL/CE loss for SlimSpec r=384 LM head.

    Never materializes `[B, K, 262144]`: computes exact full-vocab logsumexp in vocab chunks
    and gathers only the 64 teacher target rows per draft slot!
    `h_draft`: `[B, 14, d]` (slots 1..14 predicting T2..T15 in DMTP!)
    `top64_ids`: `[B, 14, 64]` int32/int64
    `top64_logits`: `[B, 14, 64]` f16/f32 (tail pad -65504.0 -> 0 prob)
    """
    bsz, k_slots, _ = h_draft.shape
    # 1. Exact full-vocab logsumexp(z @ W_up^T) in memory-bounded vocab chunks (BF16 Tensor Core matmul -> FP32 LSE!)
    w_up = slim_head.w_up.weight  # [V, r]
    z_mat = slim_head.project_lowrank(h_draft)  # [B, K_draft, r] in model dtype (bf16)
    z = z_mat.float()
    z_flat = z_mat.reshape(-1, slim_head.rank).to(w_up.dtype)  # [N, r]

    lse = None
    for start in range(0, slim_head.vocab_size, vocab_chunk):
        end = min(start + vocab_chunk, slim_head.vocab_size)
        logits_c = F.linear(z_flat, w_up[start:end]).float()  # [N, C]
        lse_c = torch.logsumexp(logits_c, dim=-1)  # [N]
        lse = lse_c if lse is None else torch.logaddexp(lse, lse_c)
    assert lse is not None
    lse = lse.view(bsz, k_slots)  # [B, K_draft]

    # 2. Exact student logits at teacher top-64 token IDs only: [B, K_draft, 64]
    safe_ids = top64_ids.long().clamp(0, slim_head.vocab_size - 1)
    w_top = F.embedding(safe_ids, w_up).float()  # [B, K_draft, 64, r]
    s_top = torch.einsum("bkr,bkcr->bkc", z, w_top)  # [B, K_draft, 64]

    # 3. Teacher top-64 renormalized distribution p_t = softmax(top64_logits / T)
    tl = torch.nan_to_num(top64_logits.float(), nan=-1e4, neginf=-1e4, posinf=1e4).clamp(min=-1e4)
    p_t = F.softmax(tl / temperature, dim=-1)
    ce_per_slot = lse - (p_t * s_top).sum(dim=-1)  # [B, K_draft]

    # 4. Exponential slot decay w_k = exp(-k / 7)
    slot_idx = torch.arange(k_slots, device=h_draft.device, dtype=torch.float32)
    w_slot = torch.exp(-slot_idx / slot_decay_tau)
    w_slot = w_slot / w_slot.sum()
    return (ce_per_slot.mean(dim=0) * w_slot).sum()


# ---------------------------------------------------------------------------
# Collate & Teacher-Conditioned Batch Builder (`CHNCFEAT` v1 -> GPU tensors)
# ---------------------------------------------------------------------------
def build_anchor_batch_from_records(
    samples: Sequence[Tuple[torch.Tensor, int, int, ChncFeatRecord, int]],
    cfg: DashDmtpConfig,
    device: torch.device,
    dtype: torch.dtype,
    t1_mtp_mix: float = 0.0,
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """Assemble a padded GPU mini-batch from `[(tokens, prompt_len, domain_id, rec, local_idx), ...]`.

    Exact 1-to-1 parity with live Blackwell `record_dash_draft`:
      - `block_ids`: `[A_tok, T1, 999, ..., 999]` (`[B, 16]`)
      - `h_mtp`: `[B, 3072]` BF16
      - `pos_offset`: `[B]` int64 (`A` per sample)
      - `dsa_k / dsa_v`: list of `num_layers` `[B, R_max, 256]` BF16 + `dsa_mask [B, R_max]` bool (`pos < A`)
      - `gdp_states`: list of `num_layers` `[B, 24, 64, 128]` BF16
      - `top64_ids`: `[B, 14, 64]` int32 (slots `1..14` predicting `T2..T15`)
      - `top64_logits`: `[B, 14, 64]` float16
      - `t1_mtp_ids`: `[B]` int64, `slot0_top1_ids`: `[B]` int64 (for exact end-to-end DMTP tau eval!)
    """
    bsz = len(samples)
    block_ids = torch.full((bsz, cfg.block_size), cfg.mask_token_id, dtype=torch.long)
    pos_offsets = torch.zeros(bsz, dtype=torch.long)
    h_mtp_list: List[torch.Tensor] = []
    has_mtp = samples[0][3].h_mtp is not None and samples[0][3].t1_ids is not None
    has_dsa = samples[0][3].dsa_kv_raw is not None and cfg.use_dfly2_dsa
    has_gdp = samples[0][3].gdp_s is not None and cfg.use_gdp_reader

    top64_ids_list: List[torch.Tensor] = []
    top64_logits_list: List[torch.Tensor] = []
    slot0_top1_list: List[int] = []
    t1_mtp_list: List[int] = []
    gt_tokens_list: List[torch.Tensor] = []
    domain_ids: List[int] = []

    max_r = 0
    for b, (tokens, _plen, dom_id, rec, ai) in enumerate(samples):
        a_pos = int(rec.anchors[ai].item())
        pos_offsets[b] = a_pos
        max_r = max(max_r, a_pos)
        block_ids[b, 0] = int(tokens[a_pos].item())
        gt_t1 = int(tokens[a_pos + 1].item())
        mtp_t1 = int(rec.t1_ids[ai].item()) if has_mtp else gt_t1
        use_mtp_t1 = (t1_mtp_mix > 0.0) and (rng is not None and rng.random() < t1_mtp_mix)
        block_ids[b, 1] = mtp_t1 if use_mtp_t1 else gt_t1
        t1_mtp_list.append(mtp_t1)
        gt_tokens_list.append(tokens[a_pos + 2 : a_pos + cfg.block_size])
        domain_ids.append(dom_id)

        if has_mtp:
            h_mtp_list.append(rec.h_mtp[ai])
        if rec.top64_ids is not None and rec.top64_logits is not None:
            # Slot 0 predicts T1; slots 1..14 (14 slots) predict T2..T15!
            slot0_top1_list.append(int(rec.top64_ids[ai, 0, 0].item()))
            top64_ids_list.append(rec.top64_ids[ai, 1:15, :])
            top64_logits_list.append(rec.top64_logits[ai, 1:15, :])
        else:
            slot0_top1_list.append(gt_t1)

    h_mtp = torch.stack(h_mtp_list, dim=0).to(device=device, dtype=dtype) if has_mtp else None

    dsa_k_layers: Optional[List[torch.Tensor]] = None
    dsa_v_layers: Optional[List[torch.Tensor]] = None
    dsa_mask: Optional[torch.Tensor] = None
    if has_dsa and max_r > 0:
        n_dsa = cfg.num_layers
        # Cap to DSA topk=2048 recent window (all seqs <= 1024 so exact 0..A-1!)
        r_cap = min(max_r, 2048)
        # Pack compact raw uint8 [B, n_dsa, r_cap, 544] on CPU -> single H2D copy -> ultra-fast GPU FP8 dequant!
        raw_pack = torch.zeros((bsz, n_dsa, r_cap, 544), dtype=torch.uint8)
        dsa_mask = torch.zeros((bsz, r_cap), dtype=torch.bool)
        for b, (_tokens, _plen, _dom, rec, ai) in enumerate(samples):
            a_pos = int(rec.anchors[ai].item())
            start = max(0, a_pos - r_cap)
            r_len = a_pos - start
            if r_len <= 0:
                continue
            dsa_mask[b, :r_len] = True
            n_copy = min(n_dsa, rec.dsa_kv_raw.shape[0])
            raw_pack[b, :n_copy, :r_len, :] = rec.dsa_kv_raw[:n_copy, start:a_pos, :]
        raw_gpu = raw_pack.to(device=device, non_blocking=True)
        kf_gpu, vf_gpu = dequantize_dsa_kv_rows(raw_gpu)  # [B, n_dsa, r_cap, 256] on GPU!
        kf_gpu = kf_gpu.to(dtype)
        vf_gpu = vf_gpu.to(dtype)
        dsa_k_layers = [kf_gpu[:, li, :, :] for li in range(n_dsa)]
        dsa_v_layers = [vf_gpu[:, li, :, :] for li in range(n_dsa)]
        dsa_mask = dsa_mask.to(device=device, non_blocking=True)

    gdp_layers: Optional[List[torch.Tensor]] = None
    if has_gdp:
        n_gdp = cfg.num_layers
        gdp_layers = []
        for li in range(n_gdp):
            g_stack = torch.stack([rec.gdp_s[ai, li] for (_, _, _, rec, ai) in samples], dim=0)
            gdp_layers.append(g_stack.to(device=device, dtype=dtype, non_blocking=True))

    top64_ids = torch.stack(top64_ids_list, dim=0).to(device=device, non_blocking=True) if top64_ids_list else None
    top64_logits = torch.stack(top64_logits_list, dim=0).to(device=device, non_blocking=True) if top64_logits_list else None

    return {
        "block_ids": block_ids,
        "pos_offset": pos_offsets.to(device=device),
        "h_mtp": h_mtp,
        "dsa_k": dsa_k_layers,
        "dsa_v": dsa_v_layers,
        "dsa_mask": dsa_mask,
        "gdp_states": gdp_layers,
        "top64_ids": top64_ids,
        "top64_logits": top64_logits,
        "t1_mtp_ids": torch.tensor(t1_mtp_list, dtype=torch.long),
        "slot0_top1_ids": torch.tensor(slot0_top1_list, dtype=torch.long),
        "gt_tokens": torch.stack(gt_tokens_list, dim=0),
        "domain_ids": domain_ids,
    }


# ---------------------------------------------------------------------------
# Held-out Validation Evaluator (val_loss, s2..s15 top1/top5, exact tau)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_feature_shard(
    model: DashDmtpDraftModel,
    val_bin_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 2,
    max_anchors: int = 1024,
    vocab_chunk: int = 16384,
    exact_lm_head_w: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Evaluate exact held-out `val_loss`, per-slot `s2..s15` `top1/top5`, and simulated greedy tau."""
    was_training = model.training
    model.eval()
    rdr = TeacherFeatureShardReader(val_bin_path)
    total_anchors = min(len(rdr), max_anchors)
    # Deterministic evenly spaced anchors across entire val shard (all 5 domains!)
    if total_anchors < len(rdr):
        step = len(rdr) / float(total_anchors)
        anchor_indices = [int(i * step) for i in range(total_anchors)]
    else:
        anchor_indices = list(range(len(rdr)))

    k_slots = model.cfg.block_size - 2  # 14 slots (T2..T15)
    loss_sum = 0.0
    n_eval = 0
    slot_top1 = torch.zeros(k_slots, dtype=torch.float64)
    slot_top5 = torch.zeros(k_slots, dtype=torch.float64)
    tau_draft_sum = 0.0
    tau_e2e_sum = 0.0
    t1_acc_sum = 0.0
    dom_stats: Dict[str, Dict[str, float]] = {}

    # Small LRU cache of last read record so anchors from same sequence share 1 mmap parse
    rec_cache: Dict[int, Tuple[torch.Tensor, int, int, ChncFeatRecord]] = {}

    def get_rec(ri: int) -> Tuple[torch.Tensor, int, int, ChncFeatRecord]:
        if ri not in rec_cache:
            if len(rec_cache) > 16:
                rec_cache.clear()
            rec_cache[ri] = rdr.read_record(ri)
        return rec_cache[ri]

    for b0 in range(0, len(anchor_indices), batch_size):
        chunk_idx = anchor_indices[b0 : b0 + batch_size]
        samples = []
        for flat_i in chunk_idx:
            ri, ai = rdr.anchor_map[flat_i]
            tokens, plen, dom_id, rec = get_rec(ri)
            samples.append((tokens, plen, dom_id, rec, ai))
        batch = build_anchor_batch_from_records(samples, model.cfg, device=device, dtype=dtype)
        h = model.forward_hidden(
            batch["block_ids"],
            h_mtp=batch["h_mtp"],
            pos_offset=batch["pos_offset"],
            gdp_states=batch["gdp_states"],
            dsa_k_latents=batch["dsa_k"],
            dsa_v_latents=batch["dsa_v"],
            dsa_attn_mask=batch["dsa_mask"],
        )
        h_draft = h[:, 1:-1, :]  # [B, 14, D]
        if exact_lm_head_w is not None:
            loss = frozen_exact_top64_kl_loss(
                h_draft,
                exact_lm_head_w,
                batch["top64_ids"],
                batch["top64_logits"],
                vocab_chunk=vocab_chunk,
            )
            _, top5_ids = exact_lm_head_topk(h_draft, exact_lm_head_w, k=5, vocab_chunk=vocab_chunk)
        else:
            loss = dash_top64_ce_loss(
                h_draft,
                model.slim_head,
                batch["top64_ids"],
                batch["top64_logits"],
                vocab_chunk=vocab_chunk,
            )
            _, top5_ids = model.slim_head.topk_logits(h_draft, k=5, vocab_chunk=vocab_chunk)  # [B, 14, 5]
        bsz = h_draft.shape[0]
        loss_sum += float(loss.item()) * bsz
        top5_cpu = top5_ids.cpu()
        teacher_top1 = batch["top64_ids"][:, :, 0].cpu().long()  # [B, 14]
        match1 = (top5_cpu[:, :, 0] == teacher_top1)  # [B, 14]
        match5 = (top5_cpu == teacher_top1.unsqueeze(-1)).any(dim=-1)  # [B, 14]

        slot_top1 += match1.sum(dim=0).double()
        slot_top5 += match5.sum(dim=0).double()

        t1_ok = (batch["t1_mtp_ids"] == batch["slot0_top1_ids"])  # [B]
        t1_acc_sum += float(t1_ok.sum().item())

        # Exact simulated greedy acceptance length per anchor
        for bi in range(bsz):
            m_row = match1[bi].tolist()
            run = 0
            for ok in m_row:
                if ok:
                    run += 1
                else:
                    break
            # Given T1 accepted, verify accepts [T1, matched_drafts..., bonus] = 1 + run (draft-only gain = 1 + run)
            tau_draft = 1.0 + run
            # Exact end-to-end DMTP+DASH (B=16): if T1 rejected -> 1 bonus tok; if T1 accepted -> 2 + run (up to 16)
            tau_e2e = (2.0 + run) if bool(t1_ok[bi].item()) else 1.0
            tau_draft_sum += tau_draft
            tau_e2e_sum += tau_e2e

            d_id = batch["domain_ids"][bi]
            d_name = rdr.domains[d_id] if d_id < len(rdr.domains) else f"dom_{d_id}"
            ds = dom_stats.setdefault(d_name, {"n": 0.0, "tau_e2e": 0.0, "tau_draft": 0.0, "top1": 0.0})
            ds["n"] += 1.0
            ds["tau_e2e"] += tau_e2e
            ds["tau_draft"] += tau_draft
            ds["top1"] += float(match1[bi].float().mean().item())

        n_eval += bsz

    rdr.close()
    if was_training:
        model.train()

    n_safe = max(1, n_eval)
    s_top1 = [round(float(x / n_safe), 4) for x in slot_top1.tolist()]
    s_top5 = [round(float(x / n_safe), 4) for x in slot_top5.tolist()]
    dom_summary = {
        k: {
            "n": int(v["n"]),
            "tau_e2e": round(v["tau_e2e"] / max(1.0, v["n"]), 3),
            "tau_draft": round(v["tau_draft"] / max(1.0, v["n"]), 3),
            "mean_top1": round(v["top1"] / max(1.0, v["n"]), 4),
        }
        for k, v in sorted(dom_stats.items())
    }
    return {
        "n_anchors": n_eval,
        "val_loss": round(loss_sum / n_safe, 4),
        "t1_mtp_acc": round(t1_acc_sum / n_safe, 4),
        "tau_draft_only": round(tau_draft_sum / n_safe, 3),
        "tau_dmtp_e2e": round(tau_e2e_sum / n_safe, 3),
        "mean_top1": round(sum(s_top1) / len(s_top1), 4),
        "mean_top5": round(sum(s_top5) / len(s_top5), 4),
        "slot_top1_s2_s15": s_top1,
        "slot_top5_s2_s15": s_top5,
        "domains": dom_summary,
    }


# ---------------------------------------------------------------------------
# Verification & Smoke Tests
# ---------------------------------------------------------------------------
def verify_soft_mtp_kl_exactness(device: torch.device) -> float:
    torch.manual_seed(0)
    bsz, seq_t, d, v = 2, 6, 32, 64
    h0 = torch.randn(bsz, seq_t, d, device=device)
    w = torch.randn(v, d, device=device) * 0.1
    targets = torch.randint(0, v, (bsz, seq_t), device=device)
    hk1 = torch.randn(bsz, seq_t - 1, d, device=device, requires_grad=True)
    hk2 = torch.randn(bsz, seq_t - 2, d, device=device, requires_grad=True)

    loss_sm = soft_mtp_kl_loss(h0, [hk1, hk2], targets, w, slot_weights=[0.6, 0.4], chunk_tokens=4)
    g1_sm, g2_sm = torch.autograd.grad(loss_sm, [hk1, hk2])

    hk1_ref = hk1.detach().clone().requires_grad_(True)
    hk2_ref = hk2.detach().clone().requires_grad_(True)
    q = F.softmax(F.linear(h0, w), dim=-1).detach()
    log_p1 = F.log_softmax(F.linear(hk1_ref, w), dim=-1)
    log_p2 = F.log_softmax(F.linear(hk2_ref, w), dim=-1)
    loss_ref = 0.6 * (-(q[:, 1:] * log_p1).sum(dim=-1).mean()) + 0.4 * (-(q[:, 2:] * log_p2).sum(dim=-1).mean())
    g1_ref, g2_ref = torch.autograd.grad(loss_ref, [hk1_ref, hk2_ref])

    max_err = max((g1_sm - g1_ref).abs().max().item(), (g2_sm - g2_ref).abs().max().item())
    assert max_err < 1e-5, f"Soft-MTP KL gradient mismatch: {max_err}"
    return max_err


def cosine_lr_multiplier(step: int, warmup: int, total: int, min_ratio: float = 0.08) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_smoke_test(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    t0 = time.perf_counter()
    print(f"[smoke] device={device} dtype={dtype}", flush=True)

    kl_err = verify_soft_mtp_kl_exactness(device)
    print(f"[smoke] Soft-MTP KL grad parity PASS (max_abs_err={kl_err:.2e})", flush=True)

    # Full `runtime-df2` (562M deployed, 1-to-1 with GPU 0 `record_dash_draft`) synthetic CHNCFEAT v1
    # VRAM + fwd + bwd + Muon + AdamW + NVFP4 pack check!
    free_m, used_m, tot_m = query_gpu_vram_mib()
    print(f"[smoke] sub05 GPU before runtime-df2 check: free={free_m} MiB / total={tot_m} MiB", flush=True)

    preset = args.preset if args.preset in ("runtime-df2", "runtime-compact3") else "runtime-df2"
    cfg = DashDmtpConfig.from_preset(preset)
    if getattr(args, "use_successor_read", False):
        cfg.use_successor_read = True
    model = DashDmtpDraftModel(cfg)
    # Keep embeddings on CPU, move backbone + slim_head to GPU in BF16
    model.embed_tokens.to("cpu", dtype=torch.bfloat16)
    for name, mod in model.named_children():
        if name != "embed_tokens":
            mod.to(device=device, dtype=dtype)
    model.set_gradient_checkpointing(True)
    model.train()

    mu_p, ad_p = model.partition_muon_adamw_params(freeze_embeddings=True)
    opt_m = Muon(mu_p, lr=1e-4)
    opt_a = torch.optim.AdamW(ad_p, lr=3e-4)

    blob = encode_synthetic_chncfeat(seq_len=128, anchors=(32, 64), flags=FLAG_ALL)
    rec = parse_chncfeat(blob)
    toks = torch.arange(1000, 1128, dtype=torch.long)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    bs = 1 if free_m < 6500 else 2
    samples = [(toks, 16, 0, rec, i) for i in range(bs)]
    batch = build_anchor_batch_from_records(samples, cfg, device=device, dtype=dtype)
    h = model.forward_hidden(
        batch["block_ids"],
        h_mtp=batch["h_mtp"],
        pos_offset=batch["pos_offset"],
        gdp_states=batch["gdp_states"],
        dsa_k_latents=batch["dsa_k"],
        dsa_v_latents=batch["dsa_v"],
        dsa_attn_mask=batch["dsa_mask"],
    )
    loss = dash_top64_ce_loss(
        h[:, 1:-1, :],
        model.slim_head,
        batch["top64_ids"],
        batch["top64_logits"],
        vocab_chunk=16384,
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(mu_p + ad_p, 1.0)
    opt_m.step()
    opt_a.step()

    peak_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    counts = model.count_parameters()
    nvfp4_mib = counts["deployed_without_target_embed"] * 0.53125 / (1024**2)
    print(
        f"[smoke] FULL {preset} ({counts['deployed_without_target_embed']/1e6:.1f}M deployed, "
        f"~{nvfp4_mib:.1f} MiB NVFP4) CHNCFEAT v1 fwd+bwd+Muon+AdamW PASS: "
        f"bs={bs} loss={loss.item():.4f} peak_vram={peak_gib:.2f} GiB (free_before={free_m/1024:.2f} GiB)",
        flush=True,
    )

    if getattr(args, "use_dspruce", False):
        from dspruce import DSpruceShortlistHead, extract_shortlist_and_tail

        d_head = DSpruceShortlistHead(
            hidden_size=cfg.hidden_size,
            lm_dim=model.slim_head.rank if model.slim_head is not None else cfg.hidden_size,
            vocab_size=cfg.vocab_size,
            state_dim=getattr(args, "dspruce_dim", 256),
            shortlist_m=getattr(args, "dspruce_shortlist", 64),
        ).to(device=device, dtype=dtype)
        with torch.no_grad():
            h_s = h[:, 1:-1, :].detach()
            proj_h = model.slim_head.project_lowrank(h_s) if model.slim_head is not None else h_s
            lm_w = model.slim_head.w_up.weight if model.slim_head is not None else model.lm_head.weight
            s_ids, s_base, _, lse_rest = extract_shortlist_and_tail(
                proj_h, lm_w, shortlist_m=d_head.shortlist_m, vocab_chunk=16384
            )
        prev_toks = batch["block_ids"][:, :-2].to(device=device, non_blocking=True).clamp(0, cfg.vocab_size - 1)
        d_loss = d_head.exact_top64_kl_loss(
            h_s,
            prev_toks,
            s_ids,
            s_base,
            lse_rest,
            lm_w,
            batch["top64_ids"].to(device=device, non_blocking=True),
            batch["top64_logits"].to(device=device, non_blocking=True),
        )
        d_loss.backward()
        assert torch.isfinite(d_loss) and d_head.u_proj.weight.grad is not None
        print(
            f"[smoke] DSpruce (r={d_head.state_dim}, M={d_head.shortlist_m}) exact top-64 KL fwd+bwd PASS: "
            f"loss={d_loss.item():.4f}",
            flush=True,
        )

    # Save & pack tiny-smoke to verify pack_dash_nvfp4 round-trip cleanly
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tiny_cfg = DashDmtpConfig.from_preset("tiny-smoke")
    tiny_m = DashDmtpDraftModel(tiny_cfg)
    ckpt_p = out_dir / "smoke_ckpt.pt"
    db_p = out_dir / "smoke_dash.dashbin"
    torch.save({"config": tiny_cfg.to_dict(), "state_dict": tiny_m.state_dict()}, ckpt_p)
    pstats = pack_checkpoint_to_dashbin(ckpt_p, db_p)
    vstats = verify_dashbin_file(db_p)
    print(
        f"[smoke] NVFP4 pack+verify PASS: {pstats['total_bytes']/1024:.1f} KiB, "
        f"min_cos={pstats['min_cosine']:.5f}, tensors={vstats['num_tensors']} "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Streaming Rolling-Shard Tier C Trainer
# ---------------------------------------------------------------------------
def build_or_resume_model(
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[DashDmtpDraftModel, Muon, torch.optim.AdamW, Dict[str, Any]]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = out_dir / "latest.pt"

    resume_path = Path(args.resume) if args.resume else (latest_ckpt if (args.auto_resume and latest_ckpt.exists()) else None)
    state_meta: Dict[str, Any] = {
        "step": 0,
        "tokens_seen": 0,
        "anchors_seen": 0,
        "best_tau_e2e": -1.0,
        "best_val_loss": 1e9,
        "consumed_shards": [],
    }

    if resume_path is not None and resume_path.exists():
        print(f"[train] resuming from {resume_path}", flush=True)
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        cfg = DashDmtpConfig.from_dict(ckpt["config"])
        model = DashDmtpDraftModel(cfg)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        # Re-bind frozen Heretic embeddings if checkpoint omitted embed_tokens or to guarantee exactness
        if args.heretic_embed:
            model.load_heretic_embeddings(args.heretic_embed)
        for k in state_meta:
            if k in ckpt:
                state_meta[k] = ckpt[k]
    else:
        cfg = DashDmtpConfig.from_preset(args.preset)
        if args.exact_lm_head:
            cfg.use_slimspec = False
        if getattr(args, "use_successor_read", False):
            cfg.use_successor_read = True
        model = DashDmtpDraftModel(cfg)
        if args.heretic_embed:
            shp = model.load_heretic_embeddings(args.heretic_embed)
            print(f"[train] loaded exact frozen Heretic tok_embeddings {shp}", flush=True)
        if args.warmstart_dflash2:
            ws = model.warm_start_from_dflash2(args.warmstart_dflash2)
            print(f"[train] warm-started backbone from DFlash2: {ws}", flush=True)
        else:
            # Clean balanced residual init so L0..L2 stay ~O(1) and all 3 adapters have full leverage!
            with torch.no_grad():
                res_scale = 1.0 / math.sqrt(2.0 * cfg.num_layers)
                for layer in model.layers:
                    nn.init.normal_(layer.self_attn.q_proj.weight, std=0.02)
                    nn.init.normal_(layer.self_attn.k_proj.weight, std=0.02)
                    nn.init.normal_(layer.self_attn.v_proj.weight, std=0.02)
                    nn.init.normal_(layer.self_attn.o_proj.weight, std=0.02 * res_scale)
                    nn.init.normal_(layer.mlp.gate_proj.weight, std=0.02)
                    nn.init.normal_(layer.mlp.up_proj.weight, std=0.02)
                    nn.init.normal_(layer.mlp.down_proj.weight, std=0.02 * res_scale)
            print(f"[train] initialized clean balanced backbone (std=0.02, res_scale={res_scale:.3f})", flush=True)
        if args.heretic_norm:
            from safetensors import safe_open
            with safe_open(args.heretic_norm, framework="pt", device="cpu") as sf:
                nw = sf.get_tensor("norm.weight")
                model.norm.weight.data.copy_(nw.to(model.norm.weight.dtype))
            print(f"[train] initialized final norm.weight from Heretic ({tuple(nw.shape)}, rms={nw.float().pow(2).mean().sqrt():.3f})", flush=True)
        if args.slim_svd and model.slim_head is not None:
            sv = model.load_slim_svd(args.slim_svd)
            print(f"[train] initialized SlimSpec r=384 from Heretic SVD: {sv}", flush=True)

    # Always keep frozen 1.5 GiB `embed_tokens` on CPU; move trainable backbone + slim_head to GPU!
    model.embed_tokens.to("cpu", dtype=torch.bfloat16)
    for name, mod in model.named_children():
        if name != "embed_tokens":
            mod.to(device=device, dtype=dtype)
    if args.grad_checkpoint:
        model.set_gradient_checkpointing(True)

    muon_params, adamw_params = model.partition_muon_adamw_params(freeze_embeddings=True)
    opt_muon = Muon(muon_params, lr=args.muon_lr, momentum=0.95, weight_decay=1e-4)
    opt_adamw = AdamWBF16SR(adamw_params, lr=args.adamw_lr, weight_decay=1e-4)

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if "opt_muon" in ckpt:
            opt_muon.load_state_dict(ckpt["opt_muon"])
        if "opt_adamw" in ckpt:
            opt_adamw.load_state_dict(ckpt["opt_adamw"])

    return model, opt_muon, opt_adamw, state_meta


def save_checkpoint(
    path: Path,
    model: DashDmtpDraftModel,
    opt_muon: Optional[Muon],
    opt_adamw: Optional[torch.optim.AdamW],
    state_meta: Dict[str, Any],
    include_opt: bool = True,
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    # Save CPU state_dict cleanly (keep embed_tokens so standalone checkpoints are self-contained)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload: Dict[str, Any] = {
        "config": model.cfg.to_dict(),
        "state_dict": sd,
        **state_meta,
    }
    if include_opt and opt_muon is not None and opt_adamw is not None:
        payload["opt_muon"] = opt_muon.state_dict()
        payload["opt_adamw"] = opt_adamw.state_dict()
    torch.save(payload, tmp)
    tmp.replace(path)


def discover_ready_shards(stream_dir: Path, consumed: Sequence[str]) -> List[Path]:
    consumed_set = set(consumed)
    ready: List[Path] = []
    for p in sorted(stream_dir.glob("*.bin")):
        if p.name in consumed_set:
            continue
        if p.with_suffix(".idx.pt").exists():
            ready.append(p)
    return ready


def run_streaming_train(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    batch_size, grad_accum, vocab_chunk = apply_vram_safety_guard(
        device, args.batch_size, args.grad_accum
    )
    model, opt_muon, opt_adamw, meta = build_or_resume_model(args, device, dtype)
    exact_lm_head_w: Optional[torch.Tensor] = None
    if args.exact_lm_head:
        from safetensors import safe_open
        with safe_open(args.exact_lm_head, framework="pt", device="cpu") as sf:
            exact_lm_head_w = sf.get_tensor("output.weight").to(device=device, dtype=dtype).contiguous()
        print(f"[train] loaded FROZEN EXACT Heretic lm_head {tuple(exact_lm_head_w.shape)} ({exact_lm_head_w.dtype})", flush=True)
    muon_params, adamw_params = model.partition_muon_adamw_params(freeze_embeddings=True)
    all_trainable = muon_params + adamw_params

    out_dir = Path(args.out_dir)
    val_bin = Path(args.val_shard) if args.val_shard else None
    stream_dir = Path(args.stream_dir) if args.stream_dir else None
    single_shards = [Path(s) for s in (args.shards or [])]
    metrics_log = out_dir / "metrics.jsonl"

    rng = random.Random(args.seed + int(meta["step"]))

    def maybe_eval_and_save(tag: str, force_eval: bool = False) -> None:
        if val_bin is None or not val_bin.exists():
            return
        if not force_eval and (meta["step"] % args.eval_every != 0):
            return
        ev = evaluate_feature_shard(
            model,
            val_bin,
            device=device,
            dtype=dtype,
            batch_size=max(1, batch_size),
            max_anchors=args.val_max_anchors,
            vocab_chunk=vocab_chunk,
            exact_lm_head_w=exact_lm_head_w,
        )
        rec = {
            "time": time.time(),
            "tag": tag,
            "step": meta["step"],
            "tokens_seen": meta["tokens_seen"],
            "anchors_seen": meta["anchors_seen"],
            **ev,
        }
        with metrics_log.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")
        print(
            f"[val] step={meta['step']} toks={meta['tokens_seen']:,} | "
            f"val_loss={ev['val_loss']:.4f} | tau_e2e={ev['tau_dmtp_e2e']:.3f} "
            f"(tau_draft={ev['tau_draft_only']:.3f}, t1_mtp={ev['t1_mtp_acc']*100:.1f}%) | "
            f"top1={ev['mean_top1']*100:.2f}% top5={ev['mean_top5']*100:.2f}% | "
            f"s2..s5={ev['slot_top1_s2_s15'][:4]}",
            flush=True,
        )
        improved = (
            ev["tau_dmtp_e2e"] > meta["best_tau_e2e"] + 1e-4
            or (
                abs(ev["tau_dmtp_e2e"] - meta["best_tau_e2e"]) <= 1e-4
                and ev["val_loss"] < meta["best_val_loss"]
            )
        )
        if improved:
            meta["best_tau_e2e"] = ev["tau_dmtp_e2e"]
            meta["best_val_loss"] = ev["val_loss"]
            save_checkpoint(out_dir / "best_tau.pt", model, None, None, meta, include_opt=False)
            print(
                f"[val] NEW BEST best_tau.pt: tau_e2e={meta['best_tau_e2e']:.3f} "
                f"val_loss={meta['best_val_loss']:.4f}",
                flush=True,
            )

    # Initial step-0 baseline eval if starting fresh
    if meta["step"] == 0 and val_bin is not None and val_bin.exists():
        maybe_eval_and_save("step0_init", force_eval=True)

    model.train()
    active_train_s = 0.0
    session_anchors = 0

    def train_one_shard(shard_path: Path) -> None:
        nonlocal active_train_s, session_anchors
        rdr = TeacherFeatureShardReader(shard_path)
        n_anc = len(rdr)
        if n_anc == 0:
            rdr.close()
            return
        print(
            f"[train] >>> SHARD {shard_path.name}: records={rdr.num_records:,} "
            f"anchors={n_anc:,} toks={rdr.total_tokens:,} epochs={args.epochs_per_shard}",
            flush=True,
        )
        # Group anchors in small record chunks to maximize mmap page-cache locality while staying well-shuffled
        rec_order = list(range(rdr.num_records))
        t_sh = time.perf_counter()

        for ep in range(args.epochs_per_shard):
            rng.shuffle(rec_order)
            # Build shuffled anchor schedule over windows of 64 sequences (~512 anchors)
            win_size = 64
            for w0 in range(0, len(rec_order), win_size):
                if args.max_steps > 0 and meta["step"] >= args.max_steps:
                    break
                win_recs = rec_order[w0 : w0 + win_size]
                cache: Dict[int, Tuple[torch.Tensor, int, int, ChncFeatRecord]] = {}
                win_samples: List[Tuple[int, int]] = []
                for ri in win_recs:
                    tokens, plen, dom_id, rec = rdr.read_record(ri)
                    cache[ri] = (tokens, plen, dom_id, rec)
                    for ai in range(rec.num_anchors):
                        win_samples.append((ri, ai))
                rng.shuffle(win_samples)

                step_stride = batch_size * grad_accum
                for s0 in range(0, len(win_samples) - step_stride + 1, step_stride):
                    if args.max_steps > 0 and meta["step"] >= args.max_steps:
                        break
                    t_step0 = time.perf_counter()
                    mult = cosine_lr_multiplier(meta["step"], args.warmup_steps, args.total_steps)
                    for g in opt_muon.param_groups:
                        g["lr"] = args.muon_lr * mult
                    for g in opt_adamw.param_groups:
                        g["lr"] = args.adamw_lr * mult

                    opt_muon.zero_grad(set_to_none=True)
                    opt_adamw.zero_grad(set_to_none=True)
                    accum_loss = 0.0

                    for ga in range(grad_accum):
                        mb_pairs = win_samples[s0 + ga * batch_size : s0 + (ga + 1) * batch_size]
                        mb = [(*cache[ri], ai) for (ri, ai) in mb_pairs]
                        batch = build_anchor_batch_from_records(
                            mb,
                            model.cfg,
                            device=device,
                            dtype=dtype,
                            t1_mtp_mix=args.t1_mtp_mix,
                            rng=rng,
                        )
                        h = model.forward_hidden(
                            batch["block_ids"],
                            h_mtp=batch["h_mtp"],
                            pos_offset=batch["pos_offset"],
                            gdp_states=batch["gdp_states"],
                            dsa_k_latents=batch["dsa_k"],
                            dsa_v_latents=batch["dsa_v"],
                            dsa_attn_mask=batch["dsa_mask"],
                        )
                        if exact_lm_head_w is not None:
                            loss = frozen_exact_top64_kl_loss(
                                h[:, 1:-1, :],
                                exact_lm_head_w,
                                batch["top64_ids"],
                                batch["top64_logits"],
                                vocab_chunk=vocab_chunk,
                            )
                        else:
                            loss = dash_top64_ce_loss(
                                h[:, 1:-1, :],
                                model.slim_head,
                                batch["top64_ids"],
                                batch["top64_logits"],
                                vocab_chunk=vocab_chunk,
                            )
                        (loss / grad_accum).backward()
                        accum_loss += float(loss.item()) / grad_accum

                    torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                    opt_muon.step()
                    opt_adamw.step()

                    meta["step"] += 1
                    meta["anchors_seen"] += step_stride
                    session_anchors += step_stride
                    active_train_s += time.perf_counter() - t_step0

                    if meta["step"] % args.log_every == 0 or meta["step"] == 1:
                        dt = max(1e-3, active_train_s)
                        peak_g = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                        draft_toks_hr = (session_anchors * 14.0) / dt * 3600.0
                        print(
                            f"[train] step={meta['step']} loss={accum_loss:.4f} lr_mult={mult:.3f} "
                            f"anchors={meta['anchors_seen']:,} toks={meta['tokens_seen']:,} "
                            f"peak_vram={peak_g:.2f}GiB rate={draft_toks_hr/1e6:.2f}M_draft_tok/h",
                            flush=True,
                        )

                    if meta["step"] % args.eval_every == 0:
                        maybe_eval_and_save(shard_path.name)
                    if meta["step"] % args.save_every == 0:
                        save_checkpoint(out_dir / "latest.pt", model, opt_muon, opt_adamw, meta)
                cache.clear()

        meta["tokens_seen"] += rdr.total_tokens
        if shard_path.name not in meta["consumed_shards"]:
            meta["consumed_shards"].append(shard_path.name)
        rdr.close()

        save_checkpoint(out_dir / "latest.pt", model, opt_muon, opt_adamw, meta)
        print(
            f"[train] <<< FINISHED {shard_path.name} in {time.perf_counter()-t_sh:.1f}s | "
            f"cumulative toks={meta['tokens_seen']:,} step={meta['step']}",
            flush=True,
        )
        maybe_eval_and_save(f"end_{shard_path.name}", force_eval=args.eval_per_shard)

        if args.delete_consumed and stream_dir is not None:
            for ext_p in (shard_path, shard_path.with_suffix(".idx.pt")):
                if ext_p.exists():
                    ext_p.unlink()
            print(f"[train] auto-deleted consumed training shard {shard_path.name}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if single_shards:
        for sp in single_shards:
            train_one_shard(sp)
            if args.max_steps > 0 and meta["step"] >= args.max_steps:
                break
    elif stream_dir is not None:
        idle_s = 0.0
        while True:
            if args.max_steps > 0 and meta["step"] >= args.max_steps:
                break
            if args.target_tokens > 0 and meta["tokens_seen"] >= args.target_tokens:
                print(f"[train] TARGET REACHED: {meta['tokens_seen']:,} >= {args.target_tokens:,} tokens!", flush=True)
                break
            ready = discover_ready_shards(stream_dir, meta["consumed_shards"])
            if ready:
                idle_s = 0.0
                for sp in ready:
                    train_one_shard(sp)
                    if args.max_steps > 0 and meta["step"] >= args.max_steps:
                        break
                    if args.target_tokens > 0 and meta["tokens_seen"] >= args.target_tokens:
                        break
            else:
                if not args.watch:
                    print("[train] no more ready shards in --stream-dir; exiting.", flush=True)
                    break
                if idle_s == 0.0:
                    print(f"[train] waiting for new feature shards in {stream_dir}...", flush=True)
                time.sleep(args.poll_interval)
                idle_s += args.poll_interval
                if args.max_idle_s > 0 and idle_s >= args.max_idle_s:
                    print(f"[train] max idle {args.max_idle_s}s reached; exiting.", flush=True)
                    break

    maybe_eval_and_save("final", force_eval=True)
    save_checkpoint(out_dir / "latest.pt", model, opt_muon, opt_adamw, meta)


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier C streaming DASH+DMTP+DFly2+SlimSpec trainer")
    ap.add_argument("--smoke-test", action="store_true", help="Run full verification + VRAM budget check")
    ap.add_argument("--eval-only", action="store_true", help="Evaluate a checkpoint on --val-shard and exit")
    ap.add_argument(
        "--preset",
        default="runtime-df2",
        choices=["runtime-df2", "runtime-compact3", "compact3", "warmstart-df2", "warmstart-df2-5l", "tiny-smoke"],
    )
    ap.add_argument("--shards", nargs="*", default=None, help="Explicit list of feat_*.bin shards to train on")
    ap.add_argument("--stream-dir", default=None, help="Directory watched for rolling feat_*.bin teacher shards")
    ap.add_argument("--watch", action="store_true", help="Keep waiting for new shards in --stream-dir")
    ap.add_argument("--delete-consumed", action="store_true", help="Auto-delete consumed feat_*.bin shards after ckpt")
    ap.add_argument("--val-shard", default=None, help="Permanent held-out val_feat.bin shard")
    ap.add_argument("--val-max-anchors", type=int, default=1024)
    ap.add_argument("--heretic-embed", default=None, help="Path to Heretic tok_embeddings.safetensors")
    ap.add_argument("--heretic-norm", default=None, help="Optional Heretic heretic_norms.safetensors for final norm.weight init")
    ap.add_argument("--exact-lm-head", default=None, help="Path to Heretic output_weight.safetensors (frozen exact 262K LM head)")
    ap.add_argument("--warmstart-dflash2", default=None, help="Path to dflash2_model.safetensors")
    ap.add_argument("--slim-svd", default=None, help="Path to slim_svd384.pt")
    ap.add_argument("--resume", default=None, help="Checkpoint .pt path to resume from")
    ap.add_argument("--auto-resume", action="store_true", default=True)
    ap.add_argument("--out-dir", default="/var/tmp/dash-overnight/ckpts")
    ap.add_argument("--target-tokens", type=int, default=150_000_000)
    ap.add_argument("--total-steps", type=int, default=120_000, help="Cosine schedule horizon")
    ap.add_argument("--max-steps", type=int, default=0, help="Hard step cap (0 = unlimited)")
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--epochs-per-shard", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--muon-lr", type=float, default=1.0e-3)
    ap.add_argument("--adamw-lr", type=float, default=5.0e-4)
    ap.add_argument("--t1-mtp-mix", type=float, default=0.0)
    ap.add_argument("--grad-checkpoint", action="store_true", default=True)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-per-shard", action="store_true")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--poll-interval", type=float, default=5.0)
    ap.add_argument("--max-idle-s", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-dspruce", action="store_true", help="Enable DSpruce shortlist-restricted serial head (arXiv:2612.25909)")
    ap.add_argument("--dspruce-dim", type=int, default=256, help="DSpruce recurrent state dim r (default: 256)")
    ap.add_argument("--dspruce-shortlist", type=int, default=64, help="DSpruce shortlist size M (default: 64)")
    ap.add_argument("--use-successor-read", action="store_true", help="Enable LinearSpec SuccessorRead heads in DFly2 attention (arXiv:2612.02985)")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test(args)
    elif args.eval_only:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        batch_size, _, vocab_chunk = apply_vram_safety_guard(device, args.batch_size, 1)
        model, _, _, _ = build_or_resume_model(args, device, dtype)
        res = evaluate_feature_shard(
            model,
            Path(args.val_shard),
            device=device,
            dtype=dtype,
            batch_size=max(1, batch_size),
            max_anchors=args.val_max_anchors,
            vocab_chunk=vocab_chunk,
        )
        print(json.dumps(res, indent=2), flush=True)
    else:
        if not args.shards and not args.stream_dir:
            raise SystemExit("Pass --shards or --stream-dir (or --smoke-test / --eval-only)")
        run_streaming_train(args)


if __name__ == "__main__":
    main()
