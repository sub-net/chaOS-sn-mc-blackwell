#!/usr/bin/env python3
"""DASH + DMTP + DFly2 + Soft-MTP + SlimSpec Trainer for RTX 4080 SUPER (12.4 GiB free VRAM).

Implements:
1. Soft-MTP Zero-Logit-Materialization KL Loss (arXiv:2610.38331 Alg. 1):
   Exact teacher->student KL gradient W^T(p_k - q_t) via chunked fused CE + detached-residual
   h0_aug trick (0 extra VRAM, 0 [B, T, 262K] logit tensor materialization).
2. DASH Top-64 Renormalized CE Loss (arXiv:2612.38234 §3.2):
   Distills unshared SlimSpec r=384 low-rank LM head against teacher top-64 logits at T=1
   with exponential slot decay w_k = exp(-k/7) and chunked 262K log-partition.
3. Muon (2D matrices, 5-step Newton-Schulz (2, -1.5, 0.5), momentum 0.95) + AdamW (1D/head/embed).
4. BF16 autocast, gradient checkpointing, micro-batching, and `--smoke-test` verifying both
   tiny-smoke convergence + Soft-MTP KL gradient exactness + NVFP4 pack round-trip AND
   full-scale `compact3` (340M, 3072H/262K/r=384) RTX 4080 SUPER VRAM budget.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .model_dash_dmtp import DashDmtpConfig, DashDmtpDraftModel, SlimSpecLmHead
    from .pack_dash_nvfp4 import pack_checkpoint_to_dashbin, verify_dashbin_file
except ImportError:
    from model_dash_dmtp import DashDmtpConfig, DashDmtpDraftModel, SlimSpecLmHead
    from pack_dash_nvfp4 import pack_checkpoint_to_dashbin, verify_dashbin_file


# ---------------------------------------------------------------------------
# Muon Optimizer (Newton-Schulz orthogonalized momentum for 2D hidden matrices)
# ---------------------------------------------------------------------------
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
    """Muon optimizer for 2D hidden matrices (Nesterov momentum + NS5 orthogonalization)."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-4,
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
                orth = zeropower_via_newtonschulz5(u, steps=ns_steps).to(p.dtype)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)
        return loss


# ---------------------------------------------------------------------------
# Zero-Logit-Materialization Chunked Losses (Soft-MTP & DASH Top-64)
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
    """Soft-MTP (arXiv:2610.38331 Alg. 1): Zero-logit-materialization exact KL distillation.

    For frozen teacher NTP hidden `teacher_h0` [B, T, d] and draft slot-k hidden `draft_h_list[k-1]`
    [B, T-k, d] predicting `targets[:, k:]` under shared `lm_head` W:
      loss_draft = sum_k w_k * CE(W @ h_k, y[:, k:])
      h0_aug[:, k:] += s_k * (h_k.detach() - h_k),  where s_k = w_k * T / (T - k)
      loss_ntp = CE(W @ h0_aug, y)
      grad_{h_k}(loss_ntp + loss_draft) = (w_k / (T - k)) * W^T (p_k - q_t)  (one-hot y cancels!)
    """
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
        # Add gradient hook without changing forward value of h0_aug (hk.detach() - hk == 0 in fwd!)
        pad_left = torch.zeros(bsz, k, hk.shape[-1], device=hk.device, dtype=hk.dtype)
        delta_k = torch.cat([pad_left, sk * (hk.detach() - hk)], dim=1)
        h0_aug = h0_aug + delta_k

    loss_ntp = chunked_linear_ce(h0_aug, shared_lm_head_weight, targets, chunk_tokens=chunk_tokens)
    return loss_ntp + loss_draft


def dash_top64_ce_loss(
    h_draft: torch.Tensor,
    slim_head: SlimSpecLmHead,
    top64_ids: torch.Tensor,
    top64_logits: torch.Tensor,
    slot_decay_tau: float = 7.0,
    temperature: float = 1.0,
    vocab_chunk: int = 32768,
) -> torch.Tensor:
    """DASH (arXiv:2612.38234 §3.2) Top-64 renormalized CE loss for SlimSpec r=384 LM head.

    Never materializes [B, K, 262144]: computes exact full-vocab logsumexp in vocab chunks
    and gathers only the 64 teacher target rows per draft slot!
    `h_draft`: `[B, K_draft, d]` (slots 1..K-1 or 2..K-1)
    `top64_ids`: `[B, K_draft, 64]` int64
    `top64_logits`: `[B, K_draft, 64]` float
    """
    bsz, k_slots, _ = h_draft.shape
    z = slim_head.project_lowrank(h_draft).float()  # [B, K_draft, r]
    z_flat = z.reshape(-1, slim_head.rank)  # [N, r]
    w_up = slim_head.w_up.weight  # [V, r]

    # 1. Exact full-vocab logsumexp(z @ W_up^T) in memory-bounded vocab chunks
    lse = None
    for start in range(0, slim_head.vocab_size, vocab_chunk):
        end = min(start + vocab_chunk, slim_head.vocab_size)
        logits_c = F.linear(z_flat, w_up[start:end].float())  # [N, C]
        lse_c = torch.logsumexp(logits_c, dim=-1)  # [N]
        lse = lse_c if lse is None else torch.logaddexp(lse, lse_c)
    assert lse is not None
    lse = lse.view(bsz, k_slots)  # [B, K_draft]

    # 2. Exact student logits at teacher top-64 token IDs only: [B, K_draft, 64]
    w_top = F.embedding(top64_ids.long(), w_up).float()  # [B, K_draft, 64, r]
    s_top = torch.einsum("bkr,bkcr->bkc", z, w_top)  # [B, K_draft, 64]

    # 3. Teacher top-64 renormalized distribution p_t = softmax(top64_logits / T)
    p_t = F.softmax(top64_logits.float() / temperature, dim=-1)
    # Cross-entropy: -sum_c p_t[c] * (s_top[c] - lse) = lse - sum_c p_t[c] * s_top[c]
    ce_per_slot = lse - (p_t * s_top).sum(dim=-1)  # [B, K_draft]

    # 4. Exponential slot decay w_k = exp(-k / 7)
    slot_idx = torch.arange(k_slots, device=h_draft.device, dtype=torch.float32)
    w_slot = torch.exp(-slot_idx / slot_decay_tau)
    w_slot = w_slot / w_slot.sum()
    return (ce_per_slot.mean(dim=0) * w_slot).sum()


# ---------------------------------------------------------------------------
# Synthetic Mini-Batch Generator (for smoke tests & VRAM benchmarking)
# ---------------------------------------------------------------------------
def make_synthetic_batch(
    cfg: DashDmtpConfig,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    dsa_r: int = 64,
    carry_len: int = 4,
    top_k: int = 64,
) -> Dict[str, torch.Tensor]:
    # Deterministic structured pattern so a tiny drafter genuinely learns to drop loss quickly!
    base = torch.randint(16, min(256, cfg.vocab_size - 32), (batch_size, 1), device=device)
    offsets = torch.arange(cfg.block_size, device=device).unsqueeze(0)
    target_ids = (base + offsets * 3) % (cfg.vocab_size - 16) + 8

    # DMTP dual-anchor input: [A, T1, MASK, ..., MASK]
    block_ids = torch.full((batch_size, cfg.block_size), cfg.mask_token_id, dtype=torch.long, device=device)
    block_ids[:, 0] = target_ids[:, 0]
    block_ids[:, 1] = target_ids[:, 1]

    # Synthetic h_mtp, GDP states, DSA latents, rejected carryover
    h_mtp = torch.randn(batch_size, cfg.hidden_size, device=device, dtype=dtype) * 0.1
    gdp_states = [
        torch.randn(batch_size, cfg.gdp_heads, cfg.gdp_v_dim, cfg.gdp_k_dim, device=device, dtype=torch.float32) * 0.05
        for _ in range(cfg.num_layers)
    ]
    dsa_k = [
        torch.randn(batch_size, dsa_r, cfg.dsa_kv_dim, device=device, dtype=dtype) * 0.1
        for _ in range(cfg.num_layers)
    ]
    dsa_v = [
        torch.randn(batch_size, dsa_r, cfg.dsa_kv_dim, device=device, dtype=dtype) * 0.1
        for _ in range(cfg.num_layers)
    ]
    rej_h = torch.randn(batch_size, carry_len, cfg.hidden_size, device=device, dtype=dtype) * 0.1

    # Teacher top-64 centered sharply around ground-truth target_ids[:, 2:] (slots predicting T2..TK-1)
    k_draft = cfg.block_size - 2
    gt = target_ids[:, 2:]  # [B, K-2]
    k_eff = min(top_k, cfg.vocab_size)
    alt = torch.arange(k_eff, device=device).view(1, 1, k_eff)
    top64_ids = (gt.unsqueeze(-1) + alt) % cfg.vocab_size
    top64_logits = torch.full((batch_size, k_draft, k_eff), -4.0, device=device, dtype=torch.float32)
    top64_logits[:, :, 0] = 6.0  # sharp teacher peak on true next token
    top64_logits[:, :, 1] = 2.0

    return {
        "block_ids": block_ids,
        "target_ids": target_ids,
        "h_mtp": h_mtp,
        "gdp_states": gdp_states,
        "dsa_k": dsa_k,
        "dsa_v": dsa_v,
        "rej_h": rej_h,
        "top64_ids": top64_ids,
        "top64_logits": top64_logits,
    }


def verify_soft_mtp_kl_exactness(device: torch.device) -> float:
    """Mathematically prove Soft-MTP Alg. 1 gradient == explicit KL(q_t || p_k) gradient."""
    torch.manual_seed(0)
    bsz, seq_t, d, v = 2, 6, 32, 64
    h0 = torch.randn(bsz, seq_t, d, device=device)
    w = torch.randn(v, d, device=device) * 0.1
    targets = torch.randint(0, v, (bsz, seq_t), device=device)
    hk1 = torch.randn(bsz, seq_t - 1, d, device=device, requires_grad=True)
    hk2 = torch.randn(bsz, seq_t - 2, d, device=device, requires_grad=True)

    # 1. Soft-MTP zero-logit-materialization gradient
    loss_sm = soft_mtp_kl_loss(h0, [hk1, hk2], targets, w, slot_weights=[0.6, 0.4], chunk_tokens=4)
    g1_sm, g2_sm = torch.autograd.grad(loss_sm, [hk1, hk2])

    # 2. Explicit KL(q_t || p_k) gradient
    hk1_ref = hk1.detach().clone().requires_grad_(True)
    hk2_ref = hk2.detach().clone().requires_grad_(True)
    q = F.softmax(F.linear(h0, w), dim=-1).detach()
    log_p1 = F.log_softmax(F.linear(hk1_ref, w), dim=-1)
    log_p2 = F.log_softmax(F.linear(hk2_ref, w), dim=-1)
    kl1 = -(q[:, 1:] * log_p1).sum(dim=-1).mean()
    kl2 = -(q[:, 2:] * log_p2).sum(dim=-1).mean()
    loss_ref = 0.6 * kl1 + 0.4 * kl2
    g1_ref, g2_ref = torch.autograd.grad(loss_ref, [hk1_ref, hk2_ref])

    max_err = max((g1_sm - g1_ref).abs().max().item(), (g2_sm - g2_ref).abs().max().item())
    assert max_err < 1e-5, f"Soft-MTP KL gradient mismatch: {max_err}"
    return max_err


def cosine_lr_multiplier(step: int, warmup: int, total: int, min_ratio: float = 0.05) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_smoke_test(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    t0 = time.perf_counter()
    print(f"[smoke] device={device} dtype={dtype}", flush=True)

    # 1. Mathematical proof of Soft-MTP zero-logit-materialization KL gradient exactness
    kl_err = verify_soft_mtp_kl_exactness(device)
    print(f"[smoke] Soft-MTP KL grad parity PASS (max_abs_err={kl_err:.2e})", flush=True)

    # 2. End-to-end tiny-smoke training loop (DMTP + DASH GDP + DFly2 DSA + xPress + Pass2 + SlimSpec)
    torch.manual_seed(42)
    cfg = DashDmtpConfig.from_preset("tiny-smoke")
    model = DashDmtpDraftModel(cfg).to(device=device, dtype=dtype)
    model.train()

    muon_params, adamw_params = model.partition_muon_adamw_params(freeze_embeddings=False)
    opt_muon = Muon(muon_params, lr=3e-3, momentum=0.95, weight_decay=1e-4)
    opt_adamw = torch.optim.AdamW(adamw_params, lr=5e-3, weight_decay=1e-4)

    fixed_batch = make_synthetic_batch(cfg, batch_size=4, device=device, dtype=dtype, dsa_r=32)
    losses: List[float] = []
    for step in range(12):
        opt_muon.zero_grad(set_to_none=True)
        opt_adamw.zero_grad(set_to_none=True)
        h = model.forward_hidden(
            fixed_batch["block_ids"],
            h_mtp=fixed_batch["h_mtp"],
            pos_offset=128,
            gdp_states=fixed_batch["gdp_states"],
            dsa_k_latents=fixed_batch["dsa_k"],
            dsa_v_latents=fixed_batch["dsa_v"],
            rejected_hidden=fixed_batch["rej_h"],
            run_pass2=(step % 2 == 1),
        )
        # Predict slots T2..T15 (indices 1..14 predict tokens 2..15 in DMTP!)
        loss = dash_top64_ce_loss(
            h[:, 1:-1, :],
            model.slim_head,
            fixed_batch["top64_ids"],
            fixed_batch["top64_logits"],
            vocab_chunk=1024,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_muon.step()
        opt_adamw.step()
        losses.append(float(loss.item()))

    print(
        f"[smoke] tiny-smoke 12-step loss: start={losses[0]:.4f} -> end={losses[-1]:.4f} "
        f"(drop={losses[0] - losses[-1]:.4f})",
        flush=True,
    )
    assert losses[-1] < losses[0] - 1.0, f"Loss failed to drop cleanly: {losses}"

    # 3. Checkpoint save/load + NVFP4 pack & unpack round-trip verification
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "smoke_ckpt.pt"
    dashbin_path = out_dir / "smoke_dash.dashbin"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, ckpt_path)
    pack_stats = pack_checkpoint_to_dashbin(ckpt_path, dashbin_path)
    verify_stats = verify_dashbin_file(dashbin_path)
    print(
        f"[smoke] NVFP4 pack+verify PASS: {pack_stats['total_bytes']/1024:.1f} KiB, "
        f"min_cos={pack_stats['min_cosine']:.5f}, verified_tensors={verify_stats['num_tensors']}",
        flush=True,
    )

    # 4. Full-scale `compact3` (340M, 3072H / 262,144V / SlimSpec r=384) RTX 4080 SUPER VRAM check
    if device.type == "cuda":
        del model, opt_muon, opt_adamw, fixed_batch
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        full_cfg = DashDmtpConfig.from_preset("compact3")
        full_model = DashDmtpDraftModel(full_cfg).to(device=device, dtype=torch.bfloat16)
        full_model.set_gradient_checkpointing(True)
        full_model.train()
        # Keep frozen target embeddings on CPU/runtime-shared to mirror real training on 16 GiB GPU!
        full_model.embed_tokens.to("cpu")
        mu_p, ad_p = full_model.partition_muon_adamw_params(freeze_embeddings=True)
        opt_m = Muon(mu_p, lr=1e-4)
        opt_a = torch.optim.AdamW(ad_p, lr=3e-4)

        b_full = make_synthetic_batch(full_cfg, batch_size=2, device=device, dtype=torch.bfloat16, dsa_r=256)
        # Embed on CPU -> move tiny [B, 16, 3072] BF16 batch to GPU (192 KiB vs 1.5 GiB table!)
        x_emb = full_model.embed_tokens(b_full["block_ids"].cpu()).to(device=device, dtype=torch.bfloat16)
        if full_model.dmtp_injector is not None:
            x_emb = full_model.dmtp_injector(x_emb, b_full["h_mtp"])
        carry = b_full["rej_h"] + full_model.carryover_marker.to(torch.bfloat16)
        h_out = full_model._run_backbone(
            x_emb,
            pos_offset=256,
            gdp_states=b_full["gdp_states"],
            dsa_k_latents=b_full["dsa_k"],
            dsa_v_latents=b_full["dsa_v"],
            ctx_hidden=None,
            carryover_hidden=carry,
        )
        if full_model.xpress is not None:
            h_out = full_model.xpress(h_out)
        loss_full = dash_top64_ce_loss(
            h_out[:, 1:-1, :],
            full_model.slim_head,
            b_full["top64_ids"],
            b_full["top64_logits"],
            vocab_chunk=32768,
        )
        loss_full.backward()
        opt_m.step()
        opt_a.step()
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        counts = full_model.count_parameters()
        nvfp4_mib = counts["deployed_without_target_embed"] * 0.53125 / (1024**2)
        print(
            f"[smoke] FULL compact3 ({counts['deployed_without_target_embed']/1e6:.1f}M deployed, "
            f"~{nvfp4_mib:.1f} MiB NVFP4) fwd+bwd+Muon+AdamW PASS: "
            f"loss={loss_full.item():.4f}, peak_vram={peak_gib:.2f} GiB (budget 12.4 GiB)",
            flush=True,
        )
        assert peak_gib < 11.5, f"Peak VRAM {peak_gib:.2f} GiB too close to 12.4 GiB limit!"

    print(f"[smoke] ALL CHECKS PASSED in {time.perf_counter() - t0:.1f}s", flush=True)


def run_train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    cfg = DashDmtpConfig.from_preset(args.preset)
    model = DashDmtpDraftModel(cfg).to(device=device, dtype=dtype)
    if args.warmstart_dflash2:
        ws = model.warm_start_from_dflash2(args.warmstart_dflash2)
        print(f"[train] warm-started from {args.warmstart_dflash2}: {ws}", flush=True)
    if args.grad_checkpoint:
        model.set_gradient_checkpointing(True)
    if args.cpu_embed and device.type == "cuda":
        model.embed_tokens.to("cpu")

    muon_params, adamw_params = model.partition_muon_adamw_params(freeze_embeddings=True)
    opt_muon = Muon(muon_params, lr=args.muon_lr, momentum=0.95, weight_decay=1e-4)
    opt_adamw = torch.optim.AdamW(adamw_params, lr=args.adamw_lr, weight_decay=1e-4)

    shard = torch.load(args.shard, map_location="cpu", weights_only=False)
    input_ids = shard["input_ids"]  # [N, L]
    has_top64 = "top64_ids" in shard and "top64_logits" in shard
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    for step in range(args.steps):
        mult = cosine_lr_multiplier(step, args.warmup_steps, args.steps)
        for g in opt_muon.param_groups:
            g["lr"] = args.muon_lr * mult
        for g in opt_adamw.param_groups:
            g["lr"] = args.adamw_lr * mult

        opt_muon.zero_grad(set_to_none=True)
        opt_adamw.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            idx = torch.randint(0, input_ids.shape[0], (args.batch_size,))
            seq = input_ids[idx]
            max_start = max(1, seq.shape[1] - cfg.block_size)
            pos = int(torch.randint(0, max_start, (1,)).item())
            target_blk = seq[:, pos : pos + cfg.block_size].long()

            block_ids = torch.full_like(target_blk, cfg.mask_token_id)
            block_ids[:, 0] = target_blk[:, 0]
            block_ids[:, 1] = target_blk[:, 1]

            if args.cpu_embed and device.type == "cuda":
                x = model.embed_tokens(block_ids).to(device=device, dtype=dtype)
                h = model._run_backbone(x, pos_offset=pos, gdp_states=None, dsa_k_latents=None, dsa_v_latents=None, ctx_hidden=None, carryover_hidden=None)
                if model.xpress is not None:
                    h = model.xpress(h)
            else:
                h = model.forward_hidden(block_ids.to(device), pos_offset=pos)

            if has_top64:
                t64_ids = shard["top64_ids"][idx, pos + 2 : pos + cfg.block_size].to(device)
                t64_log = shard["top64_logits"][idx, pos + 2 : pos + cfg.block_size].to(device)
                loss = dash_top64_ce_loss(h[:, 1:-1, :], model.slim_head, t64_ids, t64_log)
            else:
                # Hard-target chunked CE fallback when teacher top-64 dump is not attached yet
                gt = target_blk[:, 2:].to(device)
                z = model.slim_head.project_lowrank(h[:, 1:-1, :])
                loss = chunked_linear_ce(z, model.slim_head.w_up.weight, gt, chunk_tokens=32)

            (loss / args.grad_accum).backward()
            accum_loss += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_muon.step()
        opt_adamw.step()

        if (step + 1) % args.log_every == 0 or step == 0:
            print(f"[train] step={step+1}/{args.steps} loss={accum_loss:.4f} lr_mult={mult:.3f}", flush=True)
        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps:
            ckpt = out_dir / f"dash_step{step+1}.pt"
            torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "step": step + 1}, ckpt)
            print(f"[train] saved {ckpt}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train DASH + DMTP + DFly2 + SlimSpec drafter")
    ap.add_argument("--smoke-test", action="store_true", help="Run full verification smoke test (<60s)")
    ap.add_argument("--preset", default="compact3", choices=["compact3", "warmstart-df2", "warmstart-df2-5l", "tiny-smoke"])
    ap.add_argument("--shard", default=None, help="Path to training .pt shard")
    ap.add_argument("--warmstart-dflash2", default=None, help="Optional nemochonk-nano-95b-dflash2/model.safetensors")
    ap.add_argument("--out-dir", default="/tmp/dash_distill_run", help="Checkpoint output directory")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--muon-lr", type=float, default=1e-4)
    ap.add_argument("--adamw-lr", type=float, default=3e-4)
    ap.add_argument("--grad-checkpoint", action="store_true", default=True)
    ap.add_argument("--cpu-embed", action="store_true", default=True)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=250)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test(args)
    else:
        if not args.shard:
            raise SystemExit("--shard is required unless --smoke-test is passed")
        run_train(args)


if __name__ == "__main__":
    main()
