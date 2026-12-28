#!/usr/bin/env python3
"""Unified Hybrid Block Drafter: DMTP + DASH + DFly2 + SlimSpec for NemoChonk-Nano-95B-A7B.

Architecture references (100% lossless target verification):
- DMTP (arXiv:2611.37561): Native MTP T1 initiation with zero-init rank-256 T1-only residual.
- DASH (arXiv:2612.38234): In-place target GDP/GDN recurrent state reader, rejected-hidden-state
  carryover, weight-shared Pass 2, and xPress rank-256 causal logit refiner.
- DFly2 (arXiv:2611.34776): Shared target DSA cached latents + top-2048 indexer selection
  (zero drafter KV cache, zero drafter indexer, zero prefill commit cost).
- SlimSpec (arXiv:2605.10453): Factorized r=d/8 (r=384 for d=3072) full-262K low-rank draft
  LM head (`Linear(d, r) -> Linear(r, V)`), 4-5x faster draft head with 0% vocab truncation.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class DashDmtpConfig:
    """Configuration for DashDmtpDraftModel aligned to Mistral 5 NemoChonk-Nano-95B."""

    hidden_size: int = 3072
    intermediate_size: int = 4096
    num_layers: int = 3
    num_attention_heads: int = 24
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 262_144
    block_size: int = 16
    mask_token_id: int = 999
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    no_rope_last_layer: bool = True

    # DMTP (arXiv:2611.37561): T1-only zero-init bottleneck from frozen native MTP h_mtp
    use_dmtp: bool = True
    dmtp_rank: int = 256

    # DASH (arXiv:2612.38234): Target GDP recurrent state reader (NemoChonk: 24 heads, d_k=128, d_v=64)
    use_gdp_reader: bool = True
    gdp_heads: int = 24
    gdp_k_dim: int = 128
    gdp_v_dim: int = 64
    gdp_tap_layers: Tuple[int, ...] = (7, 18, 30)  # GDP mixer indices (blocks 10, 23, 38)

    # DFly2 (arXiv:2611.34776): Target DSA KV latent sharing (NemoChonk: 8 DSA layers, d=256, topk=2048)
    use_dfly2_dsa: bool = True
    dsa_kv_dim: int = 256
    dsa_tap_layers: Tuple[int, ...] = (1, 4, 7)  # DSA mixer indices (blocks 7, 22, 36)

    # LinearSpec (arXiv:2612.02985 §4.3): Zero-init Successor Read on shared DSA latents
    use_successor_read: bool = False
    successor_heads: int = 4
    successor_topk: int = 8

    # DASH high-ROI zero-init add-ons
    use_carryover: bool = True
    use_pass2: bool = True
    pass2_rank: int = 256
    use_xpress: bool = True
    xpress_rank: int = 256

    # SlimSpec (arXiv:2605.10453): Low-rank draft LM head (r = d / 8 = 384)
    use_slimspec: bool = True
    slim_rank: int = 384

    # Optional DFlash-2 tap-fusion compatibility (`fc.weight [d, 5*d]` + `hidden_norm`) for warm-start
    use_tap_fc: bool = False
    num_taps: int = 5
    tap_target_layers: Tuple[int, ...] = (0, 10, 19, 29, 39)

    preset_name: str = "compact3"

    @classmethod
    def from_preset(cls, name: str) -> "DashDmtpConfig":
        if name == "runtime-df2":
            return cls(
                hidden_size=3072,
                intermediate_size=12288,
                num_layers=3,
                num_attention_heads=24,
                num_kv_heads=8,
                head_dim=128,
                vocab_size=262_144,
                block_size=16,
                slim_rank=384,
                gdp_tap_layers=(7, 18, 30),
                dsa_tap_layers=(1, 4, 7),
                use_dmtp=True,
                use_gdp_reader=True,
                use_dfly2_dsa=True,
                use_slimspec=True,
                use_tap_fc=False,
                use_carryover=False,
                use_pass2=False,
                use_xpress=False,
                preset_name="runtime-df2",
            )
        if name == "runtime-compact3":
            return cls(
                hidden_size=3072,
                intermediate_size=4096,
                num_layers=3,
                num_attention_heads=24,
                num_kv_heads=8,
                head_dim=128,
                vocab_size=262_144,
                block_size=16,
                slim_rank=384,
                gdp_tap_layers=(7, 18, 30),
                dsa_tap_layers=(1, 4, 7),
                use_dmtp=True,
                use_gdp_reader=True,
                use_dfly2_dsa=True,
                use_slimspec=True,
                use_tap_fc=False,
                use_carryover=False,
                use_pass2=False,
                use_xpress=False,
                preset_name="runtime-compact3",
            )
        if name == "compact3":
            return cls(
                hidden_size=3072,
                intermediate_size=4096,
                num_layers=3,
                num_attention_heads=24,
                num_kv_heads=8,
                head_dim=128,
                vocab_size=262_144,
                block_size=16,
                slim_rank=384,
                gdp_tap_layers=(7, 18, 30),
                dsa_tap_layers=(1, 4, 7),
                use_tap_fc=False,
                preset_name="compact3",
            )
        if name == "warmstart-df2":
            return cls(
                hidden_size=3072,
                intermediate_size=12288,
                num_layers=3,
                num_attention_heads=24,
                num_kv_heads=8,
                head_dim=128,
                vocab_size=262_144,
                block_size=16,
                slim_rank=384,
                gdp_tap_layers=(7, 18, 30),
                dsa_tap_layers=(1, 4, 7),
                use_tap_fc=True,
                preset_name="warmstart-df2",
            )
        if name == "warmstart-df2-5l":
            return cls(
                hidden_size=3072,
                intermediate_size=12288,
                num_layers=5,
                num_attention_heads=24,
                num_kv_heads=8,
                head_dim=128,
                vocab_size=262_144,
                block_size=16,
                slim_rank=384,
                gdp_tap_layers=(4, 11, 18, 25, 31),
                dsa_tap_layers=(0, 2, 4, 6, 7),
                use_tap_fc=True,
                preset_name="warmstart-df2-5l",
            )
        if name == "tiny-smoke":
            return cls(
                hidden_size=256,
                intermediate_size=512,
                num_layers=2,
                num_attention_heads=4,
                num_kv_heads=2,
                head_dim=64,
                vocab_size=4096,
                block_size=16,
                mask_token_id=999,
                dmtp_rank=64,
                gdp_heads=4,
                gdp_k_dim=32,
                gdp_v_dim=16,
                gdp_tap_layers=(0, 1),
                dsa_kv_dim=64,
                dsa_tap_layers=(0, 1),
                pass2_rank=64,
                xpress_rank=64,
                slim_rank=32,
                use_tap_fc=False,
                preset_name="tiny-smoke",
            )
        raise ValueError(f"Unknown preset: {name}")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("gdp_tap_layers", "dsa_tap_layers", "tap_target_layers"):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DashDmtpConfig":
        dd = dict(d)
        for k in ("gdp_tap_layers", "dsa_tap_layers", "tap_target_layers"):
            if k in dd:
                dd[k] = tuple(dd[k])
        return cls(**dd)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(orig) * self.weight.to(orig)


def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float = 10_000.0) -> torch.Tensor:
    """Apply NeoX half-rotated RoPE to `x` [B, H, L, hd] at integer `positions` [L] or [B, L]."""
    hd = x.shape[-1]
    half = hd // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos_f = positions.float()
    if pos_f.ndim == 1:
        freqs = torch.outer(pos_f, inv_freq)[None, None, :, :]  # [1, 1, L, half]
    else:
        freqs = torch.einsum("bl,d->bld", pos_f, inv_freq)[:, None, :, :]
    cos = freqs.cos().to(x.dtype)
    sin = freqs.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def dequantize_dsa_kv_rows(raw_u8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact dequantization of NemoChonk 544B FP8 DSA KV rows matching `k_nc_dash_dfly2_attn`.

    Row layout (`NC_DSA_KV_ROW_BYTES = 544`):
      - `[0..256)`:   K in FP8 E4M3FN (`float8_e4m3fn`), 2 blocks of 128
      - `[256..512)`: V in FP8 E4M3FN (`float8_e4m3fn`), 2 blocks of 128
      - `[512..520)`: `k_sc[2]` float32 (`k_sc[0]` for dims 0..127, `k_sc[1]` for dims 128..255)
      - `[520..528)`: `v_sc[2]` float32 (`v_sc[0]` for dims 0..127, `v_sc[1]` for dims 128..255)
      - `[528..544)`: 16B zero padding

    Accepts `raw_u8` of shape `[..., 544]` (`torch.uint8`) and returns `(k_f32, v_f32)` of shape `[..., 256]`.
    """
    assert raw_u8.dtype == torch.uint8 and raw_u8.shape[-1] == 544
    lead = raw_u8.shape[:-1]
    flat = raw_u8.reshape(-1, 544).contiguous()
    k_fp8 = flat[:, :256].view(torch.float8_e4m3fn).to(torch.float32)
    v_fp8 = flat[:, 256:512].view(torch.float8_e4m3fn).to(torch.float32)
    scales = flat[:, 512:528].contiguous().view(torch.float32)  # [N, 4]
    k_sc = scales[:, 0:2]  # [N, 2]
    v_sc = scales[:, 2:4]  # [N, 2]
    k_f32 = (k_fp8.view(-1, 2, 128) * k_sc.unsqueeze(-1)).view(*lead, 256)
    v_f32 = (v_fp8.view(-1, 2, 128) * v_sc.unsqueeze(-1)).view(*lead, 256)
    return k_f32, v_f32


class DmtpT1Injector(nn.Module):
    """DMTP (arXiv:2611.37561 §4.1-4.3): Zero-init T1-only residual from frozen native MTP h_mtp.

    Delta = W_up(SiLU(W_down(RMSNorm(sg(h_mtp))))), with W_up initialized to 0.
    Only modifies slot 1 (E(T1) + Delta); anchor slot 0 and MASK slots 2..K-1 remain untouched.
    """

    def __init__(self, hidden_size: int, rank: int = 256, eps: float = 1e-6):
        super().__init__()
        self.norm = RMSNorm(hidden_size, eps=eps)
        self.w_down = nn.Linear(hidden_size, rank, bias=False)
        self.w_up = nn.Linear(rank, hidden_size, bias=False)
        nn.init.normal_(self.w_down.weight, std=0.02)
        nn.init.zeros_(self.w_up.weight)

    def forward(self, x_blk: torch.Tensor, h_mtp: Optional[torch.Tensor]) -> torch.Tensor:
        if h_mtp is None:
            return x_blk
        delta = self.w_up(F.silu(self.w_down(self.norm(h_mtp.detach()))))  # [B, D]
        out = x_blk.clone()
        out[:, 1, :] = out[:, 1, :] + delta.to(out.dtype)
        return out


class DashGdpStateReader(nn.Module):
    """DASH (arXiv:2612.38234 §2.2): In-place batched reader of target post-anchor GDP state S.

    Target NemoChonk GDP state per layer: S in R^{H_v x d_v x d_k} (24 x 64 x 128 FP32 = 768 KiB).
      q_t = L2Norm(W_q h_t)          in R^{H_v x d_k}
      o_t = S @ q_t  (FP32)          in R^{H_v x d_v}  (1,536 dims)
      h_t <- h_t + W_o(RMSNorm(o_t)) with W_o zero-initialized!
    """

    def __init__(
        self,
        hidden_size: int,
        gdp_heads: int = 24,
        gdp_k_dim: int = 128,
        gdp_v_dim: int = 64,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.gdp_heads = gdp_heads
        self.gdp_k_dim = gdp_k_dim
        self.gdp_v_dim = gdp_v_dim
        self.in_norm = RMSNorm(hidden_size, eps=eps)
        self.w_q = nn.Linear(hidden_size, gdp_heads * gdp_k_dim, bias=False)
        self.o_norm = RMSNorm(gdp_heads * gdp_v_dim, eps=eps)
        self.w_o = nn.Linear(gdp_heads * gdp_v_dim, hidden_size, bias=False)
        nn.init.normal_(self.w_q.weight, std=0.02)
        nn.init.zeros_(self.w_o.weight)

    def forward(self, h: torch.Tensor, gdp_state: Optional[torch.Tensor]) -> torch.Tensor:
        if gdp_state is None:
            return h
        # gdp_state: [B, H_v, d_v, d_k] (matches NemoChonk GDP_STATE_S_OFF [24, 64, 128] FP32)
        bsz, k_len, _ = h.shape
        q = self.w_q(self.in_norm(h)).view(bsz, k_len, self.gdp_heads, self.gdp_k_dim)
        # Exact parity with `k_nc_dash_gdp_read`: rsqrtf(sum(q^2) + 1e-6f)
        qf = q.float()
        q_f32 = qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        o_f32 = torch.einsum("bkhd,bhvd->bkhv", q_f32, gdp_state.float())
        o_flat = o_f32.reshape(bsz, k_len, self.gdp_heads * self.gdp_v_dim).to(h.dtype)
        return h + self.w_o(self.o_norm(o_flat))


class DFly2SharedDsaAttention(nn.Module):
    """DFly2 (arXiv:2611.34776 §4): Bidirectional block GQA sharing target DSA top-2048 latents.

    Zero drafter KV cache, zero drafter indexer, zero prefill commit:
    - Projects target cached DSA latents C_R [B, R, dsa_kv_dim] (at target top-2048 indices R_i)
      into draft K/V heads via W_uk/W_uv, concatenated with bidirectional block [K_blk, V_blk]
      and optional DASH rejected carryover [K_rej, V_rej].
    - Also accepts optional `ctx_kv_states` [B, C, D] when warm-starting from DFlash-2 tap-fusion.
    """

    def __init__(self, cfg: DashDmtpConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        self.num_q_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.q_dim = self.num_q_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.use_rope = not (cfg.no_rope_last_layer and layer_idx == cfg.num_layers - 1)
        self.rope_theta = cfg.rope_theta
        self.use_dfly2_dsa = cfg.use_dfly2_dsa

        self.q_proj = nn.Linear(cfg.hidden_size, self.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

        if self.use_dfly2_dsa:
            # Target DSA KV row holds K[256] and V[256]; project into draft KV heads [H_kv * hd]
            self.dsa_k_up = nn.Linear(cfg.dsa_kv_dim, self.kv_dim, bias=False)
            self.dsa_v_up = nn.Linear(cfg.dsa_kv_dim, self.kv_dim, bias=False)
            nn.init.normal_(self.dsa_k_up.weight, std=0.02)
            nn.init.zeros_(self.dsa_v_up.weight)

        self.use_successor_read = cfg.use_successor_read and self.use_dfly2_dsa
        self.successor_heads = cfg.successor_heads
        self.successor_topk = cfg.successor_topk
        if self.use_successor_read:
            # LinearSpec (arXiv:2612.02985 §4.3): anchor query matches target DSA keys -> top-8
            # positions p_n, then slot j gathers V[p_n + j] through a zero-init output projection.
            self.succ_head_dim = cfg.dsa_kv_dim // max(cfg.successor_heads, 1)
            self.succ_q_proj = nn.Linear(cfg.hidden_size, cfg.dsa_kv_dim, bias=False)
            self.succ_o_proj = nn.Linear(cfg.dsa_kv_dim, cfg.hidden_size, bias=False)
            nn.init.normal_(self.succ_q_proj.weight, std=0.02)
            nn.init.zeros_(self.succ_o_proj.weight)

    def forward(
        self,
        h: torch.Tensor,
        pos_offset: int | torch.Tensor = 0,
        dsa_k_latents: Optional[torch.Tensor] = None,
        dsa_v_latents: Optional[torch.Tensor] = None,
        dsa_attn_mask: Optional[torch.Tensor] = None,
        dsa_v_successors: Optional[torch.Tensor] = None,
        ctx_hidden: Optional[torch.Tensor] = None,
        carryover_hidden: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, k_len, _ = h.shape
        q = self.q_proj(h).view(bsz, k_len, self.num_q_heads, self.head_dim).transpose(1, 2)
        k_blk = self.k_proj(h).view(bsz, k_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_blk = self.v_proj(h).view(bsz, k_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k_blk = self.k_norm(k_blk)
        if self.use_rope:
            if isinstance(pos_offset, torch.Tensor):
                # pos_offset: [B] -> blk_pos: [B, K]
                blk_pos = pos_offset.to(device=h.device, dtype=torch.long).unsqueeze(1) + torch.arange(
                    k_len, device=h.device
                ).unsqueeze(0)
            else:
                blk_pos = torch.arange(pos_offset, pos_offset + k_len, device=h.device)
            q = apply_rope(q, blk_pos, theta=self.rope_theta)
            k_blk = apply_rope(k_blk, blk_pos, theta=self.rope_theta)

        k_parts = []
        v_parts = []
        mask_parts = []

        # 1. DFly2 shared target DSA top-2048 cached KV latents (0 drafter KV cache!)
        # Keep dsa_k_up linear (no k_norm) so sm_120a exact W_uk absorption into Q is bit-identical.
        if self.use_dfly2_dsa and dsa_k_latents is not None and dsa_v_latents is not None:
            r_len = dsa_k_latents.shape[1]
            k_dsa = self.dsa_k_up(dsa_k_latents).view(bsz, r_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_dsa = self.dsa_v_up(dsa_v_latents).view(bsz, r_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            k_parts.append(k_dsa)
            v_parts.append(v_dsa)
            if dsa_attn_mask is not None:
                mask_parts.append(dsa_attn_mask.to(device=h.device, dtype=torch.bool))
            else:
                mask_parts.append(torch.ones((bsz, r_len), device=h.device, dtype=torch.bool))

        # 2. Optional DFlash-2 tap-fused context hidden states
        if ctx_hidden is not None and ctx_hidden.shape[1] > 0:
            c_len = ctx_hidden.shape[1]
            k_ctx = self.k_proj(ctx_hidden).view(bsz, c_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_ctx = self.v_proj(ctx_hidden).view(bsz, c_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            k_ctx = self.k_norm(k_ctx)
            if self.use_rope:
                if isinstance(pos_offset, torch.Tensor):
                    base_c = (pos_offset.to(device=h.device, dtype=torch.long) - c_len).clamp(min=0).unsqueeze(1)
                    ctx_pos = base_c + torch.arange(c_len, device=h.device).unsqueeze(0)
                else:
                    ctx_pos = torch.arange(max(0, pos_offset - c_len), max(0, pos_offset - c_len) + c_len, device=h.device)
                k_ctx = apply_rope(k_ctx, ctx_pos, theta=self.rope_theta)
            k_parts.append(k_ctx)
            v_parts.append(v_ctx)
            mask_parts.append(torch.ones((bsz, c_len), device=h.device, dtype=torch.bool))

        # 3. DASH rejected-hidden-state carryover (free — target verify already computed them!)
        if carryover_hidden is not None and carryover_hidden.shape[1] > 0:
            j_len = carryover_hidden.shape[1]
            k_rej = self.k_proj(carryover_hidden).view(bsz, j_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_rej = self.v_proj(carryover_hidden).view(bsz, j_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            k_parts.append(self.k_norm(k_rej))
            v_parts.append(v_rej)
            mask_parts.append(torch.ones((bsz, j_len), device=h.device, dtype=torch.bool))

        # 4. Bidirectional current draft block
        k_parts.append(k_blk)
        v_parts.append(v_blk)
        mask_parts.append(torch.ones((bsz, k_len), device=h.device, dtype=torch.bool))
        k_all = torch.cat(k_parts, dim=2)
        v_all = torch.cat(v_parts, dim=2)

        attn_mask = None
        if dsa_attn_mask is not None and self.use_dfly2_dsa and dsa_k_latents is not None:
            # Shape [B, 1, 1, L_total] bool (True = attend, False = mask out)
            attn_mask = torch.cat(mask_parts, dim=1)[:, None, None, :]

        # Expand GQA KV heads if PyTorch SDPA enable_gqa isn't needed or for clarity
        if self.num_kv_heads != self.num_q_heads:
            rep = self.num_q_heads // self.num_kv_heads
            k_all = k_all.repeat_interleave(rep, dim=1)
            v_all = v_all.repeat_interleave(rep, dim=1)

        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, k_len, self.q_dim)
        res = self.o_proj(out)

        # LinearSpec Successor Read (arXiv:2612.02985 §4.3): match slot-0 anchor against target
        # DSA keys (top-8 positions p_n) and gather successor values V[p_n + j] for slot j.
        if (
            self.use_successor_read
            and dsa_k_latents is not None
            and dsa_v_successors is not None
            and dsa_k_latents.shape[1] > 0
        ):
            # dsa_k_latents: [B, R, dsa_kv_dim], dsa_v_successors: [B, R, K, dsa_kv_dim]
            r_len = dsa_k_latents.shape[1]
            s_heads = self.successor_heads
            s_hd = self.succ_head_dim
            q0 = self.succ_q_proj(h[:, 0]).view(bsz, s_heads, s_hd).float()  # [B, Hs, Ds]
            k_s = dsa_k_latents.view(bsz, r_len, s_heads, s_hd).permute(0, 2, 1, 3).float()  # [B, Hs, R, Ds]
            scores = torch.einsum("bhd,bhrd->bhr", q0, k_s) * (s_hd ** -0.5)
            if dsa_attn_mask is not None:
                valid = dsa_attn_mask.to(device=h.device, dtype=torch.bool).unsqueeze(1)
                scores = scores.masked_fill(~valid, float("-inf"))
            tk = min(self.successor_topk, r_len)
            top_scores, top_idx = torch.topk(scores, k=tk, dim=-1)  # [B, Hs, tk]
            weights = F.softmax(top_scores, dim=-1)
            weights = torch.nan_to_num(weights, nan=0.0)
            # Gather successor values for all K slots: [B, R, K, Hs, Ds] -> [B, Hs, R, K, Ds]
            v_s = dsa_v_successors[:, :, :k_len].view(bsz, r_len, k_len, s_heads, s_hd).permute(0, 3, 1, 2, 4).float()
            gather_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, s_heads, tk, k_len, s_hd)
            v_top = torch.gather(v_s, dim=2, index=gather_idx)  # [B, Hs, tk, K, Ds]
            succ_out = torch.einsum("bht,bhtkd->bkhd", weights, v_top).reshape(bsz, k_len, s_heads * s_hd)
            res = res + self.succ_o_proj(succ_out.to(h.dtype))

        return res


class SwiGLUMlp(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DashDmtpLayer(nn.Module):
    """One hybrid draft layer: DFly2 Shared-DSA Attn -> DASH GDP State Reader -> SwiGLU MLP."""

    def __init__(self, cfg: DashDmtpConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = DFly2SharedDsaAttention(cfg, layer_idx)
        self.gdp_reader = (
            DashGdpStateReader(
                hidden_size=cfg.hidden_size,
                gdp_heads=cfg.gdp_heads,
                gdp_k_dim=cfg.gdp_k_dim,
                gdp_v_dim=cfg.gdp_v_dim,
                eps=cfg.rms_norm_eps,
            )
            if cfg.use_gdp_reader
            else None
        )
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMlp(cfg.hidden_size, cfg.intermediate_size)

    def forward(
        self,
        h: torch.Tensor,
        pos_offset: int | torch.Tensor = 0,
        gdp_state: Optional[torch.Tensor] = None,
        dsa_k_latents: Optional[torch.Tensor] = None,
        dsa_v_latents: Optional[torch.Tensor] = None,
        dsa_attn_mask: Optional[torch.Tensor] = None,
        ctx_hidden: Optional[torch.Tensor] = None,
        carryover_hidden: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = h + self.self_attn(
            self.input_layernorm(h),
            pos_offset=pos_offset,
            dsa_k_latents=dsa_k_latents,
            dsa_v_latents=dsa_v_latents,
            dsa_attn_mask=dsa_attn_mask,
            ctx_hidden=ctx_hidden,
            carryover_hidden=carryover_hidden,
        )
        if self.gdp_reader is not None:
            h = self.gdp_reader(h, gdp_state)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class XPressLogitRefiner(nn.Module):
    """DASH (arXiv:2612.38234 §2.3) xPress rank-256 causal block logit refiner.

    c_k = a_k + sum_{j < k} L_{k,j} * a_j
    z_k = c_k + MLP(c_k)
    h'_k = h_k + W_r z_k   (L = 0, W_r = 0 -> exact identity at init)
    """

    def __init__(self, hidden_size: int, block_size: int = 16, rank: int = 256, eps: float = 1e-6):
        super().__init__()
        self.block_size = block_size
        self.rank = rank
        self.norm = RMSNorm(hidden_size, eps=eps)
        self.w_in = nn.Linear(hidden_size, rank, bias=False)
        self.causal_mix = nn.Parameter(torch.zeros(block_size, block_size, rank))
        self.register_buffer(
            "strict_tril",
            torch.tril(torch.ones(block_size, block_size, dtype=torch.bool), diagonal=-1),
            persistent=False,
        )
        self.mlp_fc1 = nn.Linear(rank, rank * 2, bias=False)
        self.mlp_fc2 = nn.Linear(rank * 2, rank, bias=False)
        self.w_out = nn.Linear(rank, hidden_size, bias=False)
        nn.init.normal_(self.w_in.weight, std=0.02)
        nn.init.normal_(self.mlp_fc1.weight, std=0.02)
        nn.init.normal_(self.mlp_fc2.weight, std=0.02)
        nn.init.zeros_(self.w_out.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        k_len = h.shape[1]
        a = self.w_in(self.norm(h))  # [B, K, R]
        mask = self.strict_tril[:k_len, :k_len].unsqueeze(-1)
        L = self.causal_mix[:k_len, :k_len, :] * mask.to(a.dtype)
        # c[b, k, r] = a[b, k, r] + sum_{j<k} L[k, j, r] * a[b, j, r]
        c = a + torch.einsum("kjr,bjr->bkr", L, a)
        z = c + self.mlp_fc2(F.silu(self.mlp_fc1(c)))
        return h + self.w_out(z)


class SlimSpecLmHead(nn.Module):
    """SlimSpec (arXiv:2605.10453 §4): Factorized r=d/8 full-262K draft LM head.

    Replaces Linear(d, V) with Linear(d, r) -> Linear(r, V), cutting weight traffic and FLOPs
    ~8x while preserving 100% of the 262,144-token vocabulary (zero truncation ceiling).
    """

    def __init__(self, hidden_size: int, vocab_size: int, rank: int = 384):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.rank = rank
        self.w_down = nn.Linear(hidden_size, rank, bias=False)
        self.w_up = nn.Linear(rank, vocab_size, bias=False)
        nn.init.normal_(self.w_down.weight, std=0.02)
        nn.init.normal_(self.w_up.weight, std=0.02 / math.sqrt(rank))

    @torch.no_grad()
    def init_from_teacher_svd(self, teacher_weight: torch.Tensor, niter: int = 4) -> None:
        """Initialize W_up @ W_down via truncated randomized SVD of teacher lm_head [V, d]."""
        assert teacher_weight.shape == (self.vocab_size, self.hidden_size)
        wf = teacher_weight.float()
        u, s, v = torch.svd_lowrank(wf, q=self.rank, niter=niter)
        s_sqrt = s.sqrt()
        self.w_up.weight.copy_((u * s_sqrt.unsqueeze(0)).to(self.w_up.weight.dtype))
        self.w_down.weight.copy_((s_sqrt.unsqueeze(1) * v.T).to(self.w_down.weight.dtype))

    def project_lowrank(self, h: torch.Tensor) -> torch.Tensor:
        return self.w_down(h)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.w_up(self.w_down(h))

    def topk_logits(
        self,
        h: torch.Tensor,
        k: int = 1,
        vocab_chunk: int = 32768,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Memory-efficient argmax/top-k over 262K vocab without materializing [N, 262K]."""
        z = self.w_down(h)  # [..., r]
        orig_shape = z.shape[:-1]
        z_flat = z.reshape(-1, self.rank)
        n = z_flat.shape[0]
        best_vals = None
        best_ids = None
        w_up = self.w_up.weight  # [V, r]
        for start in range(0, self.vocab_size, vocab_chunk):
            end = min(start + vocab_chunk, self.vocab_size)
            logits_c = F.linear(z_flat, w_up[start:end])  # [N, C]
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


class DashDmtpDraftModel(nn.Module):
    """Complete Hybrid Block Drafter combining DMTP + DASH + DFly2 + SlimSpec."""

    def __init__(self, cfg: DashDmtpConfig):
        super().__init__()
        self.cfg = cfg
        self.grad_checkpointing = False

        # Lightweight embedding table (at runtime NemoChonk reuses VRAM-resident target embed_va)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        nn.init.normal_(self.embed_tokens.weight, std=0.02)

        # Optional DFlash-2 tap fusion for warm-starting from existing nemochonk-nano-95b-dflash2
        if cfg.use_tap_fc:
            self.fc = nn.Linear(cfg.num_taps * cfg.hidden_size, cfg.hidden_size, bias=False)
            self.hidden_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        else:
            self.fc = None
            self.hidden_norm = None

        # DMTP T1 zero-init residual injector
        self.dmtp_injector = (
            DmtpT1Injector(cfg.hidden_size, rank=cfg.dmtp_rank, eps=cfg.rms_norm_eps)
            if cfg.use_dmtp
            else None
        )

        # DASH rejected-hidden-state carryover marker (1 vector param, zero-init)
        if cfg.use_carryover:
            self.carryover_marker = nn.Parameter(torch.zeros(cfg.hidden_size))
        else:
            self.carryover_marker = None

        # Compact 3-layer (or 5-layer warmstart) hybrid parallel block backbone
        self.layers = nn.ModuleList([DashDmtpLayer(cfg, i) for i in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        # DASH weight-shared Pass 2 low-rank injection P2 (zero-init)
        if cfg.use_pass2:
            self.pass2_down = nn.Linear(cfg.hidden_size, cfg.pass2_rank, bias=False)
            self.pass2_up = nn.Linear(cfg.pass2_rank, cfg.hidden_size, bias=False)
            nn.init.normal_(self.pass2_down.weight, std=0.02)
            nn.init.zeros_(self.pass2_up.weight)
        else:
            self.pass2_down = None
            self.pass2_up = None

        # DASH xPress causal block logit refiner
        self.xpress = (
            XPressLogitRefiner(
                cfg.hidden_size,
                block_size=cfg.block_size,
                rank=cfg.xpress_rank,
                eps=cfg.rms_norm_eps,
            )
            if cfg.use_xpress
            else None
        )

        # SlimSpec r=d/8 full-vocab low-rank draft LM head
        self.slim_head = (
            SlimSpecLmHead(cfg.hidden_size, cfg.vocab_size, rank=cfg.slim_rank)
            if cfg.use_slimspec
            else None
        )

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.grad_checkpointing = enabled

    def _run_backbone(
        self,
        h: torch.Tensor,
        pos_offset: int | torch.Tensor,
        gdp_states: Optional[Sequence[Optional[torch.Tensor]]],
        dsa_k_latents: Optional[Sequence[Optional[torch.Tensor]]],
        dsa_v_latents: Optional[Sequence[Optional[torch.Tensor]]],
        ctx_hidden: Optional[torch.Tensor],
        carryover_hidden: Optional[torch.Tensor],
        dsa_attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            gs = gdp_states[i] if gdp_states is not None else None
            dk = dsa_k_latents[i] if dsa_k_latents is not None else None
            dv = dsa_v_latents[i] if dsa_v_latents is not None else None
            if self.grad_checkpointing and self.training:
                h = checkpoint(
                    layer,
                    h,
                    pos_offset,
                    gs,
                    dk,
                    dv,
                    dsa_attn_mask,
                    ctx_hidden,
                    carryover_hidden,
                    use_reentrant=False,
                )
            else:
                h = layer(
                    h,
                    pos_offset=pos_offset,
                    gdp_state=gs,
                    dsa_k_latents=dk,
                    dsa_v_latents=dv,
                    dsa_attn_mask=dsa_attn_mask,
                    ctx_hidden=ctx_hidden,
                    carryover_hidden=carryover_hidden,
                )
        return self.norm(h)

    def forward_hidden(
        self,
        block_token_ids: torch.Tensor,
        h_mtp: Optional[torch.Tensor] = None,
        pos_offset: int | torch.Tensor = 0,
        gdp_states: Optional[Sequence[Optional[torch.Tensor]]] = None,
        dsa_k_latents: Optional[Sequence[Optional[torch.Tensor]]] = None,
        dsa_v_latents: Optional[Sequence[Optional[torch.Tensor]]] = None,
        dsa_attn_mask: Optional[torch.Tensor] = None,
        target_taps: Optional[torch.Tensor] = None,
        rejected_hidden: Optional[torch.Tensor] = None,
        run_pass2: bool = False,
        pass1_pred_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute final pre-LM-head draft hidden states `[B, K, D]`.

        `block_token_ids`: `[B, K]` containing `[A, T1, MASK, ..., MASK]` (DMTP) or `[A, MASK, ...]`.
        Handles CPU-resident frozen `embed_tokens` automatically when backbone runs on CUDA.
        """
        target_dev = self.norm.weight.device
        target_dtype = self.norm.weight.dtype
        emb_dev = self.embed_tokens.weight.device
        x = self.embed_tokens(block_token_ids.to(emb_dev)).to(device=target_dev, dtype=target_dtype)
        if self.dmtp_injector is not None and h_mtp is not None:
            x = self.dmtp_injector(x, h_mtp.to(device=target_dev, dtype=target_dtype))

        ctx_hidden = None
        if self.fc is not None and target_taps is not None:
            ctx_hidden = self.hidden_norm(self.fc(target_taps))

        carryover_hidden = None
        if rejected_hidden is not None and self.carryover_marker is not None:
            carryover_hidden = rejected_hidden + self.carryover_marker.to(rejected_hidden.dtype)

        h1 = self._run_backbone(
            x,
            pos_offset=pos_offset,
            gdp_states=gdp_states,
            dsa_k_latents=dsa_k_latents,
            dsa_v_latents=dsa_v_latents,
            ctx_hidden=ctx_hidden,
            carryover_hidden=carryover_hidden,
            dsa_attn_mask=dsa_attn_mask,
        )

        # Optional DASH weight-shared Pass 2 (reusing pass-1 target states/latents)
        if run_pass2 and self.pass2_down is not None and self.pass2_up is not None:
            if pass1_pred_ids is None:
                with torch.no_grad():
                    if self.slim_head is not None:
                        _, top1 = self.slim_head.topk_logits(h1, k=1)
                        pass1_pred_ids = top1.squeeze(-1)
                    else:
                        pass1_pred_ids = block_token_ids
            p2_emb = self.embed_tokens(pass1_pred_ids.to(emb_dev)).to(device=target_dev, dtype=target_dtype).detach()
            x2 = x + self.pass2_up(F.silu(self.pass2_down(p2_emb)))
            h1 = self._run_backbone(
                x2,
                pos_offset=pos_offset,
                gdp_states=gdp_states,
                dsa_k_latents=dsa_k_latents,
                dsa_v_latents=dsa_v_latents,
                ctx_hidden=ctx_hidden,
                carryover_hidden=carryover_hidden,
                dsa_attn_mask=dsa_attn_mask,
            )

        if self.xpress is not None:
            h1 = self.xpress(h1)
        return h1

    def forward(
        self,
        block_token_ids: torch.Tensor,
        return_logits: bool = False,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.forward_hidden(block_token_ids, **kwargs)
        logits = self.slim_head(h) if (return_logits and self.slim_head is not None) else None
        return h, logits

    @torch.no_grad()
    def load_heretic_embeddings(self, safetensors_path: str | Path, key: str = "tok_embeddings.weight") -> Tuple[int, ...]:
        """Load exact frozen target Heretic `tok_embeddings.weight` matching live `self.embed_va`."""
        from safetensors import safe_open

        with safe_open(str(safetensors_path), framework="pt", device="cpu") as sf:
            t = sf.get_tensor(key)
            assert tuple(t.shape) == tuple(self.embed_tokens.weight.shape), (
                f"Embedding shape mismatch: {tuple(t.shape)} vs {tuple(self.embed_tokens.weight.shape)}"
            )
            self.embed_tokens.weight.copy_(t.to(self.embed_tokens.weight.dtype))
            self.embed_tokens.weight.requires_grad_(False)
            return tuple(t.shape)

    @torch.no_grad()
    def load_slim_svd(self, svd_pt_path: str | Path) -> Dict[str, Any]:
        """Initialize SlimSpec `w_down` / `w_up` from precomputed teacher LM-head SVD."""
        assert self.slim_head is not None, "Model has no slim_head"
        blob = torch.load(str(svd_pt_path), map_location="cpu", weights_only=False)
        assert tuple(blob["w_down"].shape) == tuple(self.slim_head.w_down.weight.shape)
        assert tuple(blob["w_up"].shape) == tuple(self.slim_head.w_up.weight.shape)
        self.slim_head.w_down.weight.copy_(blob["w_down"].to(self.slim_head.w_down.weight.dtype))
        self.slim_head.w_up.weight.copy_(blob["w_up"].to(self.slim_head.w_up.weight.dtype))
        return {"rank": int(blob["rank"]), "cos_256": float(blob.get("cos_256", 0.0))}

    @torch.no_grad()
    def warm_start_from_dflash2(
        self,
        safetensors_path: str | Path,
        layer_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, int]:
        """Warm-start matching backbone weights from `nemochonk-nano-95b-dflash2/model.safetensors`.

        All newly added DMTP / DASH GDP / DFly2 DSA / Carryover / Pass2 / xPress adapters stay
        exact zero-initialized so step-0 behavior preserves DFlash-2 representations cleanly.
        """
        from safetensors import safe_open

        if layer_indices is None:
            if self.cfg.num_layers == 3:
                layer_indices = (0, 2, 4)
            else:
                layer_indices = tuple(range(self.cfg.num_layers))
        assert len(layer_indices) == self.cfg.num_layers

        loaded = 0
        skipped = 0
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())

            def copy_if_match(dst: nn.Parameter, src_key: str) -> None:
                nonlocal loaded, skipped
                if src_key in keys:
                    t = sf.get_tensor(src_key)
                    if tuple(t.shape) == tuple(dst.shape):
                        dst.copy_(t.to(dst.dtype))
                        loaded += 1
                        return
                skipped += 1

            copy_if_match(self.norm.weight, "norm.weight")
            if self.fc is not None:
                copy_if_match(self.fc.weight, "fc.weight")
            if self.hidden_norm is not None:
                copy_if_match(self.hidden_norm.weight, "hidden_norm.weight")

            for dst_i, src_i in enumerate(layer_indices):
                lp = f"layers.{src_i}."
                layer = self.layers[dst_i]
                copy_if_match(layer.input_layernorm.weight, lp + "input_layernorm.weight")
                copy_if_match(layer.post_attention_layernorm.weight, lp + "post_attention_layernorm.weight")
                copy_if_match(layer.self_attn.q_proj.weight, lp + "self_attn.q_proj.weight")
                copy_if_match(layer.self_attn.k_proj.weight, lp + "self_attn.k_proj.weight")
                copy_if_match(layer.self_attn.v_proj.weight, lp + "self_attn.v_proj.weight")
                copy_if_match(layer.self_attn.o_proj.weight, lp + "self_attn.o_proj.weight")
                copy_if_match(layer.self_attn.q_norm.weight, lp + "self_attn.q_norm.weight")
                copy_if_match(layer.self_attn.k_norm.weight, lp + "self_attn.k_norm.weight")
                copy_if_match(layer.mlp.gate_proj.weight, lp + "mlp.gate_proj.weight")
                copy_if_match(layer.mlp.up_proj.weight, lp + "mlp.up_proj.weight")
                copy_if_match(layer.mlp.down_proj.weight, lp + "mlp.down_proj.weight")

        return {"loaded": loaded, "skipped": skipped}

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        embed = self.embed_tokens.weight.numel()
        slim = sum(p.numel() for p in self.slim_head.parameters()) if self.slim_head is not None else 0
        backbone = total - embed - slim
        return {
            "total": total,
            "backbone": backbone,
            "slim_head": slim,
            "embed_runtime_shared": embed,
            "deployed_without_target_embed": backbone + slim,
        }

    def partition_muon_adamw_params(
        self,
        freeze_embeddings: bool = True,
    ) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """Split parameters into 2D hidden matrices (Muon) vs 1D/embeddings/LM-head (AdamW)."""
        muon_params: List[nn.Parameter] = []
        adamw_params: List[nn.Parameter] = []
        for name, p in self.named_parameters():
            if freeze_embeddings and name.startswith("embed_tokens."):
                p.requires_grad_(False)
                continue
            if not p.requires_grad:
                continue
            is_head_or_embed = (
                name.startswith("embed_tokens.")
                or name.startswith("slim_head.")
                or "causal_mix" in name
            )
            if p.ndim == 2 and not is_head_or_embed:
                muon_params.append(p)
            else:
                adamw_params.append(p)
        return muon_params, adamw_params


if __name__ == "__main__":
    for preset in ("compact3", "warmstart-df2", "tiny-smoke"):
        cfg = DashDmtpConfig.from_preset(preset)
        m = DashDmtpDraftModel(cfg)
        counts = m.count_parameters()
        nvfp4_mib = counts["deployed_without_target_embed"] * 0.53125 / (1024**2)
        print(
            f"[{preset}] backbone={counts['backbone']/1e6:.1f}M "
            f"slim_head={counts['slim_head']/1e6:.1f}M "
            f"deployed={counts['deployed_without_target_embed']/1e6:.1f}M "
            f"(~{nvfp4_mib:.1f} MiB NVFP4)"
        )
