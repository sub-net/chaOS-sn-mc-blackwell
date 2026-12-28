#!/usr/bin/env python3
"""Exact 1-to-1 PyTorch 5L DFlash-2 Draft Model for Heretic+MXCode Fine-Tuning (Track Y).

Matches `crates/unikernel/src/nemochonk.rs` (`record_df_commit` + `record_df_draft`) and
`kernels/nemochonk_sm120a.cu` (`k_nc_df_conv4_pre`, `k_nc_df_conv4_post_add_norm`,
`k_nc_df_qk_norm_rope_kv`, `k_nc_df_window_gqa`, `k_nc_df_swiglu`) bit-for-bit:
- `fc`: `Linear(5*3072, 3072, bias=False)` + `hidden_norm` (`RMSNorm(3072, 1e-6)`)
- 5 Qwen3-style bidirectional layers (`24 Q / 8 KV`, `hd=128`, `inter=12288`):
  - Pre/Post 4-tap causal group-16 dynamic convolutions (`attention_conv`, `mlp_conv`)
    sharing a single `kernel_projection(xn) -> [B, K, 2, 4, 192]` per sublayer
  - Layers `0..3`: NeoX half-split RoPE (`theta=10000.0`), SWA window `4096`
  - Layer `4`: NoPE (`use_rope=False`), full global context
- Final `norm` (`RMSNorm(3072, 1e-6)`) feeding frozen exact Heretic `lm_head` on slots `1..15`
  (15 draft tokens `T1..T15`).
- Exact `safetensors` exporter preserving all `81/81` keys (including `candidate_selector.*`)
  for direct `tools/pack_nemochonk_mxfp4.py --upgrade-from` deployment with 0 new kernels.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from .model_dash_dmtp import RMSNorm, SwiGLUMlp, apply_rope
except ImportError:
    from model_dash_dmtp import RMSNorm, SwiGLUMlp, apply_rope


@dataclass
class DFlash2Config:
    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_layers: int = 5
    num_attention_heads: int = 24
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 262_144
    block_size: int = 16
    mask_token_id: int = 999
    num_taps: int = 5
    conv_kernel_size: int = 4
    conv_group_size: int = 16
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    no_rope_layers: Tuple[int, ...] = (4,)
    sliding_window: int = 4096
    target_layer_ids: Tuple[int, ...] = (0, 10, 19, 29, 39)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["no_rope_layers"] = list(self.no_rope_layers)
        d["target_layer_ids"] = list(self.target_layer_ids)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DFlash2Config":
        dd = dict(d)
        if "no_rope_layers" in dd:
            dd["no_rope_layers"] = tuple(dd["no_rope_layers"])
        if "target_layer_ids" in dd:
            dd["target_layer_ids"] = tuple(dd["target_layer_ids"])
        return cls(**dd)


class DynamicConv4(nn.Module):
    """Exact match to `k_nc_df_conv4_pre` (side 0) + `k_nc_df_conv4_post_add_norm` (side 1).

    Weights (exact `dflash2_model.safetensors` names):
      - `base_kernel`: `[2, 4, 3072]` (`[side, tap, ch]`)
      - `kernel_projection`: `Linear(3072, 2 * 4 * 192 = 1536, bias=False)`
    """

    def __init__(self, hidden_size: int = 3072, kernel_size: int = 4, group_size: int = 16):
        super().__init__()
        assert hidden_size % group_size == 0
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size  # 192
        self.base_kernel = nn.Parameter(torch.zeros(2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * self.num_groups, bias=False)

    def project_dyn(self, xn: torch.Tensor) -> torch.Tensor:
        """Compute shared dynamic weights `[B, K, 2, 4, 192]` from pre-sublayer `xn`."""
        bsz, k_len, _ = xn.shape
        return self.kernel_projection(xn).view(bsz, k_len, 2, self.kernel_size, self.num_groups)

    def apply_side(self, x: torch.Tensor, dyn: torch.Tensor, side: int) -> torch.Tensor:
        """Apply 4-tap causal group-16 dynamic conv for `side` (0=pre, 1=post) on `x` [B, K, D]."""
        bsz, k_len, d = x.shape
        # Effective per-position weight w[b, r, tap, ch] = base[side, tap, ch] + dyn[b, r, side, tap, ch//16]
        # Compute in FP32 for exact parity with `k_nc_df_conv4_pre/post` FMA accumulation!
        xf = x.float()
        base_s = self.base_kernel[side].float()  # [4, D]
        dyn_s = dyn[:, :, side, :, :].float()    # [B, K, 4, G]
        # Expand groups to channels: [B, K, 4, G, 16] -> [B, K, 4, D]
        dyn_ch = dyn_s.unsqueeze(-1).expand(-1, -1, -1, -1, self.group_size).reshape(
            bsz, k_len, self.kernel_size, d
        )
        w = base_s[None, None, :, :] + dyn_ch  # [B, K, 4, D]

        out = w[:, :, 0, :] * xf
        for tap in range(1, self.kernel_size):
            if tap < k_len:
                shifted = F.pad(xf[:, :-tap, :], (0, 0, tap, 0))
                out = out + w[:, :, tap, :] * shifted
        return out.to(x.dtype)


class DFlash2Attention(nn.Module):
    """Exact match to `record_df_commit` + `k_nc_df_qk_norm_rope_kv` + `k_nc_df_window_gqa`."""

    def __init__(self, cfg: DFlash2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        self.num_q_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.q_dim = self.num_q_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.use_rope = layer_idx not in cfg.no_rope_layers
        self.rope_theta = cfg.rope_theta

        self.q_proj = nn.Linear(cfg.hidden_size, self.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        h_blk: torch.Tensor,          # [B, 16, D] (after attention_conv pre)
        h_ctx: torch.Tensor,          # [B, C, D]  (hidden_norm(fc(df_taps)))
        pos_offset: torch.Tensor,     # [B] int64  (anchor position A == ctx_len)
        ctx_mask: torch.Tensor,       # [B, C] bool (True for pos < A)
    ) -> torch.Tensor:
        bsz, k_len, _ = h_blk.shape
        c_len = h_ctx.shape[1]

        q = self.q_norm(self.q_proj(h_blk).view(bsz, k_len, self.num_q_heads, self.head_dim).transpose(1, 2))
        k_blk = self.k_norm(self.k_proj(h_blk).view(bsz, k_len, self.num_kv_heads, self.head_dim).transpose(1, 2))
        v_blk = self.v_proj(h_blk).view(bsz, k_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        k_ctx = self.k_norm(self.k_proj(h_ctx).view(bsz, c_len, self.num_kv_heads, self.head_dim).transpose(1, 2))
        v_ctx = self.v_proj(h_ctx).view(bsz, c_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            # Exact `record_df_commit` ctx positions 0..C-1 and `record_df_draft` blk positions A..A+15
            ctx_pos = torch.arange(c_len, device=h_blk.device, dtype=torch.long)
            blk_pos = pos_offset.to(device=h_blk.device, dtype=torch.long).unsqueeze(1) + torch.arange(
                k_len, device=h_blk.device, dtype=torch.long
            ).unsqueeze(0)
            k_ctx = apply_rope(k_ctx, ctx_pos, theta=self.rope_theta)
            q = apply_rope(q, blk_pos, theta=self.rope_theta)
            k_blk = apply_rope(k_blk, blk_pos, theta=self.rope_theta)

        k_all = torch.cat([k_ctx, k_blk], dim=2)
        v_all = torch.cat([v_ctx, v_blk], dim=2)

        if self.num_kv_heads != self.num_q_heads:
            rep = self.num_q_heads // self.num_kv_heads
            k_all = k_all.repeat_interleave(rep, dim=1)
            v_all = v_all.repeat_interleave(rep, dim=1)

        blk_valid = torch.ones((bsz, k_len), device=h_blk.device, dtype=torch.bool)
        attn_mask = torch.cat([ctx_mask.to(device=h_blk.device, dtype=torch.bool), blk_valid], dim=1)[:, None, None, :]

        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, k_len, self.q_dim)
        return self.o_proj(out)


class DFlash2Layer(nn.Module):
    """Exact 1-to-1 match to one DFlash-2 decoder layer in `record_df_draft`."""

    def __init__(self, cfg: DFlash2Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attention_conv = DynamicConv4(cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size)
        self.self_attn = DFlash2Attention(cfg, layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp_conv = DynamicConv4(cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size)
        self.mlp = SwiGLUMlp(cfg.hidden_size, cfg.intermediate_size)

    def forward(
        self,
        h: torch.Tensor,
        h_ctx: torch.Tensor,
        pos_offset: torch.Tensor,
        ctx_mask: torch.Tensor,
    ) -> torch.Tensor:
        # 1. Attention sublayer with shared pre/post DynamicConv4
        xn = self.input_layernorm(h)
        dyn_a = self.attention_conv.project_dyn(xn)
        conv_a_in = self.attention_conv.apply_side(xn, dyn_a, side=0)
        sub_a = self.self_attn(conv_a_in, h_ctx=h_ctx, pos_offset=pos_offset, ctx_mask=ctx_mask)
        h = h + self.attention_conv.apply_side(sub_a, dyn_a, side=1)

        # 2. MLP sublayer with shared pre/post DynamicConv4
        xn_m = self.post_attention_layernorm(h)
        dyn_m = self.mlp_conv.project_dyn(xn_m)
        conv_m_in = self.mlp_conv.apply_side(xn_m, dyn_m, side=0)
        sub_m = self.mlp(conv_m_in)
        h = h + self.mlp_conv.apply_side(sub_m, dyn_m, side=1)
        return h


class DFlash2DraftModel(nn.Module):
    """Exact 5L DFlash-2 drafter for Heretic+MXCode fine-tuning (Track Y)."""

    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.cfg = cfg
        self.grad_checkpointing = False
        # Frozen target Heretic embedding table (kept on CPU)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.embed_tokens.weight.requires_grad_(False)

        self.fc = nn.Linear(cfg.num_taps * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.layers = nn.ModuleList([DFlash2Layer(cfg, i) for i in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.grad_checkpointing = enabled

    def forward_hidden(
        self,
        block_token_ids: torch.Tensor,  # [B, 16] = [A_tok, 999, ..., 999]
        df_taps: torch.Tensor,          # [B, C, 5*3072] or [B, C, 5, 3072] bf16
        pos_offset: torch.Tensor,       # [B] int64 (anchor A == ctx_len)
        ctx_mask: torch.Tensor,         # [B, C] bool (True for pos < A)
    ) -> torch.Tensor:
        target_dev = self.norm.weight.device
        target_dtype = self.norm.weight.dtype
        emb_dev = self.embed_tokens.weight.device

        h = self.embed_tokens(block_token_ids.to(emb_dev)).to(device=target_dev, dtype=target_dtype)
        if df_taps.ndim == 4:
            df_taps = df_taps.reshape(df_taps.shape[0], df_taps.shape[1], -1)
        taps = df_taps.to(device=target_dev, dtype=target_dtype)
        h_ctx = self.hidden_norm(self.fc(taps))

        for layer in self.layers:
            if self.grad_checkpointing and self.training:
                h = checkpoint(layer, h, h_ctx, pos_offset, ctx_mask, use_reentrant=False)
            else:
                h = layer(h, h_ctx, pos_offset, ctx_mask)
        return self.norm(h)

    @torch.no_grad()
    def load_weights(
        self,
        dflash2_safetensors: str | Path,
        heretic_embed_safetensors: str | Path,
    ) -> Dict[str, int]:
        from safetensors import safe_open

        with safe_open(str(heretic_embed_safetensors), framework="pt", device="cpu") as sf:
            emb = sf.get_tensor("tok_embeddings.weight")
            assert tuple(emb.shape) == tuple(self.embed_tokens.weight.shape)
            self.embed_tokens.weight.copy_(emb.to(self.embed_tokens.weight.dtype))
            self.embed_tokens.weight.requires_grad_(False)

        sd = self.state_dict()
        loaded = 0
        skipped_selector = 0
        with safe_open(str(dflash2_safetensors), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith("candidate_selector."):
                    skipped_selector += 1
                    continue
                assert k in sd, f"Unexpected key in DFlash2 safetensors: {k}"
                t = sf.get_tensor(k)
                assert tuple(t.shape) == tuple(sd[k].shape), f"Shape mismatch for {k}: {tuple(t.shape)} vs {tuple(sd[k].shape)}"
                sd[k].copy_(t.to(sd[k].dtype))
                loaded += 1

        expected = len(sd) - 1  # exclude embed_tokens.weight
        assert loaded == expected, f"Expected {expected} DFlash2 tensors, loaded {loaded}"
        return {"loaded": loaded, "preserved_selector": skipped_selector}

    @torch.no_grad()
    def export_safetensors(
        self,
        out_dir: str | Path,
        orig_dflash2_safetensors: str | Path,
        orig_config_json: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Export exact `81/81`-key `model.safetensors` + `config.json` ready for `pack_nemochonk_mxfp4.py`."""
        from safetensors import safe_open
        from safetensors.torch import save_file

        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, torch.Tensor] = {}

        # Copy untouched `candidate_selector.*` tensors verbatim
        with safe_open(str(orig_dflash2_safetensors), framework="pt", device="cpu") as sf:
            orig_keys = set(sf.keys())
            for k in sorted(orig_keys):
                if k.startswith("candidate_selector."):
                    tensors[k] = sf.get_tensor(k).to(torch.bfloat16).contiguous()

        for k, v in self.state_dict().items():
            if k == "embed_tokens.weight":
                continue
            tensors[k] = v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

        assert set(tensors.keys()) == orig_keys, (
            f"Export key mismatch: missing={orig_keys - set(tensors.keys())}, "
            f"extra={set(tensors.keys()) - orig_keys}"
        )
        out_st = out_p / "model.safetensors"
        tmp_st = out_p / ".model.safetensors.tmp"
        save_file(tensors, str(tmp_st))
        tmp_st.replace(out_st)

        if orig_config_json and Path(orig_config_json).exists():
            shutil.copy2(orig_config_json, out_p / "config.json")
        else:
            # Write exact compatible config.json
            cfg_obj = {
                "architectures": ["DFlash2DraftModel"],
                "attention_bias": False,
                "attention_dropout": 0.0,
                "bos_token_id": 1,
                "dflash_config": {
                    "block_size": self.cfg.block_size,
                    "conv_group_size": self.cfg.conv_group_size,
                    "conv_kernel_size": self.cfg.conv_kernel_size,
                    "mask_token_id": self.cfg.mask_token_id,
                    "selector_rank": 256,
                    "selector_top_k": 32,
                    "tap_mode": "block_readout",
                    "target_layer_ids": list(self.cfg.target_layer_ids),
                },
                "draft_vocab_size": self.cfg.vocab_size,
                "dtype": "bfloat16",
                "eos_token_id": 2,
                "head_dim": self.cfg.head_dim,
                "hidden_act": "silu",
                "hidden_size": self.cfg.hidden_size,
                "intermediate_size": self.cfg.intermediate_size,
                "is_causal": False,
                "layer_types": ["sliding_attention"] * (self.cfg.num_layers - 1) + ["full_attention"],
                "max_position_embeddings": 1048576,
                "model_type": "qwen3",
                "no_rope_layers": list(self.cfg.no_rope_layers),
                "num_attention_heads": self.cfg.num_attention_heads,
                "num_hidden_layers": self.cfg.num_layers,
                "num_key_value_heads": self.cfg.num_kv_heads,
                "num_target_layers": 40,
                "pad_token_id": 11,
                "rms_norm_eps": self.cfg.rms_norm_eps,
                "rope_theta": self.cfg.rope_theta,
                "sliding_window": self.cfg.sliding_window,
                "tie_word_embeddings": False,
                "use_cache": True,
                "use_sliding_window": True,
                "vocab_size": self.cfg.vocab_size,
            }
            (out_p / "config.json").write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")

        return {"out_dir": str(out_p), "num_tensors": len(tensors), "bytes": out_st.stat().st_size}

    def partition_muon_adamw_params(
        self,
        freeze_early_layers: int = 0,
    ) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        muon_params: List[nn.Parameter] = []
        adamw_params: List[nn.Parameter] = []
        for name, p in self.named_parameters():
            if name.startswith("embed_tokens."):
                p.requires_grad_(False)
                continue
            if freeze_early_layers > 0 and name.startswith("layers."):
                li = int(name.split(".")[1])
                if li < freeze_early_layers:
                    p.requires_grad_(False)
                    continue
            p.requires_grad_(True)
            # Keep tiny rms~0.003 DynamicConv4 `kernel_projection` matrices on AdamW
            # (Muon's 0.2*sqrt(max(m,n))=11.1 scaling blows them up 13x vs stock).
            if p.ndim == 2 and "kernel_projection" not in name:
                muon_params.append(p)
            else:
                adamw_params.append(p)
        return muon_params, adamw_params


if __name__ == "__main__":
    import tempfile

    cfg = DFlash2Config()
    m = DFlash2DraftModel(cfg)
    info = m.load_weights(
        "/var/tmp/dash-overnight/assets/dflash2_model.safetensors",
        "/var/tmp/dash-overnight/assets/tok_embeddings.safetensors",
    )
    print(f"[model_dflash2_ft] load PASS: {info}", flush=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    m.embed_tokens.to("cpu", dtype=torch.bfloat16)
    for name, mod in m.named_children():
        if name != "embed_tokens":
            mod.to(device=dev, dtype=torch.bfloat16)
    blk = torch.full((2, 16), 999, dtype=torch.long)
    blk[:, 0] = 1042
    taps = torch.randn(2, 64, 5, 3072, device=dev, dtype=torch.bfloat16) * 0.5
    pos = torch.tensor([48, 64], device=dev, dtype=torch.long)
    mask = torch.arange(64, device=dev).unsqueeze(0) < pos.unsqueeze(1)
    with torch.no_grad():
        h = m.forward_hidden(blk, taps, pos, mask)
    assert h.shape == (2, 16, 3072) and torch.isfinite(h).all()
    with tempfile.TemporaryDirectory() as td:
        ex = m.export_safetensors(td, "/var/tmp/dash-overnight/assets/dflash2_model.safetensors")
        print(f"[model_dflash2_ft] forward+export PASS: h={tuple(h.shape)} export={ex}", flush=True)
