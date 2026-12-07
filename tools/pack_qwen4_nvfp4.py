#!/usr/bin/env python3
"""Pack a Qwen4 / Qwen3.8-Flash-Next NVFP4 safetensors checkpoint (plus optional
DFlash2 drafter and Looped-Qwen4 Open-Channel v4 adapter) into a single
4 KiB-aligned chaOS zero-copy binary image (`CHQ4NVF4` v6).

Supports both:
  - Qwen4-35B-A3B        (40L, hidden=2048, 256E, top_k=8,  moe_inter=512)
  - Qwen3.8-Flash-Next   (48L, hidden=2560, 512E, top_k=10, moe_inter=640)
  - Any Qwen4-family model up to 64L / 4096H / 512E / top_k<=16

Layout:
  0x0000 .. 0x4000 : ModelHeader + LayerOffsets[64] + DFlash2Offsets + LoopOffsets (<= 16 KiB)
  0x10000 ..       : Region A — GDDR7 backbone (256 B aligned tensors,
                     row-wise INT8 dense weights, pre-folded 1+w RMSNorm weights,
                     contiguous [num_experts, ...] NVFP4 experts, DFlash2, Looped-Qwen4)
  Region B         : Host mmap tables (embed_tokens BF16 + 128-shard PLE F8_E4M3)
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

MAGIC = b"CHQ4NVF4"
VERSION = 7
HEADER_BYTES = 32768
VRAM_REGION_OFFSET = 65536
TENSOR_ALIGN = 256
PAGE_ALIGN = 4096
MAX_LAYERS = 64
V5_NUM_LAYERS = 40
DF2_NUM_LAYERS = 5
DF2_NUM_TAPS = 5
LOOP_EXTRA_PASSES = 2
LOOP_NUM_MIXERS = 16
LOOP_V6_NUM_MIXERS = 4
LOOP_MAX_LORA_SLOTS = 32
LOOP_LORA_PROJS = 9
LOOP_FLAG_SHAT_MUL_REF_RMS = 1 << 0
LOOP_FLAG_DELTA_RMS_MATCH = 1 << 1

# LayerOffsets: 25 x u64 = 200 bytes (64 * 200 = 12800 bytes)
LAYER_OFFSETS_FMT = "<25Q"
# DFlash2LayerOffsets: 15 x u64 = 120 bytes
DF2_LAYER_FMT = "<15Q"
# v6/v7 DFlash2Offsets prefix:
#   present u32, mask_token_id u32, hidden_size u32, intermediate_size u32,
#   num_q_heads u32, num_kv_heads u32, head_dim u32, rope_theta f32,
#   target_layers[5] u32, _pad u32,
#   fc, hidden_norm, norm, sel_hidden_proj, sel_pred_codebook, sel_succ_codebook (6 x u64)
DF2_PREFIX_FMT = "<7If6I6Q"
DF2_PREFIX_V5_FMT = "<2I6Q"
# v6 LoopOffsets: 10 x u32 + 36 x u64 = 328 bytes
LOOP_V6_OFFSETS_FMT = "<10I36Q"
# v7 LoopOffsets (5792 B):
#   8 x u32 (present, num_passes, core_start, core_end, rank, num_mixers, lora_rank, flags)
#   16 x u32 (mixer_layers[16])
#   64 x u8 (lora_slot_core[64]) + 64 x u8 (lora_slot_coda[64])
#   4 x u64 (entry_a, entry_b, norm_a_1p, norm_s_1p)
#   2 x u64 (gs_tanh[2]) + 2 x u64 (gm_tanh[2])
#   16 x u64 (mix_a) + 16 x u64 (mix_b) + 16 x u64 (mix_norm_1p)
#   32 x u64 (gamma_tanh[2][16]) + 32 x u64 (one_plus_dkappa_tanh[2][16])
#   32 * 18 x u64 (lora_slots[32]: a[9], b[9])
LOOP_OFFSETS_FMT = "<24I128B696Q"
# Fixed header prefix before layers[MAX_LAYERS]:
HEADER_PREFIX_FMT = "<8s24I3fIQ3q16q16q16Q"


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def bf16_u16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def bf16_bytes_add_one(raw: bytes) -> bytes:
    """Fold `1.0 + w` into BF16 weights (`Qwen4ExpTextRMSNorm`) in FP32 and round to BF16."""
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    out = bytearray(len(raw))
    for i, h in enumerate(u16s):
        f = struct.unpack("<f", struct.pack("<I", h << 16))[0] + 1.0
        bits = struct.unpack("<I", struct.pack("<f", f))[0]
        lsb = (bits >> 16) & 1
        bits = (bits + 0x7FFF + lsb) >> 16
        struct.pack_into("<H", out, i * 2, bits & 0xFFFF)
    return bytes(out)


def bf16_bytes_to_f32(raw: bytes) -> bytes:
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    out = bytearray(n * 4)
    for i, h in enumerate(u16s):
        struct.pack_into("<I", out, i * 4, h << 16)
    return bytes(out)


def f32_bytes_add_one(raw: bytes) -> bytes:
    """Fold `1.0 + w` into FP32 zero-centered RMSNorm weights."""
    n = len(raw) // 4
    vals = struct.unpack(f"<{n}f", raw)
    return struct.pack(f"<{n}f", *(v + 1.0 for v in vals))


def bf16_transpose_2d(raw: bytes, shape: list[int]) -> bytes:
    """Transpose a 2D BF16 matrix `[K, M]` into row-major `[M, K]` BF16."""
    import numpy as np

    assert len(shape) == 2, f"expected 2D BF16 matrix, got {shape}"
    k, m = int(shape[0]), int(shape[1])
    arr = np.frombuffer(raw, dtype=np.uint16).reshape(k, m)
    return np.ascontiguousarray(arr.T).tobytes()


def i8_matrix_packed_bytes(shape: list[int]) -> int:
    assert len(shape) == 2, f"expected 2D matrix, got {shape}"
    m, k = int(shape[0]), int(shape[1])
    return align_up(m * k, 64) + 4 * m


def mxfp8_matrix_to_rowwise_i8(
    raw: bytes,
    shape: list[int],
    sc_raw: bytes,
    sc_shape: list[int],
    lora_delta: tuple[bytes, list[int], str, bytes, list[int], str, float] | None = None,
) -> bytes:
    """Dequantize a ModelOpt MXFP8 matrix (`F8_E4M3` `[M, K]` + `U8` UE8M0 `[M, K/32]` scales)
    into FP32, optionally fold a LoRA delta, and quantize to row-wise INT8 + FP32 scales.
    """
    import torch

    assert len(shape) == 2, f"expected 2D matrix, got {shape}"
    m, k = int(shape[0]), int(shape[1])
    assert sc_shape == [m, k // 32], f"unexpected MXFP8 scale shape {sc_shape} for {shape}"
    w_f8 = torch.frombuffer(bytearray(raw), dtype=torch.float8_e4m3fn).reshape(m, k).to(torch.float32)
    sc_u8 = torch.frombuffer(bytearray(sc_raw), dtype=torch.uint8).reshape(m, k // 32)
    sc_f32 = torch.pow(2.0, sc_u8.to(torch.float32) - 127.0)
    w = (w_f8.reshape(m, k // 32, 32) * sc_f32.unsqueeze(-1)).reshape(m, k)
    return _f32_matrix_to_rowwise_i8(w, lora_delta=lora_delta)


def _f32_matrix_to_rowwise_i8(
    w: "torch.Tensor",
    lora_delta: tuple[bytes, list[int], str, bytes, list[int], str, float] | None = None,
) -> bytes:
    import torch

    def _to_f32(buf: bytes, shp: list[int], dt: str) -> "torch.Tensor":
        tmap = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
        if dt not in tmap:
            raise ValueError(f"unsupported LoRA tensor dtype: {dt}")
        return torch.frombuffer(bytearray(buf), dtype=tmap[dt]).reshape(*shp).to(torch.float32)

    if lora_delta is not None:
        a_raw, a_shp, a_dt, b_raw, b_shp, b_dt, scale = lora_delta
        a = _to_f32(a_raw, a_shp, a_dt)
        b = _to_f32(b_raw, b_shp, b_dt)
        delta = (b @ a) * scale
        rms = float(delta.square().mean().sqrt().item())
        max_abs = float(delta.abs().max().item())
        w.add_(delta)
        print(
            f"[pack]   folded lm_head LoRA (r={a_shp[0]}, scale={scale:.4f}): "
            f"rms_delta={rms:.6f}, max_abs_delta={max_abs:.6f}",
            flush=True,
        )
    amax = w.abs().amax(dim=1).clamp(min=1e-12)
    scales = (amax / 127.0).to(torch.float32)
    w_q = torch.round(w / scales.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8)
    q_bytes = w_q.contiguous().numpy().tobytes()
    pad = align_up(len(q_bytes), 64) - len(q_bytes)
    s_bytes = scales.contiguous().numpy().tobytes()
    return q_bytes + (b"\x00" * pad) + s_bytes


def bf16_matrix_to_rowwise_i8(
    raw: bytes,
    shape: list[int],
    lora_delta: tuple[bytes, list[int], str, bytes, list[int], str, float] | None = None,
) -> bytes:
    """Quantize a 2D BF16 matrix [M, K] into row-wise INT8 (S8) + trailing FP32 scales.

    Optionally folds a low-rank PEFT LoRA `(lora_A, lora_B, scale)` directly in FP32
    (`W' = W + scale * (B @ A)`) prior to symmetric row-wise INT8 quantization.

    Layout (all from single base VA `W`):
      [0 .. M*K)                : int8[M, K] symmetric [-127, 127] (7-bit mantissa)
      [align_up(M*K, 64) .. +4M): float32[M] per-row dequant scale = max(amax, 1e-12) / 127.0
    """
    import torch

    assert len(shape) == 2, f"expected 2D matrix, got {shape}"
    m, k = int(shape[0]), int(shape[1])
    w = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(m, k).to(torch.float32)
    return _f32_matrix_to_rowwise_i8(w, lora_delta=lora_delta)


def load_lm_head_lora(
    lora_dir: Path, expected_shape: list[int], dry_run: bool
) -> tuple[bytes, list[int], str, bytes, list[int], str, float] | None:
    """Load and validate a PEFT `lm_head` LoRA (`adapter_config.json` + `adapter_model.safetensors`)."""
    base = lora_dir / "peft" if (lora_dir / "peft" / "adapter_config.json").exists() else lora_dir
    cfg = json.loads((base / "adapter_config.json").read_text())
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / float(r)
    st_path = base / "adapter_model.safetensors"
    with open(st_path, "rb") as fp:
        hlen = struct.unpack("<Q", fp.read(8))[0]
        hdr = json.loads(fp.read(hlen))
        data_base = 8 + hlen
        a_key = next(k for k in hdr if k.endswith("lm_head.lora_A.weight"))
        b_key = next(k for k in hdr if k.endswith("lm_head.lora_B.weight"))
        a_meta, b_meta = hdr[a_key], hdr[b_key]
        m, k_dim = int(expected_shape[0]), int(expected_shape[1])
        assert a_meta["shape"] == [r, k_dim], f"bad lora_A shape {a_meta['shape']}, want {[r, k_dim]}"
        assert b_meta["shape"] == [m, r], f"bad lora_B shape {b_meta['shape']}, want {[m, r]}"
        if dry_run:
            print(
                f"[pack] DRY-RUN validated lm_head LoRA from {base} (r={r}, alpha={alpha}, scale={scale:.4f})",
                flush=True,
            )
            return None
        s, e = a_meta["data_offsets"]
        fp.seek(data_base + s)
        a_raw = fp.read(e - s)
        s, e = b_meta["data_offsets"]
        fp.seek(data_base + s)
        b_raw = fp.read(e - s)
    return (a_raw, a_meta["shape"], a_meta["dtype"], b_raw, b_meta["shape"], b_meta["dtype"], scale)


class SafetensorsReader:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text())
            self.weight_map: dict[str, str] = idx["weight_map"]
            files = sorted(set(self.weight_map.values()))
        else:
            single = "model.safetensors"
            files = [single]
            self.weight_map = {}
        self.headers: dict[str, tuple[int, dict]] = {}
        self.fds: dict[str, any] = {}
        for fn in files:
            fp = open(model_dir / fn, "rb")
            hlen = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hlen))
            self.headers[fn] = (8 + hlen, hdr)
            self.fds[fn] = fp
            if not self.weight_map:
                for k in hdr:
                    if k != "__metadata__":
                        self.weight_map[k] = fn

    def close(self) -> None:
        for fp in self.fds.values():
            fp.close()

    def meta(self, name: str) -> dict:
        if name not in self.weight_map:
            raise KeyError(f"missing tensor in safetensors: {name}")
        fn = self.weight_map[name]
        return self.headers[fn][1][name]

    def byte_size(self, name: str) -> int:
        s, e = self.meta(name)["data_offsets"]
        return int(e - s)

    def read_raw(self, name: str) -> bytes:
        fn = self.weight_map[name]
        base, hdr = self.headers[fn]
        s, e = hdr[name]["data_offsets"]
        fp = self.fds[fn]
        fp.seek(base + s)
        data = fp.read(e - s)
        if len(data) != e - s:
            raise RuntimeError(f"short read on {name}: got {len(data)}, want {e - s}")
        return data

    def copy_to(self, name: str, dst_fp, chunk_bytes: int = 16 * 1024 * 1024) -> int:
        fn = self.weight_map[name]
        base, hdr = self.headers[fn]
        s, e = hdr[name]["data_offsets"]
        rem = e - s
        src_fp = self.fds[fn]
        src_fp.seek(base + s)
        written = 0
        while rem > 0:
            buf = src_fp.read(min(rem, chunk_bytes))
            if not buf:
                raise RuntimeError(f"EOF copying {name}")
            dst_fp.write(buf)
            written += len(buf)
            rem -= len(buf)
        return written


def read_scalar_f32(reader: SafetensorsReader, name: str) -> float:
    m = reader.meta(name)
    raw = reader.read_raw(name)
    dtype = m["dtype"]
    if dtype == "F32":
        return struct.unpack("<f", raw)[0]
    if dtype == "BF16":
        return bf16_u16_to_f32(struct.unpack("<H", raw)[0])
    raise ValueError(f"unsupported scalar dtype {dtype} for {name}")


def load_text_config(model_dir: Path) -> dict:
    raw = json.loads((model_dir / "config.json").read_text())
    return raw.get("text_config", raw)


def resolve_rope_theta(cfg: dict, default: float = 10_000_000.0) -> float:
    rp = cfg.get("rope_parameters") or {}
    if "rope_theta" in rp:
        return float(rp["rope_theta"])
    if "rope_theta" in cfg:
        return float(cfg["rope_theta"])
    return float(default)


def print_vram_budget(
    cfg: dict,
    vram_backbone_bytes: int,
    region_b_bytes: int,
    has_dflash2: bool,
    has_loop: bool,
    df2_cfg: dict | None,
) -> None:
    num_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    n_qsa = sum(1 for lt in cfg["layer_types"] if lt == "full_attention")
    n_gdn = num_layers - n_qsa
    qsa_kv_heads = int(cfg["num_key_value_heads"])
    qsa_head_dim = int(cfg["head_dim"])
    lin_k = int(cfg["linear_num_key_heads"])
    lin_v = int(cfg["linear_num_value_heads"])
    lin_d = int(cfg["linear_value_head_dim"])
    lin_conv_k = int(cfg["linear_conv_kernel_dim"])
    ple_conv_k = int(cfg["ple_conv_kernel_size"])

    # Per-slot state sizes (matches crates/unikernel/src/qwen4.rs)
    gdn_s_per_layer = lin_v * lin_d * lin_d * 2  # BF16 [V, D, D]
    gdn_qkv_dim = (2 * lin_k + lin_v) * lin_d
    gdn_conv_per_layer = (lin_conv_k - 1) * gdn_qkv_dim * 2
    gdn_passes = 3 if has_loop else 1
    # Core GDN slots: for T=1 = n_gdn; for T=3 approximate full extra passes
    gdn_slots = n_gdn + (2 * int(n_gdn * 0.8) if has_loop else 0)
    qsa_slots = n_qsa + (2 * int(n_qsa * 0.8) if has_loop else 0)
    gdn_state_bytes = gdn_slots * (gdn_s_per_layer + gdn_conv_per_layer)
    ple_conv_bytes = (ple_conv_k - 1) * hidden * 2
    # NVFP4 QSA KV: 32-byte aligned (head_dim/2 nibbles + head_dim/16 E4M3 scales = 160 B for d=256)
    kv_per_head_tok = align_up((qsa_head_dim // 2) + (qsa_head_dim // 16), 32)
    kv_per_tok_all_slots = qsa_slots * 2 * qsa_kv_heads * kv_per_head_tok

    # Scratch + DF2 runtime arena (~96 MiB base)
    scratch_bytes = 24 * 1024 * 1024 + (48 * 1024 * 1024 if has_dflash2 else 0) + 64 * 1024 * 1024
    # GSP / BAR1 / driver overhead reserve (~1.1 GiB on RTX 5090, ~1.5 GiB on RTX PRO 6000)
    print("\n=== CHQ4NVF4 v6 Memory & VRAM Budget ===", flush=True)
    print(
        f"  Model dims : {num_layers}L ({n_gdn} GDN + {n_qsa} QSA), H={hidden}, "
        f"E={cfg['num_experts']}, top_k={cfg['num_experts_per_tok']}, "
        f"moe_inter={cfg['moe_intermediate_size']}, shared_inter={cfg['shared_expert_intermediate_size']}",
        flush=True,
    )
    print(
        f"  Attention  : QSA {cfg['num_attention_heads']}Q/{qsa_kv_heads}KV d={qsa_head_dim} "
        f"(NVFP4 KV={kv_per_head_tok} B/head/tok, {kv_per_tok_all_slots / 1024:.2f} KiB/tok across {qsa_slots} QSA slots)",
        flush=True,
    )
    print(
        f"  GDN state  : {lin_k}K/{lin_v}V d={lin_d} -> {gdn_s_per_layer / (1 << 20):.2f} MiB/layer "
        f"({gdn_state_bytes / (1 << 20):.1f} MiB/slot, passes={gdn_passes})",
        flush=True,
    )
    if df2_cfg is not None:
        print(
            f"  DFlash2    : 5L H={df2_cfg['hidden_size']} inter={df2_cfg['intermediate_size']} "
            f"{df2_cfg['num_attention_heads']}Q/{df2_cfg['num_key_value_heads']}KV "
            f"theta={resolve_rope_theta(df2_cfg, 1e7):.0f} taps={df2_cfg['dflash_config']['target_layer_ids']}",
            flush=True,
        )
    print(
        f"  Region A   : {vram_backbone_bytes / (1 << 30):.3f} GiB (GDDR7 backbone, 256 B aligned)",
        flush=True,
    )
    print(
        f"  Region B   : {region_b_bytes / (1 << 30):.3f} GiB (host mmap embed_tokens + 128-shard PLE)",
        flush=True,
    )

    for gpu_name, total_gib, reserve_gib, slot0_ctx, aux_ctx, aux_slots, pref_ctx in [
        ("RTX 5090 (32 GiB)", 32.0, 1.2, 131_072, 32_768, 3, 16_384),
        ("RTX PRO 6000 (96 GiB)", 96.0, 1.5, 524_288, 131_072, 3, 65_536),
    ]:
        usable = int((total_gib - reserve_gib) * (1 << 30))
        slot0_bytes = gdn_state_bytes + ple_conv_bytes + slot0_ctx * kv_per_tok_all_slots
        aux_bytes = aux_slots * (gdn_state_bytes + ple_conv_bytes + aux_ctx * kv_per_tok_all_slots)
        base_used = vram_backbone_bytes + scratch_bytes + slot0_bytes + aux_bytes
        rem = usable - base_used
        pref_slot_bytes = gdn_state_bytes + ple_conv_bytes + pref_ctx * kv_per_tok_all_slots
        if rem < 0:
            print(
                f"  [{gpu_name}] EXCEEDS VRAM by {-rem / (1 << 30):.2f} GiB "
                f"(backbone={vram_backbone_bytes / (1 << 30):.2f} GiB > usable={usable / (1 << 30):.2f} GiB)",
                flush=True,
            )
        else:
            n_pref = rem // pref_slot_bytes
            free_after = rem - n_pref * pref_slot_bytes
            print(
                f"  [{gpu_name}] FITS: backbone={vram_backbone_bytes / (1 << 30):.2f} GiB, "
                f"slot0({slot0_ctx // 1024}K)={slot0_bytes / (1 << 30):.2f} GiB, "
                f"{aux_slots}x aux({aux_ctx // 1024}K)={aux_bytes / (1 << 30):.2f} GiB, "
                f"prefix_slots={n_pref}x({pref_ctx // 1024}K, {pref_slot_bytes / (1 << 20):.0f} MiB each), "
                f"headroom={free_after / (1 << 30):.2f} GiB",
                flush=True,
            )


def pack_model(
    model_dir: Path,
    out_path: Path | None,
    dflash2_dir: Path | None = None,
    loop_adapter_dir: Path | None = None,
    lm_head_lora_dir: Path | None = None,
    dry_run: bool = False,
) -> None:
    t0 = time.monotonic()
    cfg = load_text_config(model_dir)
    num_layers = int(cfg["num_hidden_layers"])
    hidden_size = int(cfg["hidden_size"])
    num_experts = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    moe_inter = int(cfg["moe_intermediate_size"])
    shared_inter = int(cfg["shared_expert_intermediate_size"])
    assert 1 <= num_layers <= MAX_LAYERS, f"unsupported num_layers={num_layers} (max {MAX_LAYERS})"
    assert 1 <= num_experts <= 512, f"unsupported num_experts={num_experts}"
    assert 1 <= top_k <= 16, f"unsupported top_k={top_k}"
    assert hidden_size % 256 == 0, f"hidden_size={hidden_size} must be a multiple of 256"

    reader = SafetensorsReader(model_dir)
    if not dry_run:
        assert out_path is not None, "--out is required unless --dry-run is set"
        out_path.parent.mkdir(parents=True, exist_ok=True)

    layer_is_full_attn = 0
    for i, lt in enumerate(cfg["layer_types"]):
        if lt == "full_attention":
            layer_is_full_attn |= 1 << i

    ple_layer_idx = int(cfg["ple_layer_ids"][0]) - 1  # 1-indexed -> 0-indexed (layer 1)
    ple_pref = f"model.language_model.layers.{ple_layer_idx}.ple."

    ple_mults = struct.unpack("<3q", reader.read_raw(ple_pref + "ple_embedding.layer_multipliers"))
    ple_offsets = struct.unpack("<16q", reader.read_raw(ple_pref + "ple_embedding.ngram_heads_offsets"))
    ple_vocabs = struct.unpack("<16q", reader.read_raw(ple_pref + "ple_embedding.ngram_heads_vocab_sizes"))
    ple_weight_scale = read_scalar_f32(reader, ple_pref + "ple_embedding.ngram_embedding.weight_scale")

    exp_gu_w_bytes = num_experts * moe_inter * (hidden_size // 2)
    exp_gu_s_bytes = num_experts * moe_inter * (hidden_size // 16)
    exp_d_w_bytes = num_experts * hidden_size * (moe_inter // 2)
    exp_d_s_bytes = num_experts * hidden_size * (moe_inter // 16)

    out = None if dry_run else open(out_path, "wb")
    tensors_checked = 0
    df_cfg_parsed: dict | None = None
    try:
        if out is not None:
            out.write(b"\x00" * VRAM_REGION_OFFSET)
        vram_cur = 0

        def write_vram_bytes(data: bytes) -> int:
            nonlocal vram_cur
            off = align_up(vram_cur, TENSOR_ALIGN)
            if out is not None:
                if off > vram_cur:
                    out.write(b"\x00" * (off - vram_cur))
                out.write(data)
            vram_cur = off + len(data)
            return off

        def account_vram_size(nbytes: int) -> int:
            nonlocal vram_cur
            off = align_up(vram_cur, TENSOR_ALIGN)
            vram_cur = off + nbytes
            return off

        def write_vram_tensor(name: str, transform=None, scale_factor: int = 1) -> int:
            nonlocal vram_cur, tensors_checked
            tensors_checked += 1
            if dry_run:
                n = reader.byte_size(name) * scale_factor
                return account_vram_size(n)
            if transform is None:
                off = align_up(vram_cur, TENSOR_ALIGN)
                if off > vram_cur:
                    out.write(b"\x00" * (off - vram_cur))
                n = reader.copy_to(name, out)
                vram_cur = off + n
                return off
            return write_vram_bytes(transform(reader.read_raw(name)))

        def write_vram_expert_stack(layer_idx: int, proj: str, suffix: str) -> int:
            nonlocal vram_cur, tensors_checked
            off = align_up(vram_cur, TENSOR_ALIGN)
            if out is not None and off > vram_cur:
                out.write(b"\x00" * (off - vram_cur))
            total = 0
            for e in range(num_experts):
                k = f"model.language_model.layers.{layer_idx}.mlp.experts.{e}.{proj}.{suffix}"
                tensors_checked += 1
                if dry_run:
                    total += reader.byte_size(k)
                else:
                    total += reader.copy_to(k, out)
            vram_cur = off + total
            return off

        def write_vram_i8(name: str, lora_delta=None) -> int:
            nonlocal tensors_checked
            tensors_checked += 1
            meta = reader.meta(name)
            if dry_run:
                return account_vram_size(i8_matrix_packed_bytes(meta["shape"]))
            if meta["dtype"] == "F8_E4M3":
                sc_name = name + "_scale"
                sc_meta = reader.meta(sc_name)
                assert sc_meta["dtype"] == "U8", f"unsupported FP8 scale dtype {sc_meta['dtype']} for {sc_name}"
                return write_vram_bytes(
                    mxfp8_matrix_to_rowwise_i8(
                        reader.read_raw(name),
                        meta["shape"],
                        reader.read_raw(sc_name),
                        sc_meta["shape"],
                        lora_delta=lora_delta,
                    )
                )
            return write_vram_bytes(
                bf16_matrix_to_rowwise_i8(reader.read_raw(name), meta["shape"], lora_delta=lora_delta)
            )

        mode_str = "DRY-RUN validating" if dry_run else "packing"
        print(
            f"[pack] {mode_str} {num_layers}L / H={hidden_size} / {num_experts}E / top_k={top_k} "
            f"(row-wise INT8 dense + NVFP4 experts) ...",
            flush=True,
        )
        final_hc_norm = write_vram_tensor(
            "model.language_model.hyper_connection_mixer.hc_norm.weight", bf16_bytes_add_one
        )
        final_hc_down = write_vram_i8("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
        final_hc_up = write_vram_i8("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")
        lm_head_lora = (
            load_lm_head_lora(lm_head_lora_dir, reader.meta("lm_head.weight")["shape"], dry_run)
            if lm_head_lora_dir is not None
            else None
        )
        lm_head = write_vram_i8("lm_head.weight", lora_delta=lm_head_lora)

        ple_key_proj = write_vram_tensor(ple_pref + "key_proj.weight")
        ple_value_proj = write_vram_tensor(ple_pref + "value_proj.weight")
        ple_norm_key = write_vram_tensor(ple_pref + "norm_key.weight", bf16_bytes_add_one)
        ple_norm_query = write_vram_tensor(ple_pref + "norm_query.weight", bf16_bytes_add_one)
        ple_norm_conv = write_vram_tensor(ple_pref + "norm_conv.weight", bf16_bytes_add_one)
        ple_conv1d = write_vram_tensor(ple_pref + "conv1d.weight")

        layer_records: list[tuple[int, ...]] = []
        for li in range(num_layers):
            lp = f"model.language_model.layers.{li}."
            is_full = bool((layer_is_full_attn >> li) & 1)

            attn_hc_norm = write_vram_tensor(lp + "attn_hyper_connection.hc_norm.weight", bf16_bytes_add_one)
            attn_hc_down = write_vram_i8(lp + "attn_hyper_connection.input_mix_weight_down.weight")
            attn_hc_up = write_vram_i8(lp + "attn_hyper_connection.input_mix_weight_up.weight")
            attn_hc_inject = write_vram_tensor(lp + "attn_hyper_connection.block_inject_weight.weight")

            mlp_hc_norm = write_vram_tensor(lp + "mlp_hyper_connection.hc_norm.weight", bf16_bytes_add_one)
            mlp_hc_down = write_vram_i8(lp + "mlp_hyper_connection.input_mix_weight_down.weight")
            mlp_hc_up = write_vram_i8(lp + "mlp_hyper_connection.input_mix_weight_up.weight")
            mlp_hc_inject = write_vram_tensor(lp + "mlp_hyper_connection.block_inject_weight.weight")

            if is_full:
                a0 = write_vram_i8(lp + "self_attn.q_proj.weight")
                a1 = write_vram_i8(lp + "self_attn.k_proj.weight")
                a2 = write_vram_i8(lp + "self_attn.v_proj.weight")
                a3 = write_vram_i8(lp + "self_attn.o_proj.weight")
                a4 = write_vram_tensor(lp + "self_attn.q_norm.weight", bf16_bytes_add_one)
                a5 = write_vram_tensor(lp + "self_attn.k_norm.weight", bf16_bytes_add_one)
                a6 = 0
                a7 = 0
                a8 = 0
            else:
                a0 = write_vram_i8(lp + "linear_attn.in_proj_qkv.weight")
                a1 = write_vram_i8(lp + "linear_attn.in_proj_z.weight")
                a2 = write_vram_tensor(lp + "linear_attn.in_proj_a.weight")
                a3 = write_vram_tensor(lp + "linear_attn.in_proj_b.weight")
                a4 = write_vram_tensor(lp + "linear_attn.conv1d.weight")
                a5 = write_vram_tensor(lp + "linear_attn.A_log", bf16_bytes_to_f32, scale_factor=2)
                a6 = write_vram_tensor(lp + "linear_attn.dt_bias", bf16_bytes_to_f32, scale_factor=2)
                a7 = write_vram_tensor(lp + "linear_attn.norm.weight")
                a8 = write_vram_i8(lp + "linear_attn.out_proj.weight")

            router = write_vram_tensor(lp + "mlp.gate.weight")
            sh_gate = write_vram_i8(lp + "mlp.shared_expert.gate_proj.weight")
            sh_up = write_vram_i8(lp + "mlp.shared_expert.up_proj.weight")
            sh_down = write_vram_i8(lp + "mlp.shared_expert.down_proj.weight")
            sh_s_gate = write_vram_tensor(lp + "mlp.shared_expert_gate.weight")

            eg_w = write_vram_expert_stack(li, "gate_proj", "weight")
            eg_s = write_vram_expert_stack(li, "gate_proj", "weight_scale")
            eg_s2 = write_vram_expert_stack(li, "gate_proj", "weight_scale_2")
            assert eg_s - eg_w == exp_gu_w_bytes, f"L{li} gate w stride {eg_s - eg_w} != {exp_gu_w_bytes}"
            assert eg_s2 - eg_s == exp_gu_s_bytes, f"L{li} gate s stride {eg_s2 - eg_s} != {exp_gu_s_bytes}"

            eu_w = write_vram_expert_stack(li, "up_proj", "weight")
            eu_s = write_vram_expert_stack(li, "up_proj", "weight_scale")
            eu_s2 = write_vram_expert_stack(li, "up_proj", "weight_scale_2")
            assert eu_s - eu_w == exp_gu_w_bytes, f"L{li} up w stride {eu_s - eu_w} != {exp_gu_w_bytes}"
            assert eu_s2 - eu_s == exp_gu_s_bytes, f"L{li} up s stride {eu_s2 - eu_s} != {exp_gu_s_bytes}"

            ed_w = write_vram_expert_stack(li, "down_proj", "weight")
            ed_s = write_vram_expert_stack(li, "down_proj", "weight_scale")
            ed_s2 = write_vram_expert_stack(li, "down_proj", "weight_scale_2")
            assert ed_s - ed_w == exp_d_w_bytes, f"L{li} down w stride {ed_s - ed_w} != {exp_d_w_bytes}"
            assert ed_s2 - ed_s == exp_d_s_bytes, f"L{li} down s stride {ed_s2 - ed_s} != {exp_d_s_bytes}"

            layer_records.append((
                attn_hc_norm, attn_hc_down, attn_hc_up, attn_hc_inject,
                mlp_hc_norm, mlp_hc_down, mlp_hc_up, mlp_hc_inject,
                a0, a1, a2, a3, a4, a5, a6, a7, a8,
                router, sh_gate, sh_up, sh_down, sh_s_gate,
                eg_w, eu_w, ed_w,
            ))
            if (li + 1) % 8 == 0 or li == 0 or li == num_layers - 1:
                print(
                    f"[pack] layer {li + 1:2d}/{num_layers} done  vram={vram_cur / (1 << 30):.3f} GiB  "
                    f"({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

        # Pad unused LayerOffsets slots up to MAX_LAYERS (64)
        while len(layer_records) < MAX_LAYERS:
            layer_records.append((0,) * 25)

        # Optional embedded DFlash2 block speculative drafter
        df2_present = 0
        df2_mask_id = 248077
        df2_hidden = 0
        df2_inter = 0
        df2_q_heads = 0
        df2_kv_heads = 0
        df2_head_dim = 0
        df2_rope_theta = 10_000_000.0
        df2_taps = [0] * DF2_NUM_TAPS
        df2_flags = 0
        df2_top = (0, 0, 0, 0, 0, 0)
        df2_layers: list[tuple[int, ...]] = [(0,) * 15 for _ in range(DF2_NUM_LAYERS)]
        if dflash2_dir is not None:
            df_cfg = json.loads((dflash2_dir / "config.json").read_text())
            df_cfg_parsed = df_cfg
            df_st_path = dflash2_dir / "model.safetensors"
            with df_st_path.open("rb") as df_f:
                hlen = struct.unpack("<Q", df_f.read(8))[0]
                df_hdr = json.loads(df_f.read(hlen))
                df_base = 8 + hlen

                def df_read_raw(name: str) -> tuple[bytes, list[int]]:
                    if name not in df_hdr:
                        raise KeyError(f"missing DFlash2 tensor: {name}")
                    m = df_hdr[name]
                    lo, hi = m["data_offsets"]
                    df_f.seek(df_base + lo)
                    return df_f.read(hi - lo), m["shape"]

                def write_df_bf16(name: str) -> int:
                    nonlocal tensors_checked
                    tensors_checked += 1
                    if name not in df_hdr:
                        raise KeyError(f"missing DFlash2 tensor: {name}")
                    if dry_run:
                        lo, hi = df_hdr[name]["data_offsets"]
                        return account_vram_size(hi - lo)
                    raw, _ = df_read_raw(name)
                    return write_vram_bytes(raw)

                def write_df_i8(name: str) -> int:
                    nonlocal tensors_checked
                    tensors_checked += 1
                    if name not in df_hdr:
                        raise KeyError(f"missing DFlash2 tensor: {name}")
                    if dry_run:
                        return account_vram_size(i8_matrix_packed_bytes(df_hdr[name]["shape"]))
                    raw, shape = df_read_raw(name)
                    return write_vram_bytes(bf16_matrix_to_rowwise_i8(raw, shape))

                print(f"[pack] {mode_str} DFlash2 drafter from {dflash2_dir} ...", flush=True)
                df2_present = 1
                df2_mask_id = int(df_cfg["dflash_config"]["mask_token_id"])
                df2_hidden = int(df_cfg["hidden_size"])
                df2_inter = int(df_cfg["intermediate_size"])
                df2_q_heads = int(df_cfg["num_attention_heads"])
                df2_kv_heads = int(df_cfg["num_key_value_heads"])
                df2_head_dim = int(df_cfg.get("head_dim", df2_hidden // df2_q_heads))
                df2_rope_theta = resolve_rope_theta(df_cfg, 10_000_000.0)
                df2_taps = [int(x) for x in df_cfg["dflash_config"]["target_layer_ids"]]
                df2_flags = 0 if bool(df_cfg.get("is_causal", True)) else 3  # NON_CAUSAL | TAP_HC_MEAN
                assert len(df2_taps) == DF2_NUM_TAPS, f"expected 5 target_layer_ids, got {df2_taps}"
                assert df2_hidden == hidden_size, f"DFlash2 hidden {df2_hidden} != backbone {hidden_size}"
                df2_top = (
                    write_df_i8("fc.weight"),
                    write_df_bf16("hidden_norm.weight"),
                    write_df_bf16("norm.weight"),
                    write_df_bf16("candidate_selector.hidden_projection.weight"),
                    write_df_bf16("candidate_selector.predecessor_codebook"),
                    write_df_bf16("candidate_selector.successor_codebook"),
                )
                df2_layers = []
                for di in range(DF2_NUM_LAYERS):
                    dp = f"layers.{di}."
                    df2_layers.append((
                        write_df_bf16(f"{dp}input_layernorm.weight"),
                        write_df_bf16(f"{dp}post_attention_layernorm.weight"),
                        write_df_i8(f"{dp}self_attn.q_proj.weight"),
                        write_df_i8(f"{dp}self_attn.k_proj.weight"),
                        write_df_i8(f"{dp}self_attn.v_proj.weight"),
                        write_df_i8(f"{dp}self_attn.o_proj.weight"),
                        write_df_bf16(f"{dp}self_attn.q_norm.weight"),
                        write_df_bf16(f"{dp}self_attn.k_norm.weight"),
                        write_df_i8(f"{dp}mlp.gate_proj.weight"),
                        write_df_i8(f"{dp}mlp.up_proj.weight"),
                        write_df_i8(f"{dp}mlp.down_proj.weight"),
                        write_df_bf16(f"{dp}attention_conv.base_kernel"),
                        write_df_i8(f"{dp}attention_conv.kernel_projection.weight"),
                        write_df_bf16(f"{dp}mlp_conv.base_kernel"),
                        write_df_i8(f"{dp}mlp_conv.kernel_projection.weight"),
                    ))
                print(
                    f"[pack] DFlash2 checked: total vram={vram_cur / (1 << 30):.3f} GiB ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

        # Optional embedded Looped-Qwen4 (v4) / Looped-Qwen3.8 (alesha_v3) recurrence adapter
        loop_u32s = [0] * 24
        loop_u8s = [0xFF] * (2 * MAX_LAYERS)
        loop_u64s = [0] * 696
        if loop_adapter_dir is not None:
            meta_path = loop_adapter_dir / "loop_adapter_mlx.json"
            st_path = loop_adapter_dir / "loop_adapter_mlx.safetensors"
            lmeta = json.loads(meta_path.read_text())
            num_passes = int(lmeta["num_passes"])
            assert 2 <= num_passes <= 1 + LOOP_EXTRA_PASSES, f"unsupported num_passes={num_passes}"
            assert lmeta["mixer_source"] == "core_exit", f"unsupported mixer_source={lmeta['mixer_source']}"
            s_hat_mode = str(lmeta.get("s_hat_mode", "rms_match"))
            assert s_hat_mode in ("rms_match", "mul_ref_rms"), f"unsupported s_hat_mode={s_hat_mode}"
            delta_rms_match = bool(lmeta.get("delta_rms_match", False))
            loop_flags = 0
            if s_hat_mode == "mul_ref_rms":
                loop_flags |= LOOP_FLAG_SHAT_MUL_REF_RMS
            if delta_rms_match:
                loop_flags |= LOOP_FLAG_DELTA_RMS_MATCH
            mixer_layers = [int(x) for x in lmeta["mixer_layers"]]
            assert 1 <= len(mixer_layers) <= LOOP_NUM_MIXERS, f"unsupported mixer count {len(mixer_layers)}"
            extra_passes = num_passes - 1

            with st_path.open("rb") as lf:
                hlen = struct.unpack("<Q", lf.read(8))[0]
                lhdr = json.loads(lf.read(hlen))
                lbase = 8 + hlen

                def loop_read(name: str) -> tuple[bytes, list[int], str]:
                    m = lhdr[name]
                    lo, hi = m["data_offsets"]
                    lf.seek(lbase + lo)
                    return lf.read(hi - lo), m["shape"], m["dtype"]

                def write_loop_bf16_t(name: str) -> int:
                    nonlocal tensors_checked
                    tensors_checked += 1
                    m = lhdr[name]
                    assert m["dtype"] == "BF16", f"{name} expected BF16, got {m['dtype']}"
                    if dry_run:
                        lo, hi = m["data_offsets"]
                        return account_vram_size(hi - lo)
                    raw, shape, _ = loop_read(name)
                    return write_vram_bytes(bf16_transpose_2d(raw, shape))

                def write_loop_f32(name: str, add_one: bool = False) -> int:
                    nonlocal tensors_checked
                    tensors_checked += 1
                    m = lhdr[name]
                    assert m["dtype"] == "F32", f"{name} expected F32, got {m['dtype']}"
                    if dry_run:
                        lo, hi = m["data_offsets"]
                        return account_vram_size(hi - lo)
                    raw, _, _ = loop_read(name)
                    return write_vram_bytes(f32_bytes_add_one(raw) if add_one else raw)

                def write_loop_f32_any(names: list[str], add_one: bool = False) -> int:
                    for nm in names:
                        if nm in lhdr:
                            return write_loop_f32(nm, add_one=add_one)
                    raise KeyError(f"none of {names} found in {st_path}")

                print(
                    f"[pack] {mode_str} Looped adapter from {loop_adapter_dir} "
                    f"(T={num_passes}, mixers={len(mixer_layers)}, s_hat={s_hat_mode}, delta_rms={delta_rms_match}) ...",
                    flush=True,
                )
                rank = int(lhdr["workspace_entry.entry_a_t"]["shape"][1])
                entry_a = write_loop_bf16_t("workspace_entry.entry_a_t")
                entry_b = write_loop_bf16_t("workspace_entry.entry_b_t")
                norm_a_1p = write_loop_f32("workspace_entry.norm_a.weight", add_one=True)
                norm_s_1p = write_loop_f32("workspace_entry.norm_s.weight", add_one=True)

                gs_tanh = [0] * LOOP_EXTRA_PASSES
                gm_tanh = [0] * LOOP_EXTRA_PASSES
                for ep in range(extra_passes):
                    p = ep + 1
                    gs_tanh[ep] = write_loop_f32(f"pass.{p}.workspace_entry.gs_tanh")
                    gm_tanh[ep] = write_loop_f32_any([f"pass.{p}.workspace_entry.gm_tanh", f"pass.{p}.workspace_entry.gm"])

                mix_a = [0] * LOOP_NUM_MIXERS
                mix_b = [0] * LOOP_NUM_MIXERS
                mix_norm_1p = [0] * LOOP_NUM_MIXERS
                gamma_tanh = [0] * (LOOP_EXTRA_PASSES * LOOP_NUM_MIXERS)
                one_plus_dkappa_tanh = [0] * (LOOP_EXTRA_PASSES * LOOP_NUM_MIXERS)
                for mi, lid in enumerate(mixer_layers):
                    mix_a[mi] = write_loop_bf16_t(f"mixer.{lid}.mix_a_t")
                    mix_b[mi] = write_loop_bf16_t(f"mixer.{lid}.mix_b_t")
                    mix_norm_1p[mi] = write_loop_f32(f"mixer.{lid}.norm.weight", add_one=True)
                    for ep in range(extra_passes):
                        p = ep + 1
                        idx = ep * LOOP_NUM_MIXERS + mi
                        gamma_tanh[idx] = write_loop_f32_any(
                            [f"pass.{p}.mixer.{lid}.gamma_tanh", f"pass.{p}.mixer.{lid}.gamma"]
                        )
                        one_plus_dkappa_tanh[idx] = write_loop_f32_any(
                            [
                                f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh",
                                f"pass.{p}.mixer.{lid}.one_plus_dkappa",
                            ]
                        )

                # Optional per-layer rank-16 BF16 LoRA weights (core extra pass + coda)
                lora_slot_core = [0xFF] * MAX_LAYERS
                lora_slot_coda = [0xFF] * MAX_LAYERS
                lora_slots_u64 = [0] * (LOOP_MAX_LORA_SLOTS * 2 * LOOP_LORA_PROJS)
                next_lora_slot = 0
                lora_rank = 0

                def pack_layer_lora(prefix: str, li: int) -> int | None:
                    nonlocal next_lora_slot, lora_rank
                    is_full = bool((layer_is_full_attn >> li) & 1)
                    proj_names = (
                        [
                            "self_attn.q_proj",
                            "self_attn.k_proj",
                            "self_attn.v_proj",
                            None,
                            "self_attn.o_proj",
                            "mlp.gate.lora_proj",
                            "mlp.shared_expert.gate_proj",
                            "mlp.shared_expert.up_proj",
                            "mlp.shared_expert.down_proj",
                        ]
                        if is_full
                        else [
                            "linear_attn.in_proj_qkv",
                            "linear_attn.in_proj_z",
                            "linear_attn.in_proj_a",
                            "linear_attn.in_proj_b",
                            "linear_attn.out_proj",
                            "mlp.gate.lora_proj",
                            "mlp.shared_expert.gate_proj",
                            "mlp.shared_expert.up_proj",
                            "mlp.shared_expert.down_proj",
                        ]
                    )
                    a_offs = [0] * LOOP_LORA_PROJS
                    b_offs = [0] * LOOP_LORA_PROJS
                    found_any = False
                    for pi, psub in enumerate(proj_names):
                        if psub is None:
                            continue
                        ka = f"{prefix}.{psub}.a_t"
                        kb = f"{prefix}.{psub}.b_eff_t"
                        if ka in lhdr and kb in lhdr:
                            r_here = int(lhdr[ka]["shape"][1])
                            assert r_here == 16, f"only rank-16 loop LoRA supported, got {r_here} for {ka}"
                            lora_rank = r_here
                            a_offs[pi] = write_loop_bf16_t(ka)
                            b_offs[pi] = write_loop_bf16_t(kb)
                            found_any = True
                    if not found_any:
                        return None
                    assert next_lora_slot < LOOP_MAX_LORA_SLOTS, f"exceeded LOOP_MAX_LORA_SLOTS={LOOP_MAX_LORA_SLOTS}"
                    slot = next_lora_slot
                    next_lora_slot += 1
                    base = slot * 2 * LOOP_LORA_PROJS
                    lora_slots_u64[base : base + LOOP_LORA_PROJS] = a_offs
                    lora_slots_u64[base + LOOP_LORA_PROJS : base + 2 * LOOP_LORA_PROJS] = b_offs
                    return slot

                for li in range(num_layers):
                    s_core = pack_layer_lora(f"pass.1.layers.{li}", li)
                    if s_core is not None:
                        lora_slot_core[li] = s_core
                    s_coda = pack_layer_lora(f"coda.layers.{li}", li)
                    if s_coda is not None:
                        lora_slot_coda[li] = s_coda

                if next_lora_slot > 0:
                    print(
                        f"[pack]   packed {next_lora_slot} rank-{lora_rank} LoRA layer slots "
                        f"(vram={vram_cur / (1 << 30):.3f} GiB)",
                        flush=True,
                    )

                mixer_layers_padded = mixer_layers + [0] * (LOOP_NUM_MIXERS - len(mixer_layers))
                loop_u32s = [
                    1,
                    num_passes,
                    int(lmeta["core_start"]),
                    int(lmeta["core_end"]),
                    rank,
                    len(mixer_layers),
                    lora_rank,
                    loop_flags,
                    *mixer_layers_padded,
                ]
                loop_u8s = [*lora_slot_core, *lora_slot_coda]
                loop_u64s = [
                    entry_a,
                    entry_b,
                    norm_a_1p,
                    norm_s_1p,
                    *gs_tanh,
                    *gm_tanh,
                    *mix_a,
                    *mix_b,
                    *mix_norm_1p,
                    *gamma_tanh,
                    *one_plus_dkappa_tanh,
                    *lora_slots_u64,
                ]

        # Pad Region A to 4 KiB boundary
        vram_total_bytes = align_up(vram_cur, PAGE_ALIGN)
        if out is not None and vram_total_bytes > vram_cur:
            out.write(b"\x00" * (vram_total_bytes - vram_cur))
        file_pos = VRAM_REGION_OFFSET + vram_total_bytes

        # 3. Region B: host mmap resident tables (embed_tokens BF16 + PLE 128-shard F8_E4M3)
        embed_tokens_file_off = align_up(file_pos, PAGE_ALIGN)
        if out is not None and embed_tokens_file_off > file_pos:
            out.write(b"\x00" * (embed_tokens_file_off - file_pos))
        tensors_checked += 1
        if dry_run:
            n_emb = reader.byte_size("model.language_model.embed_tokens.weight")
        else:
            print(f"[pack] writing embed_tokens @ file {embed_tokens_file_off / (1 << 30):.3f} GiB ...", flush=True)
            n_emb = reader.copy_to("model.language_model.embed_tokens.weight", out)
        file_pos = embed_tokens_file_off + n_emb

        ple_table_file_off = align_up(file_pos, PAGE_ALIGN)
        if out is not None and ple_table_file_off > file_pos:
            out.write(b"\x00" * (ple_table_file_off - file_pos))
        if not dry_run:
            print(f"[pack] writing 128-shard PLE F8_E4M3 table @ file {ple_table_file_off / (1 << 30):.3f} GiB ...", flush=True)
        ple_rows = 0
        ple_bytes = 0
        for s in range(128):
            k = f"{ple_pref}ple_embedding.ngram_embedding.shard_{s}.weight"
            tensors_checked += 1
            m = reader.meta(k)
            ple_rows += int(m["shape"][0])
            if dry_run:
                ple_bytes += reader.byte_size(k)
            else:
                ple_bytes += reader.copy_to(k, out)
                if (s + 1) % 32 == 0:
                    print(f"[pack]   PLE shard {s + 1}/128 ({time.monotonic() - t0:.1f}s)", flush=True)

        end_pos = ple_table_file_off + ple_bytes
        aligned_end = align_up(end_pos, 2 * 1024 * 1024)
        if out is not None and aligned_end > end_pos:
            out.write(b"\x00" * (aligned_end - end_pos))

        # 4. Pack & validate CHQ4NVF4 v6 header
        rotary_dim = int(cfg["head_dim"] * cfg["partial_rotary_factor"])
        prefix = struct.pack(
            HEADER_PREFIX_FMT,
            MAGIC,
            VERSION,
            num_layers,
            hidden_size,
            int(cfg["hc_count"]),
            int(cfg["hc_lowrank"]),
            int(cfg["vocab_size"]),
            num_experts,
            top_k,
            moe_inter,
            shared_inter,
            int(cfg["num_attention_heads"]),
            int(cfg["num_key_value_heads"]),
            int(cfg["head_dim"]),
            rotary_dim,
            int(cfg["linear_num_key_heads"]),
            int(cfg["linear_num_value_heads"]),
            int(cfg["linear_value_head_dim"]),
            int(cfg["linear_conv_kernel_dim"]),
            ple_layer_idx,
            int(cfg["ngram_size"]),
            int(cfg["heads_per_ngram"]),
            int(cfg["ple_conv_kernel_size"]),
            int(cfg["eos_token_id"]),
            0,  # _pad0
            float(cfg["rms_norm_eps"]),
            resolve_rope_theta(cfg),
            float(ple_weight_scale),
            0,  # _pad1
            layer_is_full_attn,
            *ple_mults,
            *ple_offsets,
            *ple_vocabs,
            VRAM_REGION_OFFSET,
            vram_total_bytes,
            final_hc_norm,
            final_hc_down,
            final_hc_up,
            lm_head,
            ple_key_proj,
            ple_value_proj,
            ple_norm_key,
            ple_norm_query,
            ple_norm_conv,
            ple_conv1d,
            embed_tokens_file_off,
            ple_table_file_off,
            ple_rows,
            0,  # _reserved
        )
        layers_blob = b"".join(struct.pack(LAYER_OFFSETS_FMT, *rec) for rec in layer_records)
        df2_blob = struct.pack(
            DF2_PREFIX_FMT,
            df2_present,
            df2_mask_id,
            df2_hidden,
            df2_inter,
            df2_q_heads,
            df2_kv_heads,
            df2_head_dim,
            float(df2_rope_theta),
            *df2_taps,
            df2_flags,
            *df2_top,
        ) + b"".join(struct.pack(DF2_LAYER_FMT, *rec) for rec in df2_layers)
        loop_blob = struct.pack(LOOP_OFFSETS_FMT, *loop_u32s, *loop_u8s, *loop_u64s)
        hdr_blob = prefix + layers_blob + df2_blob + loop_blob
        assert len(hdr_blob) <= HEADER_BYTES, f"header too big: {len(hdr_blob)} > {HEADER_BYTES}"
        if out is not None:
            out.seek(0)
            out.write(hdr_blob)
            out.flush()
    finally:
        if out is not None:
            out.close()
        reader.close()

    dt = time.monotonic() - t0
    print_vram_budget(
        cfg,
        vram_total_bytes,
        n_emb + ple_bytes,
        has_dflash2=df2_present != 0,
        has_loop=loop_adapter_dir is not None,
        df2_cfg=df_cfg_parsed,
    )
    if dry_run:
        print(
            f"\n[pack] DRY-RUN OK: validated {tensors_checked} tensors, "
            f"image={aligned_end / (1 << 30):.3f} GiB, hdr={len(hdr_blob)}/{HEADER_BYTES} B in {dt:.2f}s",
            flush=True,
        )
    else:
        print(
            f"\n[pack] DONE: {out_path} ({aligned_end / (1 << 30):.3f} GiB total, "
            f"VRAM backbone={vram_total_bytes / (1 << 30):.3f} GiB, "
            f"PLE rows={ple_rows}, hdr={len(hdr_blob)} B) in {dt:.1f}s",
            flush=True,
        )


def upgrade_v6_to_v7(path: Path, backup_header: Path | None = None) -> None:
    """In-place upgrade of a CHQ4NVF4 v6 header to v7 (Region A/B untouched)."""
    p_sz = struct.calcsize(HEADER_PREFIX_FMT)
    l_sz = struct.calcsize(LAYER_OFFSETS_FMT)
    df_p_sz = struct.calcsize(DF2_PREFIX_FMT)
    df_l_sz = struct.calcsize(DF2_LAYER_FMT)
    loop6_sz = struct.calcsize(LOOP_V6_OFFSETS_FMT)

    with open(path, "r+b") as fp:
        raw_hdr = fp.read(HEADER_BYTES)
        if len(raw_hdr) != HEADER_BYTES:
            raise RuntimeError(f"{path} is smaller than {HEADER_BYTES} bytes")
        prefix = list(struct.unpack_from(HEADER_PREFIX_FMT, raw_hdr, 0))
        if prefix[0] != MAGIC:
            raise RuntimeError(f"bad magic {prefix[0]!r}")
        ver = prefix[1]
        if ver == VERSION:
            print(f"[upgrade] {path} is already CHQ4NVF4 v{VERSION}; no changes made.", flush=True)
            return
        if ver != 6:
            raise RuntimeError(f"expected CHQ4NVF4 v6, got v{ver}")

        if backup_header is not None:
            backup_header.parent.mkdir(parents=True, exist_ok=True)
            backup_header.write_bytes(raw_hdr[:16384])
            print(f"[upgrade] backed up v6 16 KiB header -> {backup_header}", flush=True)

        off = p_sz
        layers_blob = raw_hdr[off : off + MAX_LAYERS * l_sz]
        off += MAX_LAYERS * l_sz
        df_blob = raw_hdr[off : off + df_p_sz + DF2_NUM_LAYERS * df_l_sz]
        off += df_p_sz + DF2_NUM_LAYERS * df_l_sz
        v6_loop = struct.unpack_from(LOOP_V6_OFFSETS_FMT, raw_hdr, off)

        # Unpack v6 LoopOffsets: 6 u32 + 4 mixer_layers + 36 u64
        present, num_passes, core_start, core_end, rank, num_mixers = v6_loop[0:6]
        v6_mixers = list(v6_loop[6:10])
        u64s = v6_loop[10:]
        entry_a, entry_b, norm_a_1p, norm_s_1p = u64s[0:4]
        gs_tanh = list(u64s[4:6])
        gm_tanh = list(u64s[6:8])
        mix_a = list(u64s[8:12]) + [0] * (LOOP_NUM_MIXERS - LOOP_V6_NUM_MIXERS)
        mix_b = list(u64s[12:16]) + [0] * (LOOP_NUM_MIXERS - LOOP_V6_NUM_MIXERS)
        mix_norm = list(u64s[16:20]) + [0] * (LOOP_NUM_MIXERS - LOOP_V6_NUM_MIXERS)
        gamma_p0 = list(u64s[20:24]) + [0] * (LOOP_NUM_MIXERS - LOOP_V6_NUM_MIXERS)
        gamma_p1 = list(u64s[24:28]) + [0] * (LOOP_NUM_MIXERS - LOOP_V6_NUM_MIXERS)
        dk_p0 = list(u64s[28:32]) + [0] * (LOOP_NUM_MIXERS - LOOP_V6_NUM_MIXERS)
        dk_p1 = list(u64s[32:36]) + [0] * (LOOP_NUM_MIXERS - LOOP_V6_NUM_MIXERS)

        # v6 LoopOffsets was exclusively Open-Channel v4 (delta_rms_match=true, s_hat_mode=rms_match)
        flags = LOOP_FLAG_DELTA_RMS_MATCH if present != 0 else 0
        mixer_layers_padded = v6_mixers + [0] * (LOOP_NUM_MIXERS - LOOP_V6_NUM_MIXERS)
        loop_u32s = [present, num_passes, core_start, core_end, rank, num_mixers, 0, flags, *mixer_layers_padded]
        loop_u8s = [0xFF] * (2 * MAX_LAYERS)
        loop_u64s = [
            entry_a,
            entry_b,
            norm_a_1p,
            norm_s_1p,
            *gs_tanh,
            *gm_tanh,
            *mix_a,
            *mix_b,
            *mix_norm,
            *gamma_p0,
            *gamma_p1,
            *dk_p0,
            *dk_p1,
            *([0] * (LOOP_MAX_LORA_SLOTS * 2 * LOOP_LORA_PROJS)),
        ]
        new_loop_blob = struct.pack(LOOP_OFFSETS_FMT, *loop_u32s, *loop_u8s, *loop_u64s)

        prefix[1] = VERSION
        new_prefix = struct.pack(HEADER_PREFIX_FMT, *prefix)
        new_hdr = new_prefix + layers_blob + df_blob + new_loop_blob
        assert len(new_hdr) <= HEADER_BYTES, f"v7 header overflow: {len(new_hdr)}"
        padded = new_hdr + b"\x00" * (HEADER_BYTES - len(new_hdr))

        fp.seek(0)
        fp.write(padded)
        fp.flush()
        os.fsync(fp.fileno())
        print(
            f"[upgrade] upgraded {path} from CHQ4NVF4 v6 -> v7 "
            f"(hdr={len(new_hdr)}/{HEADER_BYTES} B, loop={bool(present)}, flags=0x{flags:x})",
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Qwen4 / Qwen3.8-Flash-Next NVFP4 checkpoint into CHQ4NVF4 v7")
    ap.add_argument("--src", type=Path, default=None, help="Source HuggingFace safetensors directory")
    ap.add_argument("--out", type=Path, default=None, help="Output .chaosbin path")
    ap.add_argument("--dflash2", type=Path, default=None, help="Optional DFlash2 drafter directory")
    ap.add_argument("--loop-adapter", type=Path, default=None, help="Optional Looped-Qwen4/3.8 MLX sidecar directory")
    ap.add_argument(
        "--lm-head-lora",
        type=Path,
        default=None,
        help="Optional PEFT lm_head-only LoRA directory (e.g. LPFchan Multilingual-Fix v3.1) folded in FP32 before INT8 quant",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all safetensors keys/shapes and print exact VRAM budgets without writing output",
    )
    ap.add_argument(
        "--upgrade-v6-to-v7",
        type=Path,
        default=None,
        help="Upgrade an existing CHQ4NVF4 v6 .chaosbin header in-place to v7",
    )
    ap.add_argument(
        "--backup-header",
        type=Path,
        default=None,
        help="Optional backup path for the original 16 KiB v6 header when using --upgrade-v6-to-v7",
    )
    args = ap.parse_args()
    if args.upgrade_v6_to_v7 is not None:
        upgrade_v6_to_v7(args.upgrade_v6_to_v7, args.backup_header)
        return 0
    if args.src is None:
        ap.error("--src is required (or use --upgrade-v6-to-v7)")
    if not args.dry_run and args.out is None:
        ap.error("--out is required unless --dry-run is set")
    pack_model(
        args.src,
        args.out,
        args.dflash2,
        args.loop_adapter,
        lm_head_lora_dir=args.lm_head_lora,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
