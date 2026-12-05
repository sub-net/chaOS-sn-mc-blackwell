#!/usr/bin/env python3
"""Pack a Qwen4-35B-A3B NVFP4 safetensors checkpoint (plus optional DFlash2 drafter
and Looped-Qwen4 Open-Channel v4 adapter) into a single 4 KiB-aligned chaOS
zero-copy binary image (`CHQ4NVF4` v5).

Layout:
  0x0000 .. 0x4000 : ModelHeader + LayerOffsets[40] + DFlash2Offsets + LoopOffsets (16 KiB)
  0x10000 ..       : Region A — GDDR7 backbone (~19.58 GiB, 256 B aligned tensors,
                     row-wise INT8 dense weights, pre-folded 1+w RMSNorm weights,
                     contiguous [256, ...] NVFP4 experts, DFlash2, Looped-Qwen4)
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
VERSION = 5
HEADER_BYTES = 16384
VRAM_REGION_OFFSET = 65536
TENSOR_ALIGN = 256
PAGE_ALIGN = 4096
NUM_LAYERS = 40
NUM_EXPERTS = 256
DF2_NUM_LAYERS = 5
LOOP_EXTRA_PASSES = 2
LOOP_NUM_MIXERS = 4

# LayerOffsets: 25 x u64 = 200 bytes (40 * 200 = 8000 bytes, fits inside 16 KiB header)
LAYER_OFFSETS_FMT = "<25Q"
# DFlash2LayerOffsets: 15 x u64 = 120 bytes; DFlash2Offsets prefix: 2 x u32 + 6 x u64 = 56 bytes
DF2_LAYER_FMT = "<15Q"
DF2_PREFIX_FMT = "<2I6Q"
# LoopOffsets: 10 x u32 + 36 x u64 = 328 bytes
LOOP_OFFSETS_FMT = "<10I36Q"
# Fixed header prefix before layers[40]:
# magic[8], version u32, num_layers u32, hidden_size u32, hc_count u32, hc_lowrank u32,
# vocab_size u32, num_experts u32, num_experts_per_tok u32, moe_inter u32, shared_inter u32,
# num_attn_heads u32, num_kv_heads u32, head_dim u32, rotary_dim u32,
# lin_k_heads u32, lin_v_heads u32, lin_head_dim u32, lin_conv_k u32,
# ple_layer_idx u32, ple_ngram_size u32, ple_heads_per_ngram u32, ple_conv_k u32,
# ple_eos_token_id u32, _pad0 u32,
# rms_norm_eps f32, rope_theta f32, ple_weight_scale f32, _pad1 u32,
# layer_is_full_attn u64,
# ple_multipliers[3] i64, ple_head_offsets[16] i64, ple_head_vocab_sizes[16] i64,
# vram_file_off u64, vram_total_bytes u64,
# final_hc_norm u64, final_hc_down u64, final_hc_up u64, lm_head u64,
# ple_key_proj u64, ple_value_proj u64, ple_norm_key u64, ple_norm_query u64,
# ple_norm_conv u64, ple_conv1d u64,
# embed_tokens_file_off u64, ple_table_file_off u64, ple_table_rows u64, _reserved u64
HEADER_PREFIX_FMT = "<8s24I3fIQ3q16q16q16Q"


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def bf16_bytes_add_one(raw: bytes) -> bytes:
    """Fold `1.0 + w` into BF16 weights (`Qwen4ExpTextRMSNorm`) in FP32 and round to BF16."""
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    out = bytearray(len(raw))
    for i, h in enumerate(u16s):
        f = struct.unpack("<f", struct.pack("<I", h << 16))[0] + 1.0
        bits = struct.unpack("<I", struct.pack("<f", f))[0]
        # round-to-nearest-even to BF16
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


def bf16_matrix_to_rowwise_i8(raw: bytes, shape: list[int]) -> bytes:
    """Quantize a 2D BF16 matrix [M, K] into row-wise INT8 (S8) + trailing FP32 scales.

    Layout (all from single base VA `W`):
      [0 .. M*K)                : int8[M, K] symmetric [-127, 127] (7-bit mantissa)
      [align_up(M*K, 64) .. +4M): float32[M] per-row dequant scale = max(amax, 1e-12) / 127.0
    """
    import torch

    assert len(shape) == 2, f"expected 2D matrix, got {shape}"
    m, k = int(shape[0]), int(shape[1])
    w = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(m, k).to(torch.float32)
    amax = w.abs().amax(dim=1).clamp(min=1e-12)
    scales = (amax / 127.0).to(torch.float32)
    w_q = torch.round(w / scales.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8)
    q_bytes = w_q.contiguous().numpy().tobytes()
    pad = align_up(len(q_bytes), 64) - len(q_bytes)
    s_bytes = scales.contiguous().numpy().tobytes()
    return q_bytes + (b"\x00" * pad) + s_bytes


class SafetensorsReader:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.headers: dict[str, tuple[int, dict]] = {}
        self.fds: dict[str, any] = {}
        for fn in sorted(set(self.weight_map.values())):
            fp = open(model_dir / fn, "rb")
            hlen = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hlen))
            self.headers[fn] = (8 + hlen, hdr)
            self.fds[fn] = fp

    def close(self) -> None:
        for fp in self.fds.values():
            fp.close()

    def meta(self, name: str) -> dict:
        fn = self.weight_map[name]
        return self.headers[fn][1][name]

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


def pack_model(
    model_dir: Path,
    out_path: Path,
    dflash2_dir: Path | None = None,
    loop_adapter_dir: Path | None = None,
) -> None:
    t0 = time.monotonic()
    cfg = json.loads((model_dir / "config.json").read_text())["text_config"]
    assert cfg["num_hidden_layers"] == NUM_LAYERS
    assert cfg["num_experts"] == NUM_EXPERTS

    reader = SafetensorsReader(model_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    layer_is_full_attn = 0
    for i, lt in enumerate(cfg["layer_types"]):
        if lt == "full_attention":
            layer_is_full_attn |= 1 << i

    ple_layer_idx = cfg["ple_layer_ids"][0] - 1  # 1-indexed -> 0-indexed (layer 1)
    ple_pref = f"model.language_model.layers.{ple_layer_idx}.ple."

    ple_mults = struct.unpack("<3q", reader.read_raw(ple_pref + "ple_embedding.layer_multipliers"))
    ple_offsets = struct.unpack("<16q", reader.read_raw(ple_pref + "ple_embedding.ngram_heads_offsets"))
    ple_vocabs = struct.unpack("<16q", reader.read_raw(ple_pref + "ple_embedding.ngram_heads_vocab_sizes"))
    ple_weight_scale = struct.unpack("<f", reader.read_raw(ple_pref + "ple_embedding.ngram_embedding.weight_scale"))[0]

    with open(out_path, "wb") as out:
        out.write(b"\x00" * VRAM_REGION_OFFSET)
        vram_cur = 0

        def write_vram_bytes(data: bytes) -> int:
            nonlocal vram_cur
            off = align_up(vram_cur, TENSOR_ALIGN)
            if off > vram_cur:
                out.write(b"\x00" * (off - vram_cur))
            out.write(data)
            vram_cur = off + len(data)
            return off

        def write_vram_tensor(name: str, transform=None) -> int:
            if transform is None:
                nonlocal vram_cur
                off = align_up(vram_cur, TENSOR_ALIGN)
                if off > vram_cur:
                    out.write(b"\x00" * (off - vram_cur))
                n = reader.copy_to(name, out)
                vram_cur = off + n
                return off
            return write_vram_bytes(transform(reader.read_raw(name)))

        def write_vram_expert_stack(layer_idx: int, proj: str, suffix: str) -> int:
            nonlocal vram_cur
            off = align_up(vram_cur, TENSOR_ALIGN)
            if off > vram_cur:
                out.write(b"\x00" * (off - vram_cur))
            total = 0
            for e in range(NUM_EXPERTS):
                k = f"model.language_model.layers.{layer_idx}.mlp.experts.{e}.{proj}.{suffix}"
                total += reader.copy_to(k, out)
            vram_cur = off + total
            return off

        def write_vram_i8(name: str) -> int:
            meta = reader.meta(name)
            return write_vram_bytes(bf16_matrix_to_rowwise_i8(reader.read_raw(name), meta["shape"]))

        # 1. Global final mixer + lm_head (row-wise INT8) + Layer 1 PLE (BF16)
        print("[pack] writing global & PLE projection tensors (row-wise INT8 dense) ...", flush=True)
        final_hc_norm = write_vram_tensor(
            "model.language_model.hyper_connection_mixer.hc_norm.weight", bf16_bytes_add_one
        )
        final_hc_down = write_vram_i8("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
        final_hc_up = write_vram_i8("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")
        lm_head = write_vram_i8("lm_head.weight")

        ple_key_proj = write_vram_tensor(ple_pref + "key_proj.weight")
        ple_value_proj = write_vram_tensor(ple_pref + "value_proj.weight")
        ple_norm_key = write_vram_tensor(ple_pref + "norm_key.weight", bf16_bytes_add_one)
        ple_norm_query = write_vram_tensor(ple_pref + "norm_query.weight", bf16_bytes_add_one)
        ple_norm_conv = write_vram_tensor(ple_pref + "norm_conv.weight", bf16_bytes_add_one)
        ple_conv1d = write_vram_tensor(ple_pref + "conv1d.weight")

        # 2. All 40 decoder layers
        layer_records: list[tuple[int, ...]] = []
        for li in range(NUM_LAYERS):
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
                # QSA full attention: slot a0..a8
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
                # GDN linear attention: qkv/z/out_proj INT8; tiny a/b decay gates stay BF16!
                a0 = write_vram_i8(lp + "linear_attn.in_proj_qkv.weight")
                a1 = write_vram_i8(lp + "linear_attn.in_proj_z.weight")
                a2 = write_vram_tensor(lp + "linear_attn.in_proj_a.weight")
                a3 = write_vram_tensor(lp + "linear_attn.in_proj_b.weight")
                a4 = write_vram_tensor(lp + "linear_attn.conv1d.weight")
                a5 = write_vram_tensor(lp + "linear_attn.A_log", bf16_bytes_to_f32)
                a6 = write_vram_tensor(lp + "linear_attn.dt_bias", bf16_bytes_to_f32)
                a7 = write_vram_tensor(lp + "linear_attn.norm.weight")  # already ~1.0, no +1!
                a8 = write_vram_i8(lp + "linear_attn.out_proj.weight")

            # Keep router & 1-row shared_expert_gate in BF16 for exact top-8 routing parity!
            router = write_vram_tensor(lp + "mlp.gate.weight")
            sh_gate = write_vram_i8(lp + "mlp.shared_expert.gate_proj.weight")
            sh_up = write_vram_i8(lp + "mlp.shared_expert.up_proj.weight")
            sh_down = write_vram_i8(lp + "mlp.shared_expert.down_proj.weight")
            sh_s_gate = write_vram_tensor(lp + "mlp.shared_expert_gate.weight")

            # Pack all 256 NVFP4 experts contiguously:
            # gate: [w, s, s2], up: [w, s, s2], down: [w, s, s2] -> pack w/s/s2 cleanly per proj
            # Store 3 base offsets (exp_gate_base, exp_up_base, exp_down_base) where each block is:
            #   [256 * w_bytes] + [256 * s_bytes] + [256 * 4 B s2] (all 256-aligned!)
            eg_w = write_vram_expert_stack(li, "gate_proj", "weight")
            eg_s = write_vram_expert_stack(li, "gate_proj", "weight_scale")
            eg_s2 = write_vram_expert_stack(li, "gate_proj", "weight_scale_2")
            assert eg_s - eg_w == NUM_EXPERTS * 512 * 1024
            assert eg_s2 - eg_s == NUM_EXPERTS * 512 * 128

            eu_w = write_vram_expert_stack(li, "up_proj", "weight")
            eu_s = write_vram_expert_stack(li, "up_proj", "weight_scale")
            eu_s2 = write_vram_expert_stack(li, "up_proj", "weight_scale_2")
            assert eu_s - eu_w == NUM_EXPERTS * 512 * 1024
            assert eu_s2 - eu_s == NUM_EXPERTS * 512 * 128

            ed_w = write_vram_expert_stack(li, "down_proj", "weight")
            ed_s = write_vram_expert_stack(li, "down_proj", "weight_scale")
            ed_s2 = write_vram_expert_stack(li, "down_proj", "weight_scale_2")
            assert ed_s - ed_w == NUM_EXPERTS * 2048 * 256
            assert ed_s2 - ed_s == NUM_EXPERTS * 2048 * 32

            layer_records.append((
                attn_hc_norm, attn_hc_down, attn_hc_up, attn_hc_inject,
                mlp_hc_norm, mlp_hc_down, mlp_hc_up, mlp_hc_inject,
                a0, a1, a2, a3, a4, a5, a6, a7, a8,
                router, sh_gate, sh_up, sh_down, sh_s_gate,
                eg_w, eu_w, ed_w,
            ))
            if (li + 1) % 8 == 0 or li == 0:
                print(
                    f"[pack] layer {li + 1:2d}/{NUM_LAYERS} done  vram={vram_cur / (1 << 30):.3f} GiB  "
                    f"({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

        # Optional embedded DFlash2 block speculative drafter (inside VRAM Region A)
        df2_present = 0
        df2_mask_id = 248077
        df2_top = (0, 0, 0, 0, 0, 0)
        df2_layers: list[tuple[int, ...]] = [(0,) * 15 for _ in range(DF2_NUM_LAYERS)]
        if dflash2_dir is not None:
            df_cfg = json.loads((dflash2_dir / "config.json").read_text())
            df_st_path = dflash2_dir / "model.safetensors"
            with df_st_path.open("rb") as df_f:
                hlen = struct.unpack("<Q", df_f.read(8))[0]
                df_hdr = json.loads(df_f.read(hlen))
                df_base = 8 + hlen

                def df_read_raw(name: str) -> tuple[bytes, list[int]]:
                    m = df_hdr[name]
                    lo, hi = m["data_offsets"]
                    df_f.seek(df_base + lo)
                    return df_f.read(hi - lo), m["shape"]

                def write_df_bf16(name: str) -> int:
                    raw, _ = df_read_raw(name)
                    return write_vram_bytes(raw)

                def write_df_i8(name: str) -> int:
                    raw, shape = df_read_raw(name)
                    return write_vram_bytes(bf16_matrix_to_rowwise_i8(raw, shape))

                print(f"[pack] packing DFlash2 drafter from {dflash2_dir} ...", flush=True)
                df2_present = 1
                df2_mask_id = int(df_cfg["dflash_config"]["mask_token_id"])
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
                    f"[pack] DFlash2 packed: total vram={vram_cur / (1 << 30):.3f} GiB ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

        # Optional embedded Looped-Qwen4 Open-Channel (v4) recurrence adapter (inside VRAM Region A)
        loop_fields = [0] * (10 + 36)
        if loop_adapter_dir is not None:
            meta_path = loop_adapter_dir / "loop_adapter_mlx.json"
            st_path = loop_adapter_dir / "loop_adapter_mlx.safetensors"
            lmeta = json.loads(meta_path.read_text())
            assert int(lmeta["num_passes"]) == 3, f"expected num_passes=3, got {lmeta['num_passes']}"
            assert lmeta["mixer_source"] == "core_exit", f"unsupported mixer_source={lmeta['mixer_source']}"
            assert lmeta["s_hat_mode"] == "rms_match", f"unsupported s_hat_mode={lmeta['s_hat_mode']}"
            assert bool(lmeta["delta_rms_match"]), "expected delta_rms_match=true"
            mixer_layers = [int(x) for x in lmeta["mixer_layers"]]
            assert len(mixer_layers) == LOOP_NUM_MIXERS, f"expected 4 mixers, got {mixer_layers}"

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
                    raw, shape, dtype = loop_read(name)
                    assert dtype == "BF16", f"{name} expected BF16, got {dtype}"
                    return write_vram_bytes(bf16_transpose_2d(raw, shape))

                def write_loop_f32(name: str, add_one: bool = False) -> int:
                    raw, _, dtype = loop_read(name)
                    assert dtype == "F32", f"{name} expected F32, got {dtype}"
                    return write_vram_bytes(f32_bytes_add_one(raw) if add_one else raw)

                print(f"[pack] packing Looped-Qwen4 adapter from {loop_adapter_dir} ...", flush=True)
                _, ea_shape, _ = loop_read("workspace_entry.entry_a_t")
                rank = int(ea_shape[1])
                entry_a = write_loop_bf16_t("workspace_entry.entry_a_t")
                entry_b = write_loop_bf16_t("workspace_entry.entry_b_t")
                norm_a_1p = write_loop_f32("workspace_entry.norm_a.weight", add_one=True)
                norm_s_1p = write_loop_f32("workspace_entry.norm_s.weight", add_one=True)
                gs_tanh = [
                    write_loop_f32(f"pass.{p}.workspace_entry.gs_tanh")
                    for p in range(1, 1 + LOOP_EXTRA_PASSES)
                ]
                gm_tanh = [
                    write_loop_f32(f"pass.{p}.workspace_entry.gm_tanh")
                    for p in range(1, 1 + LOOP_EXTRA_PASSES)
                ]
                mix_a = [write_loop_bf16_t(f"mixer.{lid}.mix_a_t") for lid in mixer_layers]
                mix_b = [write_loop_bf16_t(f"mixer.{lid}.mix_b_t") for lid in mixer_layers]
                mix_norm_1p = [write_loop_f32(f"mixer.{lid}.norm.weight", add_one=True) for lid in mixer_layers]
                gamma_tanh = [
                    write_loop_f32(f"pass.{p}.mixer.{lid}.gamma_tanh")
                    for p in range(1, 1 + LOOP_EXTRA_PASSES)
                    for lid in mixer_layers
                ]
                one_plus_dkappa_tanh = [
                    write_loop_f32(f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh")
                    for p in range(1, 1 + LOOP_EXTRA_PASSES)
                    for lid in mixer_layers
                ]
                loop_fields = [
                    1,
                    int(lmeta["num_passes"]),
                    int(lmeta["core_start"]),
                    int(lmeta["core_end"]),
                    rank,
                    LOOP_NUM_MIXERS,
                    *mixer_layers,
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
                ]
                print(
                    f"[pack] Looped-Qwen4 adapter packed (rank={rank}, mixers={mixer_layers}): "
                    f"total vram={vram_cur / (1 << 30):.3f} GiB ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

        # Pad Region A to 4 KiB boundary
        vram_total_bytes = align_up(vram_cur, PAGE_ALIGN)
        if vram_total_bytes > vram_cur:
            out.write(b"\x00" * (vram_total_bytes - vram_cur))
        file_pos = VRAM_REGION_OFFSET + vram_total_bytes

        # 3. Region B: host virtio-pmem resident tables (embed_tokens BF16 + PLE 128-shard F8_E4M3)
        embed_tokens_file_off = align_up(file_pos, PAGE_ALIGN)
        if embed_tokens_file_off > file_pos:
            out.write(b"\x00" * (embed_tokens_file_off - file_pos))
        print(f"[pack] writing embed_tokens @ file {embed_tokens_file_off / (1 << 30):.3f} GiB ...", flush=True)
        n_emb = reader.copy_to("model.language_model.embed_tokens.weight", out)
        file_pos = embed_tokens_file_off + n_emb

        ple_table_file_off = align_up(file_pos, PAGE_ALIGN)
        if ple_table_file_off > file_pos:
            out.write(b"\x00" * (ple_table_file_off - file_pos))
        print(f"[pack] writing 128-shard PLE F8_E4M3 table @ file {ple_table_file_off / (1 << 30):.3f} GiB ...", flush=True)
        ple_rows = 0
        for s in range(128):
            k = f"{ple_pref}ple_embedding.ngram_embedding.shard_{s}.weight"
            m = reader.meta(k)
            ple_rows += m["shape"][0]
            reader.copy_to(k, out)
            if (s + 1) % 32 == 0:
                print(f"[pack]   PLE shard {s + 1}/128 ({time.monotonic() - t0:.1f}s)", flush=True)

        # Align total file size to 2 MiB for QEMU virtio-pmem align=2M!
        end_pos = out.tell()
        aligned_end = align_up(end_pos, 2 * 1024 * 1024)
        if aligned_end > end_pos:
            out.write(b"\x00" * (aligned_end - end_pos))

        # 4. Write header at offset 0
        rotary_dim = int(cfg["head_dim"] * cfg["partial_rotary_factor"])
        prefix = struct.pack(
            HEADER_PREFIX_FMT,
            MAGIC,
            VERSION,
            NUM_LAYERS,
            cfg["hidden_size"],
            cfg["hc_count"],
            cfg["hc_lowrank"],
            cfg["vocab_size"],
            NUM_EXPERTS,
            cfg["num_experts_per_tok"],
            cfg["moe_intermediate_size"],
            cfg["shared_expert_intermediate_size"],
            cfg["num_attention_heads"],
            cfg["num_key_value_heads"],
            cfg["head_dim"],
            rotary_dim,
            cfg["linear_num_key_heads"],
            cfg["linear_num_value_heads"],
            cfg["linear_value_head_dim"],
            cfg["linear_conv_kernel_dim"],
            ple_layer_idx,
            cfg["ngram_size"],
            cfg["heads_per_ngram"],
            cfg["ple_conv_kernel_size"],
            cfg["eos_token_id"],
            0,  # _pad0
            float(cfg["rms_norm_eps"]),
            float(cfg["rope_parameters"]["rope_theta"]),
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
        df2_blob = struct.pack(DF2_PREFIX_FMT, df2_present, df2_mask_id, *df2_top) + b"".join(
            struct.pack(DF2_LAYER_FMT, *rec) for rec in df2_layers
        )
        loop_blob = struct.pack(LOOP_OFFSETS_FMT, *loop_fields)
        hdr_blob = prefix + layers_blob + df2_blob + loop_blob
        assert len(hdr_blob) <= HEADER_BYTES, f"header too big: {len(hdr_blob)}"
        out.seek(0)
        out.write(hdr_blob)
        out.flush()

    reader.close()
    dt = time.monotonic() - t0
    print(
        f"[pack] DONE: {out_path} ({aligned_end / (1 << 30):.3f} GiB total, "
        f"VRAM backbone={vram_total_bytes / (1 << 30):.3f} GiB, "
        f"PLE rows={ple_rows}, hdr={len(hdr_blob)} B) in {dt:.1f}s",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack Qwen4-35B-A3B NVFP4 checkpoint into chaOS binary image")
    ap.add_argument("--src", type=Path, required=True, help="Source HuggingFace safetensors directory")
    ap.add_argument("--out", type=Path, required=True, help="Output .chaosbin path")
    ap.add_argument("--dflash2", type=Path, default=None, help="Optional DFlash2 drafter directory")
    ap.add_argument("--loop-adapter", type=Path, default=None, help="Optional Looped-Qwen4 MLX sidecar directory")
    args = ap.parse_args()
    pack_model(args.src, args.out, args.dflash2, args.loop_adapter)
    return 0


if __name__ == "__main__":
    sys.exit(main())
