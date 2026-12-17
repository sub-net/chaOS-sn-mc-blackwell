#!/usr/bin/env python3
"""Pack mistralai/NemoChonk-Nano-95B-A7B-Preview into CHNC4MX4 v2 .chaosbin.

Layout (256-byte aligned throughout):
  [0 .. 16384]                 NemoChonkHeader (CHNC4MX4 v2: MTP + 40 blocks)
  [vram_file_off .. +vram_len] Region A (GDDR7 weights):
                               - Native MXFP4 routed experts (28 main + 1 MTP x 512)
                               - Native bit-exact MXFP8 (FP8 E4M3FN + UE8M0 block-32) for all
                                 112 qscale_weight matrices (dense FFN, shared experts, DSA, MTP)
                               - Fused BF16 projections (GDP qkvgbd, DSA idx_kw, MoE router+down)
                               - Per-row INT8 lm_head ([262144, 3072] i8 + [262144] f32 scales)
  [embed_file_off .. +emb_len] Region B (host-mmapped BF16 tok_embeddings.weight [262144, 3072])

Usage:
    python3 tools/pack_nemochonk_mxfp4.py \
        --src /srv/ai-models/mistral-nemochonk-nano-95b \
        --out /var/lib/chaos/models/nemochonk-nano-95b-mxfp4.chaosbin
"""

import argparse
import json
import os
import struct
import time
from pathlib import Path
import numpy as np

MODEL_MAGIC = b"CHNC4MX4"
MODEL_VERSION = 2
FLAG_HAS_MTP = 1 << 0
FLAG_I8_LM_HEAD = 1 << 1
FLAG_NATIVE_MXFP8 = 1 << 2

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
HIDDEN_SIZE = 3072
VOCAB_SIZE = 262_144
NUM_BLOCKS = 40
NUM_GDP = 32
NUM_DSA = 8
NUM_EXPERTS = 512
TOP_K = 10
EXPERT_LATENT = 768
EXPERT_INTER = 4096
DENSE_INTER = 12_288
DSA_TOPK = 2048
BOS_ID = 1
EOS_ID = 2
ROUTED_SCALE = 3.16

HEADER_PAD_SIZE = 16384
ALIGN = 256
EXPERT_STRIDE = 3_342_336

MIXER_GDP = 0
MIXER_DSA = 1
FFN_NONE = 0
FFN_DENSE = 1
FFN_MOE = 2


def align_up(v: int, a: int = ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def bf16_bytes_to_f32_arr(raw: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def bf16_bytes_to_f32_bytes(raw: bytes) -> bytes:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).tobytes()


# Precompute 256-entry E4M3FN -> float32 LUT for fast round-trip verification.
def _build_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 512.0)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


E4M3FN_LUT = _build_e4m3fn_lut()


def f32_to_e4m3fn(arr: np.ndarray) -> np.ndarray:
    """Vectorized IEEE FP8 E4M3FN encoding (RTNE, clamped to +-448.0)."""
    x = np.clip(arr.astype(np.float32, copy=False), -448.0, 448.0)
    bits = x.view(np.uint32)
    sign = ((bits >> 24) & 0x80).astype(np.uint8)
    abs_x = np.abs(x)
    abs_bits = bits & 0x7FFFFFFF

    out = np.zeros(x.shape, dtype=np.uint8)

    # Normal E4M3FN range: abs_x >= 2^-6 (0.015625)
    norm_mask = abs_x >= 0.015625
    if np.any(norm_mask):
        nb = abs_bits[norm_mask]
        # Round-to-nearest-even at bit 20 (mantissa has 3 bits in E4M3 vs 23 in F32)
        lsb = (nb >> 20) & 1
        rounded = nb + (0x7FFFF + lsb)
        e_f32 = ((rounded >> 23) & 0xFF).astype(np.int32)
        e4 = e_f32 - 120  # (e_f32 - 127) + 7
        m3 = ((rounded >> 20) & 0x07).astype(np.uint8)
        # Clamp overflow (e4 > 15 or (e4 == 15 and m3 == 7)) to 0x7E (448.0)
        ovf = (e4 > 15) | ((e4 == 15) & (m3 == 7))
        code = ((e4.astype(np.uint8) << 3) | m3)
        code = np.where(ovf, np.uint8(0x7E), code)
        out[norm_mask] = code

    # Subnormal range: 0 < abs_x < 2^-6 -> round(abs_x * 512) in 0..8 (8 promotes to 0x08)
    sub_mask = (~norm_mask) & (abs_x > 0.0)
    if np.any(sub_mask):
        sub_val = np.rint(abs_x[sub_mask] * 512.0).astype(np.uint8)
        out[sub_mask] = sub_val

    return out | sign


def pack_mxfp8(w_bf16_raw: bytes, qs_f32_raw: bytes, n_out: int, k_in: int, name: str) -> bytes:
    """Pack BF16 weight + exact power-of-2 qscale_weight into contiguous MXFP8 (E4M3FN + UE8M0)."""
    assert k_in % 32 == 0
    w = bf16_bytes_to_f32_arr(w_bf16_raw, [n_out, k_in])
    qs = np.frombuffer(qs_f32_raw, dtype=np.float32).reshape(n_out, k_in // 32)
    qs_bits = qs.view(np.uint32)
    # Verify exact power-of-2 (mantissa == 0) for every non-zero scale
    nonzero = qs_bits != 0
    if np.any((qs_bits[nonzero] & 0x007FFFFF) != 0):
        raise ValueError(f"{name}: qscale_weight is not exact power-of-2 UE8M0")
    ue8m0 = ((qs_bits >> 23) & 0xFF).astype(np.uint8)
    # Zero scale -> 0xFF (zero sentinel in nc_ue8m0_f32) or 0x00? Wait: PTX ue8m0 treats 0x00 as 2^-127
    # and 0xFF as NaN! For zero weight blocks, w == 0 so any non-NaN scale (e.g. 0x7F = 1.0) gives exact 0!
    ue8m0 = np.where(nonzero, ue8m0, np.uint8(0x7F))

    w_blk = w.reshape(n_out, k_in // 32, 32)
    safe_qs = np.where(nonzero, qs, np.float32(1.0))[:, :, None]
    scaled = w_blk / safe_qs
    q_u8 = f32_to_e4m3fn(scaled)

    # Sanity-check FP8 E4M3FN QAT quantization bounds (expected mean rel err ~2.2-2.6%)
    rec = E4M3FN_LUT[q_u8] * np.where(nonzero, qs, np.float32(0.0))[:, :, None]
    denom = float(np.mean(np.abs(w_blk)))
    rel_err = float(np.mean(np.abs(w_blk - rec))) / max(denom, 1e-12)
    if rel_err > 0.045:
        raise ValueError(f"{name}: MXFP8 mean rel error {rel_err:.4f} > 0.045!")

    return q_u8.tobytes() + ue8m0.tobytes()


def pack_mxfp8_fused(items: list[tuple[bytes, bytes, int, str]], k_in: int) -> bytes:
    """Concatenate multiple MXFP8 matrices vertically: [all E4M3FN data] + [all UE8M0 scales]."""
    data_chunks = []
    scale_chunks = []
    for w_raw, qs_raw, n_rows, name in items:
        packed = pack_mxfp8(w_raw, qs_raw, n_rows, k_in, name)
        d_len = n_rows * k_in
        data_chunks.append(packed[:d_len])
        scale_chunks.append(packed[d_len:])
    return b"".join(data_chunks) + b"".join(scale_chunks)


def pack_i8_rowwise(w_bf16_raw: bytes, n_out: int, k_in: int) -> bytes:
    """Pack BF16 [N, K] into per-row INT8 [N, K] + f32[N] row scales (chunked for low RAM)."""
    u16 = np.frombuffer(w_bf16_raw, dtype=np.uint16).reshape(n_out, k_in)
    i8_chunks = []
    sc_chunks = []
    step = 8192
    for r0 in range(0, n_out, step):
        r1 = min(r0 + step, n_out)
        wf = (u16[r0:r1].astype(np.uint32) << 16).view(np.float32)
        amax = np.max(np.abs(wf), axis=1)
        sc = np.where(amax > 0.0, amax / 127.0, np.float32(1.0)).astype(np.float32)
        q = np.clip(np.rint(wf / sc[:, None]), -127.0, 127.0).astype(np.int8)
        i8_chunks.append(q.tobytes())
        sc_chunks.append(sc.tobytes())
    return b"".join(i8_chunks) + b"".join(sc_chunks)


class SafetensorsIndex:
    def __init__(self, src_dir: Path):
        self.src_dir = src_dir
        self.entries: dict[str, tuple[Path, int, int, str, list[int]]] = {}
        self.fds: dict[Path, object] = {}
        shards = sorted(src_dir.glob("consolidated*.safetensors"))
        if not shards:
            raise RuntimeError(f"No consolidated*.safetensors found in {src_dir}")
        for p in shards:
            f = p.open("rb")
            self.fds[p] = f
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            data_base = 8 + hlen
            for name, spec in hdr.items():
                if name == "__metadata__":
                    continue
                b, e = spec["data_offsets"]
                self.entries[name] = (p, data_base + b, e - b, spec["dtype"], spec["shape"])

    def close(self) -> None:
        for f in self.fds.values():
            f.close()

    def read_raw(self, name: str, expected_dtype: str, expected_shape: list[int]) -> bytes:
        if name not in self.entries:
            raise KeyError(f"Missing tensor {name}")
        path, off, sz, dt, shape = self.entries[name]
        if dt != expected_dtype or shape != expected_shape:
            raise ValueError(
                f"Tensor {name} mismatch: got ({dt}, {shape}), expected ({expected_dtype}, {expected_shape})"
            )
        f = self.fds[path]
        f.seek(off)
        buf = f.read(sz)
        if len(buf) != sz:
            raise IOError(f"Short read for {name}: {len(buf)} != {sz}")
        return buf

    def read_mxfp8(self, prefix: str, n_out: int, k_in: int) -> bytes:
        w = self.read_raw(prefix + ".weight", "BF16", [n_out, k_in])
        qs = self.read_raw(prefix + ".qscale_weight", "F32", [n_out, k_in // 32])
        return pack_mxfp8(w, qs, n_out, k_in, prefix)

    def read_f32_vec(self, name: str, expected_shape: list[int]) -> bytes:
        if name not in self.entries:
            raise KeyError(f"Missing tensor {name}")
        path, off, sz, dt, shape = self.entries[name]
        if shape != expected_shape:
            raise ValueError(f"Vector {name} shape mismatch: got {shape}, expected {expected_shape}")
        f = self.fds[path]
        f.seek(off)
        raw = f.read(sz)
        if dt == "F32":
            return raw
        if dt == "BF16":
            return bf16_bytes_to_f32_bytes(raw)
        raise ValueError(f"Unsupported vector dtype {dt} for {name}")


class RegionWriter:
    def __init__(self, out_f, base_file_off: int):
        self.out_f = out_f
        self.base_file_off = base_file_off
        self.cursor = 0
        self.out_f.seek(base_file_off)

    def _pad(self) -> None:
        target = align_up(self.cursor)
        if target > self.cursor:
            self.out_f.write(b"\x00" * (target - self.cursor))
            self.cursor = target

    def append(self, data: bytes) -> int:
        self._pad()
        off = self.cursor
        self.out_f.write(data)
        self.cursor += len(data)
        return off

    def begin_aligned(self) -> int:
        self._pad()
        return self.cursor

    def write_raw_unpadded(self, data: bytes) -> None:
        self.out_f.write(data)
        self.cursor += len(data)

    def finish_aligned(self) -> int:
        self._pad()
        return self.cursor


def pack_experts(idx: SafetensorsIndex, reg_a: RegionWriter, prefix: str) -> int:
    exp_base = reg_a.begin_aligned()
    for e in range(NUM_EXPERTS):
        ep = f"{prefix}experts.{e}."
        w1_d = idx.read_raw(ep + "w1.weight", "U8", [EXPERT_INTER, EXPERT_LATENT // 2])
        w1_s = idx.read_raw(ep + "w1.weight_scale", "U8", [EXPERT_INTER, EXPERT_LATENT // 32])
        w2_d = idx.read_raw(ep + "w2.weight", "U8", [EXPERT_LATENT, EXPERT_INTER // 2])
        w2_s = idx.read_raw(ep + "w2.weight_scale", "U8", [EXPERT_LATENT, EXPERT_INTER // 32])
        chunk = w1_d + w1_s + w2_d + w2_s
        assert len(chunk) == EXPERT_STRIDE
        reg_a.write_raw_unpadded(chunk)
    return exp_base


def pack_block_struct(b: dict) -> bytes:
    return struct.pack(
        "<4I38Q",
        b["mixer_kind"],
        b["ffn_kind"],
        b["mixer_idx"],
        0,
        b["mixer_read_logit"],
        b["mixer_norm"],
        b["mixer_write_logit"],
        b["mixer_retention_logit"],
        b["wq"],
        b["wk"],
        b["wv"],
        b["wo"],
        b["wo_gate"],
        b["w_beta"],
        b["w_decay"],
        b["q_conv1d"],
        b["k_conv1d"],
        b["v_conv1d"],
        b["a_log"],
        b["dt_bias"],
        b["o_norm"],
        b["idx_wq_b"],
        b["idx_wk"],
        b["idx_weights_proj"],
        b["idx_q_norm_w"],
        b["idx_q_norm_b"],
        b["idx_k_norm_w"],
        b["idx_k_norm_b"],
        b["ffn_read_logit"],
        b["ffn_norm"],
        b["ffn_write_logit"],
        b["ffn_retention_logit"],
        b["ffn_w1"],
        b["ffn_w2"],
        b["sc_read_logit"],
        b["sc_norm"],
        b["router_w"],
        b["router_bias"],
        b["down_proj"],
        b["up_proj"],
        b["latent_norm"],
        b["experts_off"],
    )


def pack_mtp_struct(m: dict) -> bytes:
    return struct.pack(
        "<24Q",
        m["mtp_norm_e"],
        m["mtp_norm_h"],
        m["mtp_linear"],
        m["mtp_norm"],
        m["attn_norm"],
        m["w_qkv"],
        m["wo"],
        m["idx_wq_b"],
        m["w_idx_kw"],
        m["idx_q_norm_w"],
        m["idx_q_norm_b"],
        m["idx_k_norm_w"],
        m["idx_k_norm_b"],
        m["ffn_norm"],
        m["shared_w1"],
        m["shared_w2"],
        m["sc_norm"],
        m["w_router_down"],
        m["router_bias"],
        m["up_proj"],
        m["latent_norm"],
        m["experts_off"],
        0,
        0,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Directory with NemoChonk-Nano-95B safetensors + params.json")
    ap.add_argument("--out", required=True, help="Output .chaosbin path")
    args = ap.parse_args()

    src_dir = Path(args.src)
    out_path = Path(args.out)
    params = json.loads((src_dir / "params.json").read_text())
    if params.get("hybrid_layer_pattern") != PATTERN:
        raise RuntimeError(f"Unexpected hybrid_layer_pattern: {params.get('hybrid_layer_pattern')}")
    if params.get("dim") != HIDDEN_SIZE or params.get("vocab_size") != VOCAB_SIZE:
        raise RuntimeError("Unexpected dim/vocab_size in params.json")

    t0 = time.monotonic()
    idx = SafetensorsIndex(src_dir)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with tmp_path.open("wb") as out_f:
            out_f.write(b"\x00" * HEADER_PAD_SIZE)
            reg_a = RegionWriter(out_f, HEADER_PAD_SIZE)

            blocks: list[dict] = []
            gdp_i = 0
            dsa_i = 0

            for sub_i, ch in enumerate(PATTERN):
                if ch not in ("M", "*"):
                    continue
                is_gdp = ch == "M"
                nxt = PATTERN[sub_i + 1] if sub_i + 1 < len(PATTERN) else ""
                ffn_kind = FFN_MOE if nxt == "E" else (FFN_DENSE if nxt == "-" else FFN_NONE)

                b = {k: 0 for k in (
                    "mixer_kind", "ffn_kind", "mixer_idx",
                    "mixer_read_logit", "mixer_norm", "mixer_write_logit", "mixer_retention_logit",
                    "wq", "wk", "wv", "wo",
                    "wo_gate", "w_beta", "w_decay",
                    "q_conv1d", "k_conv1d", "v_conv1d", "a_log", "dt_bias", "o_norm",
                    "idx_wq_b", "idx_wk", "idx_weights_proj",
                    "idx_q_norm_w", "idx_q_norm_b", "idx_k_norm_w", "idx_k_norm_b",
                    "ffn_read_logit", "ffn_norm", "ffn_write_logit", "ffn_retention_logit",
                    "ffn_w1", "ffn_w2",
                    "sc_read_logit", "sc_norm", "router_w", "router_bias",
                    "down_proj", "up_proj", "latent_norm", "experts_off",
                )}
                b["mixer_kind"] = MIXER_GDP if is_gdp else MIXER_DSA
                b["ffn_kind"] = ffn_kind
                if is_gdp:
                    b["mixer_idx"] = gdp_i
                    gdp_i += 1
                else:
                    b["mixer_idx"] = dsa_i
                    dsa_i += 1

                p = f"layers.{sub_i}."
                a = p + "attention."
                b["mixer_read_logit"] = reg_a.append(idx.read_f32_vec(p + "attention_connection.reader.read_logit", [3]))
                b["mixer_norm"] = reg_a.append(idx.read_f32_vec(p + "attention_norm.weight", [HIDDEN_SIZE]))
                b["mixer_write_logit"] = reg_a.append(idx.read_f32_vec(p + "attention_connection.writer.write_logit", [3]))
                b["mixer_retention_logit"] = reg_a.append(idx.read_f32_vec(p + "attention_connection.writer.discount.retention_logit", [3]))

                if is_gdp:
                    # Fused BF16 w_qkvgbd [18528, 3072]
                    w_qkvgbd = (
                        idx.read_raw(a + "wq.weight", "BF16", [3072, HIDDEN_SIZE])
                        + idx.read_raw(a + "wk.weight", "BF16", [9216, HIDDEN_SIZE])
                        + idx.read_raw(a + "wv.weight", "BF16", [4608, HIDDEN_SIZE])
                        + idx.read_raw(a + "wo_gate.weight", "BF16", [1536, HIDDEN_SIZE])
                        + idx.read_raw(a + "w_beta.weight", "BF16", [72, HIDDEN_SIZE])
                        + idx.read_raw(a + "w_decay.weight", "BF16", [24, HIDDEN_SIZE])
                    )
                    b["wq"] = reg_a.append(w_qkvgbd)
                    b["wo"] = reg_a.append(idx.read_raw(a + "wo.weight", "BF16", [HIDDEN_SIZE, 1536]))
                    b["q_conv1d"] = reg_a.append(idx.read_f32_vec(a + "q_conv1d.weight", [3072, 4]))
                    b["k_conv1d"] = reg_a.append(idx.read_f32_vec(a + "k_conv1d.weight", [9216, 4]))
                    b["v_conv1d"] = reg_a.append(idx.read_f32_vec(a + "v_conv1d.weight", [4608, 4]))
                    b["a_log"] = reg_a.append(idx.read_f32_vec(a + "decay.A_log", [24]))
                    b["dt_bias"] = reg_a.append(idx.read_f32_vec(a + "decay.dt_bias", [24]))
                    b["o_norm"] = reg_a.append(idx.read_f32_vec(a + "o_norm.weight", [1536]))
                else:
                    # Fused MXFP8 w_qkv [4608, 3072]
                    w_qkv = pack_mxfp8_fused(
                        [
                            (idx.read_raw(a + "wq.weight", "BF16", [4096, HIDDEN_SIZE]),
                             idx.read_raw(a + "wq.qscale_weight", "F32", [4096, HIDDEN_SIZE // 32]), 4096, a + "wq"),
                            (idx.read_raw(a + "wk.weight", "BF16", [256, HIDDEN_SIZE]),
                             idx.read_raw(a + "wk.qscale_weight", "F32", [256, HIDDEN_SIZE // 32]), 256, a + "wk"),
                            (idx.read_raw(a + "wv.weight", "BF16", [256, HIDDEN_SIZE]),
                             idx.read_raw(a + "wv.qscale_weight", "F32", [256, HIDDEN_SIZE // 32]), 256, a + "wv"),
                        ],
                        HIDDEN_SIZE,
                    )
                    b["wq"] = reg_a.append(w_qkv)
                    b["wo"] = reg_a.append(idx.read_mxfp8(a + "wo", HIDDEN_SIZE, 4096))
                    j = a + "indexer."
                    b["idx_wq_b"] = reg_a.append(idx.read_mxfp8(j + "wq_b", 512, HIDDEN_SIZE))
                    # Fused BF16 w_idx_kw [132, 3072]
                    w_idx_kw = (
                        idx.read_raw(j + "wk.weight", "BF16", [128, HIDDEN_SIZE])
                        + idx.read_raw(j + "weights_proj.weight", "BF16", [4, HIDDEN_SIZE])
                    )
                    b["idx_wk"] = reg_a.append(w_idx_kw)
                    b["idx_q_norm_w"] = reg_a.append(idx.read_f32_vec(j + "q_input_norm.weight", [HIDDEN_SIZE]))
                    b["idx_q_norm_b"] = reg_a.append(idx.read_f32_vec(j + "q_input_norm.bias", [HIDDEN_SIZE]))
                    b["idx_k_norm_w"] = reg_a.append(idx.read_f32_vec(j + "k_norm.weight", [128]))
                    b["idx_k_norm_b"] = reg_a.append(idx.read_f32_vec(j + "k_norm.bias", [128]))

                if ffn_kind != FFN_NONE:
                    fp = p if ffn_kind == FFN_MOE else f"layers.{sub_i + 1}."
                    b["ffn_read_logit"] = reg_a.append(idx.read_f32_vec(fp + "ffn_connection.reader.read_logit", [3]))
                    b["ffn_norm"] = reg_a.append(idx.read_f32_vec(fp + "ffn_norm.weight", [HIDDEN_SIZE]))
                    b["ffn_write_logit"] = reg_a.append(idx.read_f32_vec(fp + "ffn_connection.writer.write_logit", [3]))
                    b["ffn_retention_logit"] = reg_a.append(idx.read_f32_vec(fp + "ffn_connection.writer.discount.retention_logit", [3]))
                    if ffn_kind == FFN_DENSE:
                        b["ffn_w1"] = reg_a.append(idx.read_mxfp8(fp + "ffn.ffn.w1", DENSE_INTER, HIDDEN_SIZE))
                        b["ffn_w2"] = reg_a.append(idx.read_mxfp8(fp + "ffn.ffn.w2", HIDDEN_SIZE, DENSE_INTER))
                    else:
                        b["ffn_w1"] = reg_a.append(idx.read_mxfp8(fp + "shared_experts.w1", EXPERT_INTER, HIDDEN_SIZE))
                        b["ffn_w2"] = reg_a.append(idx.read_mxfp8(fp + "shared_experts.w2", HIDDEN_SIZE, EXPERT_INTER))
                        b["sc_read_logit"] = reg_a.append(idx.read_f32_vec(p + "shortcut_moe_reader.read_logit", [3]))
                        b["sc_norm"] = reg_a.append(idx.read_f32_vec(p + "shortcut_moe_pre_norm.weight", [HIDDEN_SIZE]))
                        # Fused BF16 w_router_down [1280, 3072]
                        w_rd = (
                            idx.read_raw(p + "gate.weight", "BF16", [NUM_EXPERTS, HIDDEN_SIZE])
                            + idx.read_raw(p + "routed_expert_down_proj.weight", "BF16", [EXPERT_LATENT, HIDDEN_SIZE])
                        )
                        b["router_w"] = reg_a.append(w_rd)
                        b["router_bias"] = reg_a.append(idx.read_f32_vec(p + "router_biases", [NUM_EXPERTS]))
                        b["up_proj"] = reg_a.append(idx.read_raw(p + "routed_expert_up_proj.weight", "BF16", [HIDDEN_SIZE, EXPERT_LATENT]))
                        b["latent_norm"] = reg_a.append(idx.read_f32_vec(p + "routed_expert_norm.weight", [EXPERT_LATENT]))
                        b["experts_off"] = pack_experts(idx, reg_a, p)

                blocks.append(b)
                print(
                    f"[pack] block {len(blocks):2d}/{NUM_BLOCKS} (sublayer {sub_i:2d}, "
                    f"{'GDP' if is_gdp else 'DSA'}, ffn={ffn_kind})  "
                    f"RegionA={reg_a.cursor / (1024**3):.2f} GiB",
                    flush=True,
                )

            assert len(blocks) == NUM_BLOCKS and gdp_i == NUM_GDP and dsa_i == NUM_DSA

            # Native 1-layer MoE MTP
            mp = "mtp_layers.0."
            ma = mp + "attention."
            mj = ma + "indexer."
            mtp = {
                "mtp_norm_e": reg_a.append(idx.read_f32_vec("mtp_norm_e.weight", [HIDDEN_SIZE])),
                "mtp_norm_h": reg_a.append(idx.read_f32_vec("mtp_norm_h.weight", [HIDDEN_SIZE])),
                "mtp_linear": reg_a.append(idx.read_mxfp8("mtp_linear", HIDDEN_SIZE, HIDDEN_SIZE * 2)),
                "mtp_norm": reg_a.append(idx.read_f32_vec("mtp_norm.weight", [HIDDEN_SIZE])),
                "attn_norm": reg_a.append(idx.read_f32_vec(mp + "attention_norm.weight", [HIDDEN_SIZE])),
                "w_qkv": reg_a.append(
                    pack_mxfp8_fused(
                        [
                            (idx.read_raw(ma + "wq.weight", "BF16", [4096, HIDDEN_SIZE]),
                             idx.read_raw(ma + "wq.qscale_weight", "F32", [4096, HIDDEN_SIZE // 32]), 4096, ma + "wq"),
                            (idx.read_raw(ma + "wk.weight", "BF16", [256, HIDDEN_SIZE]),
                             idx.read_raw(ma + "wk.qscale_weight", "F32", [256, HIDDEN_SIZE // 32]), 256, ma + "wk"),
                            (idx.read_raw(ma + "wv.weight", "BF16", [256, HIDDEN_SIZE]),
                             idx.read_raw(ma + "wv.qscale_weight", "F32", [256, HIDDEN_SIZE // 32]), 256, ma + "wv"),
                        ],
                        HIDDEN_SIZE,
                    )
                ),
                "wo": reg_a.append(idx.read_mxfp8(ma + "wo", HIDDEN_SIZE, 4096)),
                "idx_wq_b": reg_a.append(idx.read_mxfp8(mj + "wq_b", 512, HIDDEN_SIZE)),
                "w_idx_kw": reg_a.append(
                    idx.read_raw(mj + "wk.weight", "BF16", [128, HIDDEN_SIZE])
                    + idx.read_raw(mj + "weights_proj.weight", "BF16", [4, HIDDEN_SIZE])
                ),
                "idx_q_norm_w": reg_a.append(idx.read_f32_vec(mj + "q_input_norm.weight", [HIDDEN_SIZE])),
                "idx_q_norm_b": reg_a.append(idx.read_f32_vec(mj + "q_input_norm.bias", [HIDDEN_SIZE])),
                "idx_k_norm_w": reg_a.append(idx.read_f32_vec(mj + "k_norm.weight", [128])),
                "idx_k_norm_b": reg_a.append(idx.read_f32_vec(mj + "k_norm.bias", [128])),
                "ffn_norm": reg_a.append(idx.read_f32_vec(mp + "ffn_norm.weight", [HIDDEN_SIZE])),
                "shared_w1": reg_a.append(idx.read_mxfp8(mp + "shared_experts.w1", EXPERT_INTER, HIDDEN_SIZE)),
                "shared_w2": reg_a.append(idx.read_mxfp8(mp + "shared_experts.w2", HIDDEN_SIZE, EXPERT_INTER)),
                "sc_norm": reg_a.append(idx.read_f32_vec(mp + "shortcut_moe_pre_norm.weight", [HIDDEN_SIZE])),
                "w_router_down": reg_a.append(
                    idx.read_raw(mp + "gate.weight", "BF16", [NUM_EXPERTS, HIDDEN_SIZE])
                    + idx.read_raw(mp + "routed_expert_down_proj.weight", "BF16", [EXPERT_LATENT, HIDDEN_SIZE])
                ),
                "router_bias": reg_a.append(idx.read_f32_vec(mp + "router_biases", [NUM_EXPERTS])),
                "up_proj": reg_a.append(idx.read_raw(mp + "routed_expert_up_proj.weight", "BF16", [HIDDEN_SIZE, EXPERT_LATENT])),
                "latent_norm": reg_a.append(idx.read_f32_vec(mp + "routed_expert_norm.weight", [EXPERT_LATENT])),
                "experts_off": pack_experts(idx, reg_a, mp),
            }
            print(f"[pack] MTP layer 0 packed  RegionA={reg_a.cursor / (1024**3):.2f} GiB", flush=True)

            readout_logit_off = reg_a.append(idx.read_f32_vec("wide_residual_readout.read_logit", [3]))
            final_norm_off = reg_a.append(idx.read_f32_vec("norm.weight", [HIDDEN_SIZE]))
            print("[pack] Quantizing lm_head [262144, 3072] to per-row INT8...", flush=True)
            lm_head_off = reg_a.append(
                pack_i8_rowwise(idx.read_raw("output.weight", "BF16", [VOCAB_SIZE, HIDDEN_SIZE]), VOCAB_SIZE, HIDDEN_SIZE)
            )
            vram_total_bytes = reg_a.finish_aligned()

            # Region B: host-mmapped tok_embeddings.weight (BF16 [262144, 3072])
            embed_file_off = HEADER_PAD_SIZE + vram_total_bytes
            out_f.seek(embed_file_off)
            emb_raw = idx.read_raw("tok_embeddings.weight", "BF16", [VOCAB_SIZE, HIDDEN_SIZE])
            out_f.write(emb_raw)
            embed_total_bytes = len(emb_raw)

            flags = FLAG_HAS_MTP | FLAG_I8_LM_HEAD | FLAG_NATIVE_MXFP8
            hdr_fixed = struct.pack(
                "<8s15If12Q",
                MODEL_MAGIC,
                MODEL_VERSION,
                flags,
                HIDDEN_SIZE,
                VOCAB_SIZE,
                NUM_BLOCKS,
                NUM_GDP,
                NUM_DSA,
                NUM_EXPERTS,
                TOP_K,
                EXPERT_LATENT,
                EXPERT_INTER,
                DENSE_INTER,
                DSA_TOPK,
                BOS_ID,
                EOS_ID,
                ROUTED_SCALE,
                HEADER_PAD_SIZE,
                vram_total_bytes,
                embed_file_off,
                embed_total_bytes,
                readout_logit_off,
                final_norm_off,
                lm_head_off,
                0, 0, 0, 0, 0,
            )
            hdr_mtp = pack_mtp_struct(mtp)
            hdr_blocks = b"".join(pack_block_struct(b) for b in blocks)
            hdr_bytes = hdr_fixed + hdr_mtp + hdr_blocks
            assert len(hdr_bytes) <= HEADER_PAD_SIZE, f"Header overflow: {len(hdr_bytes)}"
            out_f.seek(0)
            out_f.write(hdr_bytes)

        os.replace(tmp_path, out_path)
        dt = time.monotonic() - t0
        total_gib = out_path.stat().st_size / (1024**3)
        print(
            f"[pack] DONE {out_path} ({total_gib:.3f} GiB total, RegionA={vram_total_bytes/(1024**3):.3f} GiB, "
            f"RegionB={embed_total_bytes/(1024**3):.3f} GiB, hdr={len(hdr_bytes)} B) in {dt:.1f}s",
            flush=True,
        )
    finally:
        idx.close()


if __name__ == "__main__":
    main()
