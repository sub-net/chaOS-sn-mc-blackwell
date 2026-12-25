#!/usr/bin/env python3
"""Pack GSQ-RCO NemoChonk-Nano-95B-A7B GGUF (+ MTP MXFP4 GGUF) into CHNC4MX4 v3 (FLAG_RCO_EXPERTS) .chaosbin.

Layout (256-byte aligned throughout, ZERO NemoChonkHeader size change):
  - `hdr.flags |= FLAG_RCO_EXPERTS (1 << 4)`
  - `hdr._reserved[0]` = byte offset in Region A of pre-expanded 34,816 B FP16 RCO LUTs
  - `hdr.blocks[bi]._pad` = `(w1_rco_qt as u32) | ((w2_rco_qt as u32) << 8)`
    where `rco_qt` is: 1=IQ3_XXS, 2=IQ3_S, 3=IQ2_S, 4=IQ2_XS, 5=IQ2_XXS
  - All 56 routed MoE expert tensors (28 layers x 512 experts) are repacked 100% bit-exact into
    Blackwell warp-coalesced `Tile32x256` SOA layout (32 contiguous rows per 128B stripe + 64B d16).
  - All dense/mixer/shared/abliterated writers are dequantized offline from GGUF into exact CHNC4MX4
    BF16 / MXFP8 / per-row INT8 lm_head so boot NVFP4 + Basalt Q2 + FR-Spec work unchanged.
  - MTP layer (blk.40) is packed from `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` into native
    OCP MXFP4 experts + MXFP8/BF16 linears (zero MTP kernel changes).

Usage:
    python3 tools/pack_nemochonk_rco.py \
        --gguf /var/lib/chaos/models/nemochonk-uncensored-gsq-rco/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ3_XXS.gguf \
        --mtp-gguf /var/lib/chaos/models/nemochonk-uncensored-gsq-rco/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
        --out /var/lib/chaos/models/nemochonk-nano-95b-uncensored-gsq-rco-iq3xxs.chaosbin
"""

import argparse
import os
import struct
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggml_tables import build_rco_fp16_tables_blob, get_iq_grids_f32
from pack_nemochonk_mxfp4 import (
    MODEL_MAGIC,
    MODEL_VERSION,
    FLAG_HAS_MTP,
    FLAG_I8_LM_HEAD,
    FLAG_NATIVE_MXFP8,
    DF_HEADER_BYTES,
    PATTERN,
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
    EXPERT_STRIDE,
    MIXER_GDP,
    MIXER_DSA,
    FFN_NONE,
    FFN_DENSE,
    FFN_MOE,
    E4M3FN_LUT,
    f32_to_e4m3fn,
    RegionWriter,
    pack_mtp_struct,
)

FLAG_RCO_EXPERTS = 1 << 4

# CHNC3RCO MoE expert qtype codes stored in `NemoChonkBlockOffsets._pad`
# (0 = legacy MXFP4, 1..5 = Tile32x256 SOA GGML IQ formats)
GGML_TO_RCO_MOE = {
    18: (1, "IQ3_XXS",  98),
    21: (2, "IQ3_S",   110),
    22: (3, "IQ2_S",    82),
    17: (4, "IQ2_XS",   74),
    16: (5, "IQ2_XXS",  66),
}

# Bytes per block & block elements for all GGML types used in NemoChonk GSQ-RCO + MTP GGUFs
GGML_TYPE_INFO = {
    0:  ("F32",     1,   4),
    8:  ("Q8_0",   32,  34),
    12: ("Q4_K",  256, 144),
    16: ("IQ2_XXS", 256,  66),
    17: ("IQ2_XS",  256,  74),
    18: ("IQ3_XXS", 256,  98),
    21: ("IQ3_S",   256, 110),
    22: ("IQ2_S",   256,  82),
    23: ("IQ4_XS",  256, 136),
    30: ("BF16",    1,   2),
    39: ("MXFP4",  32,  17),
}

IQ_GRIDS = get_iq_grids_f32()
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
# Precompute 128-entry ksigns table -> (128, 8) float32 of +1.0 / -1.0
_KSIGNS = np.ones((128, 8), dtype=np.float32)
for _s7 in range(128):
    _s8 = _s7 | ((bin(_s7).count("1") & 1) << 7)
    for _b in range(8):
        if (_s8 >> _b) & 1:
            _KSIGNS[_s7, _b] = -1.0

# Precompute 256-entry sign byte table -> (256, 8) float32 of +1.0 / -1.0
_SIGNS256 = np.ones((256, 8), dtype=np.float32)
for _s8 in range(256):
    for _b in range(8):
        if (_s8 >> _b) & 1:
            _SIGNS256[_s8, _b] = -1.0


def read_gguf_index(path: Path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF", f"Not a GGUF file: {path}"
    _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

    def rstr():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    def rval(t):
        if t == 0: return struct.unpack("<B", f.read(1))[0]
        if t == 1: return struct.unpack("<b", f.read(1))[0]
        if t == 2: return struct.unpack("<H", f.read(2))[0]
        if t == 3: return struct.unpack("<h", f.read(2))[0]
        if t == 4: return struct.unpack("<I", f.read(4))[0]
        if t == 5: return struct.unpack("<i", f.read(4))[0]
        if t == 6: return struct.unpack("<f", f.read(4))[0]
        if t == 7: return struct.unpack("<?", f.read(1))[0]
        if t == 8: return rstr()
        if t == 9:
            et, ln = struct.unpack("<IQ", f.read(12))
            if et in (0, 1, 7):
                return f.read(ln)
            if et in (4, 5, 6):
                return f.read(ln * 4)
            return [rval(et) for _ in range(ln)]
        if t == 10: return struct.unpack("<Q", f.read(8))[0]
        if t == 11: return struct.unpack("<q", f.read(8))[0]
        if t == 12: return struct.unpack("<d", f.read(8))[0]
        raise ValueError(f"Unknown GGUF kv type {t}")

    meta = {}
    for _ in range(n_kv):
        k = rstr()
        vt = struct.unpack("<I", f.read(4))[0]
        v = rval(vt)
        if not k.startswith("tokenizer."):
            meta[k] = v

    tensors = {}
    for _ in range(n_tensors):
        name = rstr()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
        qt, off = struct.unpack("<IQ", f.read(12))
        tensors[name] = (dims, qt, off)

    align = int(meta.get("general.alignment", 32))
    data_off = ((f.tell() + align - 1) // align) * align
    return f, meta, tensors, data_off


def dequant_ggml_blocks(raw: bytes, qt: int, n_elems: int) -> np.ndarray:
    """Vectorized exact GGML dequantization -> 1D float32 array of length n_elems."""
    if qt == 0:  # F32
        return np.frombuffer(raw, dtype=np.float32).copy()
    if qt == 30:  # BF16
        u16 = np.frombuffer(raw, dtype=np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32)

    if qt == 8:  # Q8_0 (34 B / 32)
        nb = n_elems // 32
        b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        q = b[:, 2:].view(np.int8).astype(np.float32)
        return (d * q).reshape(n_elems)

    if qt == 12:  # Q4_K (144 B / 256)
        nb = n_elems // 256
        b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
        dm = b[:, :4].copy().view(np.float16).astype(np.float32)
        d = dm[:, 0:1]
        dmin = dm[:, 1:2]
        sc_raw = b[:, 4:16]  # (nb, 12)
        qs = b[:, 16:144].reshape(nb, 4, 32)
        sc = np.empty((nb, 8), dtype=np.float32)
        mn = np.empty((nb, 8), dtype=np.float32)
        for j in range(4):
            sc[:, j] = sc_raw[:, j] & 63
            mn[:, j] = sc_raw[:, j + 4] & 63
        for j in range(4, 8):
            sc[:, j] = (sc_raw[:, j + 4] & 0xF) | ((sc_raw[:, j - 4] >> 6) << 4)
            mn[:, j] = (sc_raw[:, j + 4] >> 4) | ((sc_raw[:, j] >> 6) << 4)
        out = np.empty((nb, 4, 2, 32), dtype=np.float32)
        for g in range(4):
            qlo = (qs[:, g, :] & 0x0F).astype(np.float32)
            qhi = (qs[:, g, :] >> 4).astype(np.float32)
            out[:, g, 0, :] = (d * sc[:, 2 * g : 2 * g + 1]) * qlo - (dmin * mn[:, 2 * g : 2 * g + 1])
            out[:, g, 1, :] = (d * sc[:, 2 * g + 1 : 2 * g + 2]) * qhi - (dmin * mn[:, 2 * g + 1 : 2 * g + 2])
        return out.reshape(n_elems)

    if qt == 23:  # IQ4_XS (136 B / 256)
        nb = n_elems // 256
        b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 136)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)  # (nb, 1)
        sh = b[:, 2:4].copy().view(np.uint16)[:, 0]              # (nb,)
        sl = b[:, 4:8]                                           # (nb, 4)
        qs = b[:, 8:136].reshape(nb, 8, 16)
        out = np.empty((nb, 8, 32), dtype=np.float32)
        for ib in range(8):
            lo4 = (sl[:, ib >> 1] >> (4 * (ib & 1))) & 0xF
            hi2 = (sh >> (2 * ib)) & 3
            ls = (lo4.astype(np.int32) | (hi2.astype(np.int32) << 4)) - 32
            dl = d[:, 0] * ls.astype(np.float32)
            q = qs[:, ib, :]
            out[:, ib, 0:16] = dl[:, None] * KVALUES_IQ4NL[q & 0xF]
            out[:, ib, 16:32] = dl[:, None] * KVALUES_IQ4NL[q >> 4]
        return out.reshape(n_elems)

    if qt == 21:  # IQ3_S (110 B / 256)
        nb = n_elems // 256
        b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 110)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]  # (nb,)
        qs = b[:, 2:66].reshape(nb, 8, 8)
        qh = b[:, 66:74]   # (nb, 8)
        sg = b[:, 74:106].reshape(nb, 8, 4)
        sc = b[:, 106:110] # (nb, 4)
        grid = IQ_GRIDS["iq3s"]  # (512, 4)
        out = np.empty((nb, 8, 4, 8), dtype=np.float32)
        for ib in range(8):
            sc_val = (sc[:, ib >> 1] >> (4 * (ib & 1))) & 0xF
            db = d * (1.0 + 2.0 * sc_val.astype(np.float32))
            qhb = qh[:, ib].astype(np.uint16)
            for l in range(4):
                i0 = qs[:, ib, 2 * l].astype(np.uint16) | (((qhb >> (2 * l)) & 1) << 8)
                i1 = qs[:, ib, 2 * l + 1].astype(np.uint16) | (((qhb >> (2 * l + 1)) & 1) << 8)
                mags = np.concatenate([grid[i0], grid[i1]], axis=1)  # (nb, 8)
                signs = _SIGNS256[sg[:, ib, l]]
                out[:, ib, l, :] = db[:, None] * mags * signs
        return out.reshape(n_elems)

    if qt == 18:  # IQ3_XXS (98 B / 256)
        nb = n_elems // 256
        b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 98)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
        qs = b[:, 2:66].reshape(nb, 8, 8)
        ss = b[:, 66:98].copy().view(np.uint32).reshape(nb, 8)
        grid = IQ_GRIDS["iq3xxs"]  # (256, 4)
        out = np.empty((nb, 8, 4, 8), dtype=np.float32)
        for ib in range(8):
            aux = ss[:, ib]
            db = d * (0.5 + (aux >> 28).astype(np.float32)) * 0.5
            for l in range(4):
                i0 = qs[:, ib, 2 * l]
                i1 = qs[:, ib, 2 * l + 1]
                mags = np.concatenate([grid[i0], grid[i1]], axis=1)
                s7 = (aux >> (7 * l)) & 127
                out[:, ib, l, :] = db[:, None] * mags * _KSIGNS[s7]
        return out.reshape(n_elems)

    if qt == 22:  # IQ2_S (82 B / 256)
        nb = n_elems // 256
        b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 82)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
        qs = b[:, 2:34].reshape(nb, 8, 4)
        sg = b[:, 34:66].reshape(nb, 8, 4)
        qh = b[:, 66:74]  # (nb, 8)
        sc = b[:, 74:82]  # (nb, 8)
        grid = IQ_GRIDS["iq2s"]  # (1024, 8)
        out = np.empty((nb, 8, 4, 8), dtype=np.float32)
        for ib in range(8):
            scb = sc[:, ib]
            db0 = d * (0.5 + (scb & 0xF).astype(np.float32)) * 0.25
            db1 = d * (0.5 + (scb >> 4).astype(np.float32)) * 0.25
            qhb = qh[:, ib].astype(np.uint16)
            for l in range(4):
                idx = qs[:, ib, l].astype(np.uint16) | (((qhb >> (2 * l)) & 3) << 8)
                db = db0 if l < 2 else db1
                out[:, ib, l, :] = db[:, None] * grid[idx] * _SIGNS256[sg[:, ib, l]]
        return out.reshape(n_elems)

    if qt == 17:  # IQ2_XS (74 B / 256)
        nb = n_elems // 256
        b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 74)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
        qs = b[:, 2:66].copy().view(np.uint16).reshape(nb, 8, 4)
        sc = b[:, 66:74]  # (nb, 8)
        grid = IQ_GRIDS["iq2xs"]  # (512, 8)
        out = np.empty((nb, 8, 4, 8), dtype=np.float32)
        for ib in range(8):
            scb = sc[:, ib]
            db0 = d * (0.5 + (scb & 0xF).astype(np.float32)) * 0.25
            db1 = d * (0.5 + (scb >> 4).astype(np.float32)) * 0.25
            for l in range(4):
                e = qs[:, ib, l]
                db = db0 if l < 2 else db1
                out[:, ib, l, :] = db[:, None] * grid[e & 511] * _KSIGNS[e >> 9]
        return out.reshape(n_elems)

    if qt == 16:  # IQ2_XXS (66 B / 256)
        nb = n_elems // 256
        b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 66)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
        q32 = b[:, 2:66].copy().view(np.uint32).reshape(nb, 8, 2)
        grid = IQ_GRIDS["iq2xxs"]  # (256, 8)
        out = np.empty((nb, 8, 4, 8), dtype=np.float32)
        for ib in range(8):
            a0 = q32[:, ib, 0]
            a1 = q32[:, ib, 1]
            db = d * (0.5 + (a1 >> 28).astype(np.float32)) * 0.25
            for l in range(4):
                idx = (a0 >> (8 * l)) & 0xFF
                s7 = (a1 >> (7 * l)) & 127
                out[:, ib, l, :] = db[:, None] * grid[idx] * _KSIGNS[s7]
        return out.reshape(n_elems)

    raise ValueError(f"Unsupported GGML qtype {qt}")


def repack_tile32x256_soa_batch(raw: bytes, n_exp: int, n_rows: int, k_cols: int, bsize: int) -> np.ndarray:
    """Repack `n_exp` row-major leading-d QK_K=256 GGML matrices `[n_exp, N, K]` into Blackwell `Tile32x256` SOA.

    Each `(nt, kb)` tile covers 32 output rows x 256 K-elements:
      - `W32 = (bsize - 2) // 4` stripes of `32 x uint32` (`W32 * 128 B`, coalesced warp reads)
      - Trailing `32 x uint16` (`64 B`) for the FP16 super-block scale `d`.
    Returns uint8 array of shape `(n_exp, (n_rows//32)*(k_cols//256)*32*bsize)`.
    """
    assert n_rows % 32 == 0 and k_cols % 256 == 0
    nt = n_rows // 32
    nb = k_cols // 256
    w32 = (bsize - 2) // 4
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_exp, nt, 32, nb, bsize)
    body = np.ascontiguousarray(arr[..., 2:]).view(np.uint32).transpose(0, 1, 3, 4, 2)  # (E, nt, nb, w32, 32)
    d16  = np.ascontiguousarray(arr[..., :2]).view(np.uint16).transpose(0, 1, 3, 4, 2)  # (E, nt, nb, 1, 32)
    body_b = np.ascontiguousarray(body).view(np.uint8).reshape(n_exp, nt, nb, w32 * 128)
    d16_b  = np.ascontiguousarray(d16).view(np.uint8).reshape(n_exp, nt, nb, 64)
    out = np.ascontiguousarray(np.concatenate([body_b, d16_b], axis=-1))
    return out.reshape(n_exp, nt * nb * 32 * bsize)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even FP32 -> BF16 bytes."""
    bits = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (bits >> 16) & 1
    rounded = bits + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16).tobytes()


def pack_f32_to_mxfp8(w: np.ndarray, name: str) -> bytes:
    """Quantize FP32 [N, K] into native MXFP8 (E4M3FN data + block-32 UE8M0 scales)."""
    n_out, k_in = w.shape
    assert k_in % 32 == 0
    w_blk = w.astype(np.float32, copy=False).reshape(n_out, k_in // 32, 32)
    amax = np.max(np.abs(w_blk), axis=2)
    nonzero = amax > 0.0
    raw_sc = np.where(nonzero, amax / np.float32(448.0), np.float32(1.0)).astype(np.float32)
    rbits = raw_sc.view(np.uint32)
    exp = ((rbits >> 23) & 0xFF).astype(np.int32) + ((rbits & 0x007FFFFF) != 0).astype(np.int32)
    exp = np.clip(exp, 0, 254).astype(np.uint8)
    ue8m0 = np.where(nonzero, exp, np.uint8(0x7F))
    qs = (ue8m0.astype(np.uint32) << 23).view(np.float32)

    safe_qs = np.where(nonzero, qs, np.float32(1.0))[:, :, None]
    q_u8 = f32_to_e4m3fn(w_blk / safe_qs)
    q_u8 = np.where(nonzero[:, :, None], q_u8, np.uint8(0))

    rec = E4M3FN_LUT[q_u8] * np.where(nonzero, qs, np.float32(0.0))[:, :, None]
    denom = float(np.mean(np.abs(w_blk)))
    rel_err = float(np.mean(np.abs(w_blk - rec))) / max(denom, 1e-12)
    if rel_err > 0.045:
        raise ValueError(f"{name}: F32->MXFP8 mean rel error {rel_err:.4f} > 0.045!")
    return q_u8.tobytes() + ue8m0.tobytes()


def pack_f32_to_mxfp8_fused(items: list[tuple[np.ndarray, str]], k_in: int) -> bytes:
    data_chunks = []
    scale_chunks = []
    for w, name in items:
        assert w.shape[1] == k_in
        n_rows = w.shape[0]
        packed = pack_f32_to_mxfp8(w, name)
        d_len = n_rows * k_in
        data_chunks.append(packed[:d_len])
        scale_chunks.append(packed[d_len:])
    return b"".join(data_chunks) + b"".join(scale_chunks)


def logit_f32(p: np.ndarray) -> bytes:
    u = np.clip(p.astype(np.float64), 1e-12, 1.0 - 1e-12)
    return np.log(u / (1.0 - u)).astype(np.float32).tobytes()


class GgufReader:
    def __init__(self, path: Path):
        self.path = path
        self.f, self.meta, self.tensors, self.data_off = read_gguf_index(path)

    def close(self):
        self.f.close()

    def info(self, name: str):
        return self.tensors[name]

    def read_raw(self, name: str) -> tuple[tuple[int, ...], int, bytes]:
        dims, qt, off = self.tensors[name]
        _, blk_el, blk_b = GGML_TYPE_INFO[qt]
        n = 1
        for d in dims:
            n *= d
        assert n % blk_el == 0
        nbytes = (n // blk_el) * blk_b
        self.f.seek(self.data_off + off)
        raw = self.f.read(nbytes)
        if len(raw) != nbytes:
            raise IOError(f"Short read {name}: {len(raw)} != {nbytes}")
        return dims, qt, raw

    def read_f32(self, name: str, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
        dims, qt, raw = self.read_raw(name)
        shape = dims[::-1]
        if expected_shape is not None and shape != expected_shape:
            raise ValueError(f"{name}: shape {shape} != expected {expected_shape}")
        n = 1
        for d in dims:
            n *= d
        return dequant_ggml_blocks(raw, qt, n).reshape(shape)


def pack_block_struct_rco(b: dict) -> bytes:
    pad_qtypes = (int(b["w1_qt"]) & 0xFF) | ((int(b["w2_qt"]) & 0xFF) << 8)
    return struct.pack(
        "<4I38Q",
        b["mixer_kind"],
        b["ffn_kind"],
        b["mixer_idx"],
        pad_qtypes,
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


def pack_rco_experts(gg: GgufReader, reg_a: RegionWriter, blk_i: int) -> tuple[int, int, int]:
    """Pack 512 routed experts of blk.{blk_i} in bit-exact Tile32x256 SOA layout."""
    up_name = f"blk.{blk_i}.ffn_up_exps.weight"
    dn_name = f"blk.{blk_i}.ffn_down_exps.weight"
    up_dims, up_qt_ggml, up_off = gg.info(up_name)
    dn_dims, dn_qt_ggml, dn_off = gg.info(dn_name)
    assert up_dims == (EXPERT_LATENT, EXPERT_INTER, NUM_EXPERTS), f"{up_name}: {up_dims}"
    assert dn_dims == (EXPERT_INTER, EXPERT_LATENT, NUM_EXPERTS), f"{dn_name}: {dn_dims}"
    w1_qt, w1_name, w1_b256 = GGML_TO_RCO_MOE[up_qt_ggml]
    w2_qt, w2_name, w2_b256 = GGML_TO_RCO_MOE[dn_qt_ggml]

    up_exp_raw_bytes = EXPERT_INTER * (EXPERT_LATENT // 256) * w1_b256
    dn_exp_raw_bytes = EXPERT_LATENT * (EXPERT_INTER // 256) * w2_b256
    exp_base = reg_a.begin_aligned()

    # Process in 64-expert chunks to bound RAM (< 200 MB) while staying 100% vectorized
    chunk = 64
    for e0 in range(0, NUM_EXPERTS, chunk):
        cnt = min(chunk, NUM_EXPERTS - e0)
        gg.f.seek(gg.data_off + up_off + e0 * up_exp_raw_bytes)
        up_raw = gg.f.read(cnt * up_exp_raw_bytes)
        gg.f.seek(gg.data_off + dn_off + e0 * dn_exp_raw_bytes)
        dn_raw = gg.f.read(cnt * dn_exp_raw_bytes)

        up_soa = repack_tile32x256_soa_batch(up_raw, cnt, EXPERT_INTER, EXPERT_LATENT, w1_b256)
        dn_soa = repack_tile32x256_soa_batch(dn_raw, cnt, EXPERT_LATENT, EXPERT_INTER, w2_b256)
        merged = np.ascontiguousarray(np.concatenate([up_soa, dn_soa], axis=1))
        reg_a.write_raw_unpadded(merged.tobytes())

    return exp_base, w1_qt, w2_qt


def pack_mtp_mxfp4_experts(gg: GgufReader, reg_a: RegionWriter) -> int:
    """Convert blk.40 GGML_TYPE_MXFP4 (type 39, split-half nibbles) -> native OCP MXFP4 CHNC4MX4 layout."""
    up_dims, up_qt, up_off = gg.info("blk.40.ffn_up_exps.weight")
    dn_dims, dn_qt, dn_off = gg.info("blk.40.ffn_down_exps.weight")
    assert up_qt == 39 and dn_qt == 39
    assert up_dims == (EXPERT_LATENT, EXPERT_INTER, NUM_EXPERTS)
    assert dn_dims == (EXPERT_INTER, EXPERT_LATENT, NUM_EXPERTS)

    up_exp_raw = EXPERT_INTER * (EXPERT_LATENT // 32) * 17
    dn_exp_raw = EXPERT_LATENT * (EXPERT_INTER // 32) * 17
    exp_base = reg_a.begin_aligned()

    def conv_mxfp4_chunk(raw: bytes, cnt: int, n_rows: int, k_cols: int):
        b = np.frombuffer(raw, dtype=np.uint8).reshape(cnt, n_rows, k_cols // 32, 17)
        scales = np.ascontiguousarray(b[..., 0])  # (cnt, n_rows, k_cols//32)
        q = b[..., 1:]                            # (cnt, n_rows, k_cols//32, 16)
        # GGML MXFP4 stores low nibbles = elem 0..15, high nibbles = elem 16..31.
        # Convert to OCP/Blackwell adjacent nibble pairs: byte[i] = elem[2i] | (elem[2i+1] << 4).
        nibs = np.concatenate([q & 0x0F, q >> 4], axis=-1)  # (cnt, n_rows, k_cols//32, 32)
        data = np.ascontiguousarray(nibs[..., 0::2] | (nibs[..., 1::2] << 4))
        return data.reshape(cnt, n_rows * (k_cols // 2)), scales.reshape(cnt, n_rows * (k_cols // 32))

    chunk = 64
    for e0 in range(0, NUM_EXPERTS, chunk):
        cnt = min(chunk, NUM_EXPERTS - e0)
        gg.f.seek(gg.data_off + up_off + e0 * up_exp_raw)
        up_d, up_s = conv_mxfp4_chunk(gg.f.read(cnt * up_exp_raw), cnt, EXPERT_INTER, EXPERT_LATENT)
        gg.f.seek(gg.data_off + dn_off + e0 * dn_exp_raw)
        dn_d, dn_s = conv_mxfp4_chunk(gg.f.read(cnt * dn_exp_raw), cnt, EXPERT_LATENT, EXPERT_INTER)
        merged = np.ascontiguousarray(np.concatenate([up_d, up_s, dn_d, dn_s], axis=1))
        assert merged.shape == (cnt, EXPERT_STRIDE)
        reg_a.write_raw_unpadded(merged.tobytes())

    return exp_base


def pack_lm_head_i8_from_gguf(gg: GgufReader) -> bytes:
    """Dequant output.weight [262144, 3072] from GGUF in 8192-row chunks -> per-row INT8 + f32 scales."""
    dims, qt, off = gg.info("output.weight")
    assert dims == (HIDDEN_SIZE, VOCAB_SIZE), f"output.weight dims={dims}"
    _, blk_el, blk_b = GGML_TYPE_INFO[qt]
    row_bytes = (HIDDEN_SIZE // blk_el) * blk_b
    i8_chunks = []
    sc_chunks = []
    step = 8192
    for r0 in range(0, VOCAB_SIZE, step):
        cnt = min(step, VOCAB_SIZE - r0)
        gg.f.seek(gg.data_off + off + r0 * row_bytes)
        raw = gg.f.read(cnt * row_bytes)
        wf = dequant_ggml_blocks(raw, qt, cnt * HIDDEN_SIZE).reshape(cnt, HIDDEN_SIZE)
        amax = np.max(np.abs(wf), axis=1)
        sc = np.where(amax > 0.0, amax / 127.0, np.float32(1.0)).astype(np.float32)
        q = np.clip(np.rint(wf / sc[:, None]), -127.0, 127.0).astype(np.int8)
        i8_chunks.append(q.tobytes())
        sc_chunks.append(sc.tobytes())
    return b"".join(i8_chunks) + b"".join(sc_chunks)


def run_self_test(gg_path: Path, ref_st_dir: Path | None) -> None:
    """Verify GGML dequantizers, Tile32x256 SOA round-trip, and GDP Householder orientation."""
    gg = GgufReader(gg_path)
    # 1. Verify Tile32x256 SOA round-trip reconstructs exact raw GGML blocks for all 5 MoE IQ formats
    seen = set()
    for bi in range(NUM_BLOCKS):
        for suffix, nr, kc in (("ffn_up_exps.weight", EXPERT_INTER, EXPERT_LATENT),
                               ("ffn_down_exps.weight", EXPERT_LATENT, EXPERT_INTER)):
            name = f"blk.{bi}.{suffix}"
            if name not in gg.tensors:
                continue
            dims, qt, off = gg.info(name)
            if qt in seen:
                continue
            rco_qt, qname, b256 = GGML_TO_RCO_MOE[qt]
            exp_bytes = nr * (kc // 256) * b256
            gg.f.seek(gg.data_off + off)
            raw0 = gg.f.read(exp_bytes)
            if len(raw0) < exp_bytes:
                continue
            soa = repack_tile32x256_soa_batch(raw0, 1, nr, kc, b256)[0]
            # Unpack SOA back to raw GGML blocks and check 100% byte equality!
            nt, nb, w32 = nr // 32, kc // 256, (b256 - 2) // 4
            tiles = soa.reshape(nt, nb, 32 * b256)
            body = tiles[..., : w32 * 128].copy().view(np.uint32).reshape(nt, nb, w32, 32).transpose(0, 3, 1, 2)
            d16 = tiles[..., w32 * 128 :].copy().view(np.uint16).reshape(nt, nb, 1, 32).transpose(0, 3, 1, 2)
            rec = np.concatenate(
                [np.ascontiguousarray(d16).view(np.uint8), np.ascontiguousarray(body).view(np.uint8)],
                axis=-1,
            ).reshape(-1)
            assert np.array_equal(rec, np.frombuffer(raw0, dtype=np.uint8)), f"SOA round-trip failed for {qname}"
            # Also dequant check (no NaNs/Infs, reasonable std)
            vals = dequant_ggml_blocks(raw0, qt, nr * kc)
            assert np.all(np.isfinite(vals)) and float(np.std(vals)) > 1e-4
            seen.add(qt)
            print(f"[self-test] {qname:8s} ({name}): Tile32x256 SOA 100% bit-exact, dequant std={np.std(vals):.5f}")

    # 2. Optional comparison of blk.0 GDP wk/wv/wq/wo/wgate against safetensors
    if ref_st_dir is not None and ref_st_dir.exists():
        from pack_nemochonk_mxfp4 import SafetensorsIndex, bf16_bytes_to_f32_arr
        sidx = SafetensorsIndex(ref_st_dir)
        try:
            wk_gg = gg.read_f32("blk.0.attn_k.weight", (9216, 3072))
            wk_st = bf16_bytes_to_f32_arr(sidx.read_raw("layers.0.attention.wk.weight", "BF16", [9216, 3072]), [9216, 3072])
            wk_tr = wk_gg.reshape(3, 24, 128, 3072).transpose(1, 0, 2, 3).reshape(9216, 3072)
            print(f"[self-test] blk.0 wk direct={np.mean(np.abs(wk_gg - wk_st)):.5f}  T(3,24->24,3)={np.mean(np.abs(wk_tr - wk_st)):.5f}")
            assert np.mean(np.abs(wk_tr - wk_st)) < 0.01

            wv_gg = gg.read_f32("blk.0.attn_v.weight", (4608, 3072))
            wv_st = bf16_bytes_to_f32_arr(sidx.read_raw("layers.0.attention.wv.weight", "BF16", [4608, 3072]), [4608, 3072])
            wv_tr = wv_gg.reshape(3, 24, 64, 3072).transpose(1, 0, 2, 3).reshape(4608, 3072)
            print(f"[self-test] blk.0 wv direct={np.mean(np.abs(wv_gg - wv_st)):.5f}  T(3,24->24,3)={np.mean(np.abs(wv_tr - wv_st)):.5f}")
            assert np.mean(np.abs(wv_tr - wv_st)) < 0.01

            wq_gg = gg.read_f32("blk.0.attn_q.weight", (3072, 3072))
            wq_st = bf16_bytes_to_f32_arr(sidx.read_raw("layers.0.attention.wq.weight", "BF16", [3072, 3072]), [3072, 3072])
            print(f"[self-test] blk.0 wq direct={np.mean(np.abs(wq_gg - wq_st)):.5f}")
            assert np.mean(np.abs(wq_gg - wq_st)) < 0.01

            wg_gg = gg.read_f32("blk.0.attn_gate.weight", (1536, 3072))
            wg_st = bf16_bytes_to_f32_arr(sidx.read_raw("layers.0.attention.wo_gate.weight", "BF16", [1536, 3072]), [1536, 3072])
            print(f"[self-test] blk.0 wo_gate direct={np.mean(np.abs(wg_gg - wg_st)):.5f}")
            assert np.mean(np.abs(wg_gg - wg_st)) < 0.01

            wo_gg = gg.read_f32("blk.0.attn_output.weight", (3072, 1536))
            wo_st = bf16_bytes_to_f32_arr(sidx.read_raw("layers.0.attention.wo.weight", "BF16", [3072, 1536]), [3072, 1536])
            print(f"[self-test] blk.0 wo direct={np.mean(np.abs(wo_gg - wo_st)):.5f}")
            assert np.mean(np.abs(wo_gg - wo_st)) < 0.01
        finally:
            sidx.close()
    gg.close()
    print("[self-test] ALL CHECKS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Main NemoChonk GSQ-RCO GGUF")
    ap.add_argument("--mtp-gguf", help="MTP MXFP4 GGUF (mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf)")
    ap.add_argument("--out", help="Output .chaosbin path")
    ap.add_argument("--self-test", action="store_true", help="Run dequant & SOA self-test only")
    ap.add_argument("--ref-st", help="Optional safetensors dir for self-test cross-check")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(Path(args.gguf), Path(args.ref_st) if args.ref_st else None)
        return
    if not args.mtp_gguf or not args.out:
        raise SystemExit("--mtp-gguf and --out are required unless --self-test is set")

    t0 = time.monotonic()
    gg = GgufReader(Path(args.gguf))
    gg_mtp = GgufReader(Path(args.mtp_gguf))
    out_path = Path(args.out)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Derive the 40-block (mixer_kind, ffn_kind) schedule from canonical PATTERN
    block_sched = []
    for sub_i, ch in enumerate(PATTERN):
        if ch not in ("M", "*"):
            continue
        is_gdp = ch == "M"
        nxt = PATTERN[sub_i + 1] if sub_i + 1 < len(PATTERN) else ""
        ffn_kind = FFN_MOE if nxt == "E" else (FFN_DENSE if nxt == "-" else FFN_NONE)
        block_sched.append((is_gdp, ffn_kind))
    assert len(block_sched) == NUM_BLOCKS

    try:
        with tmp_path.open("wb") as out_f:
            out_f.write(b"\x00" * HEADER_PAD_SIZE)
            reg_a = RegionWriter(out_f, HEADER_PAD_SIZE)

            # 0. Pre-expanded 34,816 B FP16 RCO LUT blob (stored at hdr._reserved[0])
            rco_tables_off = reg_a.append(build_rco_fp16_tables_blob())
            print(f"[pack-rco] FP16 RCO LUTs (34,816 B) @ 0x{rco_tables_off:x}", flush=True)

            blocks: list[dict] = []
            gdp_i = 0
            dsa_i = 0

            for bi, (is_gdp, ffn_kind) in enumerate(block_sched):
                p = f"blk.{bi}."
                b = {k: 0 for k in (
                    "mixer_kind", "ffn_kind", "mixer_idx", "w1_qt", "w2_qt",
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

                # Wide-residual mixer reader / writer / diagonal mix -> exact CHNC4MX4 logits
                b["mixer_read_logit"] = reg_a.append(logit_f32(gg.read_f32(p + "hc_attn_read.weight", (3,))))
                b["mixer_norm"] = reg_a.append(gg.read_f32(p + "attn_norm.weight", (HIDDEN_SIZE,)).tobytes())
                b["mixer_write_logit"] = reg_a.append(logit_f32(gg.read_f32(p + "hc_attn_write.weight", (3,)) * 0.5))
                mix_diag = np.diag(gg.read_f32(p + "hc_attn_mix.weight", (3, 3)))
                b["mixer_retention_logit"] = reg_a.append(logit_f32((mix_diag - 0.9) * 10.0))

                if is_gdp:
                    # Fused BF16 w_qkvgbd [18528, 3072] — un-transpose Householder [3, 24, ...] -> [24, 3, ...] on K, V, beta!
                    wq = gg.read_f32(p + "attn_q.weight", (3072, HIDDEN_SIZE))
                    wk = gg.read_f32(p + "attn_k.weight", (9216, HIDDEN_SIZE)).reshape(3, 24, 128, HIDDEN_SIZE).transpose(1, 0, 2, 3).reshape(9216, HIDDEN_SIZE)
                    wv = gg.read_f32(p + "attn_v.weight", (4608, HIDDEN_SIZE)).reshape(3, 24, 64, HIDDEN_SIZE).transpose(1, 0, 2, 3).reshape(4608, HIDDEN_SIZE)
                    wg = gg.read_f32(p + "attn_gate.weight", (1536, HIDDEN_SIZE))
                    wb = gg.read_f32(p + "ssm_beta.weight", (72, HIDDEN_SIZE)).reshape(3, 24, HIDDEN_SIZE).transpose(1, 0, 2).reshape(72, HIDDEN_SIZE)
                    wd = gg.read_f32(p + "ssm_alpha.weight", (24, HIDDEN_SIZE))
                    w_qkvgbd = (
                        f32_to_bf16_bytes(wq)
                        + f32_to_bf16_bytes(wk)
                        + f32_to_bf16_bytes(wv)
                        + f32_to_bf16_bytes(wg)
                        + f32_to_bf16_bytes(wb)
                        + f32_to_bf16_bytes(wd)
                    )
                    b["wq"] = reg_a.append(w_qkvgbd)
                    b["wo"] = reg_a.append(f32_to_bf16_bytes(gg.read_f32(p + "attn_output.weight", (HIDDEN_SIZE, 1536))))

                    conv = gg.read_f32(p + "ssm_conv1d.weight", (16896, 4))
                    cq = np.ascontiguousarray(conv[:3072])
                    ck = np.ascontiguousarray(conv[3072:12288].reshape(3, 24, 128, 4).transpose(1, 0, 2, 3).reshape(9216, 4))
                    cv = np.ascontiguousarray(conv[12288:].reshape(3, 24, 64, 4).transpose(1, 0, 2, 3).reshape(4608, 4))
                    b["q_conv1d"] = reg_a.append(cq.tobytes())
                    b["k_conv1d"] = reg_a.append(ck.tobytes())
                    b["v_conv1d"] = reg_a.append(cv.tobytes())

                    # GGUF stores -exp(A_log) -> invert back to A_log
                    ssm_a = gg.read_f32(p + "ssm_a.weight", (24,))
                    a_log = np.log(np.maximum(-ssm_a.astype(np.float64), 1e-30)).astype(np.float32)
                    b["a_log"] = reg_a.append(a_log.tobytes())
                    b["dt_bias"] = reg_a.append(gg.read_f32(p + "ssm_dt.bias", (24,)).tobytes())
                    b["o_norm"] = reg_a.append(gg.read_f32(p + "ssm_norm.weight", (1536,)).tobytes())
                else:
                    # DSA: fused MXFP8 w_qkv [4608, 3072], MXFP8 wo [3072, 4096], MXFP8 idx_wq_b [512, 3072], BF16 idx_kw [132, 3072]
                    w_qkv = pack_f32_to_mxfp8_fused(
                        [
                            (gg.read_f32(p + "attn_q.weight", (4096, HIDDEN_SIZE)), p + "attn_q"),
                            (gg.read_f32(p + "attn_k.weight", (256, HIDDEN_SIZE)), p + "attn_k"),
                            (gg.read_f32(p + "attn_v.weight", (256, HIDDEN_SIZE)), p + "attn_v"),
                        ],
                        HIDDEN_SIZE,
                    )
                    b["wq"] = reg_a.append(w_qkv)
                    b["wo"] = reg_a.append(pack_f32_to_mxfp8(gg.read_f32(p + "attn_output.weight", (HIDDEN_SIZE, 4096)), p + "attn_output"))
                    b["idx_wq_b"] = reg_a.append(pack_f32_to_mxfp8(gg.read_f32(p + "indexer.attn_q_b.weight", (512, HIDDEN_SIZE)), p + "idx_wq_b"))
                    w_idx_kw = (
                        f32_to_bf16_bytes(gg.read_f32(p + "indexer.attn_k.weight", (128, HIDDEN_SIZE)))
                        + f32_to_bf16_bytes(gg.read_f32(p + "indexer.proj.weight", (4, HIDDEN_SIZE)))
                    )
                    b["idx_wk"] = reg_a.append(w_idx_kw)
                    b["idx_q_norm_w"] = reg_a.append(gg.read_f32(p + "indexer.q_norm.weight", (HIDDEN_SIZE,)).tobytes())
                    b["idx_q_norm_b"] = reg_a.append(gg.read_f32(p + "indexer.q_norm.bias", (HIDDEN_SIZE,)).tobytes())
                    b["idx_k_norm_w"] = reg_a.append(gg.read_f32(p + "indexer.k_norm.weight", (128,)).tobytes())
                    b["idx_k_norm_b"] = reg_a.append(gg.read_f32(p + "indexer.k_norm.bias", (128,)).tobytes())

                if ffn_kind != FFN_NONE:
                    b["ffn_read_logit"] = reg_a.append(logit_f32(gg.read_f32(p + "hc_ffn_read.weight", (3,))))
                    b["ffn_norm"] = reg_a.append(gg.read_f32(p + "ffn_norm.weight", (HIDDEN_SIZE,)).tobytes())
                    b["ffn_write_logit"] = reg_a.append(logit_f32(gg.read_f32(p + "hc_ffn_write.weight", (3,)) * 0.5))
                    fmix_diag = np.diag(gg.read_f32(p + "hc_ffn_mix.weight", (3, 3)))
                    b["ffn_retention_logit"] = reg_a.append(logit_f32((fmix_diag - 0.9) * 10.0))
                    if ffn_kind == FFN_DENSE:
                        b["ffn_w1"] = reg_a.append(pack_f32_to_mxfp8(gg.read_f32(p + "ffn_up.weight", (DENSE_INTER, HIDDEN_SIZE)), p + "ffn_up"))
                        b["ffn_w2"] = reg_a.append(pack_f32_to_mxfp8(gg.read_f32(p + "ffn_down.weight", (HIDDEN_SIZE, DENSE_INTER)), p + "ffn_down"))
                    else:
                        b["ffn_w1"] = reg_a.append(pack_f32_to_mxfp8(gg.read_f32(p + "ffn_up_shexp.weight", (EXPERT_INTER, HIDDEN_SIZE)), p + "up_shexp"))
                        b["ffn_w2"] = reg_a.append(pack_f32_to_mxfp8(gg.read_f32(p + "ffn_down_shexp.weight", (HIDDEN_SIZE, EXPERT_INTER)), p + "dn_shexp"))
                        b["sc_read_logit"] = reg_a.append(logit_f32(gg.read_f32(p + "hc_moe_read.weight", (3,))))
                        b["sc_norm"] = reg_a.append(gg.read_f32(p + "ffn_pre_exp_norm.weight", (HIDDEN_SIZE,)).tobytes())
                        w_rd = (
                            f32_to_bf16_bytes(gg.read_f32(p + "ffn_gate_inp.weight", (NUM_EXPERTS, HIDDEN_SIZE)))
                            + f32_to_bf16_bytes(gg.read_f32(p + "ffn_latent_down.weight", (EXPERT_LATENT, HIDDEN_SIZE)))
                        )
                        b["router_w"] = reg_a.append(w_rd)
                        b["router_bias"] = reg_a.append(gg.read_f32(p + "exp_probs_b.bias", (NUM_EXPERTS,)).tobytes())
                        b["up_proj"] = reg_a.append(f32_to_bf16_bytes(gg.read_f32(p + "ffn_latent_up.weight", (HIDDEN_SIZE, EXPERT_LATENT))))
                        b["latent_norm"] = reg_a.append(gg.read_f32(p + "ffn_routed_norm.weight", (EXPERT_LATENT,)).tobytes())
                        exp_off, w1_qt, w2_qt = pack_rco_experts(gg, reg_a, bi)
                        b["experts_off"] = exp_off
                        b["w1_qt"] = w1_qt
                        b["w2_qt"] = w2_qt

                blocks.append(b)
                qt_str = f" w1={b['w1_qt']} w2={b['w2_qt']}" if ffn_kind == FFN_MOE else ""
                print(
                    f"[pack-rco] blk {bi:2d}/{NUM_BLOCKS} ({'GDP' if is_gdp else 'DSA'}, ffn={ffn_kind}{qt_str})  "
                    f"RegionA={reg_a.cursor / (1024**3):.2f} GiB  ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

            assert len(blocks) == NUM_BLOCKS and gdp_i == NUM_GDP and dsa_i == NUM_DSA

            # Native 1-layer MoE MTP from mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
            mp = "blk.40."
            mtp = {
                "mtp_norm_e": reg_a.append(gg_mtp.read_f32(mp + "nextn.enorm.weight", (HIDDEN_SIZE,)).tobytes()),
                "mtp_norm_h": reg_a.append(gg_mtp.read_f32(mp + "nextn.hnorm.weight", (HIDDEN_SIZE,)).tobytes()),
                "mtp_linear": reg_a.append(pack_f32_to_mxfp8(gg_mtp.read_f32(mp + "nextn.eh_proj.weight", (HIDDEN_SIZE, HIDDEN_SIZE * 2)), mp + "eh_proj")),
                "mtp_norm": reg_a.append(gg_mtp.read_f32(mp + "nextn.shared_head_norm.weight", (HIDDEN_SIZE,)).tobytes()),
                "attn_norm": reg_a.append(gg_mtp.read_f32(mp + "attn_norm.weight", (HIDDEN_SIZE,)).tobytes()),
                "w_qkv": reg_a.append(
                    pack_f32_to_mxfp8_fused(
                        [
                            (gg_mtp.read_f32(mp + "attn_q.weight", (4096, HIDDEN_SIZE)), mp + "attn_q"),
                            (gg_mtp.read_f32(mp + "attn_k.weight", (256, HIDDEN_SIZE)), mp + "attn_k"),
                            (gg_mtp.read_f32(mp + "attn_v.weight", (256, HIDDEN_SIZE)), mp + "attn_v"),
                        ],
                        HIDDEN_SIZE,
                    )
                ),
                "wo": reg_a.append(pack_f32_to_mxfp8(gg_mtp.read_f32(mp + "attn_output.weight", (HIDDEN_SIZE, 4096)), mp + "attn_output")),
                "idx_wq_b": reg_a.append(pack_f32_to_mxfp8(gg_mtp.read_f32(mp + "indexer.attn_q_b.weight", (512, HIDDEN_SIZE)), mp + "idx_wq_b")),
                "w_idx_kw": reg_a.append(
                    f32_to_bf16_bytes(gg_mtp.read_f32(mp + "indexer.attn_k.weight", (128, HIDDEN_SIZE)))
                    + f32_to_bf16_bytes(gg_mtp.read_f32(mp + "indexer.proj.weight", (4, HIDDEN_SIZE)))
                ),
                "idx_q_norm_w": reg_a.append(gg_mtp.read_f32(mp + "indexer.q_norm.weight", (HIDDEN_SIZE,)).tobytes()),
                "idx_q_norm_b": reg_a.append(gg_mtp.read_f32(mp + "indexer.q_norm.bias", (HIDDEN_SIZE,)).tobytes()),
                "idx_k_norm_w": reg_a.append(gg_mtp.read_f32(mp + "indexer.k_norm.weight", (128,)).tobytes()),
                "idx_k_norm_b": reg_a.append(gg_mtp.read_f32(mp + "indexer.k_norm.bias", (128,)).tobytes()),
                "ffn_norm": reg_a.append(gg_mtp.read_f32(mp + "ffn_norm.weight", (HIDDEN_SIZE,)).tobytes()),
                "shared_w1": reg_a.append(pack_f32_to_mxfp8(gg_mtp.read_f32(mp + "ffn_up_shexp.weight", (EXPERT_INTER, HIDDEN_SIZE)), mp + "up_shexp")),
                "shared_w2": reg_a.append(pack_f32_to_mxfp8(gg_mtp.read_f32(mp + "ffn_down_shexp.weight", (HIDDEN_SIZE, EXPERT_INTER)), mp + "dn_shexp")),
                "sc_norm": reg_a.append(gg_mtp.read_f32(mp + "ffn_pre_exp_norm.weight", (HIDDEN_SIZE,)).tobytes()),
                "w_router_down": reg_a.append(
                    f32_to_bf16_bytes(gg_mtp.read_f32(mp + "ffn_gate_inp.weight", (NUM_EXPERTS, HIDDEN_SIZE)))
                    + f32_to_bf16_bytes(gg_mtp.read_f32(mp + "ffn_latent_down.weight", (EXPERT_LATENT, HIDDEN_SIZE)))
                ),
                "router_bias": reg_a.append(gg_mtp.read_f32(mp + "exp_probs_b.bias", (NUM_EXPERTS,)).tobytes()),
                "up_proj": reg_a.append(f32_to_bf16_bytes(gg_mtp.read_f32(mp + "ffn_latent_up.weight", (HIDDEN_SIZE, EXPERT_LATENT)))),
                "latent_norm": reg_a.append(gg_mtp.read_f32(mp + "ffn_routed_norm.weight", (EXPERT_LATENT,)).tobytes()),
                "experts_off": pack_mtp_mxfp4_experts(gg_mtp, reg_a),
            }
            print(f"[pack-rco] MTP layer 0 packed  RegionA={reg_a.cursor / (1024**3):.2f} GiB", flush=True)

            readout_logit_off = reg_a.append(logit_f32(gg.read_f32("hc_head_read.weight", (3,))))
            final_norm_off = reg_a.append(gg.read_f32("output_norm.weight", (HIDDEN_SIZE,)).tobytes())
            print("[pack-rco] Quantizing lm_head [262144, 3072] to per-row INT8...", flush=True)
            lm_head_off = reg_a.append(pack_lm_head_i8_from_gguf(gg))

            flags = FLAG_HAS_MTP | FLAG_I8_LM_HEAD | FLAG_NATIVE_MXFP8 | FLAG_RCO_EXPERTS
            hdr_df = b"\x00" * DF_HEADER_BYTES
            vram_total_bytes = reg_a.finish_aligned()

            # Region B: exact BF16 token_embd.weight [262144, 3072]
            embed_file_off = HEADER_PAD_SIZE + vram_total_bytes
            out_f.seek(embed_file_off)
            emb_dims, emb_qt, emb_raw = gg.read_raw("token_embd.weight")
            assert emb_dims == (HIDDEN_SIZE, VOCAB_SIZE) and emb_qt == 30, f"bad embed {emb_dims} qt={emb_qt}"
            out_f.write(emb_raw)
            embed_total_bytes = len(emb_raw)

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
                rco_tables_off, 0, 0, 0, 0,
            )
            hdr_mtp = pack_mtp_struct(mtp)
            hdr_blocks = b"".join(pack_block_struct_rco(b) for b in blocks)
            hdr_bytes = hdr_fixed + hdr_mtp + hdr_blocks + hdr_df
            assert len(hdr_bytes) <= HEADER_PAD_SIZE, f"Header overflow: {len(hdr_bytes)}"
            out_f.seek(0)
            out_f.write(hdr_bytes)

        os.replace(tmp_path, out_path)
        dt = time.monotonic() - t0
        total_gib = out_path.stat().st_size / (1024**3)
        print(
            f"[pack-rco] DONE {out_path} ({total_gib:.3f} GiB total, RegionA={vram_total_bytes/(1024**3):.3f} GiB, "
            f"RegionB={embed_total_bytes/(1024**3):.3f} GiB, hdr={len(hdr_bytes)} B) in {dt:.1f}s",
            flush=True,
        )
    finally:
        gg.close()
        gg_mtp.close()


if __name__ == "__main__":
    main()
