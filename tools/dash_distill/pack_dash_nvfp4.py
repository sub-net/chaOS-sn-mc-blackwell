#!/usr/bin/env python3
"""Pack trained DASH + DMTP + DFly2 + SlimSpec drafter weights to Blackwell NVFP4 (`CHNCDASH` v1).

Bit-compatible with `chaOS-sn-mc-blackwell`'s `k_nc_quant_bf16_to_nvfp4` / `k_nc_nvfp4_gemm_*`
convention (`kernels/nemochonk_sm120a.cu`):
- Weight boost: `NC_NVFP4_W_BOOST = 256.0f`
- Block-16 `UE4M3` (`float8_e4m3fn`) scale = `e4m3(amax(block16 * 256.0) / 6.0)`
- Packed `FP4 E2M1` nibble pairs (`low = even col, high = odd col`), data `[N, K/2]` followed
  immediately by scales `[N, K/16]` (256-byte aligned).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    from .model_dash_dmtp import DashDmtpConfig, DashDmtpDraftModel
except ImportError:
    from model_dash_dmtp import DashDmtpConfig, DashDmtpDraftModel

DASH_MAGIC = b"CHNCDASH"
DASH_VERSION = 1
ALIGN = 256
NC_NVFP4_W_BOOST = 256.0

# Exact FP4 E2M1 magnitude lookup (indices 0..7 positive, 8..15 negative)
E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
# Midpoint decision boundaries for nearest E2M1 quantization
E2M1_THRESH = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)


def quantize_nvfp4_nc(weight: torch.Tensor) -> Tuple[bytes, bytes, float]:
    """Quantize `[N, K]` matrix (K % 32 == 0) to exact NemoChonk NVFP4 E2M1 + UE4M3 block-16.

    Returns `(packed_data_bytes, scale_bytes, cosine_similarity)`.
    """
    assert weight.ndim == 2, f"Expected 2D weight, got {tuple(weight.shape)}"
    n_out, k_in = weight.shape
    assert k_in % 16 == 0, f"K={k_in} must be divisible by 16 for NVFP4 block-16"

    wf = weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
    wb = wf * NC_NVFP4_W_BOOST
    blocks = wb.view(n_out, k_in // 16, 16)
    amax = blocks.abs().amax(dim=-1)  # [N, K/16]

    # Exact FP8 E4M3FN positive scale (clamped to max finite 448.0)
    raw_sc = torch.clamp(amax / 6.0, min=0.0, max=448.0)
    sc_fp8 = raw_sc.to(torch.float8_e4m3fn)
    sc_q = sc_fp8.to(torch.float32)  # exact dequantized UE4M3 scale

    inv_sc = torch.where(sc_q > 0.0, 1.0 / sc_q, torch.zeros_like(sc_q))
    qv = blocks * inv_sc.unsqueeze(-1)  # scaled into [-6, 6]

    sign = (qv < 0).to(torch.uint8) << 3
    mag = qv.abs()
    code = torch.bucketize(mag, E2M1_THRESH).to(torch.uint8)  # 0..7
    nib = (sign | code).view(n_out, k_in)

    # Pack pairs: low nibble = even col, high nibble = odd col
    lo = nib[:, 0::2]
    hi = nib[:, 1::2]
    packed = (lo | (hi << 4)).contiguous()  # [N, K/2] uint8
    scales = sc_fp8.view(torch.uint8).contiguous()  # [N, K/16] uint8

    # Exact reconstruction quality check
    deq = dequantize_nvfp4_nc(packed.numpy().tobytes(), scales.numpy().tobytes(), n_out, k_in)
    w_norm = wf.norm().item()
    d_norm = deq.norm().item()
    if w_norm < 1e-12 and d_norm < 1e-12:
        cos = 1.0
    elif w_norm < 1e-12 or d_norm < 1e-12:
        cos = 0.0
    else:
        cos = float(torch.dot(wf.view(-1), deq.view(-1)).item() / (w_norm * d_norm + 1e-12))

    return packed.numpy().tobytes(), scales.numpy().tobytes(), cos


def dequantize_nvfp4_nc(data_bytes: bytes, scale_bytes: bytes, n_out: int, k_in: int) -> torch.Tensor:
    """Exact inverse of `quantize_nvfp4_nc` matching `NC_NVFP4_INV_W`."""
    packed = torch.from_numpy(np.frombuffer(data_bytes, dtype=np.uint8).copy()).view(n_out, k_in // 2)
    scales_u8 = torch.from_numpy(np.frombuffer(scale_bytes, dtype=np.uint8).copy()).view(n_out, k_in // 16)
    sc_f32 = scales_u8.view(torch.float8_e4m3fn).to(torch.float32)

    lo = (packed & 0x0F).long()
    hi = ((packed >> 4) & 0x0F).long()
    nib = torch.empty((n_out, k_in), dtype=torch.long)
    nib[:, 0::2] = lo
    nib[:, 1::2] = hi
    vals = E2M1_LUT[nib].view(n_out, k_in // 16, 16)
    return (vals * sc_f32.unsqueeze(-1)).view(n_out, k_in) / NC_NVFP4_W_BOOST


def raw_f32_bytes(t: torch.Tensor) -> bytes:
    return t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()


def raw_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


class AlignedWriter:
    def __init__(self, align: int = ALIGN):
        self.align = align
        self.buf = bytearray()

    def append(self, data: bytes) -> int:
        rem = len(self.buf) % self.align
        if rem:
            self.buf.extend(b"\x00" * (self.align - rem))
        off = len(self.buf)
        self.buf.extend(data)
        return off

    def bytes(self) -> bytes:
        rem = len(self.buf) % self.align
        if rem:
            self.buf.extend(b"\x00" * (self.align - rem))
        return bytes(self.buf)


def pack_checkpoint_to_dashbin(ckpt_path: Path, out_path: Path) -> Dict[str, Any]:
    """Pack a `train_dash.py` `.pt` checkpoint into a self-describing `CHNCDASH` v1 NVFP4 appendix."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = DashDmtpConfig.from_dict(ckpt["config"])
    sd: Dict[str, torch.Tensor] = ckpt["state_dict"]

    writer = AlignedWriter(ALIGN)
    manifest: List[Dict[str, Any]] = []
    cosines: List[float] = []

    def add_nvfp4(name: str, w: torch.Tensor) -> None:
        d_bytes, s_bytes, cos = quantize_nvfp4_nc(w)
        off = writer.append(d_bytes + s_bytes)
        manifest.append(
            {
                "name": name,
                "dtype": "nvfp4_nc",
                "shape": list(w.shape),
                "offset": off,
                "data_bytes": len(d_bytes),
                "scale_bytes": len(s_bytes),
                "cosine": round(cos, 6),
            }
        )
        cosines.append(cos)

    def add_f32(name: str, t: torch.Tensor) -> None:
        raw = raw_f32_bytes(t)
        off = writer.append(raw)
        manifest.append({"name": name, "dtype": "f32", "shape": list(t.shape), "offset": off, "bytes": len(raw)})

    def add_bf16(name: str, t: torch.Tensor) -> None:
        raw = raw_bf16_bytes(t)
        off = writer.append(raw)
        manifest.append({"name": name, "dtype": "bf16", "shape": list(t.shape), "offset": off, "bytes": len(raw)})

    # 1. Global norms, DMTP T1 injector, carryover marker, pass2, xPress
    add_f32("norm.weight", sd["norm.weight"])
    if "dmtp_injector.norm.weight" in sd:
        add_f32("dmtp_injector.norm.weight", sd["dmtp_injector.norm.weight"])
        add_nvfp4("dmtp_injector.w_down.weight", sd["dmtp_injector.w_down.weight"])
        add_nvfp4("dmtp_injector.w_up.weight", sd["dmtp_injector.w_up.weight"])
    if "carryover_marker" in sd:
        add_f32("carryover_marker", sd["carryover_marker"])
    if "pass2_down.weight" in sd:
        add_nvfp4("pass2_down.weight", sd["pass2_down.weight"])
        add_nvfp4("pass2_up.weight", sd["pass2_up.weight"])
    if "xpress.norm.weight" in sd:
        add_f32("xpress.norm.weight", sd["xpress.norm.weight"])
        add_nvfp4("xpress.w_in.weight", sd["xpress.w_in.weight"])
        add_bf16("xpress.causal_mix", sd["xpress.causal_mix"])
        add_nvfp4("xpress.mlp_fc1.weight", sd["xpress.mlp_fc1.weight"])
        add_nvfp4("xpress.mlp_fc2.weight", sd["xpress.mlp_fc2.weight"])
        add_nvfp4("xpress.w_out.weight", sd["xpress.w_out.weight"])

    # 2. Per-layer fused QKV, O, DFly2 DSA adapters, DASH GDP reader, fused Gate+Up, Down
    for i in range(cfg.num_layers):
        lp = f"layers.{i}."
        add_f32(lp + "input_layernorm.weight", sd[lp + "input_layernorm.weight"])
        add_f32(lp + "post_attention_layernorm.weight", sd[lp + "post_attention_layernorm.weight"])
        add_f32(lp + "self_attn.q_norm.weight", sd[lp + "self_attn.q_norm.weight"])
        add_f32(lp + "self_attn.k_norm.weight", sd[lp + "self_attn.k_norm.weight"])

        w_qkv = torch.cat(
            [sd[lp + "self_attn.q_proj.weight"], sd[lp + "self_attn.k_proj.weight"], sd[lp + "self_attn.v_proj.weight"]],
            dim=0,
        )
        add_nvfp4(lp + "self_attn.w_qkv", w_qkv)
        add_nvfp4(lp + "self_attn.o_proj.weight", sd[lp + "self_attn.o_proj.weight"])

        if lp + "self_attn.dsa_k_up.weight" in sd:
            add_bf16(lp + "self_attn.dsa_k_up.weight", sd[lp + "self_attn.dsa_k_up.weight"])
            add_bf16(lp + "self_attn.dsa_v_up.weight", sd[lp + "self_attn.dsa_v_up.weight"])

        if lp + "gdp_reader.w_q.weight" in sd:
            add_f32(lp + "gdp_reader.in_norm.weight", sd[lp + "gdp_reader.in_norm.weight"])
            add_nvfp4(lp + "gdp_reader.w_q.weight", sd[lp + "gdp_reader.w_q.weight"])
            add_f32(lp + "gdp_reader.o_norm.weight", sd[lp + "gdp_reader.o_norm.weight"])
            add_nvfp4(lp + "gdp_reader.w_o.weight", sd[lp + "gdp_reader.w_o.weight"])

        w_gu = torch.cat([sd[lp + "mlp.gate_proj.weight"], sd[lp + "mlp.up_proj.weight"]], dim=0)
        add_nvfp4(lp + "mlp.w_gu", w_gu)
        add_nvfp4(lp + "mlp.down_proj.weight", sd[lp + "mlp.down_proj.weight"])

    # 3. SlimSpec r=d/8 low-rank full-vocab LM head (both factors in native NVFP4!)
    if "slim_head.w_down.weight" in sd:
        add_nvfp4("slim_head.w_down.weight", sd["slim_head.w_down.weight"])
        add_nvfp4("slim_head.w_up.weight", sd["slim_head.w_up.weight"])

    blob = writer.bytes()
    meta_json = json.dumps(
        {
            "version": DASH_VERSION,
            "nvfp4_w_boost": NC_NVFP4_W_BOOST,
            "config": cfg.to_dict(),
            "tensors": manifest,
            "blob_sha256": hashlib.sha256(blob).hexdigest(),
        },
        indent=2,
    ).encode("utf-8")

    # Binary container: [8B magic][4B version][4B meta_len][meta_json][zero-pad to 256B][blob]
    prefix = struct.pack("<8sII", DASH_MAGIC, DASH_VERSION, len(meta_json)) + meta_json
    pad = (ALIGN - (len(prefix) % ALIGN)) % ALIGN
    full_bytes = prefix + (b"\x00" * pad) + blob

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(full_bytes)

    return {
        "out_path": str(out_path),
        "total_bytes": len(full_bytes),
        "blob_bytes": len(blob),
        "num_tensors": len(manifest),
        "min_cosine": min(cosines) if cosines else 1.0,
        "mean_cosine": sum(cosines) / max(1, len(cosines)),
    }


def verify_dashbin_file(path: Path) -> Dict[str, Any]:
    raw = path.read_bytes()
    magic, ver, meta_len = struct.unpack_from("<8sII", raw, 0)
    assert magic == DASH_MAGIC, f"Bad magic: {magic!r}"
    assert ver == DASH_VERSION, f"Bad version: {ver}"
    meta = json.loads(raw[16 : 16 + meta_len].decode("utf-8"))
    blob_off = ((16 + meta_len + ALIGN - 1) // ALIGN) * ALIGN
    blob = raw[blob_off:]
    assert hashlib.sha256(blob).hexdigest() == meta["blob_sha256"], "SHA-256 mismatch"

    for t in meta["tensors"]:
        off = t["offset"]
        assert off % ALIGN == 0, f"Unaligned tensor {t['name']} at {off}"
        if t["dtype"] == "nvfp4_nc":
            n_out, k_in = t["shape"]
            db = blob[off : off + t["data_bytes"]]
            sb = blob[off + t["data_bytes"] : off + t["data_bytes"] + t["scale_bytes"]]
            deq = dequantize_nvfp4_nc(db, sb, n_out, k_in)
            assert torch.isfinite(deq).all(), f"Non-finite dequant in {t['name']}"
    return {"num_tensors": len(meta["tensors"]), "blob_bytes": len(blob), "config": meta["config"]}


def run_self_test() -> None:
    import tempfile

    torch.manual_seed(123)
    # 1. Standalone NVFP4 precision test on realistic Gaussian weight matrix
    w = torch.randn(512, 3072) * 0.02
    db, sb, cos = quantize_nvfp4_nc(w)
    deq = dequantize_nvfp4_nc(db, sb, 512, 3072)
    rel_rmse = float((w - deq).norm() / (w.norm() + 1e-12))
    print(f"[self-test] NVFP4 [512, 3072] cos={cos:.6f}, rel_rmse={rel_rmse:.5f}", flush=True)
    assert cos > 0.990 and rel_rmse < 0.12, f"Unexpected NVFP4 error: cos={cos}, rmse={rel_rmse}"

    # 2. Full model pack + verify round-trip
    cfg = DashDmtpConfig.from_preset("tiny-smoke")
    model = DashDmtpDraftModel(cfg)
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "model.pt"
        out_p = Path(td) / "model.dashbin"
        torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, ckpt_p)
        stats = pack_checkpoint_to_dashbin(ckpt_p, out_p)
        v = verify_dashbin_file(out_p)
        print(
            f"[self-test] pack+verify PASS: {stats['total_bytes']/1024:.1f} KiB, "
            f"tensors={v['num_tensors']}, min_cos={stats['min_cosine']:.5f}",
            flush=True,
        )
        assert stats["min_cosine"] > 0.985


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack DASH+DMTP+SlimSpec drafter to Blackwell NVFP4 (.dashbin)")
    ap.add_argument("--ckpt", help="Input .pt checkpoint from train_dash.py")
    ap.add_argument("--out", help="Output .dashbin path")
    ap.add_argument("--verify", help="Verify an existing .dashbin file")
    ap.add_argument("--self-test", action="store_true", help="Run NVFP4 round-trip self-test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    elif args.verify:
        info = verify_dashbin_file(Path(args.verify))
        print(f"[verify] PASS: {info['num_tensors']} tensors, {info['blob_bytes']} B", flush=True)
    else:
        if not args.ckpt or not args.out:
            raise SystemExit("--ckpt and --out are required unless --self-test or --verify is set")
        stats = pack_checkpoint_to_dashbin(Path(args.ckpt), Path(args.out))
        print(f"[pack] DONE: {json.dumps(stats, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
