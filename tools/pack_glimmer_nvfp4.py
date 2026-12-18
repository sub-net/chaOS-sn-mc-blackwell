#!/usr/bin/env python3
"""Pack Meta Muse Glimmer 1.5 30B NVFP4 (+ DFlash-2 NVFP4 assistant) into CHGL4NV4 v1 chaosbin.

Zero weight re-quantization: copies the exact ModelOpt QAD NVFP4 E2M1 nibbles and FP8 E4M3FN
block-16 scales verbatim, fuses [q, k, v, gate] and [gate, up] (asserting identical weight_scale_2),
and folds the +1.0 offset into the 4 centered RMSNorms per decoder layer (keeping model.language_model.norm
and all DFlash-2 norms un-offset).

Also emits optional Region B host BF16 embedding table (dequantized from NVFP4 embed_tokens,
for fast host-proxy compatibility) alongside Region A on-GPU NVFP4 embed_tokens.

Usage:
    python3 tools/pack_glimmer_nvfp4.py \
        --model-dir /srv/ai-models/muse-glimmer-1.5-30b-nvfp4 \
        --assistant-dir /srv/ai-models/muse-glimmer-1.5-30b-nvfp4-assistant \
        --out /var/lib/chaos/models/muse-glimmer-1.5-30b-nvfp4-df2.chaosbin
"""

import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

MODEL_MAGIC = b"CHGL4NV4"
MODEL_VERSION = 1
FLAG_HAS_DFLASH2 = 1 << 0

HEADER_AREA = 16384
ALIGN = 256

HIDDEN_SIZE = 6656
INTERMEDIATE_SIZE = 19968
VOCAB_SIZE = 202048
NUM_LAYERS = 52
Q_HEADS = 32
KV_HEADS = 2
HEAD_DIM = 128
SWA_WINDOW = 2048

DF_NUM_LAYERS = 5
DF_NUM_TAPS = 5
DF_BLOCK_SIZE = 16
DF_MASK_TOKEN_ID = 201818
DF_SEL_RANK = 256
DF_SEL_TOPK = 16

LAYER_FMT = "<2I4f12Q"         # 120 B
DF_LAYER_FMT = "<4f16Q"        # 144 B
DF_PREFIX_FMT = "<10IfI7Q"     # 104 B (+ 5 * 144 = 824 B)
HDR_TOP_FMT = "<8s14I8f16Q"    # 224 B

assert struct.calcsize(LAYER_FMT) == 120
assert struct.calcsize(DF_LAYER_FMT) == 144
assert struct.calcsize(DF_PREFIX_FMT) == 104
assert struct.calcsize(HDR_TOP_FMT) == 224
HDR_TOTAL_SIZE = 224 + 104 + DF_NUM_LAYERS * 144 + NUM_LAYERS * 120
assert HDR_TOTAL_SIZE == 7288, f"unexpected header size {HDR_TOTAL_SIZE}"

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


class ShardReader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, "r") as f:
                self.weight_map = json.load(f)["weight_map"]
        else:
            st_path = os.path.join(model_dir, "model.safetensors")
            with safe_open(st_path, framework="pt", device="cpu") as sf:
                self.weight_map = {k: "model.safetensors" for k in sf.keys()}
        self._handles = {}

    def get(self, key: str) -> torch.Tensor:
        fn = self.weight_map[key]
        h = self._handles.get(fn)
        if h is None:
            h = safe_open(os.path.join(self.model_dir, fn), framework="pt", device="cpu")
            self._handles[fn] = h
        return h.get_tensor(key)

    def get_f32_scalar(self, key: str) -> float:
        t = self.get(key)
        assert t.numel() == 1, f"{key} expected scalar, got {tuple(t.shape)}"
        return float(t.float().item())

    def close(self):
        self._handles.clear()


def raw_bytes(t: torch.Tensor) -> bytes:
    """Return raw contiguous little-endian bytes for uint8 / float8 / bf16 / f32 tensors."""
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy().tobytes()
    if t.dtype == torch.float8_e4m3fn:
        return t.view(torch.uint8).numpy().tobytes()
    return t.numpy().tobytes()


def dequant_nvfp4_to_bf16_chunks(w_u8: torch.Tensor, s_fp8: torch.Tensor, s2: float, chunk_rows: int = 8192):
    """Stream-dequantize [V, H/2] NVFP4 + [V, H/16] FP8 -> BF16 row chunks for host Region B."""
    v = w_u8.shape[0]
    for r0 in range(0, v, chunk_rows):
        r1 = min(r0 + chunk_rows, v)
        wc = w_u8[r0:r1]
        sc = s_fp8[r0:r1].float() * s2
        lo = E2M1_LUT[(wc & 0xF).long()]
        hi = E2M1_LUT[((wc >> 4) & 0xF).long()]
        vals = torch.stack([lo, hi], dim=-1).reshape(r1 - r0, -1, 16) * sc.unsqueeze(-1)
        bf16 = vals.reshape(r1 - r0, -1).to(torch.bfloat16)
        yield bf16.view(torch.uint16).numpy().tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--assistant-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-host-embed", action="store_true", help="Skip Region B host BF16 embed_tokens")
    args = ap.parse_args()

    t0 = time.monotonic()
    with open(os.path.join(args.model_dir, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg["text_config"]
    assert tc["hidden_size"] == HIDDEN_SIZE
    assert tc["intermediate_size"] == INTERMEDIATE_SIZE
    assert tc["vocab_size"] == VOCAB_SIZE
    assert tc["num_hidden_layers"] == NUM_LAYERS
    assert tc["num_attention_heads"] == Q_HEADS
    assert tc["num_key_value_heads"] == KV_HEADS
    assert tc["head_dim"] == HEAD_DIM
    assert tc["sliding_window"] == SWA_WINDOW

    reader = ShardReader(args.model_dir)
    asst_reader = ShardReader(args.assistant_dir) if args.assistant_dir else None
    df_cfg = None
    if args.assistant_dir:
        with open(os.path.join(args.assistant_dir, "config.json")) as f:
            df_cfg = json.load(f)
        assert df_cfg["num_hidden_layers"] == DF_NUM_LAYERS
        assert df_cfg["hidden_size"] == HIDDEN_SIZE
        assert df_cfg["intermediate_size"] == INTERMEDIATE_SIZE
        assert df_cfg["dflash_config"]["block_size"] == DF_BLOCK_SIZE

    tmp_out = args.out + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    with open(tmp_out, "wb") as out_f:
        # Reserve 16 KiB header area
        out_f.write(b"\x00" * HEADER_AREA)
        vram_file_off = HEADER_AREA
        vram_cur = 0

        def write_vram_bytes(data: bytes) -> int:
            nonlocal vram_cur
            pad = (ALIGN - (vram_cur % ALIGN)) % ALIGN
            if pad:
                out_f.write(b"\x00" * pad)
                vram_cur += pad
            off = vram_cur
            out_f.write(data)
            vram_cur += len(data)
            return off

        def write_vram_f32(t: torch.Tensor, add_one: bool = False) -> int:
            tf = t.float()
            if add_one:
                tf = tf + 1.0
            return write_vram_bytes(tf.contiguous().numpy().tobytes())

        def write_vram_bf16(t: torch.Tensor) -> int:
            return write_vram_bytes(raw_bytes(t.to(torch.bfloat16)))

        def write_vram_nvfp4(rd: ShardReader, prefix: str, expected_shape: tuple[int, int]):
            w = rd.get(prefix + ".weight")
            s = rd.get(prefix + ".weight_scale")
            s2 = rd.get_f32_scalar(prefix + ".weight_scale_2")
            assert tuple(w.shape) == (expected_shape[0], expected_shape[1] // 2), (
                f"{prefix}.weight shape {tuple(w.shape)} != {(expected_shape[0], expected_shape[1] // 2)}"
            )
            assert tuple(s.shape) == (expected_shape[0], expected_shape[1] // 16), (
                f"{prefix}.weight_scale shape {tuple(s.shape)}"
            )
            assert w.dtype == torch.uint8 and s.dtype == torch.float8_e4m3fn
            d_off = write_vram_bytes(raw_bytes(w))
            s_off = write_vram_bytes(raw_bytes(s))
            return d_off, s_off, s2

        def write_vram_nvfp4_concat(rd: ShardReader, prefixes: list[str], expected_rows: list[int], k_in: int):
            ws, ss, s2s = [], [], []
            for p, nr in zip(prefixes, expected_rows):
                w = rd.get(p + ".weight")
                s = rd.get(p + ".weight_scale")
                s2 = rd.get_f32_scalar(p + ".weight_scale_2")
                assert tuple(w.shape) == (nr, k_in // 2), f"{p}.weight {tuple(w.shape)}"
                assert tuple(s.shape) == (nr, k_in // 16), f"{p}.weight_scale {tuple(s.shape)}"
                assert w.dtype == torch.uint8 and s.dtype == torch.float8_e4m3fn
                ws.append(w)
                ss.append(s)
                s2s.append(s2)
            assert all(x == s2s[0] for x in s2s), f"weight_scale_2 mismatch across {prefixes}: {s2s}"
            d_off = write_vram_bytes(raw_bytes(torch.cat(ws, dim=0)))
            s_off = write_vram_bytes(raw_bytes(torch.cat(ss, dim=0)))
            return d_off, s_off, s2s[0]

        print("[pack] writing global target weights (embed_tokens, final_norm, lm_head)...", flush=True)
        embed_d, embed_s, embed_s2 = write_vram_nvfp4(
            reader, "model.language_model.embed_tokens", (VOCAB_SIZE, HIDDEN_SIZE)
        )
        # model.language_model.norm is standard MuseGlimmerRMSNorm (NO +1.0 offset!)
        final_norm_off = write_vram_f32(reader.get("model.language_model.norm.weight"), add_one=False)
        lm_d, lm_s, lm_s2 = write_vram_nvfp4(reader, "lm_head", (VOCAB_SIZE, HIDDEN_SIZE))

        layer_records = []
        swa_idx = 0
        global_idx = 0
        for li in range(NUM_LAYERS):
            lp = f"model.language_model.layers.{li}."
            lt = tc["layer_types"][li]
            if lt == "sliding_attention":
                layer_kind = 0
                kv_idx = swa_idx
                swa_idx += 1
                assert tc["layer_rope_theta"][li] == 500000.0
            else:
                assert lt == "full_attention"
                layer_kind = 1
                kv_idx = global_idx
                global_idx += 1
                assert tc["layer_rope_theta"][li] == 0

            # All 4 per-layer norms are MuseGlimmerTextCenteredRMSNorm -> fold +1.0!
            in_norm = write_vram_f32(reader.get(lp + "input_layernorm.weight"), add_one=True)
            post_attn_norm = write_vram_f32(reader.get(lp + "post_attention_layernorm.weight"), add_one=True)
            pre_ffn_norm = write_vram_f32(reader.get(lp + "pre_feedforward_layernorm.weight"), add_one=True)
            post_ffn_norm = write_vram_f32(reader.get(lp + "post_feedforward_layernorm.weight"), add_one=True)

            # Fused [Q(4096), K(256), V(256), Gate(4096)] = [8704, 6656]
            qkvg_d, qkvg_s, qkvg_s2 = write_vram_nvfp4_concat(
                reader,
                [
                    lp + "self_attn.q_proj",
                    lp + "self_attn.k_proj",
                    lp + "self_attn.v_proj",
                    lp + "self_attn.gate_proj",
                ],
                [4096, 256, 256, 4096],
                HIDDEN_SIZE,
            )
            o_d, o_s, o_s2 = write_vram_nvfp4(reader, lp + "self_attn.o_proj", (HIDDEN_SIZE, 4096))

            # Fused [Gate(19968), Up(19968)] = [39936, 6656]
            gu_d, gu_s, gu_s2 = write_vram_nvfp4_concat(
                reader,
                [lp + "mlp.gate_proj", lp + "mlp.up_proj"],
                [INTERMEDIATE_SIZE, INTERMEDIATE_SIZE],
                HIDDEN_SIZE,
            )
            dn_d, dn_s, dn_s2 = write_vram_nvfp4(
                reader, lp + "mlp.down_proj", (HIDDEN_SIZE, INTERMEDIATE_SIZE)
            )

            layer_records.append((
                layer_kind, kv_idx,
                qkvg_s2, o_s2, gu_s2, dn_s2,
                in_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm,
                qkvg_d, qkvg_s, o_d, o_s, gu_d, gu_s, dn_d, dn_s,
            ))
            if (li + 1) % 10 == 0 or li == 0 or li == NUM_LAYERS - 1:
                print(
                    f"[pack] target layer {li + 1:2d}/{NUM_LAYERS}  vram={vram_cur / (1 << 30):.3f} GiB  "
                    f"({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

        assert swa_idx == 39 and global_idx == 13

        # Embedded DFlash-2 assistant
        flags = 0
        df_prefix = (0,) * 19
        df_layer_records = [(0.0,) * 4 + (0,) * 16 for _ in range(DF_NUM_LAYERS)]
        if asst_reader is not None:
            flags |= FLAG_HAS_DFLASH2
            print("[pack] writing embedded DFlash-2 NVFP4 assistant...", flush=True)
            taps = [int(x) for x in df_cfg["dflash_config"]["target_layer_ids"]]
            assert len(taps) == DF_NUM_TAPS, f"bad taps {taps}"
            fc_d, fc_s, fc_s2 = write_vram_nvfp4(
                asst_reader, "fc", (HIDDEN_SIZE, DF_NUM_TAPS * HIDDEN_SIZE)
            )
            hidden_norm = write_vram_f32(asst_reader.get("hidden_norm.weight"), add_one=False)
            df_final_norm = write_vram_f32(asst_reader.get("norm.weight"), add_one=False)
            sel_h_proj = write_vram_bf16(asst_reader.get("candidate_selector.hidden_projection.weight"))
            sel_pred = write_vram_bf16(asst_reader.get("candidate_selector.predecessor_codebook"))
            sel_succ = write_vram_bf16(asst_reader.get("candidate_selector.successor_codebook"))

            df_prefix = (
                1,
                int(df_cfg["dflash_config"]["block_size"]),
                int(df_cfg["dflash_config"]["mask_token_id"]),
                int(df_cfg["dflash_config"]["selector_rank"]),
                int(df_cfg["dflash_config"]["selector_top_k"]),
                taps[0], taps[1], taps[2], taps[3], taps[4],
                fc_s2,
                0,
                fc_d, fc_s, hidden_norm, df_final_norm,
                sel_h_proj, sel_pred, sel_succ,
            )
            df_layer_records = []
            for dl in range(DF_NUM_LAYERS):
                dp = f"layers.{dl}."
                in_n = write_vram_f32(asst_reader.get(dp + "input_layernorm.weight"), add_one=False)
                pa_n = write_vram_f32(asst_reader.get(dp + "post_attention_layernorm.weight"), add_one=False)
                qn = write_vram_f32(asst_reader.get(dp + "self_attn.q_norm.weight"), add_one=False)
                kn = write_vram_f32(asst_reader.get(dp + "self_attn.k_norm.weight"), add_one=False)
                acb = write_vram_bf16(asst_reader.get(dp + "attention_conv.base_kernel"))
                acp = write_vram_bf16(asst_reader.get(dp + "attention_conv.kernel_projection.weight"))
                mcb = write_vram_bf16(asst_reader.get(dp + "mlp_conv.base_kernel"))
                mcp = write_vram_bf16(asst_reader.get(dp + "mlp_conv.kernel_projection.weight"))
                qkv_d, qkv_s, qkv_s2 = write_vram_nvfp4_concat(
                    asst_reader,
                    [dp + "self_attn.q_proj", dp + "self_attn.k_proj", dp + "self_attn.v_proj"],
                    [4096, 1024, 1024],
                    HIDDEN_SIZE,
                )
                do_d, do_s, do_s2 = write_vram_nvfp4(asst_reader, dp + "self_attn.o_proj", (HIDDEN_SIZE, 4096))
                dgu_d, dgu_s, dgu_s2 = write_vram_nvfp4_concat(
                    asst_reader,
                    [dp + "mlp.gate_proj", dp + "mlp.up_proj"],
                    [INTERMEDIATE_SIZE, INTERMEDIATE_SIZE],
                    HIDDEN_SIZE,
                )
                ddn_d, ddn_s, ddn_s2 = write_vram_nvfp4(
                    asst_reader, dp + "mlp.down_proj", (HIDDEN_SIZE, INTERMEDIATE_SIZE)
                )
                df_layer_records.append((
                    qkv_s2, do_s2, dgu_s2, ddn_s2,
                    in_n, pa_n, qn, kn,
                    acb, acp, mcb, mcp,
                    qkv_d, qkv_s, do_d, do_s, dgu_d, dgu_s, ddn_d, ddn_s,
                ))
            print(
                f"[pack] DFlash-2 done  total_vram={vram_cur / (1 << 30):.3f} GiB  "
                f"({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

        # Pad Region A end to 4 KiB
        pad4k = (4096 - (vram_cur % 4096)) % 4096
        if pad4k:
            out_f.write(b"\x00" * pad4k)
            vram_cur += pad4k
        vram_total_bytes = vram_cur

        # Optional Region B: host BF16 embed_tokens (for host-proxy compat / fast fallback)
        embed_file_off = 0
        embed_total_bytes = 0
        if not args.no_host_embed:
            print("[pack] writing Region B host BF16 embed_tokens...", flush=True)
            embed_file_off = out_f.tell()
            ew = reader.get("model.language_model.embed_tokens.weight")
            es = reader.get("model.language_model.embed_tokens.weight_scale")
            for chunk in dequant_nvfp4_to_bf16_chunks(ew, es, embed_s2):
                out_f.write(chunk)
                embed_total_bytes += len(chunk)
            assert embed_total_bytes == VOCAB_SIZE * HIDDEN_SIZE * 2

        # Pack and write header at byte 0
        hdr_buf = bytearray()
        hdr_buf += struct.pack(
            HDR_TOP_FMT,
            MODEL_MAGIC,
            MODEL_VERSION,
            flags,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            VOCAB_SIZE,
            NUM_LAYERS,
            Q_HEADS,
            KV_HEADS,
            HEAD_DIM,
            SWA_WINDOW,
            int(tc["bos_token_id"]),
            int(tc["eos_token_id"]),
            200007,  # <|eom|>
            200008,  # <|eot|>
            float(tc["rope_parameters"]["rope_theta"]),
            float(tc["qk_scale_factor"]),
            float(tc["output_multiplier"]),
            float(tc["final_logit_softcapping"]),
            float(tc["rms_norm_eps"]),
            float(tc["post_norm_eps"]),
            embed_s2,
            lm_s2,
            vram_file_off,
            vram_total_bytes,
            embed_file_off,
            embed_total_bytes,
            embed_d,
            embed_s,
            final_norm_off,
            lm_d,
            lm_s,
            0, 0, 0, 0, 0, 0, 0,
        )
        hdr_buf += struct.pack(DF_PREFIX_FMT, *df_prefix)
        for drec in df_layer_records:
            hdr_buf += struct.pack(DF_LAYER_FMT, *drec)
        for lrec in layer_records:
            hdr_buf += struct.pack(LAYER_FMT, *lrec)
        assert len(hdr_buf) == HDR_TOTAL_SIZE, f"{len(hdr_buf)} != {HDR_TOTAL_SIZE}"

        out_f.seek(0)
        out_f.write(hdr_buf)

    os.replace(tmp_out, args.out)
    reader.close()
    if asst_reader:
        asst_reader.close()

    total_sz = os.path.getsize(args.out)
    print(
        f"[pack] DONE {args.out}: file={total_sz / (1 << 30):.3f} GiB  "
        f"vram_region_a={vram_total_bytes / (1 << 30):.3f} GiB  "
        f"embed_region_b={embed_total_bytes / (1 << 30):.3f} GiB  "
        f"elapsed={time.monotonic() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
