#!/usr/bin/env python3
"""Pack mistralai/NemoChonk-Nano-95B-A7B-Preview into CHNC4MX4 v1 .chaosbin.

Layout (256-byte aligned throughout):
  [0 .. 16384]                 NemoChonkHeader (CHNC4MX4 v1, 40 blocks)
  [vram_file_off .. +vram_len] Region A (GDDR7 weights: native MXFP4 experts + BF16 mats + FP32 vecs + BF16 lm_head)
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

MODEL_MAGIC = b"CHNC4MX4"
MODEL_VERSION = 1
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


def bf16_bytes_to_f32_bytes(raw: bytes) -> bytes:
    """Convert raw little-endian BF16 bytes to FP32 bytes (zero external deps)."""
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    u32s = [u << 16 for u in u16s]
    return struct.pack(f"<{n}I", *u32s)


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
                    b["wq"] = reg_a.append(idx.read_raw(a + "wq.weight", "BF16", [3072, HIDDEN_SIZE]))
                    b["wk"] = reg_a.append(idx.read_raw(a + "wk.weight", "BF16", [9216, HIDDEN_SIZE]))
                    b["wv"] = reg_a.append(idx.read_raw(a + "wv.weight", "BF16", [4608, HIDDEN_SIZE]))
                    b["wo"] = reg_a.append(idx.read_raw(a + "wo.weight", "BF16", [HIDDEN_SIZE, 1536]))
                    b["wo_gate"] = reg_a.append(idx.read_raw(a + "wo_gate.weight", "BF16", [1536, HIDDEN_SIZE]))
                    b["w_beta"] = reg_a.append(idx.read_raw(a + "w_beta.weight", "BF16", [72, HIDDEN_SIZE]))
                    b["w_decay"] = reg_a.append(idx.read_raw(a + "w_decay.weight", "BF16", [24, HIDDEN_SIZE]))
                    b["q_conv1d"] = reg_a.append(idx.read_f32_vec(a + "q_conv1d.weight", [3072, 4]))
                    b["k_conv1d"] = reg_a.append(idx.read_f32_vec(a + "k_conv1d.weight", [9216, 4]))
                    b["v_conv1d"] = reg_a.append(idx.read_f32_vec(a + "v_conv1d.weight", [4608, 4]))
                    b["a_log"] = reg_a.append(idx.read_f32_vec(a + "decay.A_log", [24]))
                    b["dt_bias"] = reg_a.append(idx.read_f32_vec(a + "decay.dt_bias", [24]))
                    b["o_norm"] = reg_a.append(idx.read_f32_vec(a + "o_norm.weight", [1536]))
                else:
                    b["wq"] = reg_a.append(idx.read_raw(a + "wq.weight", "BF16", [4096, HIDDEN_SIZE]))
                    b["wk"] = reg_a.append(idx.read_raw(a + "wk.weight", "BF16", [256, HIDDEN_SIZE]))
                    b["wv"] = reg_a.append(idx.read_raw(a + "wv.weight", "BF16", [256, HIDDEN_SIZE]))
                    b["wo"] = reg_a.append(idx.read_raw(a + "wo.weight", "BF16", [HIDDEN_SIZE, 4096]))
                    j = a + "indexer."
                    b["idx_wq_b"] = reg_a.append(idx.read_raw(j + "wq_b.weight", "BF16", [512, HIDDEN_SIZE]))
                    b["idx_wk"] = reg_a.append(idx.read_raw(j + "wk.weight", "BF16", [128, HIDDEN_SIZE]))
                    b["idx_weights_proj"] = reg_a.append(idx.read_raw(j + "weights_proj.weight", "BF16", [4, HIDDEN_SIZE]))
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
                        b["ffn_w1"] = reg_a.append(idx.read_raw(fp + "ffn.ffn.w1.weight", "BF16", [DENSE_INTER, HIDDEN_SIZE]))
                        b["ffn_w2"] = reg_a.append(idx.read_raw(fp + "ffn.ffn.w2.weight", "BF16", [HIDDEN_SIZE, DENSE_INTER]))
                    else:
                        b["ffn_w1"] = reg_a.append(idx.read_raw(fp + "shared_experts.w1.weight", "BF16", [EXPERT_INTER, HIDDEN_SIZE]))
                        b["ffn_w2"] = reg_a.append(idx.read_raw(fp + "shared_experts.w2.weight", "BF16", [HIDDEN_SIZE, EXPERT_INTER]))
                        b["sc_read_logit"] = reg_a.append(idx.read_f32_vec(p + "shortcut_moe_reader.read_logit", [3]))
                        b["sc_norm"] = reg_a.append(idx.read_f32_vec(p + "shortcut_moe_pre_norm.weight", [HIDDEN_SIZE]))
                        b["router_w"] = reg_a.append(idx.read_raw(p + "gate.weight", "BF16", [NUM_EXPERTS, HIDDEN_SIZE]))
                        b["router_bias"] = reg_a.append(idx.read_f32_vec(p + "router_biases", [NUM_EXPERTS]))
                        b["down_proj"] = reg_a.append(idx.read_raw(p + "routed_expert_down_proj.weight", "BF16", [EXPERT_LATENT, HIDDEN_SIZE]))
                        b["up_proj"] = reg_a.append(idx.read_raw(p + "routed_expert_up_proj.weight", "BF16", [HIDDEN_SIZE, EXPERT_LATENT]))
                        b["latent_norm"] = reg_a.append(idx.read_f32_vec(p + "routed_expert_norm.weight", [EXPERT_LATENT]))
                        exp_base = reg_a.begin_aligned()
                        b["experts_off"] = exp_base
                        for e in range(NUM_EXPERTS):
                            ep = f"{p}experts.{e}."
                            w1_d = idx.read_raw(ep + "w1.weight", "U8", [EXPERT_INTER, EXPERT_LATENT // 2])
                            w1_s = idx.read_raw(ep + "w1.weight_scale", "U8", [EXPERT_INTER, EXPERT_LATENT // 32])
                            w2_d = idx.read_raw(ep + "w2.weight", "U8", [EXPERT_LATENT, EXPERT_INTER // 2])
                            w2_s = idx.read_raw(ep + "w2.weight_scale", "U8", [EXPERT_LATENT, EXPERT_INTER // 32])
                            chunk = w1_d + w1_s + w2_d + w2_s
                            assert len(chunk) == EXPERT_STRIDE
                            reg_a.write_raw_unpadded(chunk)

                blocks.append(b)
                print(
                    f"[pack] block {len(blocks):2d}/{NUM_BLOCKS} (sublayer {sub_i:2d}, "
                    f"{'GDP' if is_gdp else 'DSA'}, ffn={ffn_kind})  "
                    f"RegionA={reg_a.cursor / (1024**3):.2f} GiB",
                    flush=True,
                )

            assert len(blocks) == NUM_BLOCKS and gdp_i == NUM_GDP and dsa_i == NUM_DSA

            readout_logit_off = reg_a.append(idx.read_f32_vec("wide_residual_readout.read_logit", [3]))
            final_norm_off = reg_a.append(idx.read_f32_vec("norm.weight", [HIDDEN_SIZE]))
            lm_head_off = reg_a.append(idx.read_raw("output.weight", "BF16", [VOCAB_SIZE, HIDDEN_SIZE]))
            vram_total_bytes = reg_a.finish_aligned()

            # Region B: host-mmapped tok_embeddings.weight (BF16 [262144, 3072])
            embed_file_off = HEADER_PAD_SIZE + vram_total_bytes
            out_f.seek(embed_file_off)
            emb_raw = idx.read_raw("tok_embeddings.weight", "BF16", [VOCAB_SIZE, HIDDEN_SIZE])
            out_f.write(emb_raw)
            embed_total_bytes = len(emb_raw)

            # Write NemoChonkHeader at file offset 0
            hdr_fixed = struct.pack(
                "<8s15If12Q",
                MODEL_MAGIC,
                MODEL_VERSION,
                0,  # flags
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
            hdr_blocks = b"".join(pack_block_struct(b) for b in blocks)
            hdr_bytes = hdr_fixed + hdr_blocks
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
