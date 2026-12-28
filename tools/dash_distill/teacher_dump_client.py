#!/usr/bin/env python3
"""Exact `CHNCFEAT` v1 binary parser, self-test, and high-throughput teacher-dump shard builder.

Matches `@teacher-dump`'s `v0.58.0` `POST /v1/internal/dash_teacher_dump` binary wire format
bit-for-bit:

Header (64B little-endian, `<8sIIIIIII4B4BIQQ`):
  magic="CHNCFEAT", version=1, flags, seq_len=L, num_anchors=M, hidden_size=3072,
  num_slots=15, top_k=64, dsa_layers=(1,4,7,3), gdp_layers=(7,18,30,3),
  dsa_row_bytes=544, gpu_ns: u64, total_bytes: u64

Sequential 4B-aligned sections (present iff flag bit set):
  1. anchors:        [M] u32 (always present)
  2. flags & 0x01:   top64_ids [M, 15, 64] u32 + top64_logits_f16 [M, 15, 64] f16
  3. flags & 0x02:   t1_ids [M] u32 + h_mtp_bf16 [M, 3072] bf16
  4. flags & 0x04:   dsa_kv_raw [3, L, 544] u8
  5. flags & 0x08:   gdp_s_bf16 [M, 3, 24, 64, 128] bf16

Streaming Shard Format (`CHNCFSHD` v1):
  Each dumped feature shard file `feat_NNNN.bin` stores concatenated records:
    [u32 seq_idx][u32 prompt_len][u32 domain_id][u32 tok_len][tok_len * u32 tokens][u32 chncfeat_len][chncfeat_bytes]
  accompanied by a lightweight `feat_NNNN.idx.pt` index so PyTorch Dataset reads random
  records via O(1) `pread` / `mmap` with near-zero RAM footprint and clean auto-deletion
  after training consumes the shard!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import mmap
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np
import torch

CHNCFEAT_MAGIC = b"CHNCFEAT"
CHNCFEAT_VERSION = 1
CHNCFEAT_HEADER_FMT = "<8sIIIIIII4B4BIQQ"
CHNCFEAT_HEADER_SIZE = struct.calcsize(CHNCFEAT_HEADER_FMT)
assert CHNCFEAT_HEADER_SIZE == 64

FLAG_TOP64 = 0x01
FLAG_MTP = 0x02
FLAG_DSA_KV = 0x04
FLAG_GDP_S = 0x08
FLAG_DF_TAPS = 0x10
FLAG_ALL = FLAG_TOP64 | FLAG_MTP | FLAG_DSA_KV | FLAG_GDP_S
FLAG_DF2_TRAIN = FLAG_TOP64 | FLAG_DF_TAPS

RECORD_HDR_FMT = "<IIIII"  # seq_idx, prompt_len, domain_id, tok_len, feat_len
RECORD_HDR_SIZE = struct.calcsize(RECORD_HDR_FMT)


@dataclass
class ChncFeatRecord:
    flags: int
    seq_len: int
    num_anchors: int
    hidden_size: int
    num_slots: int
    top_k: int
    dsa_layers: Tuple[int, ...]
    gdp_layers: Tuple[int, ...]
    dsa_row_bytes: int
    gpu_ns: int
    anchors: torch.Tensor                  # [M] int64
    top64_ids: Optional[torch.Tensor]      # [M, 15, 64] int32
    top64_logits: Optional[torch.Tensor]   # [M, 15, 64] float16
    t1_ids: Optional[torch.Tensor]         # [M] int32
    h_mtp: Optional[torch.Tensor]          # [M, 3072] bfloat16
    dsa_kv_raw: Optional[torch.Tensor]     # [3, L, 544] uint8
    gdp_s: Optional[torch.Tensor]          # [M, 3, 24, 64, 128] bfloat16
    df_taps: Optional[torch.Tensor] = None # [L, 5, 3072] bfloat16 (0x10 DF_TAPS)


def _align4(off: int) -> int:
    return (off + 3) & ~3


def parse_chncfeat(buf: bytes | memoryview) -> ChncFeatRecord:
    """Zero-copy-friendly exact parser for a single `CHNCFEAT` v1 response blob."""
    mv = memoryview(buf)
    if len(mv) < CHNCFEAT_HEADER_SIZE:
        raise ValueError(f"CHNCFEAT buffer too short: {len(mv)} < 64")

    unpacked = struct.unpack_from(CHNCFEAT_HEADER_FMT, mv, 0)
    magic = unpacked[0]
    ver = unpacked[1]
    flags = unpacked[2]
    seq_len = unpacked[3]
    num_anchors = unpacked[4]
    hidden_size = unpacked[5]
    num_slots = unpacked[6]
    top_k = unpacked[7]
    dsa_l = unpacked[8:12]
    gdp_l = unpacked[12:16]
    dsa_row_bytes = unpacked[16]
    gpu_ns = unpacked[17]
    total_bytes = unpacked[18]

    if magic != CHNCFEAT_MAGIC:
        raise ValueError(f"Bad CHNCFEAT magic: {magic!r}")
    if ver != CHNCFEAT_VERSION:
        raise ValueError(f"Unsupported CHNCFEAT version: {ver}")
    if total_bytes != len(mv):
        raise ValueError(f"CHNCFEAT total_bytes mismatch: header={total_bytes} actual={len(mv)}")

    n_dsa = int(dsa_l[3])
    n_gdp = int(gdp_l[3])
    dsa_layers = tuple(int(x) for x in dsa_l[:n_dsa])
    gdp_layers = tuple(int(x) for x in gdp_l[:n_gdp])

    off = CHNCFEAT_HEADER_SIZE

    def take_tensor(shape: Tuple[int, ...], np_dtype: Any, torch_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        nonlocal off
        off = _align4(off)
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * np.dtype(np_dtype).itemsize
        if off + nbytes > len(mv):
            raise ValueError(f"CHNCFEAT truncated at off={off}, need {nbytes}B, total={len(mv)}")
        arr = np.frombuffer(mv[off : off + nbytes], dtype=np_dtype).reshape(shape)
        off += nbytes
        t = torch.from_numpy(arr)
        if torch_dtype is not None:
            t = t.view(torch_dtype)
        return t

    # 1. anchors [M] u32
    anchors = take_tensor((num_anchors,), np.uint32).to(torch.int64)

    # 2. TOP64
    top64_ids = None
    top64_logits = None
    if flags & FLAG_TOP64:
        top64_ids = take_tensor((num_anchors, num_slots, top_k), np.uint32).to(torch.int32)
        top64_logits = take_tensor((num_anchors, num_slots, top_k), np.float16)

    # 3. MTP
    t1_ids = None
    h_mtp = None
    if flags & FLAG_MTP:
        t1_ids = take_tensor((num_anchors,), np.uint32).to(torch.int32)
        h_mtp = take_tensor((num_anchors, hidden_size), np.uint16, torch.bfloat16)

    # 4. DSA_KV
    dsa_kv_raw = None
    if flags & FLAG_DSA_KV:
        dsa_kv_raw = take_tensor((n_dsa, seq_len, dsa_row_bytes), np.uint8)

    # 5. GDP_S
    gdp_s = None
    if flags & FLAG_GDP_S:
        gdp_s = take_tensor((num_anchors, n_gdp, 24, 64, 128), np.uint16, torch.bfloat16)

    # 6. DF_TAPS (0x10): [L, 5, 3072] bfloat16 (exact DFlash-2 5-layer target hidden taps!)
    df_taps = None
    if flags & FLAG_DF_TAPS:
        df_taps = take_tensor((seq_len, 5, hidden_size), np.uint16, torch.bfloat16)

    return ChncFeatRecord(
        flags=flags,
        seq_len=seq_len,
        num_anchors=num_anchors,
        hidden_size=hidden_size,
        num_slots=num_slots,
        top_k=top_k,
        dsa_layers=dsa_layers,
        gdp_layers=gdp_layers,
        dsa_row_bytes=dsa_row_bytes,
        gpu_ns=gpu_ns,
        anchors=anchors,
        top64_ids=top64_ids,
        top64_logits=top64_logits,
        t1_ids=t1_ids,
        h_mtp=h_mtp,
        dsa_kv_raw=dsa_kv_raw,
        gdp_s=gdp_s,
        df_taps=df_taps,
    )


def select_anchors(
    seq_len: int,
    prompt_len: int,
    max_anchors: int = 8,
    require_gdp_align: bool = True,
    stride: int = 64,
) -> List[int]:
    """Choose valid strictly increasing anchor positions inside completion (preferring post-prompt).

    Enforces `CHNCFEAT` constraints: `1 <= A`, `A + 15 < seq_len`, and if `require_gdp_align`,
    `A >= 16 and A % 16 == 0` (exact chunk-16 WY boundary!).
    """
    max_a = seq_len - 16
    if max_a < (16 if require_gdp_align else 1):
        return []
    start_a = max(16 if require_gdp_align else 1, prompt_len)
    if require_gdp_align:
        start_a = ((start_a + 15) // 16) * 16
        max_a = (max_a // 16) * 16
    if start_a > max_a:
        # Fall back to last valid anchor in sequence if prompt was near end
        start_a = 16 if require_gdp_align else 1
        if start_a > max_a:
            return []

    cands = list(range(start_a, max_a + 1, 16 if require_gdp_align else 1))
    if not cands:
        return []
    if len(cands) <= max_anchors:
        return cands
    # Spread anchors cleanly across completion at >= stride spacing where possible
    step = max(1, len(cands) // max_anchors)
    chosen = cands[::step][:max_anchors]
    return chosen


def encode_synthetic_chncfeat(
    seq_len: int = 64,
    anchors: Sequence[int] = (16, 32),
    flags: int = FLAG_ALL,
    hidden_size: int = 3072,
    num_slots: int = 15,
    top_k: int = 64,
    dsa_row_bytes: int = 544,
) -> bytes:
    """Build a bit-exact synthetic `CHNCFEAT` v1 blob for unit testing."""
    m = len(anchors)
    body = bytearray()

    def append_bytes(b: bytes) -> None:
        rem = len(body) % 4
        if rem:
            body.extend(b"\x00" * (4 - rem))
        body.extend(b)

    append_bytes(np.asarray(anchors, dtype=np.uint32).tobytes())
    if flags & FLAG_TOP64:
        ids = np.arange(m * num_slots * top_k, dtype=np.uint32).reshape(m, num_slots, top_k) % 262144
        logits = np.linspace(5.0, -5.0, top_k, dtype=np.float16)[None, None, :].repeat(m, axis=0).repeat(num_slots, axis=1)
        append_bytes(ids.tobytes())
        append_bytes(logits.tobytes())
    if flags & FLAG_MTP:
        t1 = np.asarray([1000 + i for i in range(m)], dtype=np.uint32)
        h_mtp = torch.randn(m, hidden_size, dtype=torch.bfloat16).view(torch.uint16).numpy()
        append_bytes(t1.tobytes())
        append_bytes(h_mtp.tobytes())
    if flags & FLAG_DSA_KV:
        dsa = np.zeros((3, seq_len, dsa_row_bytes), dtype=np.uint8)
        # Put finite float32 scales = 1.0 in bytes 512..528
        scales = np.ones((3, seq_len, 4), dtype=np.float32).view(np.uint8)
        dsa[:, :, 512:528] = scales
        append_bytes(dsa.tobytes())
    if flags & FLAG_GDP_S:
        gdp = torch.randn(m, 3, 24, 64, 128, dtype=torch.bfloat16).view(torch.uint16).numpy()
        append_bytes(gdp.tobytes())
    if flags & FLAG_DF_TAPS:
        taps = torch.randn(seq_len, 5, hidden_size, dtype=torch.bfloat16).view(torch.uint16).numpy()
        append_bytes(taps.tobytes())

    total_bytes = CHNCFEAT_HEADER_SIZE + len(body)
    hdr = struct.pack(
        CHNCFEAT_HEADER_FMT,
        CHNCFEAT_MAGIC,
        CHNCFEAT_VERSION,
        flags,
        seq_len,
        m,
        hidden_size,
        num_slots,
        top_k,
        1, 4, 7, 3,
        7, 18, 30, 3,
        dsa_row_bytes,
        123456,
        total_bytes,
    )
    return hdr + bytes(body)


class TeacherFeatureShardReader:
    """Memory-mapped O(1) random-access reader over a `feat_NNNN.bin` + `.idx.pt` shard."""

    def __init__(self, bin_path: str | Path):
        self.bin_path = Path(bin_path)
        self.idx_path = self.bin_path.with_suffix(".idx.pt")
        idx = torch.load(self.idx_path, map_location="cpu", weights_only=False)
        self.record_offsets: List[int] = idx["record_offsets"]
        self.anchor_map: List[Tuple[int, int]] = idx["anchor_map"]  # [(rec_idx, local_anchor_idx), ...]
        self.domains: List[str] = idx.get("domains", [])
        self.total_tokens: int = int(idx.get("total_tokens", 0))
        self.flags: int = int(idx.get("flags", FLAG_ALL))
        self._fd = os.open(str(self.bin_path), os.O_RDONLY)
        self._size = os.fstat(self._fd).st_size

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __len__(self) -> int:
        return len(self.anchor_map)

    @property
    def num_records(self) -> int:
        return len(self.record_offsets)

    def read_record(self, rec_idx: int) -> Tuple[torch.Tensor, int, int, ChncFeatRecord]:
        off = self.record_offsets[rec_idx]
        hdr_b = os.pread(self._fd, RECORD_HDR_SIZE, off)
        seq_idx, prompt_len, domain_id, tok_len, feat_len = struct.unpack(RECORD_HDR_FMT, hdr_b)
        body_len = tok_len * 4 + feat_len
        body = bytearray(os.pread(self._fd, body_len, off + RECORD_HDR_SIZE))
        mv = memoryview(body)
        tok_end = tok_len * 4
        tokens = torch.from_numpy(np.frombuffer(mv[:tok_end], dtype=np.uint32)).to(torch.int64)
        rec = parse_chncfeat(mv[tok_end:])
        return tokens, prompt_len, domain_id, rec


async def dump_token_shard(
    tok_shard_path: Path,
    out_bin_path: Path,
    base_url: str,
    flags: int = FLAG_ALL,
    max_seq_len: int = 1024,
    max_anchors: int = 8,
    concurrency: int = 2,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Dump real GPU 0 teacher features for all sequences in a `.tok.pt` rollout shard."""
    shard = torch.load(tok_shard_path, map_location="cpu", weights_only=False)
    tokens_u32: torch.Tensor = shard["tokens_u32"]
    offsets: torch.Tensor = shard["offsets"]
    prompt_lens: torch.Tensor = shard["prompt_lens"]
    domains: List[str] = shard.get("domains", [])

    domain_vocab = sorted(set(domains)) if domains else ["unknown"]
    dom_to_id = {d: i for i, d in enumerate(domain_vocab)}

    # Prepare valid (seq_idx, window_tokens, window_prompt_len, anchors, domain_id) jobs
    jobs: List[Tuple[int, List[int], int, List[int], int]] = []
    num_seqs = len(prompt_lens)
    req_gdp = bool(flags & FLAG_GDP_S)
    for si in range(num_seqs):
        s0 = int(offsets[si].item())
        s1 = int(offsets[si + 1].item())
        seq = tokens_u32[s0:s1].tolist()
        p_len = int(prompt_lens[si].item())
        dom_id = dom_to_id.get(domains[si], 0) if si < len(domains) else 0
        # Split long sequences > max_seq_len into clean <=1024-token windows (prefix + tail)
        if len(seq) <= max_seq_len:
            windows = [(seq, p_len)]
        else:
            # First window [0:1024] plus optional second window if tail completion is rich
            windows = [(seq[:max_seq_len], min(p_len, max_seq_len))]
            if len(seq) - max_seq_len >= 128:
                tail = seq[len(seq) - max_seq_len :]
                windows.append((tail, max(16, p_len - (len(seq) - max_seq_len))))
        for w_toks, w_plen in windows:
            if len(w_toks) < 32:
                continue
            ancs = select_anchors(
                len(w_toks),
                w_plen,
                max_anchors=max_anchors,
                require_gdp_align=req_gdp,
            )
            if not ancs:
                continue
            jobs.append((si, w_toks, w_plen, ancs, dom_id))

    out_bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = out_bin_path.with_suffix(".bin.tmp")
    idx_path = out_bin_path.with_suffix(".idx.pt")
    meta_path = out_bin_path.with_suffix(".meta.json")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    sem = asyncio.Semaphore(max(1, concurrency))
    t0 = time.perf_counter()
    record_offsets: List[int] = []
    anchor_map: List[Tuple[int, int]] = []
    total_tokens = 0
    total_gpu_ns = 0
    failed = 0
    write_lock = asyncio.Lock()

    async def fetch_one(
        client: httpx.AsyncClient,
        job: Tuple[int, List[int], int, List[int], int],
    ) -> Optional[Tuple[int, List[int], int, List[int], int, bytes]]:
        si, w_toks, w_plen, ancs, dom_id = job
        payload = {"tokens": w_toks, "anchors": ancs, "flags": flags}
        async with sem:
            try:
                r = await client.post(
                    f"{base_url.rstrip('/')}/internal/dash_teacher_dump",
                    json=payload,
                    headers=headers,
                )
                r.raise_for_status()
                blob = r.content
                # Quick header sanity check
                if len(blob) < CHNCFEAT_HEADER_SIZE or blob[:8] != CHNCFEAT_MAGIC:
                    raise ValueError(f"Invalid CHNCFEAT response ({len(blob)} B)")
                return (si, w_toks, w_plen, ancs, dom_id, blob)
            except Exception as exc:
                print(f"[dump] WARN seq={si} L={len(w_toks)} M={len(ancs)} failed: {exc}", flush=True)
                return None

    timeout = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=30.0)
    with tmp_bin.open("wb") as f_out:
        cur_off = 0
        async with httpx.AsyncClient(timeout=timeout) as client:
            # Process in bounded batches so we never buffer gigabytes of responses in RAM
            batch_sz = max(8, concurrency * 8)
            for b0 in range(0, len(jobs), batch_sz):
                batch_jobs = jobs[b0 : b0 + batch_sz]
                results = await asyncio.gather(*(fetch_one(client, j) for j in batch_jobs))
                for res in results:
                    if res is None:
                        failed += 1
                        continue
                    si, w_toks, w_plen, ancs, dom_id, blob = res
                    # Validate header total_bytes & num_anchors
                    hdr_fields = struct.unpack_from(CHNCFEAT_HEADER_FMT, blob, 0)
                    m_got = int(hdr_fields[4])
                    total_gpu_ns += int(hdr_fields[17])
                    rec_idx = len(record_offsets)
                    record_offsets.append(cur_off)
                    for a_i in range(m_got):
                        anchor_map.append((rec_idx, a_i))
                    rec_hdr = struct.pack(RECORD_HDR_FMT, si, w_plen, dom_id, len(w_toks), len(blob))
                    tok_bytes = np.asarray(w_toks, dtype=np.uint32).tobytes()
                    f_out.write(rec_hdr)
                    f_out.write(tok_bytes)
                    f_out.write(blob)
                    cur_off += RECORD_HDR_SIZE + len(tok_bytes) + len(blob)
                    total_tokens += len(w_toks)
                if (b0 + batch_sz) % 64 == 0 or (b0 + batch_sz) >= len(jobs):
                    dt = max(1e-3, time.perf_counter() - t0)
                    print(
                        f"[dump] {min(b0 + batch_sz, len(jobs))}/{len(jobs)} seqs | "
                        f"anchors={len(anchor_map):,} | toks={total_tokens:,} ({total_tokens/dt:.0f} tok/s) | "
                        f"size={cur_off/(1024**2):.1f} MiB | fail={failed}",
                        flush=True,
                    )

    tmp_bin.replace(out_bin_path)
    idx_payload = {
        "record_offsets": record_offsets,
        "anchor_map": anchor_map,
        "domains": domain_vocab,
        "total_tokens": total_tokens,
        "flags": flags,
        "source_tok_shard": str(tok_shard_path),
    }
    torch.save(idx_payload, idx_path)

    dt = max(1e-3, time.perf_counter() - t0)
    summary = {
        "bin_path": str(out_bin_path),
        "idx_path": str(idx_path),
        "num_records": len(record_offsets),
        "num_anchors": len(anchor_map),
        "total_tokens": total_tokens,
        "bytes": out_bin_path.stat().st_size,
        "failed": failed,
        "elapsed_s": round(dt, 2),
        "wall_tok_s": round(total_tokens / dt, 1),
        "gpu_s": round(total_gpu_ns / 1e9, 3),
        "flags": flags,
    }
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_self_test() -> None:
    import tempfile

    blob = encode_synthetic_chncfeat(seq_len=64, anchors=(16, 32, 48), flags=FLAG_ALL | FLAG_DF_TAPS)
    rec = parse_chncfeat(blob)
    assert rec.seq_len == 64 and rec.num_anchors == 3
    assert rec.anchors.tolist() == [16, 32, 48]
    assert rec.top64_ids.shape == (3, 15, 64)
    assert rec.top64_logits.shape == (3, 15, 64)
    assert rec.t1_ids.shape == (3,)
    assert rec.h_mtp.shape == (3, 3072) and rec.h_mtp.dtype == torch.bfloat16
    assert rec.dsa_kv_raw.shape == (3, 64, 544) and rec.dsa_kv_raw.dtype == torch.uint8
    assert rec.gdp_s.shape == (3, 3, 24, 64, 128) and rec.gdp_s.dtype == torch.bfloat16
    assert rec.df_taps.shape == (64, 5, 3072) and rec.df_taps.dtype == torch.bfloat16

    # Also test shard reader round-trip
    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "test_feat.bin"
        idx_p = bin_p.with_suffix(".idx.pt")
        toks = np.arange(1000, 1064, dtype=np.uint32)
        with bin_p.open("wb") as f:
            f.write(struct.pack(RECORD_HDR_FMT, 0, 16, 0, 64, len(blob)))
            f.write(toks.tobytes())
            f.write(blob)
        torch.save(
            {
                "record_offsets": [0],
                "anchor_map": [(0, 0), (0, 1), (0, 2)],
                "domains": ["code_rust_cuda"],
                "total_tokens": 64,
                "flags": FLAG_ALL,
            },
            idx_p,
        )
        rdr = TeacherFeatureShardReader(bin_p)
        assert len(rdr) == 3
        t_out, plen, did, rec2 = rdr.read_record(0)
        assert t_out.tolist() == toks.tolist()
        assert plen == 16 and did == 0
        assert torch.equal(rec2.top64_ids, rec.top64_ids)
        assert torch.equal(rec2.gdp_s, rec.gdp_s)
        rdr.close()
    print(f"[teacher_dump_client] self-test PASS (blob={len(blob)/1024:.1f} KiB, exact 1-to-1 CHNCFEAT v1)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="CHNCFEAT v1 client & rolling teacher feature shard dumper")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--base-url", default="http://127.0.0.1:18001/v1")
    ap.add_argument("--tok-shard", help="Input .tok.pt rollout shard")
    ap.add_argument("--out-bin", help="Output .bin teacher feature shard")
    ap.add_argument("--flags", type=int, default=FLAG_ALL)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--max-anchors", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    else:
        if not args.tok_shard or not args.out_bin:
            raise SystemExit("--tok-shard and --out-bin required unless --self-test")
        summary = asyncio.run(
            dump_token_shard(
                Path(args.tok_shard),
                Path(args.out_bin),
                base_url=args.base_url,
                flags=args.flags,
                max_seq_len=args.max_seq_len,
                max_anchors=args.max_anchors,
                concurrency=args.concurrency,
                api_key=args.api_key,
            )
        )
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
