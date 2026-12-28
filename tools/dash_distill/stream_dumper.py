#!/usr/bin/env python3
"""Continuous rolling-shard teacher feature dumper with `< 100 GiB` disk backpressure.

Watches `--rollouts-dir` for completed `rollout_NNNN.tok.pt` shards, calls `gpu02`'s
`/v1/internal/dash_teacher_dump` (`CHNCFEAT` v1) to produce `feat_NNNN.bin` + `.idx.pt`
in `--shards-dir`, tracks a persistent `dumped_shards.json` cursor so already-dumped
rollout shards are never re-dumped, and pauses automatically if `>= --max-pending-shards`
unconsumed `.bin` shards exist on disk (keeping active disk strictly `< 100 GiB` across
all 150M tokens!).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Set

try:
    from .teacher_dump_client import FLAG_ALL, dump_token_shard
except ImportError:
    from teacher_dump_client import FLAG_ALL, dump_token_shard


def load_cursor(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    try:
        return set(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return set()


def save_cursor(path: Path, done: Set[str]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sorted(done), indent=2), encoding="utf-8")
    tmp.replace(path)


async def run_stream_dumper(args: argparse.Namespace) -> None:
    rollouts_dir = Path(args.rollouts_dir)
    shards_dir = Path(args.shards_dir)
    shards_dir.mkdir(parents=True, exist_ok=True)
    cursor_path = shards_dir / "dumped_shards.json"
    done = load_cursor(cursor_path)

    # 1. Optional permanent validation shard dump first (one-shot if not already dumped)
    if args.val_tok_shard and args.val_out_bin:
        val_tok = Path(args.val_tok_shard)
        val_bin = Path(args.val_out_bin)
        if val_tok.exists() and not (val_bin.exists() and val_bin.with_suffix(".idx.pt").exists()):
            print(f"[stream-dumper] dumping permanent held-out val shard {val_tok.name} -> {val_bin}", flush=True)
            v_sum = await dump_token_shard(
                val_tok,
                val_bin,
                base_url=args.base_url,
                flags=args.flags,
                max_seq_len=args.max_seq_len,
                max_anchors=args.val_max_anchors,
                concurrency=args.concurrency,
                api_key=args.api_key,
            )
            print(f"[stream-dumper] VAL DUMP DONE: {json.dumps(v_sum)}", flush=True)

    # 2. Continuous rolling training shards
    while True:
        # Enforce strict < 100 GiB disk budget via pending shard count cap
        pending_bins = list(shards_dir.glob("feat_*.bin"))
        pending_gb = sum(p.stat().st_size for p in pending_bins) / (1024**3)
        if len(pending_bins) >= args.max_pending_shards or pending_gb >= args.max_pending_gb:
            print(
                f"[stream-dumper] backpressure: {len(pending_bins)} pending shards ({pending_gb:.1f} GiB) — sleeping 15s",
                flush=True,
            )
            await asyncio.sleep(15.0)
            continue

        tok_shards = sorted(rollouts_dir.glob(f"{args.prefix}_*.tok.pt"))
        todo = [p for p in tok_shards if p.name not in done]
        if not todo:
            if not args.watch:
                print("[stream-dumper] all rollout shards dumped; exiting.", flush=True)
                return
            await asyncio.sleep(args.poll_interval)
            continue

        for tok_p in todo:
            # Re-check backpressure before each shard
            pending_bins = list(shards_dir.glob("feat_*.bin"))
            pending_gb = sum(p.stat().st_size for p in pending_bins) / (1024**3)
            if len(pending_bins) >= args.max_pending_shards or pending_gb >= args.max_pending_gb:
                break

            stem = tok_p.name.replace(".tok.pt", "")
            out_bin = shards_dir / f"feat_{stem}.bin"
            print(f"[stream-dumper] dumping {tok_p.name} -> {out_bin.name}", flush=True)
            try:
                summary = await dump_token_shard(
                    tok_p,
                    out_bin,
                    base_url=args.base_url,
                    flags=args.flags,
                    max_seq_len=args.max_seq_len,
                    max_anchors=args.max_anchors,
                    concurrency=args.concurrency,
                    api_key=args.api_key,
                )
                print(
                    f"[stream-dumper] DONE {out_bin.name}: anchors={summary['num_anchors']:,} "
                    f"toks={summary['total_tokens']:,} size={summary['bytes']/(1024**3):.2f}GiB "
                    f"rate={summary['wall_tok_s']:.0f}tok/s",
                    flush=True,
                )
                if summary["num_anchors"] > 0:
                    done.add(tok_p.name)
                    save_cursor(cursor_path, done)
            except Exception as exc:
                print(f"[stream-dumper] ERROR dumping {tok_p.name}: {exc} (retrying in 10s)", flush=True)
                await asyncio.sleep(10.0)
                break


def main() -> None:
    ap = argparse.ArgumentParser(description="Rolling-shard CHNCFEAT v1 teacher dumper with disk backpressure")
    ap.add_argument("--base-url", default="http://127.0.0.1:18001/v1")
    ap.add_argument("--rollouts-dir", default="/var/tmp/dash-overnight/rollouts")
    ap.add_argument("--shards-dir", default="/var/tmp/dash-overnight/shards")
    ap.add_argument("--prefix", default="rollout")
    ap.add_argument("--val-tok-shard", default="/var/tmp/dash-overnight/val/val_0000.tok.pt")
    ap.add_argument("--val-out-bin", default="/var/tmp/dash-overnight/val/val_feat.bin")
    ap.add_argument("--val-max-anchors", type=int, default=8)
    ap.add_argument("--flags", type=int, default=FLAG_ALL)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--max-anchors", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-pending-shards", type=int, default=4)
    ap.add_argument("--max-pending-gb", type=float, default=65.0)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--poll-interval", type=float, default=10.0)
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    asyncio.run(run_stream_dumper(args))


if __name__ == "__main__":
    main()
