#!/usr/bin/env python3
"""Zero-contention alternating Tier C (150M-token) local collector + CHNCFEAT v1 dumper.

Because `gpu02`'s `/v1/internal/dash_teacher_dump` requires `active.is_empty()`, this
orchestrator alternates cleanly per `1M`-token shard:
  1. Collect `1M` fresh on-policy Heretic rollout tokens at `conc=8` (~8.5 min -> `rollout_NNNN.tok.pt`)
  2. Immediately dump `CHNCFEAT` v1 teacher features at `~11,350 tok/s` wall (~88s -> `feat_rollout_NNNN.bin`)
  3. Respect `< 65 GiB` pending feature shard backpressure while `train_dash.py --watch --delete-consumed`
     trains continuously in parallel on `sub05`!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Set

try:
    from .teacher_dump_client import FLAG_ALL, dump_token_shard
except ImportError:
    from teacher_dump_client import FLAG_ALL, dump_token_shard


def load_json_set(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    try:
        return set(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return set()


def save_json_set(path: Path, s: Set[str]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sorted(s), indent=2), encoding="utf-8")
    tmp.replace(path)


def current_rollout_tokens(rollouts_dir: Path, prefix: str) -> int:
    tot = 0
    for p in sorted(rollouts_dir.glob(f"{prefix}_*.tok.pt")):
        mp = p.with_suffix(".json")
        if mp.exists():
            tot += int(json.loads(mp.read_text(encoding="utf-8")).get("total_tokens", 0))
    return tot


async def run_pipeline(args: argparse.Namespace) -> None:
    rollouts_dir = Path(args.rollouts_dir)
    shards_dir = Path(args.shards_dir)
    rollouts_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)
    dumped_cursor = shards_dir / "dumped_shards.json"
    dumped = load_json_set(dumped_cursor)

    collect_script = Path(__file__).resolve().parent / "collect_rollouts.py"

    last_quiet_log = 0.0
    inter_dir = Path(args.interleave_rollouts_dir) if args.interleave_rollouts_dir else None
    while True:
        # 1. Build ordered undumped rollout list (optionally alternating primary + secondary rollouts 50/50)
        primary_shards = [
            p for p in sorted(rollouts_dir.glob(f"{args.prefix}_*.tok.pt"))
            if p.name not in dumped
        ]
        if inter_dir is not None and inter_dir.exists():
            sec_all = sorted(inter_dir.glob(f"{args.interleave_prefix}_*.tok.pt"))
            sec_shards = []
            for p in sec_all:
                if p.name in dumped:
                    continue
                # Optional start index filter (e.g. skip already-seen rollout_0000..0025)
                if args.interleave_min_idx > 0:
                    try:
                        idx_num = int(p.name.replace(f"{args.interleave_prefix}_", "").replace(".tok.pt", ""))
                        if idx_num < args.interleave_min_idx:
                            continue
                    except ValueError:
                        pass
                # Skip tiny <100K-tok flush tail shards when interleaving so ratio stays 50/50
                mp = p.with_suffix(".json")
                if mp.exists():
                    try:
                        if int(json.loads(mp.read_text(encoding="utf-8")).get("total_tokens", 0)) < 100_000:
                            continue
                    except Exception:
                        pass
                sec_shards.append(p)
            # Also skip tiny <100K-tok tail shards on primary when interleaving
            pri_big = []
            for p in primary_shards:
                mp = p.with_suffix(".json")
                if mp.exists():
                    try:
                        if int(json.loads(mp.read_text(encoding="utf-8")).get("total_tokens", 0)) < 100_000:
                            continue
                    except Exception:
                        pass
                pri_big.append(p)
            n_pri_dumped = sum(1 for name in dumped if name.startswith(f"{args.prefix}_"))
            n_sec_dumped = sum(1 for name in dumped if name.startswith(f"{args.interleave_prefix}_"))
            # Always prioritize whichever stream has fewer dumped shards so cumulative mix stays strictly 50/50!
            undumped = []
            pi, si = 0, 0
            cur_pri, cur_sec = n_pri_dumped, n_sec_dumped
            while pi < len(pri_big) or si < len(sec_shards):
                if si < len(sec_shards) and (pi >= len(pri_big) or cur_sec < cur_pri):
                    undumped.append(sec_shards[si])
                    si += 1
                    cur_sec += 1
                elif pi < len(pri_big):
                    undumped.append(pri_big[pi])
                    pi += 1
                    cur_pri += 1
            tok_shards_total = len(pri_big) + len(sec_shards)
        else:
            undumped = primary_shards
            tok_shards_total = len(list(rollouts_dir.glob(f"{args.prefix}_*.tok.pt")))

        if args.dump_only and not undumped:
            print(
                f"[pipeline] --dump-only DONE: all {tok_shards_total} banked rollout shards dumped!",
                flush=True,
            )
            break

        hit_cap = False
        for tok_p in undumped:
            pending = list(shards_dir.glob("feat_*.bin"))
            pending_gb = sum(p.stat().st_size for p in pending) / (1024**3)
            if len(pending) >= args.max_pending_shards or pending_gb >= args.max_pending_gb:
                hit_cap = True
                if args.dump_only:
                    now = time.time()
                    if now - last_quiet_log >= 300.0:
                        print(
                            f"[pipeline] --dump-only waiting ({len(pending)} pending shards, {pending_gb:.1f} GiB; "
                            f"{len(undumped)} banked shards left) — sleeping 30s (gpu02 quiet!)",
                            flush=True,
                        )
                        last_quiet_log = now
                else:
                    print(
                        f"[pipeline] dump paused ({len(pending)} pending shards, {pending_gb:.1f} GiB >= {args.max_pending_gb:.0f} GiB) "
                        "— continuing compact .tok.pt rollout collection!",
                        flush=True,
                    )
                break

            last_quiet_log = 0.0
            stem = tok_p.name.replace(".tok.pt", "")
            out_bin = shards_dir / f"feat_{stem}.bin"
            print(f"[pipeline] DUMPING {tok_p.name} -> {out_bin.name}", flush=True)
            try:
                summary = await dump_token_shard(
                    tok_p,
                    out_bin,
                    base_url=args.base_url,
                    flags=args.flags,
                    max_seq_len=args.max_seq_len,
                    max_anchors=args.max_anchors,
                    concurrency=1,
                )
            except Exception as exc:
                print(
                    f"[pipeline] WARN dump {tok_p.name} failed ({type(exc).__name__}: {exc}); sleeping 60s before retry",
                    flush=True,
                )
                for partial in (out_bin, out_bin.with_suffix(".bin.tmp"), out_bin.with_suffix(".idx.pt")):
                    if partial.exists():
                        partial.unlink()
                await asyncio.sleep(60.0)
                break
            print(
                f"[pipeline] DUMPED {out_bin.name}: anchors={summary['num_anchors']:,} "
                f"toks={summary['total_tokens']:,} size={summary['bytes']/(1024**3):.2f}GiB "
                f"wall={summary['wall_tok_s']:.0f}tok/s fail={summary['failed']}",
                flush=True,
            )
            if summary["num_anchors"] > 0:
                dumped.add(tok_p.name)
                save_json_set(dumped_cursor, dumped)
            else:
                print(f"[pipeline] WARN dump {tok_p.name} produced 0 anchors; sleeping 60s before retry", flush=True)
                for partial in (out_bin, out_bin.with_suffix(".idx.pt")):
                    if partial.exists():
                        partial.unlink()
                await asyncio.sleep(60.0)
                break

        if args.dump_only:
            if hit_cap:
                await asyncio.sleep(30.0)
            continue

        # 2. Check if target token budget reached
        cur_toks = current_rollout_tokens(rollouts_dir, args.prefix)
        if cur_toks >= args.target_tokens:
            print(f"[pipeline] TARGET REACHED: {cur_toks:,} >= {args.target_tokens:,} tokens!", flush=True)
            break

        # 3. Collect next 1M-token rollout shard on gpu02
        next_target = min(args.target_tokens, cur_toks + args.shard_tokens)
        print(
            f"[pipeline] COLLECTING next shard: {cur_toks:,} -> {next_target:,} "
            f"(target={args.target_tokens:,}, conc={args.concurrency})",
            flush=True,
        )
        cmd = [
            sys.executable,
            str(collect_script),
            "--base-url",
            args.base_url,
            "--model",
            args.model,
            "--prompts-jsonl",
            args.prompts_jsonl,
            "--tekken",
            args.tekken,
            "--shards-dir",
            str(rollouts_dir),
            "--prefix",
            args.prefix,
            "--concurrency",
            str(args.concurrency),
            "--max-tokens",
            str(args.max_tokens),
            "--greedy-ratio",
            str(args.greedy_ratio),
            "--shard-tokens",
            str(args.shard_tokens),
            "--target-tokens",
            str(next_target),
            "--multi-epoch",
            "--log-every",
            "100",
        ]
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"[pipeline] WARN collect_rollouts exited rc={rc}; sleeping 10s before retry", flush=True)
            await asyncio.sleep(10.0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-contention alternating Tier C collector + CHNCFEAT dumper")
    ap.add_argument("--base-url", default="http://127.0.0.1:18001/v1")
    ap.add_argument("--model", default="local-nemochonk")
    ap.add_argument("--prompts-jsonl", default="/var/tmp/dash-overnight/prompts/train_prompts.jsonl")
    ap.add_argument("--tekken", default="/var/tmp/dash-overnight/assets/nemochonk-tekken.json")
    ap.add_argument("--rollouts-dir", default="/var/tmp/dash-overnight/rollouts")
    ap.add_argument("--shards-dir", default="/var/tmp/dash-overnight/shards")
    ap.add_argument("--prefix", default="rollout")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--greedy-ratio", type=float, default=0.5)
    ap.add_argument("--shard-tokens", type=int, default=1_000_000)
    ap.add_argument("--target-tokens", type=int, default=150_000_000)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--max-anchors", type=int, default=8)
    ap.add_argument("--flags", type=int, default=FLAG_ALL)
    ap.add_argument("--max-pending-shards", type=int, default=4)
    ap.add_argument("--max-pending-gb", type=float, default=65.0)
    ap.add_argument("--interleave-rollouts-dir", default=None, help="Optional second rollouts dir to alternate 50/50 (e.g. banked think shards)")
    ap.add_argument("--interleave-prefix", default="rollout", help="Filename prefix in --interleave-rollouts-dir")
    ap.add_argument("--interleave-min-idx", type=int, default=0, help="Minimum shard index in --interleave-rollouts-dir")
    ap.add_argument(
        "--dump-only",
        action="store_true",
        help="Only dump already-banked .tok.pt shards on demand (never launch collect_rollouts.py; sleep 30s at cap so gpu02 stays quiet).",
    )
    args = ap.parse_args()

    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
