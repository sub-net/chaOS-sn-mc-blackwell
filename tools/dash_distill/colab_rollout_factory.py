#!/usr/bin/env python3
"""Colab G4/H100 High-Throughput Offline Batched Rollout Factory for Tier C (150M tokens).

Uses Mistral's `Mistral5-NemoChonk-Preview` vLLM engine in offline batched mode (`LLM.generate`)
with exact Tekken v15 `prompt_token_ids` so output `token_ids` require zero re-tokenization and
match `chaOS-sn-mc-blackwell`'s `TekkenTokenizer` bit-for-bit.

Flushes compact `uint32` rolling `.tok.pt` shards (`~20 MB` per 5M tokens -> `~600 MB` total for 150M tokens).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from tekken_v15 import TEKKEN_EOS, TekkenV15Tokenizer


def load_prompts(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def flush_shard(
    out_dir: Path,
    prefix: str,
    shard_idx: int,
    buf_tokens: List[int],
    buf_offsets: List[int],
    buf_plens: List[int],
    buf_domains: List[str],
    buf_ids: List[str],
    buf_temps: List[float],
    buf_thinks: List[bool],
    comp_tokens: int,
) -> Path:
    out_pt = out_dir / f"{prefix}_{shard_idx:04d}.tok.pt"
    tmp_pt = out_dir / f".{prefix}_{shard_idx:04d}.tok.pt.tmp"
    dom_counts: Dict[str, int] = {}
    for d in buf_domains:
        dom_counts[d] = dom_counts.get(d, 0) + 1

    payload = {
        "tokens_u32": torch.tensor(buf_tokens, dtype=torch.int32),
        "offsets": torch.tensor(buf_offsets, dtype=torch.int64),
        "prompt_lens": torch.tensor(buf_plens, dtype=torch.int32),
        "domains": list(buf_domains),
        "prompt_ids": list(buf_ids),
        "temperatures": list(buf_temps),
        "enable_thinks": list(buf_thinks),
        "total_tokens": len(buf_tokens),
        "completion_tokens": comp_tokens,
        "num_seqs": len(buf_plens),
        "domain_counts": dom_counts,
    }
    torch.save(payload, tmp_pt)
    tmp_pt.replace(out_pt)

    meta = {
        "shard_idx": shard_idx,
        "path": str(out_pt),
        "num_seqs": len(buf_plens),
        "total_tokens": len(buf_tokens),
        "completion_tokens": comp_tokens,
        "domain_counts": dom_counts,
        "created_at": time.time(),
    }
    out_pt.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_pt


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab G4/H100 batched vLLM rollout factory")
    ap.add_argument("--model", default="synthetic0x/NemoChonk-Nano-95B-A7B-Heretic")
    ap.add_argument("--tekken", required=True, help="Path to nemochonk-tekken.json")
    ap.add_argument("--prompts-jsonl", required=True)
    ap.add_argument("--out-dir", default="/content/rollouts")
    ap.add_argument("--prefix", default="rollout")
    ap.add_argument("--target-tokens", type=int, default=150_000_000)
    ap.add_argument("--shard-tokens", type=int, default=5_000_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-prompt-tokens", type=int, default=384)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--greedy-ratio", type=float, default=0.5)
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--use-mtp", action="store_true", help="Enable native MTP-3 during rollout generation")
    ap.add_argument("--start-shard-idx", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_path = out_dir / f"{args.prefix}_done_ids.txt"
    done_ids = set()
    if done_path.exists():
        done_ids = {l.strip() for l in done_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    existing = sorted(out_dir.glob(f"{args.prefix}_*.tok.pt"))
    shard_idx = max(args.start_shard_idx, len(existing))
    flushed_tokens = 0
    for ep in existing:
        mp = ep.with_suffix(".json")
        if mp.exists():
            flushed_tokens += int(json.loads(mp.read_text(encoding="utf-8")).get("total_tokens", 0))

    print(
        f"[factory] loading Tekken v15 from {args.tekken} & prompts from {args.prompts_jsonl}...",
        flush=True,
    )
    tok = TekkenV15Tokenizer(args.tekken)
    seeds = load_prompts(Path(args.prompts_jsonl))
    print(
        f"[factory] loaded {len(seeds):,} prompts | already_done={len(done_ids):,} | "
        f"already_tokens={flushed_tokens:,} | target={args.target_tokens:,}",
        flush=True,
    )

    llm_kwargs: Dict[str, Any] = dict(
        model=args.model,
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=max(args.batch_size, 128),
        trust_remote_code=False,
    )
    if args.use_mtp:
        llm_kwargs["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 3}

    print(f"[factory] initializing vLLM LLM({args.model})...", flush=True)
    t_init = time.perf_counter()
    llm = LLM(**llm_kwargs)
    print(f"[factory] vLLM READY in {time.perf_counter() - t_init:.1f}s", flush=True)

    rng = random.Random(args.seed)
    buf_tokens: List[int] = []
    buf_offsets: List[int] = [0]
    buf_plens: List[int] = []
    buf_domains: List[str] = []
    buf_ids: List[str] = []
    buf_temps: List[float] = []
    buf_thinks: List[bool] = []
    buf_comp_tokens = 0

    t_start = time.perf_counter()
    session_comp = 0
    session_total = 0
    session_seqs = 0

    done_f = done_path.open("a", encoding="utf-8")
    try:
        for epoch in range(20):
            if flushed_tokens + len(buf_tokens) >= args.target_tokens:
                break
            order = list(seeds)
            if epoch > 0:
                rng.shuffle(order)

            pending_batch: List[Tuple[Dict[str, Any], str, float, bool, List[int]]] = []

            def run_batch(batch_items: List[Tuple[Dict[str, Any], str, float, bool, List[int]]]) -> None:
                nonlocal shard_idx, flushed_tokens, buf_comp_tokens
                nonlocal session_comp, session_total, session_seqs
                if not batch_items:
                    return
                prompts_in = [TokensPrompt(prompt_token_ids=it[4]) for it in batch_items]
                sp_list = []
                for _row, _rid, temp, _th, _pids in batch_items:
                    if temp <= 0.0:
                        sp_list.append(
                            SamplingParams(
                                temperature=0.0,
                                max_tokens=args.max_new_tokens,
                                stop_token_ids=[TEKKEN_EOS],
                            )
                        )
                    else:
                        sp_list.append(
                            SamplingParams(
                                temperature=1.0,
                                top_p=1.0,
                                min_p=args.min_p,
                                max_tokens=args.max_new_tokens,
                                stop_token_ids=[TEKKEN_EOS],
                            )
                        )

                outputs = llm.generate(prompts_in, sp_list, use_tqdm=False)
                for (row, rid, temp, ethink, pids), out in zip(batch_items, outputs):
                    gen_ids = list(out.outputs[0].token_ids)
                    if not gen_ids:
                        continue
                    full_ids = pids + gen_ids
                    if len(full_ids) < 32:
                        continue
                    buf_tokens.extend(full_ids)
                    buf_offsets.append(len(buf_tokens))
                    buf_plens.append(len(pids))
                    buf_domains.append(str(row.get("domain", "unknown")))
                    buf_ids.append(rid)
                    buf_temps.append(temp)
                    buf_thinks.append(ethink)
                    buf_comp_tokens += len(gen_ids)
                    session_comp += len(gen_ids)
                    session_total += len(full_ids)
                    session_seqs += 1
                    done_f.write(rid + "\n")
                done_f.flush()

                dt = max(1e-3, time.perf_counter() - t_start)
                cum_toks = flushed_tokens + len(buf_tokens)
                print(
                    f"[factory] ep={epoch} seqs={session_seqs:,} | "
                    f"gen={session_comp/dt:.0f} tok/s total={session_total/dt:.0f} tok/s | "
                    f"cum={cum_toks:,}/{args.target_tokens:,} ({100.0*cum_toks/args.target_tokens:.2f}%)",
                    flush=True,
                )

                if len(buf_tokens) >= args.shard_tokens:
                    out_p = flush_shard(
                        out_dir,
                        args.prefix,
                        shard_idx,
                        buf_tokens,
                        buf_offsets,
                        buf_plens,
                        buf_domains,
                        buf_ids,
                        buf_temps,
                        buf_thinks,
                        buf_comp_tokens,
                    )
                    flushed_tokens += len(buf_tokens)
                    print(
                        f"[factory] FLUSHED {out_p.name} ({out_p.stat().st_size/(1024**2):.1f} MiB, "
                        f"toks={len(buf_tokens):,}, cumulative={flushed_tokens:,})",
                        flush=True,
                    )
                    shard_idx += 1
                    buf_tokens.clear()
                    buf_offsets[:] = [0]
                    buf_plens.clear()
                    buf_domains.clear()
                    buf_ids.clear()
                    buf_temps.clear()
                    buf_thinks.clear()
                    buf_comp_tokens = 0

                    (out_dir / "progress.json").write_text(
                        json.dumps(
                            {
                                "flushed_tokens": flushed_tokens,
                                "shards": shard_idx,
                                "session_seqs": session_seqs,
                                "gen_tok_s": round(session_comp / dt, 1),
                                "total_tok_s": round(session_total / dt, 1),
                                "updated_at": time.time(),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

            for row in order:
                if flushed_tokens + len(buf_tokens) >= args.target_tokens:
                    break
                pid = str(row["id"])
                rid = pid if epoch == 0 else f"{pid}__ep{epoch}"
                if rid in done_ids:
                    continue
                ethink = bool(row.get("enable_think", False))
                if epoch > 0 and epoch % 2 == 1:
                    ethink = not ethink
                temp = (0.0 if rng.random() < args.greedy_ratio else 1.0) if epoch == 0 else 1.0

                msgs: List[Tuple[str, str]] = []
                if row.get("system"):
                    msgs.append(("system", str(row["system"])))
                msgs.append(("user", str(row["prompt"])))
                pids = tok.encode_chat_prompt(msgs, enable_thinking=ethink)
                if len(pids) > args.max_prompt_tokens:
                    # Keep BOS+settings+INST_START prefix and truncate middle cleanly, preserving INST_END
                    pids = pids[: args.max_prompt_tokens - 1] + [pids[-1]]
                pending_batch.append((row, rid, temp, ethink, pids))
                if len(pending_batch) >= args.batch_size:
                    run_batch(pending_batch)
                    pending_batch.clear()

            if pending_batch and (flushed_tokens + len(buf_tokens) < args.target_tokens):
                run_batch(pending_batch)
                pending_batch.clear()
    finally:
        if buf_plens:
            out_p = flush_shard(
                out_dir,
                args.prefix,
                shard_idx,
                buf_tokens,
                buf_offsets,
                buf_plens,
                buf_domains,
                buf_ids,
                buf_temps,
                buf_thinks,
                buf_comp_tokens,
            )
            flushed_tokens += len(buf_tokens)
            print(f"[factory] FINAL FLUSH {out_p.name} (cumulative={flushed_tokens:,})", flush=True)
        done_f.close()


if __name__ == "__main__":
    main()
