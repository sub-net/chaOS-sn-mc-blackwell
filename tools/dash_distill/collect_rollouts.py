#!/usr/bin/env python3
"""High-throughput resumable Tier C (150M-token) self-rollout collector for NemoChonk-Nano-95B.

Collects greedy + stochastic (Mistral 5 T=1.0, min_p=0.005) and think-on/think-off traces
from live `local-nemochonk` (`MXCode 2.50 + DRIFTGUARD=safe`, ~1,500 tok/s at conc=8).
Tokenizes every trace with exact Tekken v15 (`tekken_v15.py`) and flushes compact rolling
`uint32` token shards (`~4 MB` per 1M tokens -> `~600 MB` total for 150M tokens!) with a
persistent cursor so restarts never lose work.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import httpx
import torch

try:
    from .tekken_v15 import TekkenV15Tokenizer
except ImportError:
    from tekken_v15 import TekkenV15Tokenizer


@dataclass(frozen=True)
class SeedPrompt:
    prompt_id: str
    domain: str
    prompt: str
    system: str = ""
    enable_think: bool = False


BUILTIN_SEEDS: List[SeedPrompt] = [
    SeedPrompt(
        "rust_lockfree_spsc",
        "code_rust_cuda",
        "Write a `no_std` lock-free SPSC ring buffer in Rust using `AtomicUsize` with Acquire/Release ordering, cache-line padding, and unit tests for wraparound.",
        enable_think=False,
    ),
    SeedPrompt(
        "math_combinatorics",
        "math_reasoning",
        "How many 6-digit integers have strictly increasing digits from left to right and are divisible by 5? Show every step clearly.",
        enable_think=True,
    ),
    SeedPrompt(
        "de_infra_runbook",
        "german_tech",
        "Erklaere auf Deutsch die Unterschiede zwischen IPv6-Prefix-Delegation, SLAAC und DHCPv6 in einem mittelstaendischen Rechenzentrum mit mehreren VLANs.",
        enable_think=False,
    ),
    SeedPrompt(
        "tool_netbox_audit",
        "tool_calling",
        "Generate a structured JSON plan with tool calls `netbox_list_prefixes(site)`, `proxmox_vm_status(node, vmid)`, and `loki_query(logql, limit)` to audit VLAN 3120 on gpu02.",
        system="Respond strictly with valid JSON tool calls.",
        enable_think=False,
    ),
]


def load_prompts(prompts_jsonl: Optional[Path], limit: Optional[int] = None) -> List[SeedPrompt]:
    seeds: List[SeedPrompt] = []
    if prompts_jsonl is not None:
        with prompts_jsonl.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                prompt = row.get("prompt") or row.get("text") or ""
                if not prompt:
                    continue
                pid = str(row.get("id") or hashlib.sha1(prompt.encode()).hexdigest()[:12])
                seeds.append(
                    SeedPrompt(
                        prompt_id=pid,
                        domain=str(row.get("domain", "custom")),
                        prompt=prompt,
                        system=str(row.get("system", "")),
                        enable_think=bool(row.get("enable_think", idx % 2 == 1)),
                    )
                )
    else:
        seeds = list(BUILTIN_SEEDS)
    if limit is not None:
        seeds = seeds[:limit]
    return seeds


class RollingTokenShardWriter:
    """Packs Tekken v15 tokenized rollout traces into compact ~4MB/1M-tok `.tok.pt` shards."""

    def __init__(
        self,
        shards_dir: Path,
        prefix: str = "rollout",
        shard_tokens: int = 1_000_000,
    ):
        self.shards_dir = shards_dir
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shard_tokens = shard_tokens

        existing = sorted(self.shards_dir.glob(f"{prefix}_*.tok.pt"))
        self.next_shard_idx = len(existing)
        self.total_flushed_tokens = 0
        self.total_flushed_seqs = 0
        for p in existing:
            meta_p = p.with_suffix(".json")
            if meta_p.exists():
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                self.total_flushed_tokens += int(m.get("total_tokens", 0))
                self.total_flushed_seqs += int(m.get("num_seqs", 0))

        self._buf_tokens: List[int] = []
        self._buf_offsets: List[int] = [0]
        self._buf_prompt_lens: List[int] = []
        self._buf_domains: List[str] = []
        self._buf_prompt_ids: List[str] = []
        self._buf_temps: List[float] = []
        self._buf_thinks: List[bool] = []
        self._buf_completion_tokens: int = 0

    @property
    def buffered_tokens(self) -> int:
        return len(self._buf_tokens)

    @property
    def total_tokens(self) -> int:
        return self.total_flushed_tokens + len(self._buf_tokens)

    def add_sequence(
        self,
        token_ids: Sequence[int],
        prompt_len: int,
        domain: str,
        prompt_id: str,
        temperature: float,
        enable_think: bool,
        completion_tokens: int,
    ) -> Optional[Path]:
        if len(token_ids) < 32:
            return None
        self._buf_tokens.extend(int(t) for t in token_ids)
        self._buf_offsets.append(len(self._buf_tokens))
        self._buf_prompt_lens.append(int(prompt_len))
        self._buf_domains.append(domain)
        self._buf_prompt_ids.append(prompt_id)
        self._buf_temps.append(float(temperature))
        self._buf_thinks.append(bool(enable_think))
        self._buf_completion_tokens += int(completion_tokens)
        if len(self._buf_tokens) >= self.shard_tokens:
            return self.flush()
        return None

    def flush(self) -> Optional[Path]:
        if len(self._buf_prompt_lens) == 0:
            return None
        idx = self.next_shard_idx
        self.next_shard_idx += 1
        out_pt = self.shards_dir / f"{self.prefix}_{idx:04d}.tok.pt"
        tmp_pt = self.shards_dir / f".{self.prefix}_{idx:04d}.tok.pt.tmp"
        out_meta = out_pt.with_suffix(".json")

        dom_counts: Dict[str, int] = {}
        for d in self._buf_domains:
            dom_counts[d] = dom_counts.get(d, 0) + 1

        payload = {
            "tokens_u32": torch.tensor(self._buf_tokens, dtype=torch.int32),
            "offsets": torch.tensor(self._buf_offsets, dtype=torch.int64),
            "prompt_lens": torch.tensor(self._buf_prompt_lens, dtype=torch.int32),
            "domains": list(self._buf_domains),
            "prompt_ids": list(self._buf_prompt_ids),
            "temperatures": list(self._buf_temps),
            "enable_thinks": list(self._buf_thinks),
            "total_tokens": len(self._buf_tokens),
            "completion_tokens": self._buf_completion_tokens,
            "num_seqs": len(self._buf_prompt_lens),
            "domain_counts": dom_counts,
        }
        torch.save(payload, tmp_pt)
        tmp_pt.replace(out_pt)

        meta = {
            "shard_idx": idx,
            "path": str(out_pt),
            "num_seqs": len(self._buf_prompt_lens),
            "total_tokens": len(self._buf_tokens),
            "completion_tokens": self._buf_completion_tokens,
            "domain_counts": dom_counts,
            "created_at": time.time(),
        }
        out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        self.total_flushed_tokens += len(self._buf_tokens)
        self.total_flushed_seqs += len(self._buf_prompt_lens)
        print(
            f"[rollout-shard] FLUSHED {out_pt.name}: seqs={meta['num_seqs']} "
            f"toks={meta['total_tokens']:,} (comp={meta['completion_tokens']:,}) "
            f"cumulative={self.total_flushed_tokens:,}",
            flush=True,
        )

        self._buf_tokens.clear()
        self._buf_offsets = [0]
        self._buf_prompt_lens.clear()
        self._buf_domains.clear()
        self._buf_prompt_ids.clear()
        self._buf_temps.clear()
        self._buf_thinks.clear()
        self._buf_completion_tokens = 0
        return out_pt


async def collect_one(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    seed: SeedPrompt,
    run_id: str,
    max_tokens: int,
    temperature: float,
    min_p: float,
    enable_think: bool,
    min_interval_s: float,
    api_key: Optional[str],
) -> Optional[Dict[str, Any]]:
    messages: List[Dict[str, str]] = []
    if seed.system:
        messages.append({"role": "system", "content": seed.system})
    messages.append({"role": "user", "content": seed.prompt})

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": bool(enable_think)},
        "stream": False,
    }
    if enable_think:
        payload["reasoning_effort"] = "high"
    if temperature > 0.0:
        payload["top_p"] = 1.0
        payload["min_p"] = min_p

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.perf_counter()
    try:
        resp = await client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        print(f"[collect] WARN id={run_id} failed: {exc}", flush=True)
        return None
    finally:
        if min_interval_s > 0:
            await asyncio.sleep(min_interval_s)

    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage", {})
    return {
        "run_id": run_id,
        "prompt_id": seed.prompt_id,
        "domain": seed.domain,
        "system": seed.system,
        "prompt": seed.prompt,
        "enable_think": enable_think,
        "temperature": temperature,
        "reasoning_content": reasoning,
        "response": content,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "latency_s": round(dt, 3),
    }


async def run_collection(args: argparse.Namespace) -> None:
    tok = TekkenV15Tokenizer(args.tekken) if args.tekken else None
    shards_dir = Path(args.shards_dir)
    shards_dir.mkdir(parents=True, exist_ok=True)
    cursor_path = shards_dir / f"{args.prefix}_done_ids.txt"

    done_ids: Set[str] = set()
    if cursor_path.exists():
        with cursor_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    done_ids.add(s)

    writer = RollingTokenShardWriter(
        shards_dir=shards_dir,
        prefix=args.prefix,
        shard_tokens=args.shard_tokens,
    )
    out_jsonl = Path(args.out_jsonl) if args.out_jsonl else None
    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    seeds = load_prompts(Path(args.prompts_jsonl) if args.prompts_jsonl else None, args.limit)
    print(
        f"[collect] loaded {len(seeds):,} prompts | already_done={len(done_ids):,} | "
        f"already_tokens={writer.total_tokens:,} | target_tokens={args.target_tokens:,} | conc={args.concurrency}",
        flush=True,
    )

    # Build streaming work queue across epochs until target_tokens reached
    work_items: List[Tuple[SeedPrompt, str, float, bool]] = []
    rng = random.Random(args.seed)
    max_epochs = args.max_epochs
    for ep in range(max_epochs):
        order = list(seeds)
        if ep > 0:
            rng.shuffle(order)
        for s in order:
            run_id = s.prompt_id if ep == 0 else f"{s.prompt_id}__ep{ep}"
            if run_id in done_ids:
                continue
            if ep == 0:
                temp = 0.0 if rng.random() < args.greedy_ratio else 1.0
                if args.think_mode == "think":
                    ethink = True
                elif args.think_mode == "nothink":
                    ethink = False
                else:
                    ethink = s.enable_think
            else:
                # Subsequent epochs always sample stochastically with varied think mode
                temp = 1.0
                if args.think_mode == "think":
                    ethink = True
                elif args.think_mode == "nothink":
                    ethink = False
                else:
                    ethink = (not s.enable_think) if (ep % 2 == 1) else s.enable_think
            work_items.append((s, run_id, temp, ethink))
        if not args.multi_epoch:
            break

    if not work_items or (args.target_tokens > 0 and writer.total_tokens >= args.target_tokens):
        print(f"[collect] target already reached ({writer.total_tokens:,} tokens) or no pending prompts.", flush=True)
        return

    queue: asyncio.Queue[Optional[Tuple[SeedPrompt, str, float, bool]]] = asyncio.Queue(maxsize=max(64, args.concurrency * 8))
    stop_event = asyncio.Event()

    t_start = time.perf_counter()
    session_comp_tokens = 0
    session_total_tokens = 0
    session_ok = 0
    session_fail = 0
    write_lock = asyncio.Lock()

    cursor_f = cursor_path.open("a", encoding="utf-8")
    jsonl_f = out_jsonl.open("a", encoding="utf-8") if out_jsonl is not None else None

    async def producer() -> None:
        for item in work_items:
            if stop_event.is_set():
                break
            await queue.put(item)
        for _ in range(args.concurrency):
            await queue.put(None)

    async def worker(wid: int, client: httpx.AsyncClient) -> None:
        nonlocal session_comp_tokens, session_total_tokens, session_ok, session_fail
        while True:
            item = await queue.get()
            if item is None:
                queue.task_done()
                return
            if stop_event.is_set():
                queue.task_done()
                continue
            seed, run_id, temp, ethink = item
            rec = await collect_one(
                client=client,
                base_url=args.base_url,
                model=args.model,
                seed=seed,
                run_id=run_id,
                max_tokens=args.max_tokens,
                temperature=temp,
                min_p=args.min_p,
                enable_think=ethink,
                min_interval_s=args.min_interval,
                api_key=args.api_key,
            )
            if rec is None:
                session_fail += 1
                queue.task_done()
                continue

            if tok is not None:
                full_ids, p_len = tok.encode_rollout_trace(
                    prompt=rec["prompt"],
                    response=rec["response"],
                    system=rec["system"],
                    reasoning_content=rec["reasoning_content"],
                    enable_thinking=rec["enable_think"],
                )
                srv_p = int(rec.get("prompt_tokens", 0))
                if session_ok < 5 and srv_p > 0 and p_len != srv_p:
                    print(
                        f"[collect] WARN prompt_len mismatch id={run_id} think={rec['enable_think']}: "
                        f"enc_p={p_len} != srv_p={srv_p}",
                        flush=True,
                    )
            else:
                txt = (rec["system"] + "\n" + rec["prompt"] + "\n" + rec["reasoning_content"] + "\n" + rec["response"]).encode("utf-8")
                full_ids = [1] + [1000 + b for b in txt] + [2]
                p_len = min(len(full_ids), len((rec["system"] + "\n" + rec["prompt"]).encode("utf-8")) + 1)

            async with write_lock:
                if jsonl_f is not None:
                    jsonl_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    jsonl_f.flush()
                cursor_f.write(run_id + "\n")
                cursor_f.flush()

                writer.add_sequence(
                    token_ids=full_ids,
                    prompt_len=p_len,
                    domain=rec["domain"],
                    prompt_id=run_id,
                    temperature=rec["temperature"],
                    enable_think=rec["enable_think"],
                    completion_tokens=rec["completion_tokens"],
                )
                session_ok += 1
                session_comp_tokens += int(rec["completion_tokens"])
                session_total_tokens += len(full_ids)

                if session_ok % args.log_every == 0:
                    dt = max(1e-3, time.perf_counter() - t_start)
                    comp_tps = session_comp_tokens / dt
                    tot_tps = session_total_tokens / dt
                    print(
                        f"[collect] ok={session_ok:,} fail={session_fail} | "
                        f"session_comp={session_comp_tokens:,} ({comp_tps:.1f} gen tok/s) | "
                        f"total_toks={writer.total_tokens:,}/{args.target_tokens:,} ({tot_tps:.1f} total tok/s)",
                        flush=True,
                    )

                if args.target_tokens > 0 and writer.total_tokens >= args.target_tokens:
                    stop_event.set()

            queue.task_done()

    timeout = httpx.Timeout(connect=10.0, read=240.0, write=30.0, pool=30.0)
    limits = httpx.Limits(max_connections=args.concurrency + 8, max_keepalive_connections=args.concurrency + 4)
    try:
        async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
            prod = asyncio.create_task(producer())
            workers = [asyncio.create_task(worker(i, client)) for i in range(args.concurrency)]
            await prod
            await asyncio.gather(*workers)
    finally:
        writer.flush()
        cursor_f.close()
        if jsonl_f is not None:
            jsonl_f.close()

    dt = max(1e-3, time.perf_counter() - t_start)
    print(
        f"[collect] DONE ok={session_ok:,} fail={session_fail} total_toks={writer.total_tokens:,} "
        f"gen_tps={session_comp_tokens/dt:.1f} elapsed={dt:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="High-throughput rolling-shard rollout collector for Tier C DASH")
    ap.add_argument("--base-url", default="http://127.0.0.1:18001/v1", help="OpenAI-compatible endpoint URL")
    ap.add_argument("--model", default="local-nemochonk", help="Served model ID")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--prompts-jsonl", default=None, help="Input prompts JSONL")
    ap.add_argument("--tekken", required=True, help="Path to nemochonk-tekken.json")
    ap.add_argument("--shards-dir", required=True, help="Output directory for rolling .tok.pt shards")
    ap.add_argument("--prefix", default="rollout", help="Shard filename prefix (e.g. rollout or val)")
    ap.add_argument("--out-jsonl", default=None, help="Optional raw JSONL log")
    ap.add_argument("--concurrency", type=int, default=8, help="Concurrent requests (6..8 optimal for MXCode 2.50)")
    ap.add_argument("--min-interval", type=float, default=0.0, help="Optional pacing sleep per worker")
    ap.add_argument("--max-tokens", type=int, default=768, help="Max completion tokens per rollout")
    ap.add_argument("--greedy-ratio", type=float, default=0.5, help="Fraction greedy T=0 vs Mistral 5 stochastic")
    ap.add_argument("--think-mode", choices=["auto", "think", "nothink"], default="auto", help="Override prompt enable_think mode")
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--shard-tokens", type=int, default=1_000_000, help="Tokens per rolling .tok.pt shard")
    ap.add_argument("--target-tokens", type=int, default=150_000_000, help="Total token target (0 = exhaust prompts)")
    ap.add_argument("--multi-epoch", action="store_true", help="Loop prompts with stochastic sampling until target-tokens")
    ap.add_argument("--max-epochs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    asyncio.run(run_collection(args))


if __name__ == "__main__":
    main()
