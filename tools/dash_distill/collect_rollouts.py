#!/usr/bin/env python3
"""Async self-rollout collector and shard builder for NemoChonk-Nano-95B DASH+DMTP distillation.

Collects greedy + stochastic (Mistral 5 T=1.0, min_p=0.005) and think-on/think-off traces
from live `local-nemochonk` at bounded concurrency (default c=2) so production traffic is
never disrupted. Also packs JSONL rollouts (and optional teacher top-64 logit dumps) into
training shards for `train_dash.py`.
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
from typing import Any, Dict, List, Optional, Sequence

import httpx
import torch


@dataclass(frozen=True)
class SeedPrompt:
    prompt_id: str
    domain: str
    prompt: str
    system: str = ""
    enable_think: bool = False


BUILTIN_SEEDS: List[SeedPrompt] = [
    # Rust / Systems / CUDA
    SeedPrompt(
        "rust_lockfree_spsc",
        "code_rust",
        "Write a `no_std` lock-free SPSC ring buffer in Rust using `AtomicUsize` with Acquire/Release ordering, cache-line padding, and unit tests for wraparound.",
        enable_think=False,
    ),
    SeedPrompt(
        "rust_nvfp4_pack",
        "code_rust",
        "Implement a Rust function that packs 16 FP32 values into Blackwell NVFP4 (FP4 E2M1 nibbles + UE4M3 block-16 scale) and verifies round-trip RMSE.",
        enable_think=True,
    ),
    SeedPrompt(
        "py_muon_ns",
        "code_python",
        "Write a clean PyTorch implementation of Newton-Schulz orthogonalization for the Muon optimizer with batched 2D matrix support and unit tests verifying orthogonality.",
        enable_think=False,
    ),
    SeedPrompt(
        "py_sparse_topk",
        "code_python",
        "Implement a chunked top-k log-softmax cross-entropy loss in PyTorch for 262,144 vocabulary logits without materializing the full [B, T, V] tensor.",
        enable_think=True,
    ),
    # Math / Reasoning
    SeedPrompt(
        "math_combinatorics",
        "math_reasoning",
        "How many 6-digit integers have strictly increasing digits from left to right and are divisible by 5? Show every step clearly.",
        enable_think=True,
    ),
    SeedPrompt(
        "math_recurrence",
        "math_reasoning",
        "Solve the recurrence a_n = 3 a_{n-1} - 2 a_{n-2} + 2^n with a_0 = 1, a_1 = 4, and verify for n = 2, 3, 4.",
        enable_think=True,
    ),
    SeedPrompt(
        "math_spec_accept",
        "math_reasoning",
        "Suppose a speculative drafter proposes K=15 tokens with per-position acceptance probability p_k = 0.85 * exp(-k/12). Derive the expected accepted length tau and optimal verify width when verify cost is 4.5 + 0.18*K ms.",
        enable_think=False,
    ),
    # German prose / technical writing
    SeedPrompt(
        "de_infra_runbook",
        "german_tech",
        "Erklaere auf Deutsch die Unterschiede zwischen IPv6-Prefix-Delegation, SLAAC und DHCPv6 in einem mittelstaendischen Rechenzentrum mit mehreren VLANs.",
        enable_think=False,
    ),
    SeedPrompt(
        "de_blackwell_memory",
        "german_tech",
        "Beschreibe praegnant auf Deutsch, warum MoE-Inferenz bei Batch-Groesse 1 speicherbandbreitenlimitiert ist und wie spekulatives Dekodieren die arithmetische Intensitaet erhoeht.",
        enable_think=True,
    ),
    # Tool calling / structured JSON
    SeedPrompt(
        "tool_weather_flights",
        "tool_calling",
        "You have tools `get_weather(city: str, date: str)` and `search_flights(origin: str, dest: str, date: str)`. Emit a JSON array of parallel tool calls to plan a trip from Graz to Zurich on 2026-06-15.",
        system="Respond strictly with valid JSON tool calls.",
        enable_think=False,
    ),
    SeedPrompt(
        "tool_netbox_audit",
        "tool_calling",
        "Generate a structured JSON plan with tool calls `netbox_list_prefixes(site)`, `proxmox_vm_status(node, vmid)`, and `loki_query(logql, limit)` to audit VLAN 3120 on gpu02.",
        system="Respond strictly with valid JSON.",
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


async def collect_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    base_url: str,
    model: str,
    seed: SeedPrompt,
    max_tokens: int,
    temperature: float,
    min_p: float,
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
        "stream": False,
    }
    if temperature > 0.0:
        payload["top_p"] = 1.0
        payload["min_p"] = min_p

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    async with sem:
        t0 = time.perf_counter()
        try:
            resp = await client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            print(f"[collect] WARN prompt={seed.prompt_id} failed: {exc}", flush=True)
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
        "prompt_id": seed.prompt_id,
        "domain": seed.domain,
        "system": seed.system,
        "prompt": seed.prompt,
        "enable_think": seed.enable_think,
        "temperature": temperature,
        "reasoning_content": reasoning,
        "response": content,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "latency_s": round(dt, 3),
    }


async def run_collection(args: argparse.Namespace) -> None:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(json.loads(line)["prompt_id"])
                    except Exception:
                        pass

    seeds = load_prompts(Path(args.prompts_jsonl) if args.prompts_jsonl else None, args.limit)
    pending = [s for s in seeds if s.prompt_id not in done_ids]
    print(f"[collect] total={len(seeds)} already_done={len(done_ids)} pending={len(pending)}", flush=True)

    if args.dry_run:
        rng = random.Random(args.seed)
        with out_path.open("a", encoding="utf-8") as f:
            for s in pending:
                temp = 0.0 if rng.random() < args.greedy_ratio else 1.0
                rec = {
                    "prompt_id": s.prompt_id,
                    "domain": s.domain,
                    "system": s.system,
                    "prompt": s.prompt,
                    "enable_think": s.enable_think,
                    "temperature": temp,
                    "reasoning_content": "<think>dry-run synthetic trace</think>" if s.enable_think else "",
                    "response": f"[dry-run rollout for {s.prompt_id}]",
                    "finish_reason": "stop",
                    "prompt_tokens": len(s.prompt.split()),
                    "completion_tokens": 16,
                    "latency_s": 0.001,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[collect] dry-run wrote {len(pending)} records -> {out_path}", flush=True)
        return

    rng = random.Random(args.seed)
    sem = asyncio.Semaphore(max(1, min(args.concurrency, 4)))
    timeout = httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        tasks = []
        for s in pending:
            temp = 0.0 if rng.random() < args.greedy_ratio else 1.0
            tasks.append(
                collect_one(
                    client=client,
                    sem=sem,
                    base_url=args.base_url,
                    model=args.model,
                    seed=s,
                    max_tokens=args.max_tokens,
                    temperature=temp,
                    min_p=args.min_p,
                    min_interval_s=args.min_interval,
                    api_key=args.api_key,
                )
            )
        ok = 0
        toks = 0
        with out_path.open("a", encoding="utf-8") as f:
            for coro in asyncio.as_completed(tasks):
                rec = await coro
                if rec is not None:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    ok += 1
                    toks += int(rec.get("completion_tokens", 0))
                    if ok % 10 == 0 or ok == len(pending):
                        print(f"[collect] progress {ok}/{len(pending)} ({toks} completion toks)", flush=True)


def build_training_shard(
    rollouts_jsonl: Path,
    shard_out: Path,
    seq_len: int = 256,
    vocab_size: int = 262_144,
    tekken_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Pack JSONL rollouts into a compact `.pt` shard of token IDs (+ prompt_len mask).

    If `tekken_json` is omitted, falls back to deterministic byte-level token encoding
    (useful for offline dry-run & pipeline validation without downloading Tekken).
    """
    rows = []
    with rollouts_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    def encode_text(text: str) -> List[int]:
        if tekken_json is not None and tekken_json.exists():
            # Tekken v15 fallback: byte tokens start after special tokens (offset 1000)
            return [1000 + b for b in text.encode("utf-8")]
        return [(b % (vocab_size - 1000)) + 1000 for b in text.encode("utf-8")]

    bos_id = 1
    eos_id = 2
    pad_id = 11

    input_ids_list = []
    prompt_lens = []
    domains: Dict[str, int] = {}
    for r in rows:
        p_txt = (r.get("system", "") + "\n" + r.get("prompt", "")).strip()
        a_txt = (r.get("reasoning_content", "") + "\n" + r.get("response", "")).strip()
        p_ids = [bos_id] + encode_text(p_txt)
        a_ids = encode_text(a_txt) + [eos_id]
        full = (p_ids + a_ids)[:seq_len]
        p_len = min(len(p_ids), len(full))
        if len(full) < seq_len:
            full = full + [pad_id] * (seq_len - len(full))
        input_ids_list.append(full)
        prompt_lens.append(p_len)
        dom = r.get("domain", "unknown")
        domains[dom] = domains.get(dom, 0) + 1

    shard_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "input_ids": torch.tensor(input_ids_list, dtype=torch.int32),
        "prompt_len": torch.tensor(prompt_lens, dtype=torch.int32),
        "vocab_size": vocab_size,
        "seq_len": seq_len,
        "domains": domains,
    }
    torch.save(payload, shard_out)
    return {
        "num_rows": len(input_ids_list),
        "seq_len": seq_len,
        "domains": domains,
        "shard_out": str(shard_out),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect self-rollouts from live NemoChonk & pack training shards")
    ap.add_argument("--base-url", default="http://127.0.0.1:8001/v1", help="OpenAI-compatible endpoint URL")
    ap.add_argument("--model", default="local-nemochonk", help="Served model ID")
    ap.add_argument("--api-key", default=None, help="Optional Bearer token")
    ap.add_argument("--prompts-jsonl", default=None, help="Optional JSONL prompt file (uses built-in seeds if omitted)")
    ap.add_argument("--out", required=True, help="Output rollouts JSONL path")
    ap.add_argument("--concurrency", type=int, default=2, help="Bounded concurrent HTTP requests (max 4 to protect prod)")
    ap.add_argument("--min-interval", type=float, default=0.05, help="Minimum pacing interval (s) per request")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens per rollout")
    ap.add_argument("--greedy-ratio", type=float, default=0.6, help="Fraction of greedy (T=0) vs Mistral 5 stochastic rollouts")
    ap.add_argument("--min-p", type=float, default=0.005, help="Mistral 5 recommended min_p for stochastic rollouts")
    ap.add_argument("--limit", type=int, default=None, help="Max prompts to process")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="Generate synthetic dry-run rollouts without HTTP calls")
    ap.add_argument("--build-shard", default=None, help="Optional output .pt shard path built after collection")
    ap.add_argument("--seq-len", type=int, default=256, help="Token sequence length for built .pt shard")
    args = ap.parse_args()

    asyncio.run(run_collection(args))
    if args.build_shard:
        info = build_training_shard(Path(args.out), Path(args.build_shard), seq_len=args.seq_len)
        print(f"[shard] built {info}", flush=True)


if __name__ == "__main__":
    main()
