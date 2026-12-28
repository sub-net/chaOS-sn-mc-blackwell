#!/usr/bin/env python3
"""Build a massive, ultra-diverse, zero-repetition multi-domain prompt bank for Tier C (150M tokens).

Sources (strictly sanitized — zero secrets, keys, tokens, or vault/env files):
1. `code_rust_cuda`: Real Rust, CUDA, WGSL, C/C++ excerpts from local public/workspace repos paired
   with varied software engineering tasks (review, optimize, test, refactor, explain, translate, debug).
2. `code_python_systems`: Real Python, TypeScript, Go, Shell, SQL, Dockerfile excerpts with diverse
   engineering, architecture, debugging, and API design prompts.
3. `math_reasoning`: Non-repetitive parameterized Olympiad/contest/applied math, combinatorics,
   number theory, probability, linear algebra, calculus, graph theory, and systems math problems.
4. `german_tech`: Real German legal/technical/prose excerpts from local public docs + German
   engineering, networking, ML systems, architecture, and conversational prompts.
5. `tool_calling`: Diverse multi-tool JSON planning, schema extraction, function-calling, SQL/API
   composition, and multi-turn agentic troubleshooting prompts.

Outputs:
- `train_prompts.jsonl`: Large shuffled prompt bank (target 40,000-100,000+ unique prompts)
- `val_prompts.jsonl`: Fixed stratified held-out validation set (300 prompts, 60 per domain,
  strict repo-level holdout so validation repos never appear in train!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

# Strict secret / credential / sensitive path filters
FORBIDDEN_DIR_NAMES = {
    ".git",
    "node_modules",
    "target",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".next",
    ".cache",
    "vendor",
    "host_vars",
    "group_vars",
    "vault",
    "secrets",
    ".ssh",
    ".gnupg",
    "credentials",
}

FORBIDDEN_FILE_PATTERNS = re.compile(
    r"(\.env|secret|password|passwd|token|apikey|api_key|private|id_rsa|id_ed25519|\.pem$|\.key$|\.p12$|\.kdbx$|vault|shadow|htpasswd|\.netrc|auth\.json|credentials)",
    re.IGNORECASE,
)

SECRET_CONTENT_RE = re.compile(
    r"(-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"sk-[A-Za-z0-9]{20,}|"
    r"ghp_[A-Za-z0-9]{20,}|"
    r"glpat-[A-Za-z0-9_-]{20,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|"
    r"AIza[0-9A-Za-z_-]{35}|"
    r"hvs\.[A-Za-z0-9_-]{20,}|"
    r"\$ANSIBLE_VAULT;|"
    r"(?:password|passwd|api_key|secret_key|access_token)\s*[:=]\s*['\"][^'\"]{10,}['\"])",
    re.IGNORECASE,
)

RUST_CUDA_EXTS = {".rs", ".cu", ".cuh", ".c", ".h", ".cpp", ".hpp", ".wgsl"}
PY_SYS_EXTS = {".py", ".ts", ".tsx", ".js", ".go", ".sh", ".sql", ".toml", ".yaml"}
DOC_EXTS = {".md", ".txt", ".rst"}

RUST_TASKS = [
    "Review this {lang} excerpt for memory safety, alignment, concurrency bugs, and undefined behavior. Propose concrete fixes with corrected code.",
    "Explain the architecture and dataflow of this {lang} code step by step, including every invariant and performance bottleneck.",
    "Write comprehensive unit tests (including edge cases, boundary values, and error paths) for the logic in this {lang} snippet.",
    "Optimize this {lang} implementation for throughput and cache locality without changing observable semantics. Show the optimized code and justify each change.",
    "Refactor this {lang} code into cleaner, modular functions with explicit error handling and clear doc comments.",
    "Identify potential edge cases or failure modes in this {lang} snippet and implement defensive validation plus recovery logic.",
    "Translate the core algorithm from this {lang} snippet into idiomatic Python with type annotations and a quick self-test.",
    "Write a concise technical design note documenting the public interface, invariants, and complexity of this {lang} module.",
    "Suppose we need to make this {lang} code lock-free or zero-allocation on the hot path. Design and write the improved version.",
    "Trace execution of this {lang} code on a non-trivial concrete input, showing intermediate state at each major step.",
]

PY_SYS_TASKS = [
    "Audit this {lang} code for bugs, race conditions, resource leaks, and unhandled edge cases. Provide a patched version.",
    "Write pytest/unit tests covering normal paths, malformed inputs, and failure recovery for this {lang} excerpt.",
    "Refactor this {lang} code to improve clarity, typing, and asymptotic performance while preserving exact behavior.",
    "Explain how this {lang} component works, its assumptions, and how it should be monitored and debugged in production.",
    "Extend this {lang} snippet with structured logging, timeout handling, and graceful cancellation/retry semantics.",
    "Translate the core logic of this {lang} snippet into idiomatic Rust with explicit error types.",
    "Write a concise API specification and usage examples for the functions/classes shown in this {lang} code.",
    "Analyze the time and space complexity of this {lang} excerpt and rewrite any quadratic or memory-heavy section.",
]

GERMAN_DOC_TASKS = [
    "Fasse den folgenden Abschnitt präzise auf Deutsch zusammen und arbeite die drei wichtigsten Kernaussagen sowie mögliche Konsequenzen heraus.",
    "Erkläre den folgenden Sachverhalt verständlich auf Deutsch für eine technisch versierte Leserschaft und nenne ein konkretes Praxisbeispiel.",
    "Formuliere auf Basis des folgenden Textes fünf kritische Rückfragen und beantworte jede davon knapp und fundiert auf Deutsch.",
    "Strukturiere die Informationen aus dem folgenden Text als klare Checkliste mit konkreten Handlungsschritten auf Deutsch.",
    "Erstelle auf Deutsch eine sachliche Gegenüberstellung der im Text genannten Anforderungen, Risiken und Ausnahmen.",
    "Übersetze die Kernaussagen des folgenden Abschnitts ins Englische und füge eine kurze deutsche Einordnung für die Praxis hinzu.",
]

GERMAN_TECH_TOPICS = [
    ("IPv6-Netzwerkdesign", ["ULA vs. GUA", "Prefix-Delegation", "SLAAC mit RDNSS", "NDP-Sicherheit", "BGP-Anycast", "Dual-Stack-Migration", "MTU-Discovery", "VLAN-Segmentierung"]),
    ("Linux-Kernel & Virtualisierung", ["eBPF-XDP-Packet-Filtering", "cgroup v2 CPU/Memory-Isolation", "VFIO-PCI-Passthrough", "io_uring vs. epoll", "NUMA-Pinning", "ZFS ARC-Tuning", "KVM/QEMU PVH-Boot", "systemd-Netzwerkd"]),
    ("GPU-Architektur & KI-Inferenz", ["Speicherbandbreite vs. Tensor-Core-FLOPs", "FP4/FP8-Quantisierung", "KV-Cache-Kompression", "Spekulatives Dekodieren", "CUDA-Graphs & PDL", "MoE-Routing & Lastverteilung", "Continuous Batching", "PagedAttention"]),
    ("Verteilte Systeme & Datenbanken", ["PostgreSQL WAL & MVCC", "Raft-Konsens & Split-Brain", "Idempotente Message-Queues", "Backpressure in Streaming-Pipelines", "Zero-Downtime-Schema-Migration", "Prometheus/Mimir-Kardinalität", "Loki-Log-Indizierung", "TLS-1.3 & mTLS-Rotation"]),
    ("IT-Sicherheit & Compliance", ["Zero-Trust-Segmentierung", "Secret-Management mit OpenBao", "OIDC/OAuth2 PKCE-Flow", "SSH-Zertifikate statt statischer Keys", "NIS2-Meldepflichten in Österreich", "DSGVO-Auftragsverarbeitung", "Supply-Chain-Signing mit Sigstore", "Backup-3-2-1-1-0-Strategie"]),
    ("Software-Architektur", ["Event Sourcing vs. CRUD", "Hexagonale Architektur in Rust", "Deterministische Simulationstests", "API-Versionierung ohne Breaking Changes", "Feature-Flags & Canary-Rollouts", "Structured Concurrency", "Observability mit OpenTelemetry", "Fehlertolerante Retry-Budgets"]),
]

GERMAN_STYLES = [
    "Schreibe ein kompaktes technisches Runbook auf Deutsch zum Thema {sub} im Bereich {area}, inklusive typischer Fehlerbilder und Diagnosebefehle.",
    "Erkläre auf Deutsch die wichtigsten Architektur-Trade-offs bei {sub} ({area}) und vergleiche mindestens zwei konkrete Lösungsansätze.",
    "Ein mittelständisches Unternehmen möchte {sub} ({area}) einführen. Erstelle auf Deutsch einen realistischen Stufenplan mit Risiken und Prüfkriterien.",
    "Beantworte auf Deutsch folgende Praxisfrage eines Senior-Engineers: Welche drei subtilen Fallen treten bei {sub} ({area}) in Produktion am häufigsten auf, und wie vermeidet man sie?",
    "Schreibe eine präzise deutsche Erklärung von {sub} ({area}) samt konkretem Konfigurations- oder Rechenbeispiel.",
]


def is_safe_text(text: str) -> bool:
    if not text or len(text) < 120:
        return False
    if "\x00" in text:
        return False
    if SECRET_CONTENT_RE.search(text):
        return False
    return True


def iter_repo_files(roots: Sequence[Path]) -> Iterator[Tuple[str, Path]]:
    for root in roots:
        if not root.exists():
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            repo_name = f"{root.name}/{entry.name}"
            for dirpath, dirnames, filenames in os.walk(entry):
                dirnames[:] = [
                    d for d in sorted(dirnames)
                    if d not in FORBIDDEN_DIR_NAMES and not d.startswith(".")
                ]
                for fn in sorted(filenames):
                    if FORBIDDEN_FILE_PATTERNS.search(fn):
                        continue
                    p = Path(dirpath) / fn
                    ext = p.suffix.lower()
                    if ext not in RUST_CUDA_EXTS and ext not in PY_SYS_EXTS and ext not in DOC_EXTS:
                        continue
                    try:
                        st = p.stat()
                        if st.st_size < 400 or st.st_size > 250_000:
                            continue
                    except OSError:
                        continue
                    yield repo_name, p


def slice_file_chunks(
    path: Path,
    max_chunks: int,
    rng: random.Random,
    min_lines: int = 35,
    max_lines: int = 110,
) -> List[Tuple[int, int, str]]:
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    lines = raw.splitlines()
    if len(lines) < min_lines:
        return []
    # Slice non-overlapping windows
    chunks: List[Tuple[int, int, str]] = []
    pos = 0
    while pos + min_lines <= len(lines) and len(chunks) < max_chunks * 2:
        win = rng.randint(min_lines, max_lines)
        end = min(len(lines), pos + win)
        body = "\n".join(lines[pos:end]).strip()
        if 250 <= len(body) <= 4200 and is_safe_text(body):
            chunks.append((pos + 1, end, body))
        pos = end + rng.randint(5, 30)
    if len(chunks) > max_chunks:
        chunks = rng.sample(chunks, max_chunks)
    return chunks


def generate_math_prompts(count: int, rng: random.Random, id_prefix: str = "math") -> List[Dict[str, Any]]:
    """Generate diverse, non-trivial, parameterized math/CS/reasoning problems."""
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def add(prompt: str, enable_think: bool = True) -> None:
        h = hashlib.sha1(prompt.encode()).hexdigest()[:14]
        if h in seen:
            return
        seen.add(h)
        out.append({
            "id": f"{id_prefix}_{h}",
            "domain": "math_reasoning",
            "system": "",
            "prompt": prompt,
            "enable_think": enable_think,
        })

    templates = 18
    i = 0
    while len(out) < count and i < count * 4:
        kind = i % templates
        i += 1
        if kind == 0:
            a, b, c = rng.randint(11, 999), rng.randint(13, 999), rng.randint(2, 97)
            d = rng.randint(3, 40)
            add(f"Compute ({a} * {b} + {c}^{d % 5 + 2}) mod {c}. Show every modular reduction step and double-check the final remainder.")
        elif kind == 1:
            n = rng.randint(5, 14)
            k = rng.randint(2, min(6, n - 1))
            m = rng.choice([2, 3, 4, 5, 6, 7, 9])
            add(f"How many {n}-digit integers with strictly increasing digits (or non-decreasing digits from 1..9) have digit sum divisible by {m} and contain at least {k} odd digits? Solve systematically.")
        elif kind == 2:
            r1 = rng.randint(2, 6)
            r2 = rng.randint(-4, 5)
            if r2 == 0 or r2 == r1:
                r2 = -2
            p = -(r1 + r2)
            q = r1 * r2
            c_base = rng.choice([2, 3, 5])
            a0 = rng.randint(0, 7)
            a1 = rng.randint(1, 12)
            add(f"Solve the linear recurrence a_n + ({p})*a_{{n-1}} + ({q})*a_{{n-2}} = {c_base}^n with initial conditions a_0 = {a0}, a_1 = {a1}. Derive the closed form and verify for n = 2, 3, 4.")
        elif kind == 3:
            k_blk = rng.choice([8, 12, 16, 20, 24])
            p0 = round(rng.uniform(0.65, 0.94), 2)
            decay = rng.randint(5, 22)
            base_ms = round(rng.uniform(2.5, 7.5), 2)
            slope_ms = round(rng.uniform(0.08, 0.35), 2)
            add(f"A speculative decoder drafts K={k_blk} tokens with per-position conditional acceptance p_j = {p0} * exp(-j/{decay}) for j=0..K-1. Compute the expected accepted length tau (including the bonus token) and find the optimal verify width K* <= {k_blk} minimizing ms/token when verification takes {base_ms} + {slope_ms}*K ms.", enable_think=(i % 3 != 0))
        elif kind == 4:
            n = rng.randint(8, 30)
            p_num = rng.randint(1, 5)
            p_den = rng.randint(p_num + 2, 12)
            k = rng.randint(2, 6)
            add(f"A biased coin lands heads with probability {p_num}/{p_den}. We toss it {n} times independently. Derive the exact expected number of maximal runs of heads of length at least {k}, and compute the variance for the special case n={min(n, 10)}.")
        elif kind == 5:
            a, b = rng.randint(2, 15), rng.randint(2, 15)
            c, d = rng.randint(1, 9), rng.randint(1, 9)
            n_pow = rng.randint(5, 20)
            add(f"Let M = [[{a}, {b}], [{c}, {d}]]. Find the eigenvalues, eigenvectors, and a closed-form expression for Tr(M^{n_pow}) and det(M^{n_pow}).")
        elif kind == 6:
            v = rng.randint(6, 18)
            e = rng.randint(v, min(v * (v - 1) // 2, v * 3))
            add(f"Consider a simple connected graph G with {v} vertices and {e} edges. Derive tight upper and lower bounds on: (a) the chromatic number, (b) the size of a minimum vertex cover, and (c) the number of fundamental cycles. Construct an extremal example achieving one bound.")
        elif kind == 7:
            a = rng.randint(2, 9)
            b = rng.randint(1, 12)
            lo = rng.randint(0, 3)
            hi = lo + rng.randint(1, 5)
            add(f"Evaluate the definite integral of x^2 * exp(-{a}*x) + {b}/(1 + {a}*x^2) from x={lo} to x={hi}. Give both the exact symbolic expression and a 4-decimal numerical estimate.")
        elif kind == 8:
            mod1 = rng.choice([7, 11, 13, 17, 19, 23])
            mod2 = rng.choice([8, 9, 16, 25, 27])
            r1 = rng.randint(1, mod1 - 1)
            r2 = rng.randint(1, mod2 - 1)
            lo = rng.randint(500, 5000)
            add(f"Find the smallest integer x > {lo} satisfying x ≡ {r1} (mod {mod1}) and x ≡ {r2} (mod {mod2}), and count how many solutions exist in [{lo}, {lo + 10000}].")
        elif kind == 9:
            h = rng.choice([2048, 3072, 4096, 5120])
            v = rng.choice([128000, 151936, 262144])
            r = rng.choice([256, 384, 512])
            bw = rng.choice([1200, 1792, 3350])
            flops = rng.choice([400, 1000, 2000])
            add(f"Compare a dense FP4 LM head [V={v}, d={h}] against a factorized rank-r={r} SlimSpec LM head [d->{r}->{v}] on a GPU with {bw} GB/s HBM bandwidth and {flops} TFLOPS FP4 compute across batch sizes B in {{1, 8, 16, 64}}. Derive memory bytes, FLOPs, roofline latency, and arithmetic intensity.", enable_think=(i % 2 == 0))
        elif kind == 10:
            n = rng.randint(10, 50)
            m = rng.randint(3, 9)
            add(f"Prove or disprove: In any set of {n} integers, there exist {m} distinct integers whose sum is divisible by {m} (or state the exact Erdős-Ginzburg-Ziv threshold and construct a counterexample if {n} is below it).")
        elif kind == 11:
            lam = round(rng.uniform(1.5, 12.0), 1)
            mu = round(lam + rng.uniform(1.0, 8.0), 1)
            c_srv = rng.randint(1, 4)
            add(f"In an M/M/{c_srv} queueing system with arrival rate lambda={lam}/s and per-server service rate mu={mu}/s, derive the steady-state utilization, probability of queueing (Erlang-C), mean waiting time, and p95 latency behavior as lambda approaches {c_srv}*mu.")
        elif kind == 12:
            a, b, c = rng.randint(2, 14), rng.randint(3, 18), rng.randint(4, 20)
            if a + b <= c:
                c = a + b - 1
            add(f"A triangle has side lengths {a}, {b}, and {c}. Compute its exact area (Heron's formula), inradius, circumradius, and the length of the median to the longest side.")
        elif kind == 13:
            p = rng.choice([5, 7, 11, 13, 17, 19, 23, 29, 31])
            g = rng.randint(2, p - 2)
            k = rng.randint(3, p - 2)
            add(f"In the finite field F_{p}, determine the multiplicative order of {g}, check whether {g} is a primitive root mod {p}, and solve {g}^x ≡ {k} (mod {p}) if a solution exists.")
        elif kind == 14:
            n = rng.randint(4, 12)
            w_cap = rng.randint(15, 60)
            items = [(rng.randint(2, 15), rng.randint(5, 40)) for _ in range(n)]
            add(f"Solve the 0/1 knapsack problem with capacity W={w_cap} and (weight, value) items {items}. Show the DP transition, optimal value, and exact chosen subset.", enable_think=True)
        elif kind == 15:
            d = rng.randint(2, 5)
            c_vals = [rng.randint(-6, 6) for _ in range(d + 1)]
            if c_vals[0] == 0:
                c_vals[0] = 1
            poly = " + ".join(f"({c})*x^{d-idx}" for idx, c in enumerate(c_vals))
            add(f"Analyze the polynomial P(x) = {poly}: find its critical points, intervals of monotonicity, inflection points, and count its real roots using Sturm/Descartes sign rules.")
        elif kind == 16:
            n = rng.randint(3, 8)
            k = rng.randint(2, 5)
            add(f"Using generating functions, find the number of integer solutions to x_1 + ... + x_{k} = {n * k} subject to 0 <= x_i <= {n + 2} for all i=1..{k}.")
        else:
            b1 = rng.randint(10, 50)
            b2 = rng.randint(5, 30)
            draw = rng.randint(3, 7)
            add(f"An urn contains {b1} red balls and {b2} blue balls. We draw {draw} balls without replacement. Compute the probability of drawing at least 2 red and at least 1 blue ball, and compare with the binomial approximation with replacement.")

    return out


def generate_tool_prompts(count: int, rng: random.Random, id_prefix: str = "tool") -> List[Dict[str, Any]]:
    """Generate diverse JSON / tool-calling / agentic planning prompts."""
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    tool_catalogs = [
        ("infra_ops", [
            "netbox_list_prefixes(site: str, vrf?: str)",
            "netbox_get_device(name: str)",
            "proxmox_vm_status(node: str, vmid: int)",
            "proxmox_node_metrics(node: str, timeframe: str)",
            "loki_query(logql: str, limit: int, since: str)",
            "mimir_query(promql: str, step?: str)",
            "forge_ci_runs(repo: str, branch: str, limit: int)",
        ], [
            "Audit VLAN {vlan} on node `{node}` after a kernel update on {date} and correlate any packet drops in Loki and Mimir.",
            "Diagnose why VM {vmid} on `{node}` experienced elevated PCIe latency between {t0} and {t1} on {date}.",
            "Verify NetBox IPAM consistency for site `{site}` prefix `{prefix}` and check recent CI deploys for `{repo}`.",
            "Build a read-only pre-flight health check plan for `{node}` before a rolling maintenance window on {date}.",
        ]),
        ("code_agent", [
            "read_file(path: str, start_line: int, end_line: int)",
            "grep_search(pattern: str, dir: str, glob?: str)",
            "run_tests(crate: str, filter?: str)",
            "git_diff(base: str, head: str, path?: str)",
            "create_issue(project: str, title: str, body: str, labels: list[str])",
        ], [
            "Investigate a regression in crate `{crate}` where test `{test}` fails intermittently under `--release`, starting from commit `{sha}`.",
            "Plan parallel read-only searches to locate all callers of `{symbol}` across `{crate}` and verify ABI layout assertions.",
            "Triage a compiler warning and potential UB in `{path}` without modifying unrelated modules, then file a tracking issue.",
        ]),
        ("data_analytics", [
            "sql_query(database: str, query: str, timeout_s: int)",
            "fetch_parquet_schema(uri: str)",
            "plot_timeseries(metric: str, start: str, end: str, group_by: str)",
            "export_csv(query_id: str, path: str)",
            "send_alert(channel: str, severity: str, summary: str)",
        ], [
            "Investigate a {pct}% spike in p99 API latency for tenant `{tenant}` on {date} across region `{region}` and export the top 20 slow endpoints.",
            "Validate daily ETL completeness for table `{table}` partitioned by {date}, checking row-count drift against the 7-day rolling median.",
            "Compute cohort retention for signups between {date} and 30 days later, segmented by plan tier `{tier}`.",
        ]),
        ("travel_finance", [
            "search_flights(origin: str, dest: str, date: str, cabin?: str)",
            "search_trains(origin: str, dest: str, date: str)",
            "get_weather(city: str, date: str)",
            "convert_currency(amount: float, from_ccy: str, to_ccy: str)",
            "book_hotel(city: str, checkin: str, nights: int, max_eur: float)",
        ], [
            "Plan a {nights}-night business trip from {orig} to {dest} starting {date} with a hotel budget of {budget} EUR, comparing rail and flight options plus weather.",
            "Compare total EUR cost of a multi-city itinerary {orig} -> {dest} -> {dest2} starting {date} with currency conversion.",
        ]),
        ("ml_training", [
            "gpu_inventory(host: str)",
            "list_checkpoints(run_dir: str)",
            "eval_checkpoint(ckpt: str, val_shard: str, batch_size: int)",
            "pack_nvfp4(ckpt: str, out_path: str, verify: bool)",
            "log_experiment(run_id: str, metrics: dict)",
        ], [
            "Evaluate the latest 3 checkpoints in `{run_dir}` on `{val_shard}`, verify VRAM headroom on `{host}`, and pack the highest-tau model to NVFP4.",
            "Compare distillation run `{run_id}` against baseline on `{val_shard}` and log per-slot top-1/top-5 and tau metrics.",
        ]),
    ]

    nodes = ["gpu02", "gpu01", "pve01", "pve02", "sub05", "git04", "nfs01"]
    sites = ["hartl-dc1", "graz-pop", "vienna-ix"]
    repos = ["chaOS-sn-mc-blackwell", "ansible", "nfa-engine", "switchyard"]
    crates = ["unikernel", "host-proxy", "inference", "gpu-runtime", "scheduler"]
    symbols = ["record_dash_draft", "step_nc_df16", "write_df_scalars", "encode_chat", "pack_nvfp4"]
    cities = ["Graz", "Vienna", "Zurich", "Munich", "Prague", "Ljubljana", "Milan", "Frankfurt", "Amsterdam", "Basel"]
    tenants = ["acme-eu", "nordic-fin", "alpen-med", "styria-grid", "vienna-pay"]
    regions = ["eu-central-1", "at-styria-1", "de-fra-1", "ch-zrh-1"]
    tables = ["events_raw", "billing_ledger", "inference_traces", "audit_log"]

    sys_variants = [
        "Respond strictly with a valid JSON object containing `plan` (short string) and `tool_calls` (array of `{name, arguments}`). No prose outside JSON.",
        "You are a precise function-calling assistant. Emit valid JSON with `reasoning_steps` (list of strings) and `calls` (list of `{id, tool, args, depends_on}`).",
        "First explain your diagnostic strategy briefly, then emit a fenced ```json block with the exact ordered tool calls.",
    ]

    i = 0
    while len(out) < count and i < count * 3:
        i += 1
        cat_name, tools, task_tmpls = tool_catalogs[i % len(tool_catalogs)]
        tmpl = task_tmpls[(i // len(tool_catalogs)) % len(task_tmpls)]
        orig, dest, dest2 = rng.sample(cities, 3)
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        h0 = rng.randint(0, 21)
        prompt_body = tmpl.format(
            vlan=rng.choice([3103, 3110, 3120, 3140, 3200]),
            node=rng.choice(nodes),
            site=rng.choice(sites),
            prefix=f"2a10:bd40:dead:{rng.randint(3100, 3299)}::/64",
            repo=rng.choice(repos),
            vmid=rng.randint(100, 999),
            date=f"2026-{month:02d}-{day:02d}",
            t0=f"{h0:02d}:00 UTC",
            t1=f"{h0+2:02d}:00 UTC",
            crate=rng.choice(crates),
            test=f"test_{rng.choice(['pdl', 'kv_ring', 'nvfp4', 'accept', 'ipc', 'rope'])}_{rng.randint(1, 99)}",
            sha=f"{rng.randint(0x1000000, 0xFFFFFFF):07x}",
            symbol=rng.choice(symbols),
            path=f"crates/{rng.choice(crates)}/src/{rng.choice(['main', 'engine', 'nemochonk', 'scheduler', 'ipc'])}.rs",
            pct=rng.randint(15, 340),
            tenant=rng.choice(tenants),
            region=rng.choice(regions),
            table=rng.choice(tables),
            tier=rng.choice(["starter", "pro", "enterprise"]),
            nights=rng.randint(1, 5),
            orig=orig,
            dest=dest,
            dest2=dest2,
            budget=rng.choice([120, 160, 210, 280, 350]),
            run_dir=f"/var/tmp/dash-overnight/run_{rng.randint(1, 50)}",
            val_shard=f"val_shard_{rng.randint(0, 9)}.bin",
            host=rng.choice(["sub05", "gpu02"]),
            run_id=f"dash-tierc-{rng.randint(100, 999)}",
        )
        tools_str = "\n".join(f"- `{t}`" for t in tools)
        full_prompt = f"Available tools:\n{tools_str}\n\nTask:\n{prompt_body}"
        h = hashlib.sha1((full_prompt + str(i % 3)).encode()).hexdigest()[:14]
        if h in seen:
            continue
        seen.add(h)
        out.append({
            "id": f"{id_prefix}_{cat_name}_{h}",
            "domain": "tool_calling",
            "system": sys_variants[i % len(sys_variants)],
            "prompt": full_prompt,
            "enable_think": (i % 3 == 0),
        })
    return out


def generate_german_tech_prompts(count: int, rng: random.Random, id_prefix: str = "de_tech") -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    modifiers = [
        "Fokussiere auf hohe Verfügbarkeit und messbare SLOs.",
        "Gehe besonders auf kleine Teams ohne eigenes 24/7-NOC ein.",
        "Berücksichtige explizit IPv6-First-Umgebungen und Linux-Bordmittel.",
        "Füge eine kurze Tabelle mit Vor- und Nachteilen hinzu.",
        "Bleibe unter 500 Wörtern, aber liefere konkrete Zahlen und Beispiele.",
        "Erkläre zusätzlich, welche Metriken man in Prometheus/Mimir beobachten sollte.",
        "Zeige auch typische Fehlkonfigurationen und wie man sie erkennt.",
        "Schreibe für einen erfahrenen Systemarchitekten ohne Einführungsklischees.",
    ]
    i = 0
    while len(out) < count and i < count * 3:
        area, subs = GERMAN_TECH_TOPICS[i % len(GERMAN_TECH_TOPICS)]
        sub = subs[(i // len(GERMAN_TECH_TOPICS)) % len(subs)]
        style = GERMAN_STYLES[(i // 7) % len(GERMAN_STYLES)]
        mod = modifiers[(i // 13) % len(modifiers)]
        mod2 = modifiers[(i // 31 + 3) % len(modifiers)]
        prompt = style.format(area=area, sub=sub) + f" {mod}"
        if i >= 300:
            prompt += f" {mod2}"
        i += 1
        h = hashlib.sha1(prompt.encode()).hexdigest()[:14]
        if h in seen:
            continue
        seen.add(h)
        out.append({
            "id": f"{id_prefix}_{h}",
            "domain": "german_tech",
            "system": "",
            "prompt": prompt,
            "enable_think": (i % 2 == 1),
        })
    return out


def build_prompt_bank(args: argparse.Namespace) -> Dict[str, Any]:
    rng = random.Random(args.seed)
    roots = [Path(r) for r in args.repo_roots if Path(r).exists()]

    # Discover all repos and hold out 10% of repos strictly for validation (zero train/val overlap!)
    all_files = list(iter_repo_files(roots))
    repos = sorted({repo for repo, _ in all_files})
    rng.shuffle(repos)
    val_repo_count = max(8, len(repos) // 10)
    val_repos = set(repos[:val_repo_count])
    # Always ensure `claude-fuer-deutsches-recht` has files in both splits by file-level hash if present
    german_legal_repo = "public-repos/claude-fuer-deutsches-recht"
    if german_legal_repo in val_repos:
        val_repos.remove(german_legal_repo)

    train_by_domain: Dict[str, List[Dict[str, Any]]] = {
        "code_rust_cuda": [],
        "code_python_systems": [],
        "math_reasoning": [],
        "german_tech": [],
        "tool_calling": [],
    }
    val_by_domain: Dict[str, List[Dict[str, Any]]] = {k: [] for k in train_by_domain}
    seen_hashes: Set[str] = set()

    rng.shuffle(all_files)
    lang_map = {
        ".rs": "Rust",
        ".cu": "CUDA C++",
        ".cuh": "CUDA header",
        ".c": "C",
        ".h": "C/C++ header",
        ".cpp": "C++",
        ".hpp": "C++ header",
        ".wgsl": "WGSL shader",
        ".py": "Python",
        ".ts": "TypeScript",
        ".tsx": "TypeScript/React",
        ".js": "JavaScript",
        ".go": "Go",
        ".sh": "Bash",
        ".sql": "SQL",
        ".toml": "TOML config",
        ".yaml": "YAML config",
    }

    target_rust = args.target_rust
    target_py = args.target_py
    target_de_docs = args.target_german_docs

    for repo_name, path in all_files:
        ext = path.suffix.lower()
        is_val = repo_name in val_repos
        if repo_name == german_legal_repo:
            is_val = (hashlib.sha1(str(path).encode()).digest()[0] < 20)

        if ext in RUST_CUDA_EXTS:
            bucket = val_by_domain["code_rust_cuda"] if is_val else train_by_domain["code_rust_cuda"]
            cap = args.val_per_domain * 3 if is_val else target_rust
            if len(bucket) >= cap:
                continue
            chunks = slice_file_chunks(path, max_chunks=3, rng=rng)
            lang = lang_map.get(ext, ext.lstrip("."))
            for s_line, e_line, body in chunks:
                if len(bucket) >= cap:
                    break
                task = rng.choice(RUST_TASKS).format(lang=lang)
                prompt = f"{task}\n\nFile: `{path.name}` (lines {s_line}-{e_line})\n```{ext.lstrip('.')}\n{body}\n```"
                h = hashlib.sha1(prompt.encode()).hexdigest()[:14]
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                bucket.append({
                    "id": f"rc_{h}",
                    "domain": "code_rust_cuda",
                    "system": "",
                    "prompt": prompt,
                    "enable_think": rng.random() < 0.45,
                })
        elif ext in PY_SYS_EXTS:
            bucket = val_by_domain["code_python_systems"] if is_val else train_by_domain["code_python_systems"]
            cap = args.val_per_domain * 3 if is_val else target_py
            if len(bucket) >= cap:
                continue
            chunks = slice_file_chunks(path, max_chunks=2, rng=rng)
            lang = lang_map.get(ext, ext.lstrip("."))
            for s_line, e_line, body in chunks:
                if len(bucket) >= cap:
                    break
                task = rng.choice(PY_SYS_TASKS).format(lang=lang)
                prompt = f"{task}\n\nFile: `{path.name}` (lines {s_line}-{e_line})\n```{ext.lstrip('.')}\n{body}\n```"
                h = hashlib.sha1(prompt.encode()).hexdigest()[:14]
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                bucket.append({
                    "id": f"ps_{h}",
                    "domain": "code_python_systems",
                    "system": "",
                    "prompt": prompt,
                    "enable_think": rng.random() < 0.45,
                })
        elif ext in DOC_EXTS:
            # Prefer German docs (detected by umlauts / German stopwords) for german_tech
            if not is_val and len(train_by_domain["german_tech"]) >= target_de_docs:
                continue
            if is_val and len(val_by_domain["german_tech"]) >= args.val_per_domain * 2:
                continue
            chunks = slice_file_chunks(path, max_chunks=2, rng=rng, min_lines=15, max_lines=60)
            for s_line, e_line, body in chunks:
                low = body.lower()
                is_de = (
                    repo_name == german_legal_repo
                    or sum(w in low for w in (" und ", " der ", " die ", " das ", " nicht ", " für ", " mit ", " ist ")) >= 4
                )
                if not is_de:
                    continue
                bucket = val_by_domain["german_tech"] if is_val else train_by_domain["german_tech"]
                task = rng.choice(GERMAN_DOC_TASKS)
                prompt = f"{task}\n\n---\n{body}\n---"
                h = hashlib.sha1(prompt.encode()).hexdigest()[:14]
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                bucket.append({
                    "id": f"de_{h}",
                    "domain": "german_tech",
                    "system": "",
                    "prompt": prompt,
                    "enable_think": rng.random() < 0.4,
                })

    # Synthetic/parameterized high-diversity math, tool-calling, and German tech prompts
    rng_val = random.Random(args.seed + 99991)
    train_by_domain["math_reasoning"] = generate_math_prompts(args.target_math, rng, "math_tr")
    val_by_domain["math_reasoning"] = generate_math_prompts(args.val_per_domain, rng_val, "math_va")

    train_by_domain["tool_calling"] = generate_tool_prompts(args.target_tools, rng, "tool_tr")
    val_by_domain["tool_calling"] = generate_tool_prompts(args.val_per_domain, rng_val, "tool_va")

    extra_de_train = generate_german_tech_prompts(args.target_german_tech, rng, "det_tr")
    extra_de_val = generate_german_tech_prompts(max(20, args.val_per_domain // 2), rng_val, "det_va")
    train_by_domain["german_tech"].extend(extra_de_train)
    val_by_domain["german_tech"].extend(extra_de_val)

    # Final stratified validation set (exact val_per_domain per domain)
    val_rows: List[Dict[str, Any]] = []
    val_ids: Set[str] = set()
    for dom, items in val_by_domain.items():
        rng.shuffle(items)
        chosen = items[: args.val_per_domain]
        for r in chosen:
            val_rows.append(r)
            val_ids.add(r["id"])

    # Interleave domains cleanly in train so every rolling 1M-token shard has balanced multi-domain coverage!
    for items in train_by_domain.values():
        rng.shuffle(items)

    train_rows: List[Dict[str, Any]] = []
    dom_order = ["code_rust_cuda", "code_python_systems", "math_reasoning", "german_tech", "tool_calling"]
    dom_weights = {
        "code_rust_cuda": 3,
        "code_python_systems": 3,
        "math_reasoning": 2,
        "german_tech": 1,
        "tool_calling": 1,
    }
    cursors = {d: 0 for d in dom_order}
    while True:
        progressed = False
        for d in dom_order:
            w = dom_weights[d]
            items = train_by_domain[d]
            for _ in range(w):
                if cursors[d] < len(items):
                    row = items[cursors[d]]
                    cursors[d] += 1
                    if row["id"] not in val_ids:
                        train_rows.append(row)
                    progressed = True
        if not progressed:
            break

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_prompts.jsonl"
    val_path = out_dir / "val_prompts.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "train_domains": {d: len(v) for d, v in train_by_domain.items()},
        "val_domains": {d: sum(1 for r in val_rows if r["domain"] == d) for d in dom_order},
        "train_path": str(train_path),
        "val_path": str(val_path),
        "repos_scanned": len(repos),
        "val_holdout_repos": len(val_repos),
    }
    (out_dir / "prompt_bank_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Tier C multi-domain prompt bank + stratified val split")
    ap.add_argument("--out-dir", default="/var/tmp/dash-overnight/prompts")
    ap.add_argument(
        "--repo-roots",
        nargs="+",
        default=["/home/sub/public-repos", "/home/sub/repos/sub-net/microkernels"],
    )
    ap.add_argument("--target-rust", type=int, default=20000)
    ap.add_argument("--target-py", type=int, default=20000)
    ap.add_argument("--target-math", type=int, default=15000)
    ap.add_argument("--target-german-docs", type=int, default=6000)
    ap.add_argument("--target-german-tech", type=int, default=2000)
    ap.add_argument("--target-tools", type=int, default=8000)
    ap.add_argument("--val-per-domain", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    summary = build_prompt_bank(args)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
