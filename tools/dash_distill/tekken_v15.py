#!/usr/bin/env python3
"""Exact Tekken v15 (Mistral 5 NemoChonk-Nano-95B) tokenizer + MistralV7 chat encoder.

Matches `crates/host-proxy/src/tokenizer.rs` (`TekkenTokenizer`) bit-for-bit using
`tiktoken.Encoding` backed directly by `nemochonk-tekken.json`.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import tiktoken

# Exact Tekken v15 control token IDs (0..999) matching `crates/host-proxy/src/tokenizer.rs`
TEKKEN_BOS = 1
TEKKEN_EOS = 2
TEKKEN_INST_START = 3
TEKKEN_INST_END = 4
TEKKEN_TOOLS_START = 5
TEKKEN_TOOLS_END = 6
TEKKEN_TOOL_RESULTS_START = 7
TEKKEN_TOOL_RESULTS_END = 8
TEKKEN_TOOL_CALLS = 9
TEKKEN_IMG = 10
TEKKEN_PAD = 11
TEKKEN_IMG_BREAK = 12
TEKKEN_IMG_END = 13
TEKKEN_SYS_START = 17
TEKKEN_SYS_END = 18
TEKKEN_ARGS = 32
TEKKEN_THINK_START = 34
TEKKEN_THINK_END = 35
TEKKEN_SETTINGS_START = 36
TEKKEN_SETTINGS_END = 37


class TekkenV15Tokenizer:
    """Fast BPE Tekken v15 tokenizer matching `host-proxy`'s `TekkenTokenizer`."""

    def __init__(self, tekken_json_path: str | Path):
        path = Path(tekken_json_path)
        root = json.loads(path.read_text(encoding="utf-8"))
        cfg = root["config"]
        self.num_special: int = int(cfg.get("default_num_special_tokens", 1000))
        self.vocab_size: int = int(cfg.get("default_vocab_size", 262_144))
        self.pattern: str = str(cfg["pattern"])

        mergeable_ranks: Dict[bytes, int] = {}
        self.id_to_bytes: List[bytes] = [b""] * self.vocab_size

        for item in root.get("special_tokens", []):
            rank = int(item["rank"])
            tstr = item.get("token_str")
            if tstr is not None and 0 <= rank < self.vocab_size:
                self.id_to_bytes[rank] = tstr.encode("utf-8")

        max_rank = self.vocab_size - self.num_special
        for item in root["vocab"]:
            rank = int(item["rank"])
            if rank >= max_rank:
                continue
            raw = base64.b64decode(item["token_bytes"])
            mergeable_ranks[raw] = rank
            self.id_to_bytes[rank + self.num_special] = raw

        self._enc = tiktoken.Encoding(
            name="tekken_v15",
            pat_str=self.pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens={},
        )

    def encode_ordinary(self, text: str) -> List[int]:
        if not text:
            return []
        return [r + self.num_special for r in self._enc.encode_ordinary(text)]

    def decode(self, ids: Sequence[int], skip_special: bool = False) -> str:
        parts: List[bytes] = []
        for tid in ids:
            if skip_special and tid < self.num_special:
                continue
            if 0 <= tid < self.vocab_size:
                parts.append(self.id_to_bytes[tid])
        return b"".join(parts).decode("utf-8", errors="replace")

    def encode_chat_prompt(
        self,
        messages: Sequence[Tuple[str, str]],
        enable_thinking: bool = False,
        reasoning_effort: Optional[str] = None,
        tools_json: Optional[Sequence[str]] = None,
    ) -> List[int]:
        """Encode chat prompt messages matching `TekkenTokenizer::encode_chat`."""
        if reasoning_effort is not None:
            e = reasoning_effort.lower()
            effort = e if e in ("low", "high", "max") else ("high" if enable_thinking else "low")
        else:
            effort = "high" if enable_thinking else "low"

        tokens: List[int] = [TEKKEN_BOS]
        first_user = True
        for role, text in messages:
            if role in ("system", "developer"):
                tokens.append(TEKKEN_SYS_START)
                if text:
                    tokens.extend(self.encode_ordinary(text))
                tokens.append(TEKKEN_SYS_END)
            elif role == "user":
                if first_user:
                    if tools_json:
                        tokens.append(TEKKEN_TOOLS_START)
                        tokens.extend(self.encode_ordinary("[" + ",".join(tools_json) + "]"))
                        tokens.append(TEKKEN_TOOLS_END)
                    tokens.append(TEKKEN_SETTINGS_START)
                    tokens.extend(self.encode_ordinary(f'{{"reasoning_effort":"{effort}"}}'))
                    tokens.append(TEKKEN_SETTINGS_END)
                    first_user = False
                tokens.append(TEKKEN_INST_START)
                if text:
                    tokens.extend(self.encode_ordinary(text))
                tokens.append(TEKKEN_INST_END)
            elif role == "assistant":
                if text:
                    tokens.extend(self.encode_ordinary(text))
                tokens.append(TEKKEN_EOS)
            elif role == "tool":
                tokens.append(TEKKEN_TOOL_RESULTS_START)
                if text:
                    tokens.extend(self.encode_ordinary(text))
                tokens.append(TEKKEN_TOOL_RESULTS_END)
        # Empty reasoning block skips thinking cleanly when `enable_thinking == false`
        # (exact 1-to-1 match to `crates/host-proxy/src/tokenizer.rs` `TekkenTokenizer::encode_chat`).
        if not enable_thinking:
            tokens.append(TEKKEN_THINK_START)
            tokens.append(TEKKEN_THINK_END)
        return tokens

    def encode_rollout_trace(
        self,
        prompt: str,
        response: str,
        system: str = "",
        reasoning_content: str = "",
        enable_thinking: bool = False,
        history: Optional[Sequence[Tuple[str, str]]] = None,
    ) -> Tuple[List[int], int]:
        """Return `(full_token_ids, prompt_len)` matching live NemoChonk token stream."""
        msgs: List[Tuple[str, str]] = []
        if system:
            msgs.append(("system", system))
        if history:
            msgs.extend(history)
        msgs.append(("user", prompt))
        p_ids = self.encode_chat_prompt(msgs, enable_thinking=enable_thinking)
        prompt_len = len(p_ids)

        a_ids: List[int] = []
        if enable_thinking and reasoning_content:
            a_ids.append(TEKKEN_THINK_START)
            a_ids.extend(self.encode_ordinary(reasoning_content))
            a_ids.append(TEKKEN_THINK_END)
        if response:
            a_ids.extend(self.encode_ordinary(response))
        a_ids.append(TEKKEN_EOS)
        return p_ids + a_ids, prompt_len


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Verify Tekken v15 tokenizer round-trip")
    ap.add_argument("--tekken", required=True, help="Path to nemochonk-tekken.json")
    args = ap.parse_args()
    tok = TekkenV15Tokenizer(args.tekken)
    sample = "Hello! 347 * 829 = 287663. Rust: `fn foo<T: Copy>(x: &[T]) -> usize { x.len() }`. Grüße aus der Steiermark!"
    ids = tok.encode_ordinary(sample)
    dec = tok.decode(ids)
    assert dec == sample, f"Roundtrip mismatch:\n{dec!r}\n!=\n{sample!r}"
    full, plen = tok.encode_rollout_trace(
        prompt="Compute 2+2.",
        response="4.",
        reasoning_content="2+2 is 4.",
        enable_thinking=True,
    )
    print(
        f"[tekken_v15] PASS vocab={tok.vocab_size} special={tok.num_special} "
        f"sample_len={len(ids)} trace_len={len(full)} prompt_len={plen} "
        f"first_ids={full[:10]}",
        flush=True,
    )
