#!/usr/bin/env python3
"""Track Y Streaming Trainer: Exact 5L DFlash-2 Fine-Tuning on Heretic+MXCode (`flags=0x11`).

Consumes `CHNCFEAT` v1 `TOP64 | DF_TAPS` (`flags = 0x11`) rolling shards:
- Exact 1-to-1 `DFlash2DraftModel` (`81/81` keys matching `nemochonk-nano-95b-dflash2`)
- Exact frozen Heretic `tok_embeddings.weight` (CPU) + frozen exact Heretic `output.weight` `lm_head`
- Zero-activation-VRAM exact full-262K top-64 KL loss (`_FrozenExactTop64KLFn`) across all 15 draft
  slots (`s1..s15` predicting `tokens[A+1 .. A+15]`) with exponential slot decay `w_k = exp(-k/7)`
- Moonlight-scaled `Muon` + `AdamWBF16SR` (unbiased BF16 stochastic rounding, 0 underflow)
- Strict `sub05` VRAM safety guard + rolling shard auto-delete (`< 65 GiB` active disk)
- Held-out `val_df2_chncfeat.bin` evaluator reporting exact `val_loss`, per-slot `s1..s15` `top1/top5`,
  per-domain & overall exact greedy `tau` (apples-to-apples with live `df2_acc`!) + auto-export of
  `best_tau_hf/model.safetensors` ready for `tools/pack_nemochonk_mxfp4.py --upgrade-from`!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

try:
    from .model_dflash2_ft import DFlash2Config, DFlash2DraftModel
    from .teacher_dump_client import ChncFeatRecord, TeacherFeatureShardReader
    from .train_dash import (
        AdamWBF16SR,
        Muon,
        apply_vram_safety_guard,
        cosine_lr_multiplier,
        discover_ready_shards,
        exact_lm_head_topk,
        frozen_exact_top64_kl_loss,
        quantize_lm_head_per_row_i8,
        query_gpu_vram_mib,
    )
except ImportError:
    from model_dflash2_ft import DFlash2Config, DFlash2DraftModel
    from teacher_dump_client import ChncFeatRecord, TeacherFeatureShardReader
    from train_dash import (
        AdamWBF16SR,
        Muon,
        apply_vram_safety_guard,
        cosine_lr_multiplier,
        discover_ready_shards,
        exact_lm_head_topk,
        frozen_exact_top64_kl_loss,
        quantize_lm_head_per_row_i8,
        query_gpu_vram_mib,
    )


def build_df2_batch(
    samples: Sequence[Tuple[torch.Tensor, int, int, ChncFeatRecord, int]],
    cfg: DFlash2Config,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """Assemble exact 1-to-1 `DFlash2DraftModel` mini-batch from `flags=0x11` `CHNCFEAT` records.

    For each anchor `A = rec.anchors[ai]`:
      - `block_ids`: `[tokens[A], 999, 999, ..., 999]` (`[B, 16]`)
      - `df_taps`: `rec.df_taps[:A]` (`[B, C_max, 5, 3072]`, padded to max `A` in batch)
      - `ctx_mask`: `[B, C_max]` bool (`pos < A`)
      - `pos_offset`: `[B]` int64 (`A`)
      - `top64_ids`: `[B, 15, 64]` (ALL 15 slots `0..14` predicting `T1..T15`!)
      - `top64_logits`: `[B, 15, 64]`
    """
    bsz = len(samples)
    block_ids = torch.full((bsz, cfg.block_size), cfg.mask_token_id, dtype=torch.long)
    pos_offsets = torch.zeros(bsz, dtype=torch.long)
    max_a = max(int(rec.anchors[ai].item()) for (_, _, _, rec, ai) in samples)
    max_a = max(1, max_a)

    taps_buf = torch.zeros((bsz, max_a, cfg.num_taps, cfg.hidden_size), dtype=dtype)
    ctx_mask = torch.zeros((bsz, max_a), dtype=torch.bool)
    top64_ids_list: List[torch.Tensor] = []
    top64_logits_list: List[torch.Tensor] = []
    domain_ids: List[int] = []
    is_nothink: List[bool] = []

    for b, (tokens, plen, dom_id, rec, ai) in enumerate(samples):
        assert rec.df_taps is not None and rec.top64_ids is not None and rec.top64_logits is not None
        a_pos = int(rec.anchors[ai].item())
        pos_offsets[b] = a_pos
        block_ids[b, 0] = int(tokens[a_pos].item())
        taps_buf[b, :a_pos] = rec.df_taps[:a_pos].to(dtype)
        ctx_mask[b, :a_pos] = True
        top64_ids_list.append(rec.top64_ids[ai, :15, :])
        top64_logits_list.append(rec.top64_logits[ai, :15, :])
        domain_ids.append(dom_id)
        # Detect `no_think` sequences by exact `[THINK][/THINK]` ([34, 35]) prompt suffix
        nt = bool(plen >= 2 and int(tokens[plen - 2].item()) == 34 and int(tokens[plen - 1].item()) == 35)
        is_nothink.append(nt)

    return {
        "block_ids": block_ids,
        "df_taps": taps_buf.to(device=device, non_blocking=True),
        "ctx_mask": ctx_mask.to(device=device, non_blocking=True),
        "pos_offset": pos_offsets.to(device=device),
        "top64_ids": torch.stack(top64_ids_list, dim=0).to(device=device, non_blocking=True),
        "top64_logits": torch.stack(top64_logits_list, dim=0).to(device=device, non_blocking=True),
        "domain_ids": domain_ids,
        "is_nothink": is_nothink,
    }


@torch.no_grad()
def evaluate_df2_shard(
    model: DFlash2DraftModel,
    val_bin_path: Path,
    exact_lm_head_w: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 2,
    max_anchors: int = 512,
    vocab_chunk: int = 32768,
    exact_lm_head_sc: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Evaluate exact held-out `val_loss`, per-slot `s1..s15` `top1/top5`, and exact greedy `tau`."""
    was_training = model.training
    model.eval()
    rdr = TeacherFeatureShardReader(val_bin_path)
    total_anchors = min(len(rdr), max_anchors)
    if total_anchors < len(rdr):
        step = len(rdr) / float(total_anchors)
        anchor_indices = [int(i * step) for i in range(total_anchors)]
    else:
        anchor_indices = list(range(len(rdr)))

    k_slots = model.cfg.block_size - 1  # 15 slots (T1..T15)
    loss_sum = 0.0
    n_eval = 0
    slot_top1 = torch.zeros(k_slots, dtype=torch.float64)
    slot_top5 = torch.zeros(k_slots, dtype=torch.float64)
    tau_sum = 0.0
    dom_stats: Dict[str, Dict[str, float]] = {}
    mode_stats: Dict[str, Dict[str, float]] = {
        "think": {"n": 0.0, "tau": 0.0, "s1": 0.0, "top1": 0.0},
        "nothink": {"n": 0.0, "tau": 0.0, "s1": 0.0, "top1": 0.0},
    }

    rec_cache: Dict[int, Tuple[torch.Tensor, int, int, ChncFeatRecord]] = {}

    def get_rec(ri: int) -> Tuple[torch.Tensor, int, int, ChncFeatRecord]:
        if ri not in rec_cache:
            if len(rec_cache) > 8:
                rec_cache.clear()
            rec_cache[ri] = rdr.read_record(ri)
        return rec_cache[ri]

    for b0 in range(0, len(anchor_indices), batch_size):
        chunk_idx = anchor_indices[b0 : b0 + batch_size]
        samples = []
        for flat_i in chunk_idx:
            ri, ai = rdr.anchor_map[flat_i]
            tokens, plen, dom_id, rec = get_rec(ri)
            samples.append((tokens, plen, dom_id, rec, ai))
        batch = build_df2_batch(samples, model.cfg, device=device, dtype=dtype)
        h = model.forward_hidden(
            batch["block_ids"],
            df_taps=batch["df_taps"],
            pos_offset=batch["pos_offset"],
            ctx_mask=batch["ctx_mask"],
        )
        h_draft = h[:, 1:, :]  # [B, 15, D] predicting T1..T15!
        loss = frozen_exact_top64_kl_loss(
            h_draft,
            exact_lm_head_w,
            batch["top64_ids"],
            batch["top64_logits"],
            vocab_chunk=vocab_chunk,
            w_scale=exact_lm_head_sc,
        )
        bsz = h_draft.shape[0]
        loss_sum += float(loss.item()) * bsz

        _, top5_ids = exact_lm_head_topk(
            h_draft, exact_lm_head_w, k=5, vocab_chunk=vocab_chunk, w_scale=exact_lm_head_sc
        )
        top5_cpu = top5_ids.cpu()
        teacher_top1 = batch["top64_ids"][:, :, 0].cpu().long()  # [B, 15]
        match1 = (top5_cpu[:, :, 0] == teacher_top1)
        match5 = (top5_cpu == teacher_top1.unsqueeze(-1)).any(dim=-1)

        slot_top1 += match1.sum(dim=0).double()
        slot_top5 += match5.sum(dim=0).double()

        for bi in range(bsz):
            run = 0
            for ok in match1[bi].tolist():
                if ok:
                    run += 1
                else:
                    break
            tau = 1.0 + run  # 1 bonus token + consecutive accepted draft tokens (max 16.0)
            tau_sum += tau

            d_id = batch["domain_ids"][bi]
            d_name = rdr.domains[d_id] if d_id < len(rdr.domains) else f"dom_{d_id}"
            ds = dom_stats.setdefault(d_name, {"n": 0.0, "tau": 0.0, "s1": 0.0, "top1": 0.0})
            ds["n"] += 1.0
            ds["tau"] += tau
            ds["s1"] += float(match1[bi, 0].item())
            ds["top1"] += float(match1[bi].float().mean().item())

            m_key = "nothink" if batch["is_nothink"][bi] else "think"
            ms = mode_stats[m_key]
            ms["n"] += 1.0
            ms["tau"] += tau
            ms["s1"] += float(match1[bi, 0].item())
            ms["top1"] += float(match1[bi].float().mean().item())

        n_eval += bsz

    rdr.close()
    if was_training:
        model.train()

    n_safe = max(1, n_eval)
    s_top1 = [round(float(x / n_safe), 4) for x in slot_top1.tolist()]
    s_top5 = [round(float(x / n_safe), 4) for x in slot_top5.tolist()]
    dom_summary = {
        k: {
            "n": int(v["n"]),
            "tau": round(v["tau"] / max(1.0, v["n"]), 3),
            "s1_top1": round(v["s1"] / max(1.0, v["n"]), 4),
            "mean_top1": round(v["top1"] / max(1.0, v["n"]), 4),
        }
        for k, v in sorted(dom_stats.items())
    }
    n_th = int(mode_stats["think"]["n"])
    n_nt = int(mode_stats["nothink"]["n"])
    tau_th = round(mode_stats["think"]["tau"] / max(1, n_th), 3) if n_th > 0 else None
    tau_nt = round(mode_stats["nothink"]["tau"] / max(1, n_nt), 3) if n_nt > 0 else None
    return {
        "n_anchors": n_eval,
        "val_loss": round(loss_sum / n_safe, 4),
        "tau": round(tau_sum / n_safe, 3),
        "tau_think": tau_th,
        "tau_nothink": tau_nt,
        "n_think": n_th,
        "n_nothink": n_nt,
        "s1_top1": s_top1[0],
        "mean_top1": round(sum(s_top1) / len(s_top1), 4),
        "mean_top5": round(sum(s_top5) / len(s_top5), 4),
        "slot_top1_s1_s15": s_top1,
        "slot_top5_s1_s15": s_top5,
        "domains": dom_summary,
    }


def save_df2_ckpt(
    path: Path,
    model: DFlash2DraftModel,
    opt_muon: Optional[Muon],
    opt_adamw: Optional[AdamWBF16SR],
    meta: Dict[str, Any],
    include_opt: bool = True,
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if k != "embed_tokens.weight"}
    payload: Dict[str, Any] = {"config": model.cfg.to_dict(), "state_dict": sd, **meta}
    if include_opt and opt_muon is not None and opt_adamw is not None:
        payload["opt_muon"] = opt_muon.state_dict()
        payload["opt_adamw"] = opt_adamw.state_dict()
    torch.save(payload, tmp)
    tmp.replace(path)


def run_train(args: argparse.Namespace) -> None:
    from safetensors import safe_open

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    def _query_vram_and_util() -> Tuple[int, int, int, int]:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip().splitlines()[0]
            fm, um, tm, ut = (int(x.strip()) for x in out.split(","))
            return fm, um, tm, ut
        except Exception:
            return 0, 0, 0, 0

    _LIVE_GAME_MARKERS = ("pathofexile", "steam_app_")
    _HEAVY_APP_MARKERS = ("nfa-dev-client", "nfa-prototype")

    def _detect_live_game() -> Optional[str]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=process_name,used_memory", "--format=csv,noheader"],
                text=True,
                timeout=5,
            )
            for line in out.splitlines():
                low = line.lower()
                for mk in _LIVE_GAME_MARKERS:
                    if mk in low:
                        return line.strip()[:96]
                for mk in _HEAVY_APP_MARKERS:
                    if mk in low:
                        # Only yield to NFA client when actively rendering (> 500 MiB VRAM),
                        # not idle/headless 200 MiB proof daemons.
                        try:
                            mib = int(line.rsplit(",", 1)[-1].replace("MiB", "").strip())
                        except Exception:
                            mib = 0
                        if mib >= 500:
                            return line.strip()[:96]
        except Exception:
            pass
        try:
            out = subprocess.check_output(["ps", "-eo", "comm"], text=True, timeout=5)
            for line in out.splitlines():
                low = line.strip().lower()
                for mk in _LIVE_GAME_MARKERS:
                    if mk in low:
                        return line.strip()[:96]
        except Exception:
            pass
        return None

    free_m, used_m, tot_m, gpu_util = _query_vram_and_util()
    if device.type == "cuda" and args.wait_for_vram_mib > 0:
        stable_ok = 0
        while stable_ok < 2:
            game = _detect_live_game()
            if game is None and free_m >= args.wait_for_vram_mib and gpu_util <= args.wait_max_util:
                stable_ok += 1
                if stable_ok < 2:
                    print(
                        f"[vram-guard] sub05 GPU looks idle (free={free_m} MiB, util={gpu_util}%) — confirming in 30s...",
                        flush=True,
                    )
                    time.sleep(30.0)
                    free_m, used_m, tot_m, gpu_util = _query_vram_and_util()
            else:
                stable_ok = 0
                why = f"live_game={game}" if game is not None else f"free={free_m}/{args.wait_for_vram_mib} MiB util={gpu_util}%/{args.wait_max_util}%"
                print(
                    f"[vram-guard] waiting for sub05 GPU idle ({why}, used={used_m}/{tot_m} MiB) — sleeping 30s (0 B allocated)",
                    flush=True,
                )
                time.sleep(30.0)
                free_m, used_m, tot_m, gpu_util = _query_vram_and_util()
    freeze_early = args.freeze_early_layers
    if device.type == "cuda" and free_m > 0 and free_m < 7200 and freeze_early == 0:
        freeze_early = 2
        print(
            f"[vram-guard] free={free_m} MiB < 7200 MiB -> auto-freezing layers.0..1 to keep peak VRAM ~4.1 GiB!",
            flush=True,
        )

    batch_size, grad_accum, _ = apply_vram_safety_guard(
        device, args.batch_size, args.grad_accum
    )
    # Keep INT8 lm_head dequant chunk <= 16384 (96 MiB temp vs 384 MiB at 65536!)
    vocab_chunk = 16384

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = out_dir / "latest.pt"
    resume_path = Path(args.resume) if args.resume else (latest_ckpt if (args.auto_resume and latest_ckpt.exists()) else None)

    cfg = DFlash2Config()
    model = DFlash2DraftModel(cfg)
    ws = model.load_weights(args.dflash2_safetensors, args.heretic_embed)
    print(f"[df2-train] loaded pretrained 5L DFlash-2 + Heretic embed: {ws}", flush=True)

    meta: Dict[str, Any] = {
        "step": 0,
        "tokens_seen": 0,
        "anchors_seen": 0,
        "best_tau": -1.0,
        "best_val_loss": 1e9,
        "consumed_shards": [],
        "cur_shard": "",
        "cur_win": 0,
    }
    if resume_path is not None and resume_path.exists():
        print(f"[df2-train] resuming from {resume_path}", flush=True)
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        assert not unexpected and missing == ["embed_tokens.weight"], f"Resume mismatch: {missing}, {unexpected}"
        for k in meta:
            if k in ckpt:
                meta[k] = ckpt[k]

    model.embed_tokens.to("cpu", dtype=torch.bfloat16)
    for name, mod in model.named_children():
        if name != "embed_tokens":
            mod.to(device=device, dtype=dtype)
    if args.grad_checkpoint:
        model.set_gradient_checkpointing(True)

    with safe_open(args.exact_lm_head, framework="pt", device="cpu") as sf:
        w_cpu = sf.get_tensor("output.weight")
    exact_lm_head_w, exact_lm_head_sc = quantize_lm_head_per_row_i8(w_cpu, device=device)
    del w_cpu
    print(f"[df2-train] loaded FROZEN EXACT INT8 Heretic lm_head {tuple(exact_lm_head_w.shape)} (769 MiB VRAM)", flush=True)

    if args.eval_only:
        ev = evaluate_df2_shard(
            model,
            Path(args.val_shard),
            exact_lm_head_w,
            device=device,
            dtype=dtype,
            batch_size=max(1, batch_size),
            max_anchors=args.val_max_anchors,
            vocab_chunk=vocab_chunk,
            exact_lm_head_sc=exact_lm_head_sc,
        )
        print(json.dumps(ev, indent=2), flush=True)
        return

    muon_params, adamw_params = model.partition_muon_adamw_params(freeze_early_layers=freeze_early)
    all_trainable = muon_params + adamw_params
    opt_muon = Muon(muon_params, lr=args.muon_lr, momentum=0.95, weight_decay=1e-4)
    opt_adamw = AdamWBF16SR(adamw_params, lr=args.adamw_lr, weight_decay=1e-4)

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if "opt_muon" in ckpt:
            opt_muon.load_state_dict(ckpt["opt_muon"])
        if "opt_adamw" in ckpt:
            opt_adamw.load_state_dict(ckpt["opt_adamw"])

    val_bin = Path(args.val_shard) if args.val_shard else None
    stream_dir = Path(args.stream_dir) if args.stream_dir else None
    single_shards = [Path(s) for s in (args.shards or [])]
    metrics_log = out_dir / "metrics.jsonl"
    rng = random.Random(args.seed + int(meta["step"]))

    def maybe_eval_and_save(tag: str, force_eval: bool = False) -> None:
        if val_bin is None or not val_bin.exists():
            return
        if not force_eval and (meta["step"] % args.eval_every != 0):
            return
        ev = evaluate_df2_shard(
            model,
            val_bin,
            exact_lm_head_w,
            device=device,
            dtype=dtype,
            batch_size=max(1, batch_size),
            max_anchors=args.val_max_anchors,
            vocab_chunk=vocab_chunk,
            exact_lm_head_sc=exact_lm_head_sc,
        )
        rec = {
            "time": time.time(),
            "tag": tag,
            "step": meta["step"],
            "tokens_seen": meta["tokens_seen"],
            "anchors_seen": meta["anchors_seen"],
            **ev,
        }
        with metrics_log.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")
        mode_str = ""
        if ev.get("tau_think") is not None or ev.get("tau_nothink") is not None:
            mode_str = f" (think={ev.get('tau_think')}[n={ev.get('n_think',0)}] nothink={ev.get('tau_nothink')}[n={ev.get('n_nothink',0)}])"
        print(
            f"[val] step={meta['step']} toks={meta['tokens_seen']:,} | "
            f"val_loss={ev['val_loss']:.4f} | tau={ev['tau']:.3f}{mode_str} | "
            f"s1={ev['s1_top1']*100:.2f}% mean_top1={ev['mean_top1']*100:.2f}% top5={ev['mean_top5']*100:.2f}% | "
            f"s1..s5={ev['slot_top1_s1_s15'][:5]}",
            flush=True,
        )
        improved = (
            ev["tau"] > meta["best_tau"] + 1e-4
            or (abs(ev["tau"] - meta["best_tau"]) <= 1e-4 and ev["val_loss"] < meta["best_val_loss"])
        )
        if improved:
            meta["best_tau"] = ev["tau"]
            meta["best_val_loss"] = ev["val_loss"]
            save_df2_ckpt(out_dir / "best_tau.pt", model, None, None, meta, include_opt=False)
            ex = model.export_safetensors(
                out_dir / "best_tau_hf",
                orig_dflash2_safetensors=args.dflash2_safetensors,
            )
            print(
                f"[val] NEW BEST tau={meta['best_tau']:.3f} val_loss={meta['best_val_loss']:.4f} "
                f"-> exported {ex['out_dir']} ({ex['num_tensors']} tensors)",
                flush=True,
            )

    if meta["step"] == 0 and val_bin is not None and val_bin.exists():
        maybe_eval_and_save("step0_pretrained", force_eval=True)

    model.train()
    active_train_s = 0.0
    session_anchors = 0

    def train_one_shard(shard_path: Path) -> None:
        nonlocal active_train_s, session_anchors
        rdr = TeacherFeatureShardReader(shard_path)
        n_anc = len(rdr)
        if n_anc == 0:
            rdr.close()
            return
        print(
            f"[df2-train] >>> SHARD {shard_path.name}: records={rdr.num_records:,} "
            f"anchors={n_anc:,} toks={rdr.total_tokens:,}",
            flush=True,
        )
        rec_order = list(range(rdr.num_records))
        t_sh = time.perf_counter()

        for _ep in range(args.epochs_per_shard):
            shard_rng = random.Random(args.seed ^ zlib.crc32(f"{shard_path.name}:{_ep}".encode("utf-8")))
            shard_rng.shuffle(rec_order)
            # Smaller record window (32 seqs * ~30 MiB = ~1 GiB RAM!) so host RAM stays tiny
            win_size = 32
            start_w0 = 0
            if _ep == 0 and meta.get("cur_shard") == shard_path.name and int(meta.get("cur_win", 0)) > 0:
                start_w0 = int(meta["cur_win"])
                print(
                    f"[df2-train] resuming {shard_path.name} at record window {start_w0}/{len(rec_order)} (0 repeated windows!)",
                    flush=True,
                )
            meta["cur_shard"] = shard_path.name
            for w0 in range(start_w0, len(rec_order), win_size):
                meta["cur_win"] = w0
                if args.max_steps > 0 and meta["step"] >= args.max_steps:
                    break
                win_recs = rec_order[w0 : w0 + win_size]
                cache: Dict[int, Tuple[torch.Tensor, int, int, ChncFeatRecord]] = {}
                win_samples: List[Tuple[int, int]] = []
                for ri in win_recs:
                    tokens, plen, dom_id, rec = rdr.read_record(ri)
                    cache[ri] = (tokens, plen, dom_id, rec)
                    for ai in range(rec.num_anchors):
                        win_samples.append((ri, ai))
                shard_rng.shuffle(win_samples)

                step_stride = batch_size * grad_accum
                for s0 in range(0, len(win_samples) - step_stride + 1, step_stride):
                    if args.max_steps > 0 and meta["step"] >= args.max_steps:
                        break
                    t_step0 = time.perf_counter()
                    mult = cosine_lr_multiplier(meta["step"], args.warmup_steps, args.total_steps)
                    for g in opt_muon.param_groups:
                        g["lr"] = args.muon_lr * mult
                    for g in opt_adamw.param_groups:
                        g["lr"] = args.adamw_lr * mult

                    opt_muon.zero_grad(set_to_none=True)
                    opt_adamw.zero_grad(set_to_none=True)
                    accum_loss = 0.0

                    for ga in range(grad_accum):
                        mb_pairs = win_samples[s0 + ga * batch_size : s0 + (ga + 1) * batch_size]
                        mb = [(*cache[ri], ai) for (ri, ai) in mb_pairs]
                        batch = build_df2_batch(mb, model.cfg, device=device, dtype=dtype)
                        h = model.forward_hidden(
                            batch["block_ids"],
                            df_taps=batch["df_taps"],
                            pos_offset=batch["pos_offset"],
                            ctx_mask=batch["ctx_mask"],
                        )
                        loss = frozen_exact_top64_kl_loss(
                            h[:, 1:, :],
                            exact_lm_head_w,
                            batch["top64_ids"],
                            batch["top64_logits"],
                            vocab_chunk=vocab_chunk,
                            w_scale=exact_lm_head_sc,
                        )
                        (loss / grad_accum).backward()
                        accum_loss += float(loss.item()) / grad_accum

                    torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                    opt_muon.step()
                    opt_adamw.step()

                    meta["step"] += 1
                    meta["anchors_seen"] += step_stride
                    session_anchors += step_stride
                    active_train_s += time.perf_counter() - t_step0

                    if meta["step"] % args.log_every == 0 or meta["step"] == 1:
                        dt = max(1e-3, active_train_s)
                        peak_g = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                        draft_toks_hr = (session_anchors * 15.0) / dt * 3600.0
                        print(
                            f"[df2-train] step={meta['step']} loss={accum_loss:.4f} lr_mult={mult:.3f} "
                            f"anchors={meta['anchors_seen']:,} toks={meta['tokens_seen']:,} "
                            f"peak_vram={peak_g:.2f}GiB rate={draft_toks_hr/1e6:.2f}M_draft_tok/h",
                            flush=True,
                        )

                    if meta["step"] % args.eval_every == 0:
                        maybe_eval_and_save(shard_path.name)
                    if meta["step"] % args.save_every == 0:
                        save_df2_ckpt(out_dir / "latest.pt", model, opt_muon, opt_adamw, meta)
                    if (
                        device.type == "cuda"
                        and args.yield_check_every > 0
                        and (meta["step"] % args.yield_check_every == 0)
                    ):
                        game_now = _detect_live_game()
                        fm_now, um_now, _, _ = _query_vram_and_util()
                        low_vram = (
                            args.yield_free_vram_mib > 0
                            and fm_now > 0
                            and fm_now < args.yield_free_vram_mib
                        )
                        if low_vram and game_now is None:
                            time.sleep(3.0)
                            fm_now2, um_now, _, _ = _query_vram_and_util()
                            low_vram = fm_now2 > 0 and fm_now2 < args.yield_free_vram_mib
                            fm_now = fm_now2
                        if game_now is not None or low_vram:
                            why = f"live_game={game_now}" if game_now is not None else f"free_vram={fm_now}MiB<{args.yield_free_vram_mib}MiB"
                            meta["cur_win"] = min(len(rec_order), w0 + win_size)
                            print(
                                f"[vram-guard] YIELDING sub05 GPU at step={meta['step']} win={meta['cur_win']}/{len(rec_order)} "
                                f"({why}, used={um_now}MiB) — saving latest.pt and re-execing at 0 B VRAM until idle!",
                                flush=True,
                            )
                            save_df2_ckpt(out_dir / "latest.pt", model, opt_muon, opt_adamw, meta)
                            rdr.close()
                            os.execv(sys.executable, [sys.executable, *sys.argv])
                cache.clear()

        meta["cur_shard"] = ""
        meta["cur_win"] = 0
        meta["tokens_seen"] += rdr.total_tokens
        if shard_path.name not in meta["consumed_shards"]:
            meta["consumed_shards"].append(shard_path.name)
        rdr.close()

        save_df2_ckpt(out_dir / "latest.pt", model, opt_muon, opt_adamw, meta)
        print(
            f"[df2-train] <<< FINISHED {shard_path.name} in {time.perf_counter()-t_sh:.1f}s | "
            f"cumulative toks={meta['tokens_seen']:,} step={meta['step']}",
            flush=True,
        )
        maybe_eval_and_save(f"end_{shard_path.name}", force_eval=args.eval_per_shard)

        if args.delete_consumed and stream_dir is not None:
            for ext_p in (shard_path, shard_path.with_suffix(".idx.pt")):
                if ext_p.exists():
                    ext_p.unlink()
            print(f"[df2-train] auto-deleted consumed shard {shard_path.name}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if single_shards:
        for sp in single_shards:
            train_one_shard(sp)
            if args.max_steps > 0 and meta["step"] >= args.max_steps:
                break
    elif stream_dir is not None:
        while True:
            if args.max_steps > 0 and meta["step"] >= args.max_steps:
                break
            if args.target_tokens > 0 and meta["tokens_seen"] >= args.target_tokens:
                print(f"[df2-train] TARGET REACHED: {meta['tokens_seen']:,} >= {args.target_tokens:,}!", flush=True)
                break
            ready = discover_ready_shards(stream_dir, meta["consumed_shards"])
            if ready:
                # Always finish an in-progress `cur_shard` first, then consume strictly in dump order (oldest mtime first)
                # so 50/50 `nothink` / `think` interleaving is preserved across yields/restarts!
                ready.sort(key=lambda p: (0 if p.name == meta.get("cur_shard") else 1, p.stat().st_mtime, p.name))
                for sp in ready:
                    train_one_shard(sp)
                    if args.max_steps > 0 and meta["step"] >= args.max_steps:
                        break
                    if args.target_tokens > 0 and meta["tokens_seen"] >= args.target_tokens:
                        break
            else:
                if not args.watch:
                    break
                time.sleep(args.poll_interval)

    maybe_eval_and_save("final", force_eval=True)
    save_df2_ckpt(out_dir / "latest.pt", model, opt_muon, opt_adamw, meta)


def main() -> None:
    ap = argparse.ArgumentParser(description="Track Y streaming 5L DFlash-2 fine-tuner for Heretic+MXCode")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--shards", nargs="*", default=None)
    ap.add_argument("--stream-dir", default=None)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--delete-consumed", action="store_true")
    ap.add_argument("--val-shard", required=True)
    ap.add_argument("--val-max-anchors", type=int, default=512)
    ap.add_argument("--dflash2-safetensors", default="/var/tmp/dash-overnight/assets/dflash2_model.safetensors")
    ap.add_argument("--heretic-embed", default="/var/tmp/dash-overnight/assets/tok_embeddings.safetensors")
    ap.add_argument("--exact-lm-head", default="/var/tmp/dash-overnight/assets/output_weight.safetensors")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--auto-resume", action="store_true", default=True)
    ap.add_argument("--out-dir", default="/var/tmp/dash-overnight/df2_ckpts")
    ap.add_argument("--target-tokens", type=int, default=60_000_000)
    ap.add_argument("--total-steps", type=int, default=25_000)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--epochs-per-shard", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--muon-lr", type=float, default=3.0e-4)
    ap.add_argument("--adamw-lr", type=float, default=2.0e-4)
    ap.add_argument("--freeze-early-layers", type=int, default=0)
    ap.add_argument("--wait-for-vram-mib", type=int, default=9000, help="Wait cleanly at 0B VRAM until free MiB >= threshold")
    ap.add_argument("--wait-max-util", type=int, default=35, help="Also require GPU util <= threshold (never stutter live games)")
    ap.add_argument("--yield-free-vram-mib", type=int, default=1200, help="Save & yield GPU (0 B VRAM via execv) if free VRAM drops below threshold")
    ap.add_argument("--yield-check-every", type=int, default=10, help="Check for live game / low VRAM every N optimizer steps")
    ap.add_argument("--grad-checkpoint", action="store_true", default=True)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-per-shard", action="store_true")
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--poll-interval", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_train(args)


if __name__ == "__main__":
    main()
