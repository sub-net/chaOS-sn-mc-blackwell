# DASH + DMTP + DFly2 + Soft-MTP + SlimSpec Distillation Pipeline

Training, self-rollout collection, and Blackwell NVFP4 packing pipeline for the **100% lossless hybrid block drafter** targeting Mistral 5 NemoChonk-Nano-95B-A7B (`3072H / 262,144V / 32 GDP + 8 DSA / 1-layer MoE MTP`).

## Components

- [`model_dash_dmtp.py`](model_dash_dmtp.py): `DashDmtpDraftModel` combining:
  - **DMTP (`arXiv:2611.37561`)**: Frozen native MTP $T_1$ initiation + zero-init rank-256 $T_1$-only residual $\Delta(h_{\text{mtp}})$.
  - **DASH (`arXiv:2612.38234`)**: In-place target GDP recurrent state reader ($[24, 64, 128]$ FP32, zero-init $W_o$), rejected-hidden-state carryover marker, weight-shared Pass 2, and xPress rank-256 causal logit refiner.
  - **DFly2 (`arXiv:2611.34776`)**: Shared target DSA top-2048 cached KV latents (0 drafter KV cache, 0 drafter indexer, 0 prefill commit).
  - **SlimSpec (`arXiv:2605.10453`)**: Factorized $r = d/8 = 384$ full-262K draft LM head (`Linear(3072, 384) -> Linear(384, 262144)`), ~172 MiB total deployed NVFP4 for `compact3` (`339.7M` params).
  - Supports warm-starting backbone weights directly from `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (`--preset warmstart-df2 --warmstart-dflash2 ...`) with exact zero-init adapters.
- [`collect_rollouts.py`](collect_rollouts.py): Bounded-concurrency async OpenAI rollout collector (60% greedy + 40% Mistral 5 `T=1.0, min_p=0.005`, think off/on, Rust/Python/math/German/tool seeds) + `.pt` shard packer.
- [`train_dash.py`](train_dash.py): Zero-logit-materialization **Soft-MTP** KL loss (`arXiv:2610.38331` Alg. 1) + **DASH** top-64 renormalized chunked CE (`arXiv:2612.38234` §3.2) + **Muon** (2D) + **AdamW** (1D/head) trainer tuned for RTX 4080 SUPER (`2.29 GiB` peak VRAM for full `compact3`).
- [`pack_dash_nvfp4.py`](pack_dash_nvfp4.py): Bit-exact Blackwell NVFP4 (`FP4 E2M1` + `UE4M3` block-16 with `NC_NVFP4_W_BOOST=256.0`) packer emitting 256-byte-aligned `CHNCDASH` v1 appendices with `--self-test` & `--verify`.

## Quickstart (on `sub05` RTX 4080 SUPER)

```bash
PY=/home/sub/.cache/dash-distill-venv/bin/python

# 1. End-to-end GPU smoke test (Soft-MTP KL parity + tiny-smoke convergence + NVFP4 pack + full compact3 VRAM check)
$PY tools/dash_distill/train_dash.py --smoke-test --out-dir /tmp/dash_smoke

# 2. Collect rollouts from live local-nemochonk (modest concurrency=2 via SSH tunnel to gpu02 [::1]:8001)
$PY tools/dash_distill/collect_rollouts.py \
  --base-url http://127.0.0.1:8001/v1 --model local-nemochonk --concurrency 2 \
  --out /tmp/dash_data/rollouts.jsonl --build-shard /tmp/dash_data/shard0.pt

# 3. Train compact3 (or --preset warmstart-df2 --warmstart-dflash2 /path/to/model.safetensors)
$PY tools/dash_distill/train_dash.py \
  --preset compact3 --shard /tmp/dash_data/shard0.pt --out-dir /tmp/dash_ckpt --steps 2000

# 4. Pack checkpoint to Blackwell NVFP4 appendix & verify
$PY tools/dash_distill/pack_dash_nvfp4.py --ckpt /tmp/dash_ckpt/dash_step2000.pt --out /tmp/dash_ckpt/nemochonk_dash.dashbin
$PY tools/dash_distill/pack_dash_nvfp4.py --verify /tmp/dash_ckpt/nemochonk_dash.dashbin
```
