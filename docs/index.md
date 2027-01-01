---
title: "chaOS-sn-mc-blackwell (GB202)"
summary: "Bare-metal Ring-0 Rust LLM and vision inference engine for NVIDIA Blackwell GB202 (RTX 5090 / RTX PRO 6000) without Linux or CUDA."
nav_group: "GPU Inference"
nav_order: 10
tags: ["chaos", "blackwell", "gb202", "rtx-5090", "rtx-pro-6000", "llm", "nvfp4"]
slug: "blackwell"
---

# chaOS-sn-mc-blackwell (GB202)

Bare-metal Ring-0 Rust LLM and vision inference engine running directly on **NVIDIA Blackwell GB202** (RTX 5090 `32 GiB` and RTX PRO 6000 `96 GiB`) via [chaOS](/chaos/overview) and PCIe VFIO passthrough. No Linux guest OS, no NVIDIA kernel module inside the VM, no CUDA runtime, and no Python at serving time.

Source repository: [git.exil.es/chaos/chaOS-sn-mc-blackwell](https://git.exil.es/chaos/chaOS-sn-mc-blackwell) (MITNC-1.1 clean-room source; no NVIDIA firmware, compiled cubins, or weights committed).

## Architecture

![chaOS-sn-mc-blackwell Bare-Metal Ring-0 Architecture](./architecture.svg)

- **Host proxy (`crates/host-proxy`):** Pure Rust OpenAI HTTP/SSE server with continuous multi-slot scheduler (`bs=1..8`), COW LRU prefix-cache index, tokenizer frontends, Ring-0 ViT image preprocessing, `<think>` separation, OpenAI `tool_calls` parsing, and lock-free `ivshmem-plain` SPSC rings plus the `8 MiB` bulk transfer window.
- **Ring-0 unikernel (`crates/unikernel`):** `no_std` PVH ELF (`~60 ms` cold boot, `1 GiB` huge pages). Drives `chaos-drv-gb202` for VFIO BAR0/BAR1 mapping, FSP Chain-of-Trust -> GSP-RM R620 MSGQ, `450 W` PMGR cap, Async Copy Engine (`0xCAB5`), and Compute Channel (`0xCEC0`, `16,384`-slot QMD v5.0 pool with hardware PDL latches, task chasing, `c[0x0]` prefetch, and `PROGRAM_PREFETCH`).
- **Kernels (`kernels/`):** Zero-spill `sm_120a` CUDA C++ / inline PTX (`131` Qwen4, `138` NemoChonk, `60` Muse-Glimmer, `55` MiniCPM-o), audited with `--strict-pdl --strict-uniform` via `tools/build_kernels.py`.

For offline kernel build flags, `CHQ4NVF4` v7 / `CHNC4MX4` v2-v3 / `CHGL4NV4` v1 packing, and the `host-proxy` CLI, see [Blackwell Kernel Build, Packing, and Serving](/chaos/blackwell-packing-and-serving).

## Measured Performance (`v0.40.0`)

### RTX 5090 (`32 GiB`, `450 W` TGP cap) — `Qwen4-35B-A3B` (`DFlash-2` + `B<=16` Tree)

| Workload | `v0.9.43` | `v0.40.0` (Stock `306 W`) | Notes |
| :--- | ---: | ---: | :--- |
| Cold `code-v1` (`1024` tok, `cached=0`) | `462.56 tok/s` | **`633.17 tok/s`** | `+36.9%`, `5.72/8` acc, `ttft=30.2 ms` |
| Cold `reasoning-v1` (`512` tok, `cached=0`) | `423.6 tok/s` | **`595.34 tok/s`** | `+40.5%`, `614.4` peak, `4.78/8` acc |
| Prefill `B=2048` (`T=1` / `T=3`) | `25,176` / `13,758 tok/s` | **`25,212`** / **`13,758 tok/s`** | `81.2 ms` `T=1` |
| GPU Profile `T=1` (`dec1` / `ver8` tail) | `3.40` / `6.28+0.41+0.07 ms` | **`3.40`** / **`6.27+0.18+0.06 ms`** | `-57.0%` `verify_head` (`409 -> 176 us`) |
| `77.1K` 5-Needle Recall | `5/5` (`13.22 s` / `0.34 s`) | **`5/5` (`13.22 s` / `0.34 s`)** | `0` post-boot faults |

### RTX PRO 6000 (`96 GiB`, `450 W` TGP cap) — `Qwen3.8-Flash-Next` (`v0.9.43`)

- TC Prefill `B=4096`: **`9,690 tok/s`** (`422.7 ms`, `+76.4%` vs `v0.9.0`).
- Raw `T=1` decode: **`5.87 ms`** (`170 tok/s`); `ver8`: **`10.65 ms`**; `T=2`: **`8.22 ms`**.
- Ring-0 ViT (`512x512`): **`17.3 ms`**; `77.1K` 5-needle recall: **`5/5`** (`15.54 s` cold / `0.31 s` warm).

### RTX PRO 6000 (`96 GiB`, `450 W` TGP cap) — `Mistral 5 NemoChonk-Nano-95B` (`v0.36.0`)

- LocalMaxxing cold `code-v1`: **`457.90 tok/s`** (`HumanEval+` `143/164`, `MBPP+` `294/378`, `GSM8K` `100/102`).
- Prefill (`256K` ctx): **`18,890` / `22,023 tok/s`** (`pf512` / `pf1024`).
- Windowed-MTP StreamingLLM ring KV frees `+1.51 GiB` VRAM (`16` prefix slots + `4` MTP slots + `2,264 MiB` free).
- TreeWY greedy `code-py`: **`489.0 tok/s`**, stochastic `ZE` (`temp=0.7`): **`434.6 tok/s`**.

### RTX 5090 (`32 GiB`, `450 W` TGP cap) — `Meta Muse-Glimmer-1.5-30B-NVFP4` (`v0.60.0`, `tree16`)

- `reasoning-v1` (`1024` tok): **`457.1 tok/s`** at `450 W` (`+8.8%` vs `v0.59.0` at `550 W`).
- Step latency: **`13.64-13.86 ms/step`**; Basalt Q2 LM head (`B<=16`): **`325 us`**; short-prompt TTFT: **`25.3-39.0 ms`**.
- `HumanEval-164`: **`157/164` (`95.7%`)**; `50L` Ring-0 ViT (`504x504`): **`49.3 ms`**.

## Build and Smoke Test

```bash
rustup target add x86_64-unknown-none x86_64-unknown-uefi
cargo build --release --locked -p host-proxy

RUSTFLAGS="-C link-arg=-T/path/to/chaOS/crates/chaos/pvh.ld -C relocation-model=static" \
  cargo build --release --locked --manifest-path crates/unikernel/Cargo.toml \
    --target x86_64-unknown-none --no-default-features --features pvh

# No-GPU local QEMU smoke test
./scripts/run-qemu.sh
```
