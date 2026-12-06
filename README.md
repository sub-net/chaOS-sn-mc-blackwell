# chaOS-sn-mc-blackwell

Bare-metal Ring-0 Rust LLM inference engine for **Qwen4-35B-A3B NVFP4** and **Qwen3.8-Flash-Next NVFP4**, with **GDDR7 Prefix Caching**, **NVFP4 QSA KV Cache (128K–512K context)**, **Multi-Slot Continuous Batching (`bs=1..8`)**, **DFlash2** block speculative decoding, **Looped-Qwen4 (`T=3`)**, and **Ring-0 GSP-RM Thermal/VRAM Telemetry + Prometheus `/metrics`**, running directly on **NVIDIA Blackwell GB202 (RTX 5090 / RTX PRO 6000)** via [chaOS](https://github.com/sub-net/chaOS), built by [Sub-Net](https://sub-net.at).

No Linux guest OS. No NVIDIA kernel module inside the VM. No CUDA runtime. No Python at serving time.

## Measured Blackwell Performance (`v0.9.0`)

### 1. NVIDIA RTX 5090 (`32 GiB`, `450 W` TGP cap) — `Qwen4-35B-A3B` (`40L / 2048H / 256E / K=8` + `DFlash2 Turbo` + `Looped T=3`)

Single RTX 5090 via PCIe VFIO passthrough (`3.54 s` cold load at `6.02 GiB/s`, SKED hardware-chained `sm_120a` QMDs with hardware QMD v5.0 PDL latches + `CWD_MEMBAR_TASK_CHASING` + `PROGRAM_PREFETCH` + `c[0x0]` `PREFETCH_PRE`, `102` zero-spill kernels with strict PDL SASS auditing, `128K` NVFP4 KV context, `PfCap=2048`, `15` prefix slots, `4` active batch slots, live Ring-0 GSP-RM die temperature `35–51 °C` + Prometheus `/metrics`, `14/14` accuracy and `14/14` replay determinism on both `T=1` and `T=3`):

| Workload | `v0.8.0` (`T=1` / `T=3`) | **`v0.9.0` (`T=1` / `T=3`)** | Notes |
| --- | ---: | ---: | --- |
| `c=1` Prose (`128 tok`, warm) | `124.5 tok/s` (`T=3`) | **`142.5 tok/s` (`+14.5%`)** | Zero-smem PDL weight-preload kernels + Strata C1 host drafter |
| `c=1` Numeric CSV (`160 tok`, warm) | `274.4 tok/s` (`T=3`) | **`360.1 tok/s` (`+31.2%`)** | Strata C1 suffix/polynomial host drafter bypasses DFlash2 on strong matches |
| GPU Profile `pf16` / `ver8` (`T=3`) | `26.21` / `14.75 ms` | **`24.92`** / **`14.17 ms`** | **`-4.9%` `pf16` / `-4.0%` `ver8`** (`ver8` `T=1`: `8.22 → 7.87 ms`, `-4.3%`) |
| TC Prefill `B=2048` Chunk | `9,902 tok/s` (`206.8 ms`) | **`9,925 tok/s` (`206.3 ms`)** | Native `mxf4nvf4` `m16n8k64` TC MoE + GQA FA-2 + Chunk-64 WY GDN |
| DFlash2 Commit Tail / Draft | `202` / `938 µs` | **`197`** / **`920 µs`** | Fused on-GPU `k_df_check_accept` + parallel commit + `BI8Gemm1W` PDL |

### 2. NVIDIA RTX PRO 6000 (`96 GiB`, `450 W` TGP cap) — `Qwen3.8-Flash-Next` (`48L / 2560H / 512E / K=10` + `DFlash2 Turbo`, Live `v0.9.0` Production)

Single RTX PRO 6000 via PCIe VFIO passthrough running side-by-side with the RTX 5090 in a dual-GPU pure Ring-0 host (`9 s` GSP-RM boot with `450 W` PMGR power limit + live die temperature `40–52 °C` read directly from GSP-RM in Ring-0, `~27 s` cold load for `68.07 GiB` Region A, `102` zero-spill `sm_120a` kernels, `512K` primary NVFP4 KV context + **`7 × 64K` aux batch slots** = **`8` concurrent slots**, `PfCap=4096` at `5,494 tok/s`, `16` prefix slots with multi-slot checkpoint saving, `11.0 GiB` free VRAM, `93 GiB` host RAM reclaimed vs Python/SGLang):

| Workload | `chaOS` Ring-0 (`v0.9.0` Live) | Throughput / Details |
| --- | ---: | --- |
| Cold Start (`68.07 GiB` → READY) | **`~27 s`** | `512K` primary + **`7 × 64K` aux slots**, `16` prefix slots, `PfCap=4096`, `11.0 GiB` free VRAM |
| TC Prefill `B=4096` Chunk | **`5,494 tok/s`** (`745 ms`) | Native `mxf4nvf4` `m16n8k64` TC MoE + GQA FA-2 + Chunk-64 WY GDN |
| GPU Profile `pf16` / `ver8` (`T=1`) | **`22.46`** / **`13.06 ms`** | **`-5.8%` `pf16`** (`23.83 ms`), **`-5.0%` `ver8`** (`13.75 ms`), `df2_draft` `1.24 ms`, commit `210 µs` |
| `c=1` Prose / Numeric CSV (warm) | **`171.5`** / **`354.8 tok/s`** | **`+24.3%`** prose (`138.0 tok/s`) / **`+45.6%`** numeric CSV (`243.7 tok/s`) via PDL preload + C1 host drafter |
| `c=4` / `c=8` Concurrent Burst | **`579.3`** / **`560.8 tok/s` GPU** | Up to `8` simultaneous 80B/512E streams (`64K` aux ctx), live `1.18 ms` multi-slot prefix hit |
| Prefix `6K` / `12K` Repeat TTFT | **`16.9 ms`** / **`24.2 ms`** | `7.6×` / `5.4×` faster than SGLang (`1.54` / `1.84 ms` CE DMA restore) |
| Ring-0 Telemetry & Observability | **Live `/health` + `/metrics`** | Tear-free `ShmHeader` GSP-RM die temp (`40–52 °C`), VRAM, P-state, tok/s, DF2 + host-draft accept, prefix hits |

### Native `sm_120a` Blackwell Optimizations (`102` Zero-Spill Kernels)

- **Zero-SMEM PDL Weight Preload + Strict SASS Auditor (`v0.9.0`):** `k_b_hc_up_mix`, `k_b_gdn_in_proj`, `k_b_qsa_qkv_proj`, and `k_b_i8_gemm_1w` preload static INT8/BF16 weight rows and scales into registers before `pdl_wait()` while keeping `0 B` static smem on the INT8 projections (avoiding the 32 KiB QMD smem occupancy cliff and preserving 1-warp launch occupancy). `tools/check_pdl_order.py` + `tools/pdl_order.allow` audit every `LDG*.CONSTANT` before `ACQBULK` on every CUDA 13.5 cubin build (`--strict-pdl` by default).
- **Strata C1 Host Suffix & Polynomial Numeric Drafter (`v0.9.0`):** `crates/host-proxy/src/suffix_drafter.rs` predicts exact token continuations via trigram consensus and degree `0..3` integer sequences, uploading 28-byte draft blocks straight into `df::DRAFT_IDS` to bypass `STEP_MODE_DF_DRAFT` on strong matches (`CHAOS_HOST_DRAFT=0` disables; exposed via `chaos_blackwell_host_draft_{rounds,accepted}_total`).
- **`chaOS` GB202 Driver Hardening (`v0.9.0`):** ports `nvdriver` R580/R620 `GspSystemInfo` passthrough/host-bridge fields, BAR0 `0xFFFF_FFFF` bus-loss detection, stale telemetry invalidation (`pstate=u32::MAX`), UC MMIO BAR1 doorbell mapping, and GB202 FSP ucode v4.76 `mctp_ver=0` COT response validation.

- **On-GPU Verify→Commit Fusion + Parallel QMD Overlap (`v0.8.0`):** `k_df_check_accept` and `k_mb_df_check_accept` evaluate speculative acceptance directly in VRAM so `body → head → check_accept → verify_commit → df_commit` runs in **one single hardware SKED submission** (eliminating mid-round CPU sync + DMA round-trips, `+8.9–10.3%` on real Rust code). Independent projections (`router` + `SharedGateUpSilu`, DFlash2 `Q/K/V`, `df_commit` `K/V`, and `GdnCommitConvAll`/`GdnCommitSAll`/`PleCommitConv`) execute concurrently without intermediate drain barriers (`-16%` commit latency).
- **Single-Pass Tensor Core DFlash2 Draft (`v0.8.0`):** `k_tc_i8_gemm_mapped` (`IMMA.16832`, 42,048-row mapped `lm_head`, `40` regs, `0` spills) and `k_tc_nvfp4_{gemm,swiglu}` (`HMMA.16816`, `56`/`80` regs, `0` spills) read each draft weight matrix **once** across all `B <= 32` tokens (`4×` less VRAM traffic at `c=4..8`, lifting `c=4` GPU slot throughput `+6.6%` to `+19.4%`).
- **`64K` Aux Batch Slots + Multi-Slot Prefix Saving (`v0.8.0`):** 96 GiB GPUs automatically allocate `64K` NVFP4 KV caches for all `7` auxiliary batch slots (`1 × 512K + 7 × 64K`), and multi-slot `c=2..8` completions save GDDR7 prefix checkpoints from any active slot.
- **Ring-0 GSP-RM Telemetry & Prometheus `/metrics` (`v0.7.0`):** `chaos-drv-gb202` polls live GPU die temperature (`NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2`), TGP cap, P-state, and GDDR7 VRAM usage directly from GSP-RM every `2 s` and publishes atomically via `ShmHeader` (`chaos-ipc`). `host-proxy` reads telemetry lock-free for `GET /health` (feeding host chassis fan curves) and `GET /metrics` (Prometheus exposition format for Alloy/Mimir/Grafana).
- **Native Blackwell `mxf4nvf4` `m16n8k64` Batched MoE + `8`-Slot Continuous Batching (`v0.7.0`):** `k_b_moe_nvfp4_{gate_up,down_hc}` run native FP4 Tensor Cores with `LDG.E.128` (`uint4`) loads + 4-lane sub-warp register transpose (`63` / `56` regs, `0` barriers, `0` spills) and adaptive `k_blk` (`8` for `L <= 4`, `4` for `L = 5..8`) so `96 GiB` GPUs serve up to **8 concurrent streams** (`32` DFlash2 tokens/step) while `32 GiB` GPUs keep `4` active slots + `15` prefix slots.

- **Hardware QMD v5.0 PDL + Prefetch (`chaOS` `chaos-drv-gb202`):** native Hopper/Blackwell Programmatic Dependent Launch (`ENABLE_PROGRAM_PRE_EXIT` + `PRE_EXIT_AT_LAST_CTA_LAUNCH` + hardware `ARRIVE_AT_LATCH_ID`/`WAIT_ON_LATCH_ID` + `HOLD_MEMBAR_UNTIL_LATCH_ACQUIRE` + `PRIORITY_DEMOTE_UNTIL_LATCH_ACQUIRE` paired with `griddepcontrol.wait` / `ACQBULK` across 26 hot decode/DFlash2 shaders, overlapping GDN `state_s` & `conv_state` loads with predecessor tails), `CWD_MEMBAR_TASK_CHASING_ENABLE`, `c[0x0]` `PREFETCH_PRE`, and `PROGRAM_PREFETCH` (I-cache prefetch).
- **DFlash2 Turbo (`k_b_i8_gemm_1w_mapped`, `k_df_pair_scores`, `k_b_nvfp4_swiglu_1w`):** 42,048-entry draft vocabulary (`40,960` BPE base + `64` special + `1,024`-token dynamic context FIFO ring), 112-block parallel bilinear codebook pair-score selector, and load-time one-shot GPU INT8→NVFP4 weight conversion (`2.5 ms`) with fused NVFP4 SwiGLU.
- **Native Blackwell `mxf4nvf4` FP4 Tensor Core Prefill (`B <= 4096`):** `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` FP4 MoE (`86` regs, `0` spills), GQA-Grouped `HMMA.16816` FlashAttention-2 QSA prefill, `IMMA.16832` INT8 + `HMMA.16816` BF16 dense GEMMs, and 3-phase Chunk-64 WY Tensor Core Gated Delta Rule (`9,878 tok/s` at `B=2048`).
- **Full-Speed `c=4` Multi-Slot (`4×8`, `PREFILL_MAX_BATCH=32`):** full `k_blk=8` DFlash2 drafting across all 4 concurrent slots (`32`-token batched verify + `IMMA.16832` `mb_head` lm_head) plus `MADV_HUGEPAGE` / RAM-aware `MADV_WILLNEED` host PLE staging.
- **3.2× smaller NVFP4 QSA KV Cache:** `160 B` per `(kv_head, token)` (`128 B` packed `e2m1x2` + `32 B` FP16 block-16 scales vs `512 B` BF16), using native Blackwell `cvt.rn.f16x2.e2m1x2` hardware dequant inside FlashDecoding (`128K` on 32 GiB RTX 5090, `524K` on 96 GiB RTX PRO 6000).
- **Ring-0 GSP-RM Power Cap:** enforces a verified `450 W` TGP limit at boot via `NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_SET` (with read-back verification) for sustained Tensor Core stability in dual-GPU servers.

### `CHQ4NVF4` v6 & `Qwen3.8-Flash-Next` Readiness (`48L / 2560H / 512E / top_k=10`)

Every kernel, scratch buffer, and host/unikernel table is header-driven (`CHQ4NVF4` v6, `MAX_LAYERS=64`, `14,368 / 16,384 B` header) and validated via `tools/pack_qwen4_nvfp4.py --dry-run` across all **222,424 tensors** of `Qwen3.8-Flash-Next` + `Qwen3.8-Flash-Next-DFlash2`:

| Model (`CHQ4NVF4` v6) | Dims | Region A (VRAM) | Region B (Host mmap) | Target GPU Budget |
| --- | --- | ---: | ---: | --- |
| `Qwen4-35B-A3B` + DF2 + Loop `T=3` | `40L · 2048H · 256E · K=8` | `19.58 GiB` | `20.03 GiB` | **RTX 5090 (32 GiB):** `128K` slot0 + `3×32K` aux + `15` prefix slots |
| `Qwen3.8-Flash-Next` + DF2 | `48L · 2560H · 512E · K=10` | `68.07 GiB` | `48.87 GiB` | **RTX PRO 6000 (96 GiB):** `512K` slot0 (`3.80 GiB`) + `3×128K` aux (`2.98 GiB`) + `37×64K` prefix slots |

## Architecture

![chaOS-sn-mc-blackwell Bare-Metal Ring-0 Architecture](docs/architecture.svg)

*Source: [`docs/architecture.d2`](docs/architecture.d2), rendered to self-contained SVG via [d.sub-net.at](https://d.sub-net.at/llms.txt) (`D2 + ELK`).*

- **Host proxy (`crates/host-proxy`):** 759 KiB pure Rust OpenAI HTTP/SSE server with continuous multi-slot `4×8` scheduler (`bs=1..4`), LRU prefix-cache index, Qwen4 `tiktoken` tokenizer, `<think>` separation, OpenAI `tool_calls` parsing, `MADV_WILLNEED` embeddings, `MADV_HUGEPAGE` + RAM-aware PLE staging, and lock-free `ivshmem-plain` SPSC rings + `8 MiB` bulk window (supports dual-GPU multi-VM hosts via `--shm`).
- **`chaOS` Ring-0 unikernel (`crates/unikernel`):** 1.1 MiB `no_std` PVH ELF (~60 ms cold boot, `1 GiB` identity huge pages). Uses `chaos-drv-gb202` for VFIO BAR0/BAR1 mapping, FSP Chain-of-Trust -> GSP-RM R620 MSGQ + `450 W` PMGR cap, Async Copy Engine (`0xCAB5`, `3.52 s` / `27.04 s` weight load + `1.2–2.5 ms` batched prefix DMA), and Compute Channel (`0xCEC0`, `16,384`-slot QMD v5.0 pool with hardware PDL latches, task chasing, `c[0x0]` prefetch, and `PROGRAM_PREFETCH`).
- **Blackwell `sm_120a` kernels (`kernels/qwen4_sm120a.cu`):** 97 zero-spill parameterized kernels (`0 bytes stack frame, 0 spills`) — native Blackwell `mxf4nvf4` `m16n8k64` FP4 Tensor Core MoE (`256`/`512` experts), GQA-grouped `HMMA.16816` FlashAttention-2 QSA prefill, `IMMA.16832` INT8 & `HMMA.16816` BF16 dense prefill GEMMs, 3-phase Chunk-64 WY Gated Delta Rule, native NVFP4 QSA KV FlashDecoding, multi-slot `k_mb_*` + `4×8` `k_mb_df_*` batched DFlash2, DFlash2 Turbo (42,048 draft-vocab + NVFP4 SwiGLU + 112-block selector), hardware PDL (`ACQBULK`) consumer hooks, and `Looped-Qwen4` Open-Channel v4 (`22.8 MB`).

## Repository Layout

- [`crates/unikernel/`](crates/unikernel/) — `chaOS` Ring-0 module (`BOOTX64` PVH ELF / `BOOTX64.EFI`): GB202 boot, parameterized graph recording (`qwen4.rs`), prefix-cache DMA, multi-slot batched DFlash2, Tensor Core prefill, and `ivshmem` poll loop.
- [`crates/inference/`](crates/inference/) — `no_std` `CHQ4NVF4` v6 binary format (`format.rs`) and 97-kernel `CHQ4KERN` descriptor ABI (`kernels.rs`).
- [`crates/host-proxy/`](crates/host-proxy/) — Linux host `ivshmem` client, multi-slot continuous-batch scheduler, LRU prefix manager, Qwen4 tokenizer, and OpenAI-compatible HTTP/SSE server (`serve`, `generate`, `status`, `ping`, `shutdown`).
- [`kernels/`](kernels/) — clean-room MIT `sm_120a` CUDA C++ / inline PTX source (`qwen4_sm120a.cu`).
- [`tools/`](tools/) — `build_kernels.py` (strict zero-spill `sm_120a` cubin packer) and `pack_qwen4_nvfp4.py` (`CHQ4NVF4` v6 checkpoint packer with `--dry-run` VRAM budget calculator and `--upgrade-v5-to-v6`).
- [`infra/`](infra/) — sanitized example OpenTofu and Ansible snippets for VFIO + `ivshmem-plain` hosts.
- [`scripts/`](scripts/) — local QEMU + OVMF / PVH smoke tests and rootless UEFI ESP image builder.

## Build & Pack

### 1. Build the Unikernel and Host Proxy

```bash
rustup target add x86_64-unknown-none x86_64-unknown-uefi

# Host proxy (Linux)
cargo build --release --locked -p host-proxy

# Direct-boot PVH unikernel (requires chaOS pvh.ld linker script)
RUSTFLAGS="-C link-arg=-T/path/to/chaOS/crates/chaos/pvh.ld -C relocation-model=static" \
  cargo build --release --locked --manifest-path crates/unikernel/Cargo.toml \
    --target x86_64-unknown-none --no-default-features --features pvh
```

### 2. Compile the 102 `sm_120a` Kernels

On a host with CUDA 13.5+ (`nvcc` + `cuobjdump`):

```bash
python3 tools/build_kernels.py \
  --src kernels/qwen4_sm120a.cu \
  --out /tmp/qwen4_kernels.bin
```

Pack `qwen4_kernels.bin` alongside your locally supplied GB202 firmware blobs into the PVH `-initrd` tar archive.

### 3. Pack or Dry-Run a `CHQ4NVF4` v6 Model Image

```bash
# Pack Qwen4-35B-A3B + DFlash2 + Looped-Qwen4 T=3
python3 tools/pack_qwen4_nvfp4.py \
  --src /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash2 /path/to/Qwen4-35B-A3B-Dflash2 \
  --loop-adapter /path/to/Looped-Qwen4-35B-A3B/mlx/default_t3 \
  --out /var/lib/chaos/models/qwen4-35b-a3b-nvfp4-i8-df2-loop3.chaosbin

# Dry-run validate Qwen3.8-Flash-Next (48L/2560H/512E/K=10) & print 32G/96G VRAM budgets
python3 tools/pack_qwen4_nvfp4.py \
  --src /path/to/Qwen3.8-Flash-Next-NVFP4 \
  --dflash2 /path/to/Qwen3.8-Flash-Next-DFlash2 \
  --dry-run

# Upgrade an existing CHQ4NVF4 v5 image header in-place to v6 (Region A/B untouched)
python3 tools/pack_qwen4_nvfp4.py \
  --upgrade-v5-to-v6 /var/lib/chaos/models/qwen4-35b-a3b-nvfp4-i8-df2-loop3.chaosbin \
  --backup-header /var/lib/chaos/models/qwen4-35b-a3b-nvfp4-i8-df2-loop3.v5hdr.bak
```

## Serve & Switch Modes

```bash
# Serve OpenAI /v1/chat/completions on IPv6 dual-stack (default T=3, with -fast T=1 per-request alias)
host-proxy serve \
  --listen "[::]:8004" \
  --model "local-qwen4-38b" \
  --model-bin /var/lib/chaos/models/qwen4-35b-a3b-nvfp4-i8-df2-loop3.chaosbin \
  --tokenizer /path/to/Qwen4-35B-A3B-NVFP4/tiktoken.model \
  --loop-depth 3

# Switch default depth in ~40-70 ms without reloading VRAM weights
host-proxy serve ... --loop-depth 1 --regraph

# One-shot CLI generation
host-proxy generate \
  --model-bin /var/lib/chaos/models/qwen4-35b-a3b-nvfp4-i8-df2-loop3.chaosbin \
  --tokenizer /path/to/Qwen4-35B-A3B-NVFP4/tiktoken.model \
  --prompt "Explain Blackwell SKED QMD chaining in 3 bullets."

# Clean GSP-RM unload before stopping the VM
host-proxy shutdown
```

## Local QEMU Smoke Test (No GPU Required)

```bash
./scripts/run-qemu.sh
```

## Credits & Licensing

- **Clean-room MIT source code only.** Do not commit NVIDIA firmware (`gsp_*.bin`, `fmc.bin`), compiled `.cubin`/`qwen4_kernels.bin` blobs, or model weights.
- Built by [Sub-Net](https://sub-net.at) on [chaOS](https://github.com/sub-net/chaOS). Supports `Qwen4-35B-A3B-NVFP4`, `Qwen3.8-Flash-Next-NVFP4`, `DFlash2` block speculative drafting, and [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT, Jason Titus / `loopedqwen-next`).
