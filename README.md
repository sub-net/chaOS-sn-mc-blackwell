# chaOS-sn-mc-blackwell

Bare-metal Ring-0 Rust LLM and vision inference engine for **Qwen4-35B-A3B NVFP4** and **Qwen3.8-Flash-Next NVFP4**. It provides **PagedKV COW Prefix Caching**, **NVFP4 QSA KV Cache (128K to 524K context)**, **Multi-Slot Continuous Batching (`bs=1..8`)**, **DFlash2** block speculative decoding, **Looped-Qwen4 (`T=2`/`T=3`)**, **Tensor Core `r=16` LoRA**, **Ring-0 GB202 ViT Vision**, and **Ring-0 GSP-RM Thermal/VRAM Telemetry + Prometheus `/metrics`**. It runs directly on **NVIDIA Blackwell GB202 (RTX 5090 / RTX PRO 6000)** via [chaOS](https://github.com/sub-net/chaOS), built by [Sub-Net](https://sub-net.at).

No Linux guest OS. No NVIDIA kernel module inside the VM. No CUDA runtime. No Python at serving time.

## Measured Blackwell Performance (`v0.9.43`)

### 1. NVIDIA RTX 5090 (`32 GiB`, `450 W` TGP cap): `Qwen4-35B-A3B` (`40L / 2048H / 256E / K=8` + `DFlash2 Turbo` + `Looped T=3`)

Single RTX 5090 via PCIe VFIO passthrough (`10,880` SKED hardware-chained `sm_120a` QMDs with QMD v5.0 PDL latches, `CWD_MEMBAR_TASK_CHASING`, `PROGRAM_PREFETCH`, and `c[0x0]` `PREFETCH_PRE`; `124` zero-spill kernels with strict PDL SASS auditing; PagedKV `~783K` token full pool / `~1,410K` T1 across `8` batch slots and `16` COW prefix slots; `PfCap=2048`; Ring-0 ViT vision; live Ring-0 GSP-RM telemetry and Prometheus `/metrics`; exact math `347*829=287663`, `77.1K` cold/warm 5-needle recall `5/5`, concurrent `B=4` `4/4`, and `0` post-boot faults):

| Workload | `v0.9.0` | **`v0.9.43` (Live)** | Gain / Notes |
| --- | ---: | ---: | --- |
| TC Prefill `B=2048` Chunk | `9,925 tok/s` (`206.3 ms`) | **`13,758 tok/s` (`148.9 ms`)** | **`+38.6%` (`-57.4 ms`)**, sub-150 ms prefill |
| GPU Profile `pf16` / `ver8` (`T=3`) | `24.92` / `14.17 ms` | **`18.60`** / **`11.14 ms`** | **`-25.4%` `pf16` / `-21.4%` `ver8`** (`dec1`: `6.14 ms`, `162 tok/s`) |
| GPU Profile `T=1` Dual (`dec1` / `ver8`) | `3.84` / `7.87 ms` | **`3.60`** / **`6.32 ms`** | **`277 tok/s`** raw `T=1` decode (**`-19.7%` `ver8`**) |
| DFlash2 Draft / Commit Tail | `920` / `197 us` | **`488`** / **`137 us`** | **`-47.0%` draft / `-30.5%` commit** |
| Ring-0 ViT (`512x512`, `1024 -> 256 tok`) | N/A | **`18.8 ms`** | Bare-metal GB202 vision encoder (`vis=true`) |
| `77.1K` Context 5-Needle Recall | N/A | **`5/5` (`13.22 s` cold / `0.34 s` warm)** | Exact math `287663`, concurrent `B=4` `4/4`, `0` faults |

### 2. NVIDIA RTX PRO 6000 (`96 GiB`, `450 W` TGP cap): `Qwen3.8-Flash-Next` (`48L / 2560H / 512E / K=10` + `DFlash2 Turbo` + `Looped T=2` + `r=16` LoRA)

Single RTX PRO 6000 via PCIe VFIO passthrough running side-by-side with the RTX 5090 in a dual-GPU pure Ring-0 host (`11,878` SKED-chained `sm_120a` QMDs, `124` zero-spill kernels, PagedKV `~2,379K` token full pool / `~3,172K` T1 with `524K` max sequence length across `8` batch slots and `16` COW prefix slots, `PfCap=4096`, `24` `r=16` LoRA layers, `108` load-time NVFP4 GDN projections, Ring-0 ViT vision, live Ring-0 GSP-RM telemetry and `/metrics`, `0` post-boot faults):

| Workload | `v0.9.0` | **`v0.9.43` (Live)** | Gain / Notes |
| --- | ---: | ---: | --- |
| TC Prefill `B=4096` Chunk | `5,494 tok/s` (`745.5 ms`) | **`9,690 tok/s` (`422.7 ms`)** | **`+76.4%` (`-322.8 ms`)** |
| `pf_large 1L` MoE / GDN Recur | `>2,800` / `>650 us` | **`1,937`** / **`252 us`** | Sub-2 ms 1L MoE (`512E/K=10`), `-37.2%` GDN recur |
| GPU Profile `T=2` (`dec1` / `pf16` / `ver8`) | N/A (`T=1` only) | **`8.22`** / **`24.21`** / **`14.81 ms`** | `121 tok/s` raw `T=2` decode (`-15.6%` `ver8` in `v0.9.43`) |
| GPU Profile `T=1` Dual (`dec1` / `ver8`) | `6.5+` / `13.06 ms` | **`5.87`** / **`10.65 ms`** | **`170 tok/s`** raw `T=1` decode (**`-18.5%` `ver8`**) |
| DFlash2 Draft / Commit Tail | `1,240` / `210 us` | **`634`** / **`192 us`** | **`-48.9%` draft** (`25` projections rounded INT8->NVFP4) |
| Ring-0 ViT (`512x512`, `1024 -> 256 tok`) | N/A | **`17.3 ms`** | Bare-metal GB202 vision encoder (`vis=true`) |
| `77.1K` Context 5-Needle Recall | N/A | **`5/5` (`15.54 s` cold / `0.31 s` warm)** | Exact math `287663`, concurrent `B=4` `4/4`, `0` faults |

### Native `sm_120a` Blackwell Optimizations (`124` Zero-Spill Kernels)

- **512-Thread Parallel MoE CSR Scan (`v0.9.43`):** Replace the 4 serial `tid==0` expert loops in `k_p_moe_group_csr` (`39` regs, `-14.9%` SASS) with a 2-barrier warp-shuffle bit-packed prefix sum and parallel 3-tier LPT tile emit, cutting `ver8` by **`-11.6%` (`-1.46 ms`)** on RTX 5090 and **`-15.6%` (`-2.74 ms`)** on RTX PRO 6000 (`pf16` `-7.0%` / `-9.7%`).

- **Zero-Conversion `cp.async` GDN Recurrence and 3-CTA/SM GDN Out (`v0.9.37`, `v0.9.41`):** Factor `exp(g)` into the FP32 `O_inter` epilogue and `exp(g_last - g)` into `s_v_T` to eliminate `16,384` BF16 conversions per 64-token chunk (`>1M` per head at `B=4096`) and stream `W`, `Q`, and `K` via `cp_async_ca_16` (`-39.1%` on RTX 5090 with 3-barrier ping-pong, `-37.2%` on RTX PRO 6000). Shrink `k_p_gdn_chunk64_out` smem to `33.3 KiB` (`3` CTAs/SM, `-50.5%` on PRO 6000) and remove transpose passes from `k_p_gdn_chunk64_prep` (`-21.6%`).
- **128-Thread MoE NVFP4 Scales, 4-Lane `LDS.128` Epilogue, and `BK=64` BF16 GEMM (`v0.9.39` to `v0.9.42`):** Replace divergent 4-iteration serial scale loads in `k_p_moe_nvfp4_{gate_up,down_acc}` with 1-step 128-thread parallel loads and a 4-lane `float4` `LDS.128` epilogue with coalesced `uint32_t` scale stores (cutting `pf_large 1L moe` below `2 ms` on PRO 6000). Issue all 4 `res_hc` stream loads upfront for 4x HBM3e MLP across `k_pf_nvfp4_gemm`, `k_tc_i8_gemm`, `k_tc_lora_up_add_r16`, and `k_p_moe_add_hc`, and widen `k_tc_bf16_gemm` to `BK=64` (`50%` fewer CTA barriers).
- **1-Barrier MoE Router, 1-Barrier PLE, and Native NVFP4 GDN / QSA (`v0.9.25` to `v0.9.38`):** Shared register-cached warp top-k router (`25 -> 1` barrier, `512 -> 10` exponentials), 1-barrier fused PLE (`8 -> 1` barrier), load-time INT8-to-NVFP4 GDN rounding (`108` projections in `19 ms`), native `mxf4nvf4` QSA `Q @ K^T` prefill, dynamic Split-K QSA prefill, and coalesced `r=16` Tensor Core LoRA.
- **PagedKV COW Prefix Cache and Ring-0 GB202 ViT Vision (`v0.9.15` to `v0.9.35`):** 64-token block PagedKV allocator (`~783K` tok on 32 GiB, `~2.38M` tok on 96 GiB) with `16` copy-on-write prefix slots, `8` continuous batch slots, HiDraft page scoring, and bare-metal Ring-0 ViT vision kernels (`17.4` to `18.8 ms` per `512x512` image).
- **Zero-SMEM PDL Weight Preload and Strict SASS Auditor (`v0.9.0`):** `k_b_hc_up_mix`, `k_b_gdn_in_proj`, `k_b_qsa_qkv_proj`, and `k_b_i8_gemm_1w` preload static weight rows before `pdl_wait()` with `0 B` static smem on INT8 projections. `tools/check_pdl_order.py` and `tools/pdl_order.allow` audit every `LDG*.CONSTANT` before `ACQBULK` on every CUDA 13.5 cubin build (`--strict-pdl`).
- **On-GPU Verify-to-Commit Fusion and Strata C1 Host Drafter (`v0.8.0`, `v0.9.0`):** `k_df_check_accept` and `k_mb_df_check_accept` run `body -> head -> check_accept -> verify_commit -> df_commit` in one SKED submission. `crates/host-proxy/src/suffix_drafter.rs` predicts exact token continuations via trigram consensus and degree `0..3` integer sequences.
- **Hardware QMD v5.0 PDL, Telemetry, and `450 W` PMGR Cap (`v0.7.0` to `v0.9.0`):** `chaos-drv-gb202` enables `ENABLE_PROGRAM_PRE_EXIT`, hardware `ARRIVE_AT_LATCH_ID`/`WAIT_ON_LATCH_ID`, `CWD_MEMBAR_TASK_CHASING_ENABLE`, `c[0x0]` `PREFETCH_PRE`, `PROGRAM_PREFETCH`, verified `450 W` PMGR power caps, and lock-free GSP-RM thermal/VRAM telemetry via `ShmHeader` for `/health` and `/metrics`.

### `CHQ4NVF4` v6 Model Budgets

Every kernel, scratch buffer, and host/unikernel table is header-driven (`CHQ4NVF4` v6, `MAX_LAYERS=64`) and validated via `tools/pack_qwen4_nvfp4.py --dry-run`:

| Model (`CHQ4NVF4` v6) | Dims | Region A (VRAM) | Region B (Host mmap) | Live Ring-0 Pool Budget |
| --- | --- | ---: | ---: | --- |
| `Qwen4-35B-A3B` + DF2 + Loop `T=3` + ViT | `40L / 2048H / 256E / K=8` | `20.05 GiB` | `20.03 GiB` | **RTX 5090 (32 GiB):** PagedKV `7.93 GiB` (`~783K` full / `~1,410K` T1), `8` batch slots (`128K`), `16` COW prefix slots |
| `Qwen3.8-Flash-Next` + DF2 + Loop `T=2` + LoRA + ViT | `48L / 2560H / 512E / K=10` | `69.83 GiB` | `48.87 GiB` | **RTX PRO 6000 (96 GiB):** PagedKV `21.42 GiB` (`~2,379K` full / `~3,172K` T1), `8` batch slots (`524K`), `16` COW prefix slots |

## Architecture

![chaOS-sn-mc-blackwell Bare-Metal Ring-0 Architecture](docs/architecture.svg)

*Source: [`docs/architecture.d2`](docs/architecture.d2), rendered to self-contained SVG via [d.sub-net.at](https://d.sub-net.at/llms.txt) (`D2 + ELK`).*

- **Host proxy (`crates/host-proxy`):** Pure Rust OpenAI HTTP/SSE server with continuous multi-slot scheduler (`bs=1..8`), COW LRU prefix-cache index, Qwen4 `tiktoken` tokenizer, multimodal image preprocessing for Ring-0 ViT, `<think>` separation, OpenAI `tool_calls` parsing, `MADV_WILLNEED` embeddings, `MADV_HUGEPAGE` PLE staging, and lock-free `ivshmem-plain` SPSC rings + `8 MiB` bulk window (supports dual-GPU multi-VM hosts via `--shm`).
- **`chaOS` Ring-0 unikernel (`crates/unikernel`):** `no_std` PVH ELF (`~60 ms` cold boot, `1 GiB` identity huge pages). Uses `chaos-drv-gb202` for VFIO BAR0/BAR1 mapping, FSP Chain-of-Trust -> GSP-RM R620 MSGQ + `450 W` PMGR cap, Async Copy Engine (`0xCAB5`), and Compute Channel (`0xCEC0`, `16,384`-slot QMD v5.0 pool with hardware PDL latches, task chasing, `c[0x0]` prefetch, and `PROGRAM_PREFETCH`).
- **Blackwell `sm_120a` kernels (`kernels/qwen4_sm120a.cu`):** `124` zero-spill parameterized kernels (`0 bytes stack frame, 0 spills`) covering native `mxf4nvf4` `m16n8k64` FP4 Tensor Core MoE (`256`/`512` experts) and GDN dense projections, GQA-grouped `mxf4nvf4` + `HMMA.16816` FlashAttention-2 QSA prefill with dynamic Split-K, `IMMA.16832` INT8 and `BK=64` `HMMA.16816` BF16 dense GEMMs, 3-phase Chunk-64 WY Gated Delta Rule, PagedKV NVFP4 FlashDecoding, `r=16` Tensor Core LoRA, Ring-0 ViT vision, multi-slot batched DFlash2 Turbo, HiDraft page scoring, hardware PDL (`ACQBULK`) hooks, and `Looped-Qwen4` Open-Channel v4.

## Repository Layout

- [`crates/unikernel/`](crates/unikernel/): `chaOS` Ring-0 module (`BOOTX64` PVH ELF / `BOOTX64.EFI`) with GB202 boot, parameterized graph recording (`qwen4.rs`), PagedKV COW prefix DMA, multi-slot batched DFlash2, Ring-0 ViT, Tensor Core prefill, and `ivshmem` poll loop.
- [`crates/inference/`](crates/inference/): `no_std` `CHQ4NVF4` v6 binary format (`format.rs`) and `124`-kernel `CHQ4KERN` descriptor ABI (`kernels.rs`).
- [`crates/host-proxy/`](crates/host-proxy/): Linux host `ivshmem` client, multi-slot continuous-batch scheduler, COW prefix manager, Qwen4 tokenizer, and OpenAI-compatible HTTP/SSE server (`serve`, `generate`, `status`, `ping`, `shutdown`).
- [`kernels/`](kernels/): clean-room MIT `sm_120a` CUDA C++ / inline PTX source (`qwen4_sm120a.cu`).
- [`tools/`](tools/): `build_kernels.py` (strict zero-spill `sm_120a` cubin packer + `--strict-pdl` SASS auditor) and `pack_qwen4_nvfp4.py` (`CHQ4NVF4` v6 checkpoint packer with `--dry-run` VRAM budget calculator and `--upgrade-v5-to-v6`).
- [`infra/`](infra/): sanitized example OpenTofu and Ansible snippets for VFIO + `ivshmem-plain` hosts.
- [`scripts/`](scripts/): local QEMU + OVMF / PVH smoke tests and rootless UEFI ESP image builder.

## Build and Pack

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

### 2. Compile the 124 `sm_120a` Kernels

On a host with CUDA 13.5+ (`nvcc` + `cuobjdump`):

```bash
python3 tools/build_kernels.py \
  --src kernels/qwen4_sm120a.cu \
  --out /tmp/qwen4_kernels.bin \
  --strict-pdl
```

Pack `qwen4_kernels.bin` alongside your locally supplied GB202 firmware blobs into the PVH `-initrd` ustar tar archive.

### 3. Pack or Dry-Run a `CHQ4NVF4` v6 Model Image

```bash
# Pack Qwen4-35B-A3B + DFlash2 + Looped-Qwen4 T=3
python3 tools/pack_qwen4_nvfp4.py \
  --src /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash2 /path/to/Qwen4-35B-A3B-Dflash2 \
  --loop-adapter /path/to/Looped-Qwen4-35B-A3B/mlx/default_t3 \
  --out /var/lib/chaos/models/qwen4-35b-a3b-nvfp4-i8-df2-loop3.chaosbin

# Dry-run validate Qwen3.8-Flash-Next (48L/2560H/512E/K=10) and print 32G/96G VRAM budgets
python3 tools/pack_qwen4_nvfp4.py \
  --src /path/to/Qwen3.8-Flash-Next-NVFP4 \
  --dflash2 /path/to/Qwen3.8-Flash-Next-DFlash2 \
  --dry-run

# Upgrade an existing CHQ4NVF4 v5 image header in-place to v6 (Region A/B untouched)
python3 tools/pack_qwen4_nvfp4.py \
  --upgrade-v5-to-v6 /var/lib/chaos/models/qwen4-35b-a3b-nvfp4-i8-df2-loop3.chaosbin \
  --backup-header /var/lib/chaos/models/qwen4-35b-a3b-nvfp4-i8-df2-loop3.v5hdr.bak
```

## Serve and Switch Modes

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

## Credits and Licensing

- **Clean-room MIT source code only.** Do not commit NVIDIA firmware (`gsp_*.bin`, `fmc.bin`), compiled `.cubin`/`qwen4_kernels.bin` blobs, or model weights.
- Built by [Sub-Net](https://sub-net.at) on [chaOS](https://github.com/sub-net/chaOS). Supports `Qwen4-35B-A3B-NVFP4`, `Qwen3.8-Flash-Next-NVFP4`, `DFlash2` block speculative drafting, and [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT, Jason Titus / `loopedqwen-next`).
