# chaOS-sn-mc-blackwell

Bare-metal Ring-0 Rust LLM inference engine for **Qwen4-35B-A3B NVFP4** and **Qwen3.8-Flash-Next NVFP4**, with **GDDR7 Prefix Caching**, **NVFP4 QSA KV Cache (128K+ context)**, **Multi-Slot Continuous Batching (`bs=1..4`)**, **DFlash2** block speculative decoding, and **Looped-Qwen4 (`T=3`)**, running directly on **NVIDIA Blackwell GB202 (RTX 5090 / RTX PRO 6000)** via [chaOS](https://github.com/sub-net/chaOS), built by [Sub-Net](https://sub-net.at).

No Linux guest OS. No NVIDIA kernel module inside the VM. No CUDA runtime. No Python at serving time.

## Measured Blackwell Performance (`v0.6.0`)

### 1. NVIDIA RTX 5090 (`32 GiB`, `450 W` TGP cap) — `Qwen4-35B-A3B` (`40L / 2048H / 256E / K=8` + `DFlash2 Turbo` + `Looped T=3`)

Single RTX 5090 via PCIe VFIO passthrough (`3.52 s` cold load at `6.01 GiB/s`, `7,870` SKED hardware-chained `sm_120a` QMDs with hardware QMD v5.0 PDL latches + `CWD_MEMBAR_TASK_CHASING` + `PROGRAM_PREFETCH` + `c[0x0]` `PREFETCH_PRE`, `128K` NVFP4 KV context, `PfCap=2048`, `15` prefix slots, `4` active batch slots, `14/14` deterministic greedy parity on both `T=1` and `T=3`):

| Workload | `v0.5.0` (`T=1` / `T=3`) | **`v0.6.0` (`T=1` / `T=3`)** | Notes |
| --- | ---: | ---: | --- |
| `c=1` Peak Structured Wall | `734.2` / `439.3 tok/s` | **`787.1`** / **`463.8 tok/s`** | **`801.7`** / **`469.0 tok/s` GPU** (`df2_acc = 7.97/8`), 14/14 parity |
| `c=1` Realistic Rust Code | `328.6` / `202.6 tok/s` | **`397.0`** / **`292.8 tok/s`** | `+20.8%` `T=1`, **`+44.5%` `T=3`** on real code |
| `c=2` Concurrent SSE (`2×8` DF2) | `803.2 tok/s` agg | **`962.4 tok/s` decode wall** | `959.9 tok/s` GPU (`df2_acc = 8.00/8`), zero leakage |
| `c=4` Concurrent SSE (`4×8` DF2) | `790.2 tok/s` agg | **`1,066.7 tok/s` decode wall** | **`1,128.8 tok/s` GPU** (`df2_acc = 8.00/8`, `+42.8%` GPU), `4/4` isolated |
| TC Prefill `B=2048` Chunk | `5,498 tok/s` (`372.5 ms`) | **`9,878 tok/s` (`207.3 ms`)** | **`1.80×`** faster via native `mxf4nvf4` `m16n8k64` TC MoE + GQA FA-2 |
| Cold `6K` / `12K` / `46K` Needle | `1,284` / `2,449 ms` / — | **`1,062`** / **`2,248`** / **`11,145 ms`** | Prefix-hit **`307 ms`** (`7.7K`), **`325 ms`** (`15.4K`), exact 46K needle |

### 2. NVIDIA RTX PRO 6000 (`96 GiB`, `450 W` TGP cap) — `Qwen3.8-Flash-Next` (`48L / 2560H / 512E / K=10` + `DFlash2`, `v0.5.0` A/B)

Single RTX PRO 6000 via PCIe VFIO passthrough into a direct-boot PVH `chaOS` unikernel (`9 s` GSP-RM boot with `450 W` PMGR power limit read-back verified, `26.51 s` cold load for `68.07 GiB` Region A via `pread`, `4,515` SKED hardware-chained `sm_120a` QMDs, `524K` NVFP4 KV context, `PfCap=2048`, `16` prefix slots, `15.1 GiB` free VRAM):

| Workload | `chaOS` Ring-0 (`v0.5.0`) | GPU Throughput / Details |
| --- | ---: | --- |
| `c=1` Peak (`1..140`) | **`435.2 tok/s` cold / `460.9 tok/s` warm** | `465.8 tok/s` GPU (`df2_acc = 7.87/8`) |
| `c=1` Math (`256 tok`) | **`291.8 tok/s` cold / `311.6 tok/s` warm** | `314.5 tok/s` GPU (`df2_acc = 5.08/8`, adaptive `B=5..8`) |
| `c=1` Code (`256 tok`) | **`260.3 tok/s` cold / `279.7 tok/s` warm** | `282.3 tok/s` GPU (`df2_acc = 4.25/8`, adaptive `B=5..8`) |
| `c=2` Concurrent SSE (`2×8` DF2) | **`473.7 tok/s` agg** (`236.8/usr`) | `558.3 tok/s` GPU (multi-slot `2×8` DFlash2, `8.00/8`) |
| `c=4` Concurrent SSE (`4×4` DF2) | **`464.7 tok/s` agg** (`116.2/usr`) | `590.4 tok/s` GPU (multi-slot `4×4` DFlash2, `4.00/4`) |
| Prefix `6K` (`6,053 tok`) cold / repeat / follow-up | `1,932.6 ms` / **`16.9 ms`** / **`81.9 ms`** | `1.54 ms` DMA restore, exact needle (`EMERALD-4412`) |
| Prefix `12K` (`11,439 tok`) cold / repeat / follow-up | `4,128.8 ms` / **`24.2 ms`** / **`91.3 ms`** | `1.84 ms` DMA restore, exact needle (`SAPPHIRE-7731`) |

### Native `sm_120a` Blackwell Optimizations (`97` Zero-Spill Kernels)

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

- **Host proxy (`crates/host-proxy`):** 731 KiB pure Rust OpenAI HTTP/SSE server with continuous multi-slot scheduler (`bs=1..4`), LRU prefix-cache index, Qwen4 `tiktoken` tokenizer, `<think>` separation, OpenAI `tool_calls` parsing, `MADV_WILLNEED` embeddings, `MADV_RANDOM` PLE table, and lock-free `ivshmem-plain` SPSC rings + `8 MiB` bulk window.
- **`chaOS` Ring-0 unikernel (`crates/unikernel`):** 865 KiB `no_std` PVH ELF (~60 ms cold boot, `1 GiB` identity huge pages). Uses `chaos-drv-gb202` for VFIO BAR0/BAR1 mapping, FSP Chain-of-Trust -> GSP-RM R620 MSGQ bring-up, Async Copy Engine (`0xCAB5`, `3.98 s` weight load + `1.2 ms` batched prefix DMA), and Compute Channel (`0xCEC0`, `6,369` SKED `DEPENDENT_QMD0` chains).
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

### 2. Compile the 97 `sm_120a` Kernels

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
