# chaOS-sn-mc-blackwell

Bare-metal Ring-0 Rust LLM inference engine for **Qwen4-35B-A3B NVFP4** and **Qwen3.8-Flash-Next NVFP4**, with **GDDR7 Prefix Caching**, **NVFP4 QSA KV Cache (128K+ context)**, **Multi-Slot Continuous Batching (`bs=1..4`)**, **DFlash2** block speculative decoding, and **Looped-Qwen4 (`T=3`)**, running directly on **NVIDIA Blackwell GB202 (RTX 5090 / RTX PRO 6000)** via [chaOS](https://github.com/sub-net/chaOS), built by [Sub-Net](https://sub-net.at).

No Linux guest OS. No NVIDIA kernel module inside the VM. No CUDA runtime. No Python at serving time.

## Measured RTX 5090 Performance (`v0.4.0`)

Single RTX 5090 (32 GiB GDDR7) via PCIe VFIO passthrough into a direct-boot PVH `chaOS` unikernel (~60 ms VM cold boot, `3.98 s` full weight DMA load, `6,369` SKED hardware-chained `sm_120a` QMDs pre-recorded in GDDR7, `15` GDDR7 prefix-cache slots, `128K` NVFP4 KV context, `4` active batch slots):

### Single-Stream (`c=1`, Zero-Overhead `DFlash2` Fast Path)

| Model ID | Mode | Temp | Single-token GPU | Math (`df2_acc`) | Peak Structured Wall | Parity |
| --- | --- | ---: | ---: | --- | ---: | :---: |
| `local-qwen4-38b-fast` | `T=1` (40 layers) | `0.0` | 260 tok/s (`3.84 ms`) | **643.1 tok/s wall** (`6.89/8`) | **752.4 tok/s wall** | 14/14 |
| `local-qwen4-38b` / `-loop` | `T=3` (72 layers) | `0.0` | 147 tok/s (`6.79 ms`) | **334.4 to 376.5 tok/s wall** (`6.07–7.53/8`) | **439.2 tok/s wall** | 14/14 |
| `local-qwen4-38b-fast` | `T=1` (40 layers) | `0.6` | 260 tok/s | **348.5 tok/s GPU** (`3.49/8`, Gumbel-max) | — | live |
| `local-qwen4-38b` | `T=3` (72 layers) | `0.6` | 147 tok/s | **224.9 tok/s GPU** (`3.86/8`, Gumbel-max) | — | live |

### Multi-Slot Continuous Batching (`c=1..4`, Concurrent OpenAI SSE)

| Model ID | Mode | `c=2` Aggregate (`per user`) | `c=4` Warm Aggregate (`per user`) | `c=4` Cold Aggregate (`per user`) | Cross-Slot Isolation |
| --- | --- | ---: | ---: | ---: | :---: |
| `local-qwen4-38b-fast` | `T=1` (40L) | **295.1 tok/s** (`147.6/usr`) | **518.9 tok/s** (`129.7/usr`) | **353.5 tok/s** (`88.4/usr`) | Exact zero-leak |
| `local-qwen4-38b` | `T=3` (72L) | **161.0 tok/s** (`80.5/usr`) | **292.1 tok/s** (`73.0/usr`) | **222.7 tok/s** (`55.7/usr`) | Exact zero-leak |
| Mixed (`2×T1 + 2×T3`) | Dual-mode | — | **257.3 tok/s** (`64.3/usr`) | — | Exact zero-leak |

### GDDR7 Prefix Caching (GDN + QSA + PLE + DFlash2 State Snapshots)

`15` LRU prefix-cache slots in spare GDDR7 restored via batched Copy Engine DMA (`0xCAB5`), verified bit-exact against cold prefill:

| Workload | Cold Prefill TTFT | Prefix-Hit Repeat TTFT | Multi-Turn Follow-Up TTFT | Restore DMA | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `T=1` `4K` (4,023 tok) | `4,114.4 ms` | **`7.5 ms`** | **`44.8 ms`** | `1.21 ms` | **546.7×** / 91.9× |
| `T=1` `8K` (7,983 tok) | `9,067.4 ms` | **`10.4 ms`** | **`49.4 ms`** | `1.80 ms` | **870.0×** / 183.4× |
| `T=3` `4K` (4,023 tok) | `7,420.7 ms` | **`13.3 ms`** | **`68.7 ms`** | `2.11 ms` | **558.5×** / 108.0× |
| `T=3` `8K` (7,983 tok) | `16,458.4 ms` | **`18.5 ms`** | **`89.1 ms`** | `3.17 ms` | **888.6×** / 184.6× |

### Native `sm_120a` NVFP4 QSA KV Cache (`128K` RTX 5090 / `512K` RTX PRO 6000)

- **3.2× smaller KV footprint:** `160 B` per `(kv_head, token)` (`128 B` packed `e2m1x2` + `32 B` FP16 block-16 scales vs `512 B` BF16), using native Blackwell `cvt.rn.f16x2.e2m1x2` hardware dequant inside FlashDecoding.
- **`128K` context live on RTX 5090 (`32 GiB`):** `1,440 MiB` across all 18 `T=3` QSA slots on Slot 0, plus `3× 32K` auxiliary batch slots (`360 MiB` each) and `15× 32K` prefix-cache slots with `1.4 GiB` headroom.
- **Live `32,017`-token Needle-in-a-Haystack retrieval:** Both `T=1` (`75.4 s` cold TTFT, `26.1 tok/s`) and `T=3` (`136.4 s` cold TTFT, `13.3 tok/s`) retrieved the exact verbatim hidden passkey (`COBALT-7491-ORION`).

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
- **Blackwell `sm_120a` kernels (`kernels/qwen4_sm120a.cu`):** 72 zero-spill parameterized kernels (`0 bytes stack frame, 0 spills`) — `HMMA.16816.F32` Tensor Core expert-grouped NVFP4 MoE (`256`/`512` experts, `LDG.128` + `e2m1x2`/`e4m3x2`), `IDP.4A`/`IMMA.16832` INT8 dense layers, native NVFP4 QSA KV FlashDecoding, multi-slot `k_mb_*` continuous-batch kernels, `DFlash2` 5-layer sliding-window drafter with exact `temperature >= 0` Gumbel-max verification, and `Looped-Qwen4` Open-Channel v4 (`22.8 MB`).

## Repository Layout

- [`crates/unikernel/`](crates/unikernel/) — `chaOS` Ring-0 module (`BOOTX64` PVH ELF / `BOOTX64.EFI`): GB202 boot, parameterized graph recording (`qwen4.rs`), prefix-cache DMA, multi-slot batching, and `ivshmem` poll loop.
- [`crates/inference/`](crates/inference/) — `no_std` `CHQ4NVF4` v6 binary format (`format.rs`) and 72-kernel `CHQ4KERN` descriptor ABI (`kernels.rs`).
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

### 2. Compile the 72 `sm_120a` Kernels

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
