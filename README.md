# chaOS-sn-mc-blackwell

Bare-metal Ring-0 Rust LLM inference engine for **Qwen4-35B-A3B NVFP4**, **DFlash2** block speculative decoding, and **Looped-Qwen4 (`T=3`)** running directly on an **NVIDIA Blackwell GB202 (RTX 5090 / RTX PRO 6000)** via [chaOS](https://github.com/sub-net/chaOS).

No Linux guest OS. No NVIDIA kernel module inside the VM. No CUDA runtime. No Python at serving time.

## Measured RTX 5090 Performance

Single RTX 5090 (32 GiB GDDR7) via PCIe VFIO passthrough into a direct-boot PVH `chaOS` unikernel (~60 ms VM cold boot, `4.22 s` full weight DMA load at up to `5.47 GiB/s`, `4,183` SKED hardware-chained `sm_120a` QMDs pre-recorded in GDDR7):

| Model ID | Mode | Temp | Single-token GPU | Prompt 128 decode | Math (`df2_acc`) | Code (`df2_acc`) | Parity |
| --- | --- | ---: | ---: | ---: | --- | --- | :---: |
| `local-qwen4-38b-fast` | `T=1` (40 layers) | `0.0` | 260 tok/s (`3.84 ms`) | 349.6 to 397.3 tok/s | **up to 734.2 tok/s wall** (`735.8` GPU, `7.53/8`) | **376 to 520 tok/s** (`4.55 to 5.72/8`) | 14/14 |
| `local-qwen4-38b` / `-loop` | `T=3` (72 layers) | `0.0` | 147 tok/s (`6.79 ms`) | **196.1 tok/s** | **377 to 439.3 tok/s wall** (`440.7` GPU, `6.41 to 7.53/8`) | **286 to 350 tok/s** (`4.94 to 6.09/8`) | 14/14 |
| `local-qwen4-38b-fast` | `T=1` (40 layers) | `0.6` | 260 tok/s | - | - | **348.5 tok/s GPU** (`3.49/8`) | live |
| `local-qwen4-38b` | `T=3` (72 layers) | `0.6` | 147 tok/s | - | - | **224.9 tok/s GPU** (`3.86/8`) | live |

- **Zero-delay dual-mode serving:** One `39.605 GiB` `CHQ4NVF4` v5 file (`19.58 GiB` VRAM weights, `+22 MiB` for the `Looped-Qwen4` Open-Channel v4 adapter) serves both `T=1` (`-fast`) and `T=3` (`-loop` / default) per HTTP request with `0 ms` switch latency.
- **Lossless `temperature >= 0` `DFlash2`:** Target verification runs exact position-seeded Gumbel-max sampling inside `k_b_argmax_s1`, giving bit-for-bit parity with single-token decoding and keeping `DFlash2` active for non-greedy chat and agent traffic.

## Architecture

```
HTTP/SSE OpenAI client (Open WebUI, agents, curl)
        |  POST /v1/chat/completions
        v
  host-proxy (Linux, pure Rust)
   - Qwen4 tiktoken tokenizer, <think> split, OpenAI tool_calls parser
   - mmap CHQ4NVF4 v5: MADV_WILLNEED embed_tokens (969 MiB) + MADV_RANDOM 19 GiB PLE table
   - Lock-free ivshmem-plain SPSC rings + 8 MiB bulk window (/dev/shm)
        |
        v  Zero-copy PCIe BAR2 ivshmem
  chaOS Ring-0 Unikernel (BOOTX64 PVH ELF, no_std Rust, 1 GiB huge pages)
   - Direct PCIe ECAM + VFIO BAR0/BAR1 mapping
   - GB202 FSP Chain-of-Trust -> GSP-RM R620 MSGQ bring-up
   - Async Copy Engine (0xCAB5) + Compute Channel (0xCEC0) on shared 57-bit MMU V3 VASpace
   - GDDR7-resident QMD v5.0 & CB0 rings (8,192 slots) with SKED DEPENDENT_QMD0 chaining
   - 66 zero-spill sm_120a kernels:
       * HMMA.16816.F32 Tensor Core expert-grouped NVFP4 MoE (LDG.128 + e2m1x2/e4m3x2 PTX)
       * IDP.4A / IMMA.16832 row-wise INT8 dense projections, lm_head, Hyper-Connections
       * Fused per-head INT8 quantization inside Gated DeltaNet (GDN) and QSA GQA
       * DFlash2 5-layer sliding-window block drafter + single-launch GDN/PLE verify-commit
       * Looped-Qwen4 Open-Channel v4 workspace entry + 4 QSA cross-pass mixers (54 GDN / 18 KV slots)
```

## Repository Layout

- [`crates/unikernel/`](crates/unikernel/) — `chaOS` Ring-0 module (`BOOTX64` PVH ELF / `BOOTX64.EFI`): GB202 boot, graph recording (`qwen4.rs`), and `ivshmem` poll loop.
- [`crates/inference/`](crates/inference/) — `no_std` `CHQ4NVF4` v5 binary format (`format.rs`) and 66-kernel `CHQ4KERN` descriptor ABI (`kernels.rs`).
- [`crates/host-proxy/`](crates/host-proxy/) — Linux host `ivshmem` client, zero-pin model loader, Qwen4 tokenizer, and OpenAI-compatible HTTP/SSE server (`serve`, `generate`, `status`, `ping`, `shutdown`).
- [`kernels/`](kernels/) — clean-room MIT `sm_120a` CUDA C++ / inline PTX source (`qwen4_sm120a.cu`).
- [`tools/`](tools/) — `build_kernels.py` (strict zero-spill `sm_120a` cubin packer) and `pack_qwen4_nvfp4.py` (`CHQ4NVF4` v5 checkpoint packer).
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

### 2. Compile the 66 `sm_120a` Kernels

On a host with CUDA 13.5+ (`nvcc` + `cuobjdump`):

```bash
python3 tools/build_kernels.py \
  --src kernels/qwen4_sm120a.cu \
  --out /tmp/qwen4_kernels.bin
```

Pack `qwen4_kernels.bin` alongside your locally supplied GB202 firmware blobs into the PVH `-initrd` tar archive.

### 3. Pack a `CHQ4NVF4` v5 Model Image

```bash
python3 tools/pack_qwen4_nvfp4.py \
  --src /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash2 /path/to/Qwen4-35B-A3B-Dflash2 \
  --loop-adapter /path/to/Looped-Qwen4-35B-A3B/mlx/default_t3 \
  --out /var/lib/chaos/models/qwen4-35b-a3b-nvfp4-i8-df2-loop3.chaosbin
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
- Built on [chaOS](https://github.com/sub-net/chaOS). Supports `Qwen4-35B-A3B-NVFP4`, `DFlash2` block speculative drafting, and [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT, Jason Titus / `loopedqwen-next`).
