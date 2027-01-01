---
title: "Blackwell Kernel Build, Packing, and Serving"
summary: "Reference for build_kernels.py sm_120a audits, model image packing formats (CHQ4NVF4 v7, CHNC4MX4 v2/v3, CHGL4NV4 v1), and host-proxy CLI."
nav_group: "GPU Inference"
nav_order: 15
tags: ["chaos", "blackwell", "sm_120a", "packing", "host-proxy", "cli"]
slug: "blackwell-packing-and-serving"
---

# Blackwell Kernel Build, Packing, and Serving

This reference covers the offline kernel compiler, model packers, and `host-proxy` CLI in `chaOS-sn-mc-blackwell`. All proprietary NVIDIA firmware, compiled cubins, and model weights remain outside Git.

## `sm_120a` Kernel Bundles (`tools/build_kernels.py`)

`tools/build_kernels.py` compiles CUDA C++ sources with `nvcc -arch=sm_120a -cubin` (default `/usr/local/cuda-13.5/bin/nvcc`). It extracts SASS `.text.*` blobs, register counts, shared-memory sizes, and barrier counts from the ELF64 cubin.

| `--target` | Magic | Bundle Version | Kernel Count | Source File |
| :--- | :--- | ---: | ---: | :--- |
| `qwen4` | `CHQ4KERN` | `2` | `131` | `kernels/qwen4_sm120a.cu` |
| `nemochonk` | `CHNCKERN` | `43` | `138` | `kernels/nemochonk_sm120a.cu` |
| `glimmer` | `CHGLKERN` | `16` | `60` | `kernels/glimmer_sm120a.cu` |
| `minicpmo` | `CHMCKERN` | `7` | `55` | `kernels/minicpmo_sm120a.cu` |

### SASS Audit Flags

- `--strict-pdl` / `--no-strict-pdl`: Fails when an unallowed pre-wait `LDG*.CONSTANT` load precedes `ACQBULK` (uses `--pdl-allow`, default `tools/pdl_order.allow` if present).
- `--strict-uniform` / `--no-strict-uniform`: Fails on unallowed divergent `UR*` uniform-register clobbers (uses `--uniform-allow`, default `tools/uniform_clobber.allow` if present).

```bash
python3 tools/build_kernels.py \
  --target qwen4 \
  --src kernels/qwen4_sm120a.cu \
  --out /tmp/qwen4_kernels.bin \
  --strict-pdl --strict-uniform
```

Place the compiled kernel bundle beside your locally supplied GB202 firmware blobs inside the PVH `-initrd` ustar archive.

## Model Packing Tools

| Tool | Format Magic | Key Flags |
| :--- | :--- | :--- |
| `tools/pack_qwen4_nvfp4.py` | `CHQ4NVF4` (`v7`) | `--src`, `--out`, `--dflash2`, `--loop-adapter`, `--upgrade-v6-to-v7` (header-only upgrade) |
| `tools/pack_nemochonk_mxfp4.py` | `CHNC4MX4` (`v2` / `v3`) | `--src`, `--out`, `--upgrade-from` (fast v2-to-v3 copy), `--dflash2` |
| `tools/pack_glimmer_nvfp4.py` | `CHGL4NV4` (`v1`) | `--model-dir`, `--assistant-dir`, `--out`, `--no-host-embed` |

Example pack commands:

```bash
python3 tools/pack_qwen4_nvfp4.py \
  --src /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash2 /path/to/Qwen4-35B-A3B-Dflash2 \
  --loop-adapter /path/to/Looped-Qwen4-35B-A3B/mlx/default_t3 \
  --out /var/lib/chaos/models/qwen4-35b-a3b-nvfp4-i8-df2-loop3.chaosbin

python3 tools/pack_glimmer_nvfp4.py \
  --model-dir /path/to/muse-glimmer-1.5-30b-nvfp4 \
  --assistant-dir /path/to/muse-glimmer-1.5-30b-dflash2 \
  --out /var/lib/chaos/models/muse-glimmer-1.5-30b-nvfp4-df2.chaosbin
```

Pass `--no-host-embed` on `pack_glimmer_nvfp4.py` to omit Region B host BF16 embeddings when VRAM holds all required tensors.

## `host-proxy` CLI Reference

Default IPC path is `/dev/shm/chaos-blackwell-ipc`, default listen address is `[::]:8004`, and default model name is `local-qwen4-38b`.

| Subcommand | Required Flags | Optional Flags |
| :--- | :--- | :--- |
| `status` | — | `--shm PATH` |
| `ping` | — | `--shm PATH`, `--count N`, `--timeout-ms MS` |
| `shutdown` | — | `--shm PATH`, `--timeout-ms MS` |
| `serve` | `--model-bin PATH`, `--tokenizer PATH` | `--shm`, `--listen`, `--model`, `--max-seq`, `--loop-depth 0\|1\|2\|3`, `--vision-safetensors`, `--audio-safetensors`, `--vision-max-pixels`, `--skip-load`, `--regraph` |
| `generate` | `--model-bin PATH`, `--tokenizer PATH` | `--prompt TEXT` (has built-in default), `--shm`, `--max-tokens`, `--temp`, `--no-think`, `--loop-depth 0\|1\|2\|3`, `--skip-load`, `--regraph` |

Common sampling environment variables: `CHAOS_DEFAULT_TEMP`, `CHAOS_DEFAULT_TOP_P`, `CHAOS_DEFAULT_TOP_K`, `CHAOS_DEFAULT_MIN_P`, and `CHAOS_DEFAULT_MAX_TOKENS` (default `16384`).

Use `--regraph` with `--loop-depth 1` or `--loop-depth 3` to switch execution depth without reloading VRAM weights. Run `host-proxy shutdown` for a clean GSP-RM unload before stopping the VM.

## Related Pages

- [chaOS-sn-mc-blackwell (GB202)](/chaos/blackwell)
- [IPC Wire Layout and Data Planes](/chaos/ipc-and-dataplanes)
- [chaos-llm-bench](/chaos/llm-bench)
