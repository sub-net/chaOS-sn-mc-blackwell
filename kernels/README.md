# Blackwell `sm_120a` Compute Kernels (`qwen4_sm120a.cu`)

This directory contains 66 clean-room MITNC-1.1 CUDA C++ / inline PTX compute kernels for NVIDIA Blackwell (`sm_120a`), compiled ahead of time with `nvcc` and packed into a Ring-0 `CHQ4KERN` bundle (`qwen4_kernels.bin`) by [`tools/build_kernels.py`](../tools/build_kernels.py).

## Highlights

- **Zero host CUDA runtime:** `build_kernels.py` compiles with `nvcc -arch=sm_120a -cubin -O3`, parses the ELF64 cubin with `cuobjdump`, and rejects any kernel with local-memory spills, global variables (`gmem`), `c[0x2]` constant bank references, or `CALL.ABS` relocations.
- **Native Blackwell instructions:**
  - `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`HMMA.16816.F32`) + `cvt.rn.f16x2.e2m1x2` / `cvt.rn.f16x2.e4m3x2` for expert-grouped batched NVFP4 MoE (`ver8` & `pf16`).
  - `dp4a.s32.s32` (`IDP.4A.S8.S8`) + `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`IMMA.16832`) for row-wise INT8 dense projections, `lm_head`, and fused Hyper-Connections.
  - Fused per-head INT8 quantization inside Gated DeltaNet (`GDN`) and Grouped Query Attention (`QSA`), plus single-launch `GDN` / `PLE` verify-commit kernels.
  - Zero-spill `DFlash2` block speculative drafter + exact Gumbel-max verifier (`temperature >= 0`).
  - Zero-spill `Looped-Qwen4` Open-Channel v4 workspace entry and cross-pass mixer kernels.

## Build

```bash
python3 tools/build_kernels.py \
  --src kernels/qwen4_sm120a.cu \
  --out /tmp/qwen4_kernels.bin
```

Do not commit `.cubin`, `qwen4_kernels.bin`, NVIDIA firmware (`gsp_*.bin`), or model weights to this repository.
