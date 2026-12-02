# Precompiled GPU Compute Kernels (`sm_120a`)

This directory holds clean-room CUDA C++ / CUTLASS / inline PTX compute kernels
compiled ahead of time on a Linux build host with `nvcc -arch=sm_120a -cubin`.

- Milestone 3 adds `vec_add.cu` to prove bare-metal GPFIFO/QMD compute dispatch.
- Milestone 4 adds Blackwell FP4/FP8/INT4 GEMV/GEMM, RMSNorm, RoPE, SwiGLU/MoE,
  block-sparse attention, and sampling kernels.

Do not commit `.cubin` artifacts, NVIDIA firmware (`gsp_*.bin`), or proprietary
binaries to this repository.
