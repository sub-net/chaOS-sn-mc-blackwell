# X Post — chaOS Ring-0 v0.9.6 (Follow-up to v0.5.0)

follow-up to v0.5.0 where we targeted cold prefill and c=4 SSE: we just shipped chaOS Ring-0 v0.9.6 (1.15 MiB Rust PVH unikernel, 113 zero-spill sm_120a kernels, still no Linux, no Python, no CUDA runtime).

whats new since v0.5.0 on our 6000 Pro (96 GiB @ 450 W, Qwen3.8-Flash-Next 80B) and RTX 5090 (32 GiB @ 450 W, Qwen4-35B):

• Native mxf4nvf4 FP4 TC prefill + FlashAttn-2 + single-wave WY GDN: 6,580 tok/s on 6000 Pro (B=4096) / 9,400 tok/s on 5090 (B=2048)
• GPU-side paged NVFP4 KV pool + zero-copy COW prefix sharing: 8 full-context batch slots + 16 prefix slots (512K ctx on 6000 Pro / 128K on 5090, <1 ms restore, ~580 tok/s c=4 burst)
• Ring-0 Qwen4-VL Vision: full 27-layer ViT + FlashAttn-2 + 3D mRoPE on sm_120a TCs (17.1 ms for 512x512)
• Looped inference live on both GPUs: 80B T=2 on 6000 Pro (113 / 158 tok/s raw dec1) and 35B T=3 on 5090 (206-227 tok/s T=3, 337-367 tok/s T=1)
• Single-submission speculative decode: on-GPU verify+commit fusion, single-pass TC DFlash2 Turbo (42K vocab), Split-K TC FlashDecoding, and host suffix drafting
• Strict PDL SASS CI auditor, zero-smem PDL weight preload (h/t basalt), PTX L2::evict_first weight streaming + native BF16x2 E2M1 unpack + pre-PDL RoPE hoists (h/t qwengine)
• Live Ring-0 GSP-RM telemetry (die temp, 450 W cap, VRAM, P-state) straight to Prometheus /metrics

14/14 deterministic parity on both GPUs.

100% clean-room MIT Rust:
https://github.com/sub-net/chaOS-sn-mc-blackwell/releases/tag/v0.9.6
https://sub-net.at

## Attached Images

1. `docs/architecture.png` (source: `docs/architecture.d2`, SVG: `docs/architecture.svg`)
2. `docs/v0.9.6-summary.png` (source: `docs/v0.9.6-summary.d2`, SVG: `docs/v0.9.6-summary.svg`)
