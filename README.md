# chaOS-sn-mc-blackwell

Bare-metal Ring-0 Rust LLM and vision inference engine for **Qwen4-35B-A3B NVFP4**, **Qwen3.8-Flash-Next NVFP4**, **Mistral 5 NemoChonk-Nano-95B-A7B MXFP4/MXFP8**, and **Meta Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (`block_size=16`) + Ring-0 ViT**. It provides **PagedKV COW Prefix Caching**, **NVFP4 QSA, FP8 Sparse DSA, and Hybrid SWA/Global BF16 KV Cache (128K to 524K context)**, **Multi-Slot Continuous Batching (`bs=1..8`)**, **DFlash-2 (`block_size=8/16`)** and **Native 1-Layer MoE MTP-3** speculative decoding, **Looped-Qwen4 (`T=2`/`T=3`)**, **Tensor Core `r=16` LoRA**, **Ring-0 GB202 ViT Vision (Qwen4-VL, Pixtral-1540, and Muse-Glimmer 50L ViT)**, and **Ring-0 GSP-RM Thermal/VRAM Telemetry + Prometheus `/metrics`**. It runs directly on **NVIDIA Blackwell GB202 (RTX 5090 / RTX PRO 6000)** via [chaOS](https://github.com/sub-net/chaOS), built by [Sub-Net](https://sub-net.at).

No Linux guest OS. No NVIDIA kernel module inside the VM. No CUDA runtime. No Python at serving time.

## Measured Blackwell Performance (`v0.40.0`)

### 1. NVIDIA RTX 5090 (`32 GiB`, `450 W` TGP cap): `Qwen4-35B-A3B` (`40L / 2048H / 256E / K=8` + Exact INT8/FP16 `DFlash-2` + `B<=16` Tree-PLE/Tree-GDN/Tree-QSA Bilinear Draft Tree + Full-Vocab Basalt Q2 LM Head)

Single stock air-cooled RTX 5090 (`2,850 MHz` GPC, `14,001 MHz` GDDR7, actual `T=1` draw `306 W` / `450 W` cap) via PCIe VFIO passthrough (`4,072` `T=1` / `10,880` `T=3` SKED hardware-chained `sm_120a` QMDs with QMD v5.0 PDL latches, `CWD_MEMBAR_TASK_CHASING`, `PROGRAM_PREFETCH`, and `c[0x0]` `PREFETCH_PRE`; `130` zero-spill kernels with strict PDL SASS auditing; `v0.40.0` adds an exact `B<=16` **Tree-PLE + Tree-GDN (Sherman-Morrison rank-1 off-spine evaluator, zero state copies) + Tree-QSA** verification engine with on-GPU `16`-node Bilinear Lattice Draft Tree (`CandidateSelector`, dynamic pruning `B=8..10`, `min_prob=0.15`), single-pass `B<=16` dense/NVFP4 kernels + L2-resident `cnt>8` MoE expert reuse, and opt-in runtime TGP power-limit IPC (`CHAOS_POWER_LIMIT_W`); PagedKV `~1,696K` `T=1` / `~783K` `T=3` token pool across `8` batch slots and `16` COW prefix slots; `PfCap=2048`; Ring-0 ViT vision; exact math `347*829=287663`, `77.1K` 5-needle recall `5/5`, and `0` post-boot faults):

| Workload | `v0.9.43` | **`v0.40.0` (Live, Stock `306 W`)** | Gain / Notes |
| --- | ---: | ---: | --- |
| LocalMaxxing Cold `code-v1` (Verified `1024` tok, `cached=0`) | `462.56 tok/s` | **`633.17 tok/s`** (**`5.72/8`** acc, `B=10/p=0.15`) | **`+36.9%`** (`pf=7,744`, `ttft=30.2 ms`, `0` OOV) |
| LocalMaxxing Cold `reasoning-v1` (Verified `512` tok, `cached=0`) | `423.6 tok/s` | **`595.34 tok/s`** (`614.4` peak, **`4.78/8`** acc) | **`+40.5%`** (`pf=9,202`, `ttft=32.5 ms`) |
| TC Prefill `B=2048` Chunk (`T=1` / `T=3`) | `25,176` / `13,758 tok/s` | **`25,212`** / **`13,758 tok/s`** | `81.2 ms` `T=1` (`2.2–2.3x` faster prefill & TTFT) |
| GPU Profile `T=1` (`dec1` / `ver8` + `verify_head` + `commit`) | `3.40` / `6.28+0.41+0.07 ms` | **`3.40`** / **`6.27+0.18+0.06 ms`** | **`-57.0%` `verify_head` (`409 -> 176 us`)**, `df2_draft=686 us` |
| GPU Profile `T=3` (`dec1` / `pf16` / `ver8`) | `6.14` / `18.60` / `11.14 ms` | **`6.14`** / **`18.60`** / **`11.14 ms`** | `Looped T=3` preserved, Ring-0 ViT `18.8 ms` |
| `77.1K` Context 5-Needle Recall | `5/5` (`13.22 s` / `0.34 s`) | **`5/5` (`13.22 s` cold / `0.34 s` warm)** | Exact math `287663`, concurrent `B=4` `4/4`, `0` faults |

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

### 3. NVIDIA RTX PRO 6000 (`96 GiB`, `450 W` TGP cap): `Mistral 5 NemoChonk-Nano-95B` (`40blk / 3072H / 512E / K=10` + Adaptive `MTP-3..7` + `mb_spec4` + `Pixtral-1540 ViT`)

Single RTX PRO 6000 via PCIe VFIO passthrough (`5,289` SKED hardware-chained `sm_120a` QMDs with full Blackwell QMD v5.0 PDL latches, uniform `64 KiB` SMEM carveout eliminating inter-kernel repartition stalls, and parallel QMD waves; `107` zero-spill `v25` kernels with strict PDL SASS auditing; `CHNC4MX4` v2/v3 native `OMMA.SF.16864` 2-stage `BN=128` register-pipelined MXFP4 MoE Up & Down + 6-CTA/SM PDL-chained `Decode1`/`MTP1` MXFP4 MoE kernels (`k_nc_moe_mxfp4_{up,down}_decode` with 1:1 `L2::128B` `evict_first`) + `4096`-chunked exact-grid `k_nc_nvfp4_matvec` + 192-CTA 100%-SM `k_nc_gdp_recur` + 1:1 sector-matched `L2::256B` `BK=512` (`[58] N32`, `[96] MoE Down M8`) & `L2::128B` `BK=256` (`[94] N16`, `[95] MoE Up M8`) `evict_first` low-batch Tensor Core kernels + `21 ms` on-GPU boot quantization of `32` GDP `wq/wo`, `8` DSA `wqkv/wo`, `4` Dense FFN `w1/w2`, `28` MoE shared FFN `w1/w2`, `28` MoE `down_proj` latent rows (keeping `512` router logits exact BF16), `28` MoE `up_proj`, and `7` MTP projections to native Blackwell NVFP4 (`E2M1` + `UE4M3` block-16) + **calibration-free ACE Global Spectral Proxy (`[102] k_nc_boot_ace_gsp`, `56 KiB` in `SCALARS`) + runtime-gated MoE expert skipping & RScale L2 energy preservation (`[19]`, `ace=0.50` `302 tok/s` `dec1` profiled at boot; live default `0.0` exact `K=10`)** + fused `WideWriteReadNorm` / `GdpGatedNorm` / `DsaMqaReduce` / `MoeMixNormBatch` with inline NVFP4 quantization eliminating `>112` standalone quant barriers per pass + 3-wave collapsed `Multi4` MoE schedule + high-AI `BM=128 x BN=128 x BK=128` `Nvfp4GemmPf128` (`cp.async.ca` A / `cp.async.cg` B) & `GROUP_M=8` `cp.async.cg` `Nvfp4GemmPf` / `Nvfp4Gemm` + Basalt 2-bit per-32-group LM head proxy (`240 MiB`, 2-stage `sm_red` `half2` `B=1` screen1 + `cp.async.cg` multi-token screen1) with double-buffered exact top-64 INT8 rescore (`180 us`) + zero-bank-conflict XOR-swizzled register-state BF16 Tensor Core Chunk-16 WY parallel rank-3 GDP (`190 us` combined prep+recur) + **LiteTopK fused zero-materialization DSA indexer+top-2048 (`[99] k_nc_dsa_index_topk_fused`, unlocking `pf1024` all the way to `256K` context)** + **LiteDSA 2-query paired shared-KV MQA (`[100] k_nc_dsa_mqa_group_pf`, `64` regs / `2` CTAs/SM, longest-first causal scheduling, branchless dense inner loop, SMEM-hashed 2-query sparse union for `2K..256K`, `1,282 us` 1-blk `pf1024[dsa+moe]`)** + **Twig/HybridSpec snapshot-free compact-factor GDP verification (`[40]` `14.2x` less snapshot traffic, `55.7 KiB/layer/tok`) + 1-launch 32-layer commit (`[101] k_nc_gdp_commit_factors`) + on-GPU Dinkelbach confidence-gated MTP verification truncation (`[77]`/`[62]`/`[63]`)** + **Windowed-MTP StreamingLLM ring KV (`arXiv:2607.21535`, `64` sinks + `1,984` recent + `16` guard = `1.04 MiB/slot` vs `165 MiB`, `O(1)` `275 us` `mtp1` to `256K`, freeing `+1.51 GiB` VRAM -> `16` max prefix slots + `4` MTP slots)** + **DAMP decay-aware FP16+FP8 mixed-precision GDP prefix cache (`arXiv:2608.27513`, `[105] k_nc_boot_damp_mask`, 6 slowest-decay heads FP16 + 18 faster heads FP8 E4M3 = `10.25 bits/val`)** + **TreeWY + LumoTree free lossless top-2 branched speculative verification (`arXiv:2608.20961`, `2609.23900`, `[106]` 1-CTA branch commit, `0` extra MTP calls)** + **Zero Entropy Spec (`arXiv:2612.25280`, exact Gumbel-Max RNG bit alignment between MTP draft and target verification at `temp > 0`)** + VRAM-resident BF16 `tok_embeddings` for single-submit adaptive `spec3/4/6/8` on-GPU MTP + `GaaD` host-grammar/suffix merge + `B=2` multi-slot `mb_spec4` + hybrid `mb8`, `8` active slots at `256K`, `16` DAMP FP16+FP8 GDP prefix slots at `256K` with `16 GiB` Host DDR5 cache and Windowed-MTP KV sync, `30`-layer Pixtral-1540 Ring-0 ViT, streaming `[TOOL_CALLS]` SSE parser, `0` post-boot faults):

| Workload | `v0.12.0` | `v0.33.0` | **`v0.36.0` (Live, 256K)** | Gain / Notes |
| --- | ---: | ---: | ---: | --- |
| LocalMaxxing Cold `code-v1` + Official Evals | `~250` | `395.65` (`v0.26`) | **`457.90 tok/s` (`#1` Verified)** | **`HumanEval+` `143/164` (`87.2%`), `MBPP+` `294/378` (`77.8%`), `GSM8K` `100/102` (`98.0%`)** |
| Raw Solo Decode (`dec1` exact / `ace=0.50` boot profile) | `5,404 us` (`185 tok/s`) | `3,445 / 3,309 us` | **`3,451 us` (`290 tok/s`) / `3,308 us` (`302 tok/s`)** | **`+56.6%` vs v0.12**, live default `0.0` exact `K=10` |
| Speculative Verify (`ver4` / `spec3` / `spec4` / `spec6` / `spec8`) | N/A | `4.63 / 5.20 / 5.77 / 7.78 / 8.83 ms` | **`4.62 / 5.18 / 5.70 / 7.78 / 8.93 ms`** | **Windowed-MTP `mtp1=275 us` `O(1)` to `256K`**, TreeWY free top-2 branch (`0` extra MTP) |
| Live Greedy Throughput (`code-py` / `code-rust` / `prose` / `math` / `tools`) | `~250 tok/s` | `453.3 / 446.7 / 351.9 / 399.7 / 376.8` | **`489.0 / 450.9 / 412.8 / 434.6 / 394.7 tok/s`** | **TreeWY `+17.3%` prose (`+60.9`), `+35.7` code-py, `+34.9` math (`1990`), `2/2` tools** |
| Stochastic `ZE` Speculative (`quicksort` 512 tok, `temp=0.7` / `temp=1.0`) | N/A | N/A (greedy draft) | **`434.6` / `384.7 tok/s`** | **100% exact Zero Entropy Spec Gumbel-Max bit alignment (`c=1` + `c=2` `mb_spec4` on slots `0..3`)** |
| Prefill (`pf512` / `pf1024`, full `256K` ctx) | `5,144 tok/s` (`pf128`) | `18,891` / `22,017 tok/s` | **`18,890` / `22,023 tok/s` (`46.50 ms`)** | **`4.28x` vs v0.12**, LiteTopK + 2-query SMEM-union LiteDSA |
| Long-Context Sparse Needles (`5K` / `13K` / `32K` / `66K`) | N/A | `0.57 / 1.23 / 3.27 / 8.01 s` cold | **`0.54 / 1.25 / 3.28 / 7.66 s` cold** | **`0.20–0.28 s` warm** (DAMP FP16+FP8), **`8,640` eff tok/s E2E at `66.2K`**, `4/4` exact |
| VRAM Headroom (`96 GiB` PRO 6000 w/ ViT) | N/A | `15` prefix / `2` MTP / `750 MiB` free | **`16` prefix (max) / `4` MTP / `2,264 MiB` free** | **`+1.51 GiB` freed** by Windowed-MTP (`1.04 MiB/slot` vs `165 MiB`) |
| Continuous Batching (`c=2` `mb_spec4` / `c=4` / `c=8` HTTP / `mb8` GPU) | `472` / `538` / `455 agg` | `929` / `1,800` / `1,216 agg` | **`528.8` / `771.4` / `1,195` / `1,800 agg`** | **`c=2` `264.4 tok/s/user`** (`mb_spec4` + `ZE`), `4.30 ms` `mb4`, `4.44 ms` `mb8`, `0` faults |

### 4. NVIDIA RTX 5090 (`32 GiB`, `450 W` TGP cap): `Meta Muse-Glimmer-1.5-30B-NVFP4` (`52L / 6656H / Dense` + `B=32` Bilinear Lattice Draft Tree + Multi-Batch `DFlash-2` + `50L Ring-0 ViT`)

Single RTX 5090 via PCIe VFIO passthrough (`4,797` SKED hardware-chained `sm_120a` QMDs with QMD v5.0 PDL latches and uniform `64 KiB` SMEM carveout eliminating inter-kernel repartition stalls; `54` zero-spill `sm_120a` `v5` kernels with strict `--strict-pdl` SASS auditing; `16.34 GiB` text/DFlash-2 weights + `1.62 GiB` native mixed-precision 50-layer ViT packed from `model-00005-of-00005.safetensors` in `0.47 s` and streamed at `5.45–6.43 GiB/s`, reusing the existing `384 MiB` scratch arena for `0 B` extra vision scratch VRAM; **`B=32` Bilinear Lattice Draft Tree (`DForkTree`, `arXiv:2611.12356` + `PRESTO`, `arXiv:2607.22634`, `[51] k_gl_df_tree_build`, `[52] k_gl_df_tree_accept`, `[53] k_gl_tree_kv_compact`, `1.40 MiB` dedicated `tree_kv` buffer): expands the exact 16-node DFlash-2 spine (`0..15`) with 16 best-first off-spine fork branches (`16..31`) from the already-computed `15x16x16` bilinear `CandidateSelector` transition matrix, verifies all 32 nodes in ONE target weight read via `BK=256` `3–4 CTAs/SM` `OMMA.SF.16864` GEMMs (`Nvfp4GemmN32` `31 us` `w_qkvg`, `Nvfp4GemmN64` `78` regs `20 us` `w_o` Split-K=2 / `100 us` `w_gu` / `57 us` `w_down` Split-K=3) + `Q_TILE=8` Shared-KV tree-masked FlashDecoding Split-K (`[50]`, 16 splits SWA & Global) + single-pass 32-column Basalt Q2 LM head (`435 us`) + 1-launch parallel 57-CTA KV & tap commit (`[53]`), achieving `619.97 tok/s` cold single-user `code-v1` (`df2_acc=9.08/16`, `14.64 ms/step`), `463.7 tok/s` at `temp=0.7` `ZE`, and `157/164` (`95.7%`) official HumanEval-164 at `882.2 tok/s` GPU decode!**; **`128K` max context across `4` active slots + `10` VRAM prefix slots (`+3.33x` vs `v0.29.0`, with `1,115 MiB` free VRAM!) + `16 GiB` Host DDR5 prefix cache spill (`12–17 ms` DMA park/reload) via `39` exact SWA-2048 BF16 layers + `13` Global-NoPE MpFA QK4V8 (`arXiv:2609.33135`) + BitDecoding-FP4 WHT-16 (`arXiv:2611.09825`) layers (`448 B/row` vs `1,024 B/row`, `2.29x` smaller Global KV) accelerated by `Q_TILE=8` Shared-KV FlashAttention-2 (`[14]`, `8x` less KV DRAM traffic & FP8 V dequant across prefill) + `Q_TILE=8` Shared-KV FlashDecoding Split-K across ALL `52` layers (`[50]`)** + `4` per-slot DFlash-2 FP8 KV rings (`82.5 MiB` total); `2.18 ms` on-GPU boot pack of a `400.8 MiB` Basalt 2-bit LM-head proxy (`6,314` tiles via native INT8 TC `mma.sync.aligned.m16n8k32` + 16-warp pipelined exact NVFP4 rescore); **Zero Entropy Spec (`arXiv:2612.25280`, exact per-depth Gumbel-Max RNG bit alignment across DFlash-2 Q2 screen, NVFP4 rescore, tree builder, and `B=32` target verify at `temp > 0` for both solo `c=1` and concurrent `c=4`)**; `BM=128 x BN=128 x BK=128` 2-stage `cp.async.cg` prefill (`8,642 tok/s`) and **Multi-Batch DFlash-2 (`STEP_MODE_GL_MB_DF16`, `1..=4` concurrent slots, `715.5 tok/s` wall / `889.7 tok/s` GPU at `c=4`)**; native 50-layer `muse_glimmer_vision` Ring-0 ViT (`14.4 ms` `112x112` / `49.3 ms` `504x504` / `132.0 ms` `868x896`); full OpenAI `<atem:function_calls>` streaming & non-streaming tool calling, `reasoning_effort=none|low|medium|high`, official **HumanEval-164 `157/164` (`95.7%`, `v0.38.0`)**, **HumanEval+ `151/164` (`92.1%`)**, **MBPP+ `297/378` (`78.6%`)**, **GSM8K `100/102` (`98.0%`)**, `0` post-boot faults):

| Workload | `v0.35.0` (`v2`) | `v0.37.0` (`v4`) | **`v0.38.0` (Live, `v5` `B=32` Draft Tree)** | Gain / Notes |
| --- | ---: | ---: | ---: | --- |
| LocalMaxxing Cold `code-v1` + Official Evals | `593.36 tok/s` (`#1`) | `564.7 tok/s` (`13.22 ms/step`) | **`619.97 tok/s` (`9.08/16` acc, `14.64 ms/step`)** | **`HumanEval-164` `157/164` (`95.7%`, `882.2 tok/s` GPU), `HE+` `92.1%`, `MBPP+` `78.6%`, `GSM8K` `98.0%`** |
| Stochastic `ZE` Single-User (`code-v1`, `temp=0.7`) | N/A | N/A | **`463.7 tok/s` (`df2_acc=6.78/16`)** | **100% exact per-depth Gumbel-Max tree alignment (`temp > 0`)** |
| `128K` Prefix Cache Capacity (RTX 5090 `32 GiB` w/ 50L ViT) | `10` VRAM slots (`1,117 MiB`) | `10` VRAM + `16 GiB` DDR5 | **`10` VRAM (`1,115 MiB` free) + `16 GiB` Host DDR5** | **`+2 MiB` for `tree_kv` (`1.40 MiB`), `12–17 ms` DDR5 park/reload** |
| Long-Context Decode (`64K`–`68K` / `102K` Context) | `69.3 tok/s` (`64K`) | **`214.0 tok/s` (`65.5K`)** / `17.36 ms` (`102K`) | **`174.5–195.1 tok/s` (`65.8K–68.4K`, `4.98/16` acc)** | **`64K` needle exact (`ok=True`), `df2_acc` `+43%` vs linear `B=16`** |
| Long-Context Prefill & Needles (`7K` / `26.5K` / `64K` / `110K`) | `1.06` / `5.03` / `16.74 s` | **`0.865` / `3.79` / `11.90` / `25.91 s`** | **`0.865` / `3.79` / `11.90` / `25.91 s` TTFT** | **`-28.9%` `64K` prefill vs `v0.35.0` (`4,985 tok/s` at `65.8K`), `4/4` exact!** |
| Concurrent `c=4` Multi-Batch DFlash-2 (`code-v1` / `temp=0.7 ZE`) | `504.8 agg` (`0.7`) | `432.6–625.1 GPU agg` | **`715.5 agg` (`889.7 GPU agg`, `219.9/user`)** | **Zero Entropy Spec (`ZE`)**, `128`-CTA `MbVerGqa`, `0` faults |
| Ring-0 Muse-Glimmer 50L ViT (`112x112` / `504x504` / `868x896`) | `14.4` / `49.3` / `132.0 ms` | `14.4` / `49.3` / `132.0 ms` | **`14.4 ms` / `49.3 ms` / `132.0 ms`** | Exact `Red`/`Green` (`325.6 tok/s` dec) + `5/5` multimodal QA PASS |
| Basalt Q2 LM Head (`202,048` vocab + exact NVFP4 rescore) | `294 us` (`B=16`) | `293 us` (`B=16`) | **`356 us` (`B=16`) / `435 us` (`B=32` single-pass)** | **1x `400.8 MiB` Q2 read for all 32 tree nodes (`+79 us` for 2x tokens!)** |

### Native `sm_120a` Blackwell Optimizations (`130` Zero-Spill Qwen4 Kernels)

- **512-Thread Parallel MoE CSR Scan (`v0.9.43`):** Replace the 4 serial `tid==0` expert loops in `k_p_moe_group_csr` (`39` regs, `-14.9%` SASS) with a 2-barrier warp-shuffle bit-packed prefix sum and parallel 3-tier LPT tile emit, cutting `ver8` by **`-11.6%` (`-1.46 ms`)** on RTX 5090 and **`-15.6%` (`-2.74 ms`)** on RTX PRO 6000 (`pf16` `-7.0%` / `-9.7%`).

- **Zero-Conversion `cp.async` GDN Recurrence and 3-CTA/SM GDN Out (`v0.9.37`, `v0.9.41`):** Factor `exp(g)` into the FP32 `O_inter` epilogue and `exp(g_last - g)` into `s_v_T` to eliminate `16,384` BF16 conversions per 64-token chunk (`>1M` per head at `B=4096`) and stream `W`, `Q`, and `K` via `cp_async_ca_16` (`-39.1%` on RTX 5090 with 3-barrier ping-pong, `-37.2%` on RTX PRO 6000). Shrink `k_p_gdn_chunk64_out` smem to `33.3 KiB` (`3` CTAs/SM, `-50.5%` on PRO 6000) and remove transpose passes from `k_p_gdn_chunk64_prep` (`-21.6%`).
- **128-Thread MoE NVFP4 Scales, 4-Lane `LDS.128` Epilogue, and `BK=64` BF16 GEMM (`v0.9.39` to `v0.9.42`):** Replace divergent 4-iteration serial scale loads in `k_p_moe_nvfp4_{gate_up,down_acc}` with 1-step 128-thread parallel loads and a 4-lane `float4` `LDS.128` epilogue with coalesced `uint32_t` scale stores (cutting `pf_large 1L moe` below `2 ms` on PRO 6000). Issue all 4 `res_hc` stream loads upfront for 4x HBM3e MLP across `k_pf_nvfp4_gemm`, `k_tc_i8_gemm`, `k_tc_lora_up_add_r16`, and `k_p_moe_add_hc`, and widen `k_tc_bf16_gemm` to `BK=64` (`50%` fewer CTA barriers).
- **1-Barrier MoE Router, 1-Barrier PLE, and Native NVFP4 GDN / QSA (`v0.9.25` to `v0.9.38`):** Shared register-cached warp top-k router (`25 -> 1` barrier, `512 -> 10` exponentials), 1-barrier fused PLE (`8 -> 1` barrier), load-time INT8-to-NVFP4 GDN rounding (`108` projections in `19 ms`), native `mxf4nvf4` QSA `Q @ K^T` prefill, dynamic Split-K QSA prefill, and coalesced `r=16` Tensor Core LoRA.
- **PagedKV COW Prefix Cache and Ring-0 GB202 ViT Vision (`v0.9.15` to `v0.9.35`):** 64-token block PagedKV allocator (`~783K` tok on 32 GiB, `~2.38M` tok on 96 GiB) with `16` copy-on-write prefix slots, `8` continuous batch slots, HiDraft page scoring, and bare-metal Ring-0 ViT vision kernels (`17.4` to `18.8 ms` per `512x512` image).
- **Zero-SMEM PDL Weight Preload and Strict SASS Auditor (`v0.9.0`):** `k_b_hc_up_mix`, `k_b_gdn_in_proj`, `k_b_qsa_qkv_proj`, and `k_b_i8_gemm_1w` preload static weight rows before `pdl_wait()` with `0 B` static smem on INT8 projections. `tools/check_pdl_order.py` and `tools/pdl_order.allow` audit every `LDG*.CONSTANT` before `ACQBULK` on every CUDA 13.5 cubin build (`--strict-pdl`).
- **On-GPU Verify-to-Commit Fusion and Strata C1 Host Drafter (`v0.8.0`, `v0.9.0`):** `k_df_check_accept` and `k_mb_df_check_accept` run `body -> head -> check_accept -> verify_commit -> df_commit` in one SKED submission. `crates/host-proxy/src/suffix_drafter.rs` predicts exact token continuations via trigram consensus and degree `0..3` integer sequences.
- **Hardware QMD v5.0 PDL, Telemetry, and `450 W` PMGR Cap (`v0.7.0` to `v0.9.0`):** `chaos-drv-gb202` enables `ENABLE_PROGRAM_PRE_EXIT`, hardware `ARRIVE_AT_LATCH_ID`/`WAIT_ON_LATCH_ID`, `CWD_MEMBAR_TASK_CHASING_ENABLE`, `c[0x0]` `PREFETCH_PRE`, `PROGRAM_PREFETCH`, verified `450 W` PMGR power caps, and lock-free GSP-RM thermal/VRAM telemetry via `ShmHeader` for `/health` and `/metrics`.

### `CHQ4NVF4` v6, `CHNC4MX4` v2, and `CHGLNVF4` v1 Model Budgets

Every kernel, scratch buffer, and host/unikernel table is header-driven (`CHQ4NVF4` v6 for Qwen4, `CHNC4MX4` v2 for Mistral 5 NemoChonk, and `CHGLNVF4` v1 for Meta Muse-Glimmer):

| Model | Dims | Region A (VRAM) | Region B (Host mmap) | Live Ring-0 Pool Budget |
| --- | --- | ---: | ---: | --- |
| `Qwen4-35B-A3B` + DF2 + Loop `T=3` + ViT | `40L / 2048H / 256E / K=8` | `20.05 GiB` | `20.03 GiB` | **RTX 5090 (32 GiB):** PagedKV `7.93 GiB` (`~783K` full / `~1,410K` T1), `8` batch slots (`128K`), `16` COW prefix slots |
| `Qwen3.8-Flash-Next` + DF2 + Loop `T=2` + LoRA + ViT | `48L / 2560H / 512E / K=10` | `69.83 GiB` | `48.87 GiB` | **RTX PRO 6000 (96 GiB):** PagedKV `21.42 GiB` (`~2,379K` full / `~3,172K` T1), `8` batch slots (`524K`), `16` COW prefix slots |
| `Mistral 5 NemoChonk-Nano-95B` + MTP + Pixtral-1540 | `40blk / 3072H / 512E / K=10` | `52.25 GiB` | `1.50 GiB` | **RTX PRO 6000 (96 GiB):** `8` active slots (`256K`) + `16` DAMP FP16+FP8 GDP prefix slots (`256K`) + `16 GiB` DDR5 cache + `674 MiB` `pf1024` scratch + VRAM `tok_embeddings` (`1.50 GiB`) + boot-quant NVFP4/Q2 (`240 MiB` proxy) + `4` Windowed-MTP KV slots (`4.2 MiB`) + `3.61 GiB` Pixtral ViT (`2,264 MiB` free) |
| `Meta Muse-Glimmer-1.5-30B-NVFP4` + `MB DFlash-2` + `50L ViT` | `52L / 6656H / Dense` | `16.34 + 1.62 GiB` | `2.50 GiB` | **RTX 5090 (32 GiB):** `4` active slots + `10` prefix slots (`128K` max ctx, `39` SWA-2048 BF16 + `13` Global-NoPE MpFA QK4V8 WHT-16 KV layers) + `4` per-slot 5L DFlash-2 FP8 ring KVs (`82.5 MiB`) + `401 MiB` Basalt Q2 LM head + `1.62 GiB` 50L ViT (`0 B` extra scratch, `30.16 GiB` used / `1,117 MiB` free) |

## Architecture

![chaOS-sn-mc-blackwell Bare-Metal Ring-0 Architecture](docs/architecture.svg)

*Source: [`docs/architecture.d2`](docs/architecture.d2), rendered to self-contained SVG via [d.sub-net.at](https://d.sub-net.at/llms.txt) (`D2 + ELK`).*

- **Host proxy (`crates/host-proxy`):** Pure Rust OpenAI HTTP/SSE server with continuous multi-slot scheduler (`bs=1..8`), COW LRU prefix-cache index, Qwen4 `tiktoken` tokenizer, multimodal image preprocessing for Ring-0 ViT, `<think>` separation, OpenAI `tool_calls` parsing, `MADV_WILLNEED` embeddings, `MADV_HUGEPAGE` PLE staging, and lock-free `ivshmem-plain` SPSC rings + `8 MiB` bulk window (supports dual-GPU multi-VM hosts via `--shm`).
- **`chaOS` Ring-0 unikernel (`crates/unikernel`):** `no_std` PVH ELF (`~60 ms` cold boot, `1 GiB` identity huge pages). Uses `chaos-drv-gb202` for VFIO BAR0/BAR1 mapping, FSP Chain-of-Trust -> GSP-RM R620 MSGQ + `450 W` PMGR cap, Async Copy Engine (`0xCAB5`), and Compute Channel (`0xCEC0`, `16,384`-slot QMD v5.0 pool with hardware PDL latches, task chasing, `c[0x0]` prefetch, and `PROGRAM_PREFETCH`).
- **Blackwell `sm_120a` kernels (`kernels/qwen4_sm120a.cu`, `kernels/nemochonk_sm120a.cu`, `kernels/glimmer_sm120a.cu`):** `130` zero-spill Qwen4 kernels, `107` zero-spill NemoChonk kernels, and `54` zero-spill Muse-Glimmer kernels (`0 bytes stack frame, 0 spills`, `--strict-pdl` verified) covering native `mxf4nvf4` `m16n8k64` NVFP4/MXFP4 and `mxf8f6f4` `m16n8k32` MXFP8 Tensor Core MoE and dense GEMMs, `128B`/`256B`-coalesced `L2::evict_first` W4A16 `HMMA.16816` & W4A4 `OMMA.SF.16864` projections, SM-aligned persistent `half2` `__hfma2` matvecs, Basalt 2-bit LM head proxy with exact top-64/128 INT8 rescore, on-GPU boot quantization + ACE Global Spectral Proxy + DAMP FP16/FP8 head selector, Chunk-64 GDN and zero-bank-conflict Chunk-16 WY Householder GDP, Twig snapshot-free compact-factor 1-launch GDP commit + TreeWY free top-2 branch verification, BF16 Tensor Core GQA-16 FlashAttention, PagedKV NVFP4 FlashDecoding, MpFA QK4V8 + WHT-16 Global-NoPE KV cache, LiteTopK fused zero-materialization DSA indexer+top-2048 and LiteDSA 2-query SMEM-union shared-KV MQA, Windowed-MTP StreamingLLM ring KV, Zero Entropy Spec exact Gumbel-Max stochastic draft alignment, single-submit adaptive `spec3/4/6/8` HybridSpec confidence-gated MTP and `block_size=8/16` DFlash-2 speculative decoding, Qwen4-VL, Pixtral-1540, and Muse-Glimmer 50L Ring-0 ViTs, `r=16` Tensor Core LoRA, and `Looped-Qwen4` Open-Channel v4.

## Repository Layout

- [`crates/unikernel/`](crates/unikernel/): `chaOS` Ring-0 module (`BOOTX64` PVH ELF / `BOOTX64.EFI`) with unified `ActiveEngine` dispatch (`qwen4/`, `nemochonk.rs`, and `glimmer.rs`), GB202 boot, parameterized graph recording, prefix caching, speculative decoding, Ring-0 ViT, and `ivshmem` poll loop.
- [`crates/inference/`](crates/inference/): `no_std` `CHQ4NVF4` v6, `CHNC4MX4` v2, and `CHGLNVF4` v1 binary formats and `CHQ4KERN` (`130`) / `CHNCKERN` (`107`) / `CHGLKERN` (`54`) descriptor ABIs.
- [`crates/host-proxy/`](crates/host-proxy/): Linux host `ivshmem` client, multi-slot continuous-batch scheduler, prefix manager, Qwen4 `tiktoken`, Mistral Tekken v15, and Muse-Glimmer `o200k` BPE tokenizers, Qwen4-VL and Pixtral-1540 vision frontends, and OpenAI-compatible HTTP/SSE server (`serve`, `generate`, `status`, `ping`, `shutdown`).
- [`kernels/`](kernels/): clean-room MIT `sm_120a` CUDA C++ / inline PTX sources (`qwen4_sm120a.cu`, `nemochonk_sm120a.cu`, `glimmer_sm120a.cu`).
- [`tools/`](tools/): `build_kernels.py` (`--target qwen4|nemochonk|glimmer`, strict zero-spill `sm_120a` cubin packer + `--strict-pdl` SASS auditor), `pack_qwen4_nvfp4.py`, `pack_nemochonk_mxfp4.py`, and `pack_glimmer_nvfp4.py`.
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

### 2. Compile the `sm_120a` Kernels

On a host with CUDA 13.5+ (`nvcc` + `cuobjdump`):

```bash
# Qwen4 (124 kernels)
python3 tools/build_kernels.py \
  --target qwen4 \
  --src kernels/qwen4_sm120a.cu \
  --out /tmp/qwen4_kernels.bin \
  --strict-pdl

# Mistral 5 NemoChonk (107 kernels)
python3 tools/build_kernels.py \
  --target nemochonk \
  --src kernels/nemochonk_sm120a.cu \
  --out /tmp/nemochonk_kernels.bin \
  --strict-pdl

# Meta Muse-Glimmer-1.5-30B + DFlash-2 + 50L ViT (51 kernels)
python3 tools/build_kernels.py \
  --target glimmer \
  --src kernels/glimmer_sm120a.cu \
  --out /tmp/glimmer_kernels.bin \
  --strict-pdl
```

Pack `qwen4_kernels.bin`, `nemochonk_kernels.bin`, or `glimmer_kernels.bin` alongside your locally supplied GB202 firmware blobs into the PVH `-initrd` ustar tar archive.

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
# Pack Mistral 5 NemoChonk-Nano-95B (CHNC4MX4 v2 with native MXFP8/MXFP4 + MTP)
python3 tools/pack_nemochonk_mxfp4.py \
  --src /srv/ai-models/mistral-nemochonk-nano-95b \
  --out /var/lib/chaos/models/nemochonk-nano-95b-mxfp4.chaosbin

# Pack Meta Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (CHGLNVF4 v1)
python3 tools/pack_glimmer_nvfp4.py \
  --src /srv/ai-models/muse-glimmer-1.5-30b-nvfp4 \
  --dflash2 /srv/ai-models/muse-glimmer-1.5-30b-dflash2 \
  --out /var/lib/chaos/models/muse-glimmer-1.5-30b-nvfp4-df2.chaosbin
```

## Serve and Switch Modes

```bash
# Serve Meta Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (block_size=16) on RTX 5090
host-proxy serve \
  --listen "[::]:8004" \
  --model "local-glimmer-30b" \
  --model-bin /var/lib/chaos/models/muse-glimmer-1.5-30b-nvfp4-df2.chaosbin \
  --tokenizer /var/lib/chaos/models/muse-glimmer-tokenizer.json

# Serve Qwen4 on IPv6 dual-stack (default T=3, with -fast T=1 per-request alias)
host-proxy serve \
  --listen "[::]:8004" \
  --model "local-qwen4-38b" \
  --model-bin /var/lib/chaos/models/qwen4-35b-a3b-nvfp4-i8-df2-loop3.chaosbin \
  --tokenizer /path/to/Qwen4-35B-A3B-NVFP4/tiktoken.model \
  --loop-depth 3

# Serve Mistral 5 NemoChonk-Nano-95B with native MTP-3 and Pixtral-1540 Ring-0 ViT
host-proxy serve \
  --listen "[::1]:8001" \
  --model "nemochonk-nano-95b" \
  --model-bin /var/lib/chaos/models/nemochonk-nano-95b-mxfp4.chaosbin \
  --tokenizer /var/lib/chaos/models/nemochonk-tekken.json \
  --vision-safetensors /srv/ai-models/mistral-nemochonk-nano-95b \
  --max-seq 131072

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
- Built by [Sub-Net](https://sub-net.at) on [chaOS](https://github.com/sub-net/chaOS). Supports `Qwen4-35B-A3B-NVFP4`, `Qwen3.8-Flash-Next-NVFP4`, `Mistral 5 NemoChonk-Nano-95B-A7B-Preview`, `Meta Muse-Glimmer-1.5-30B-NVFP4`, `DFlash-2` block speculative drafting, and [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT, Jason Titus / `loopedqwen-next`).

> **Contributing:** Development happens on [git.exil.es](https://git.exil.es) (GitHub is a mirror). If you want to contribute to this project, email **florian.berthold@sub-net.at** to request a `git.exil.es` account.
