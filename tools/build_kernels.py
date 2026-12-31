#!/usr/bin/env python3
"""Compile clean-room sm_120a CUDA kernels into a Ring-0 chaOS kernel bundle.

Produces `qwen4_kernels.bin` (magic `CHQ4KERN`) or `nemochonk_kernels.bin`
(magic `CHNCKERN`) containing aligned SASS `.text.*` blobs + exact register
counts, static shared-memory bytes, and barrier counts parsed directly from the
`nvcc -arch=sm_120a -cubin` ELF64 output.

Usage:
    python3 build_kernels.py --src kernels/qwen4_sm120a.cu --out qwen4_kernels.bin
    python3 build_kernels.py --target nemochonk --src kernels/nemochonk_sm120a.cu --out nemochonk_kernels.bin
"""

import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_pdl_order
import check_uniform

# Static shared memory ceiling enforced by Ring-0 QMD carveout (48 KiB).
MAX_STATIC_SMEM_BYTES = 49152

# Canonical Qwen4 kernel order — MUST match `KernelId` enum in `crates/inference/src/qwen4/kernels.rs`.
QWEN4_KERNEL_NAMES = [
    "k_init_res_hc",
    "k_bf16_to_f32",
    "k_hc_norm",
    "k_bf16_matvec",
    "k_hc_down_inject",
    "k_hc_up_mix",
    "k_bf16_matvec_hc_combine",
    "k_ple_fused",
    "k_gdn_in_proj",
    "k_gdn_conv_silu",
    "k_gdn_delta_rule",
    "k_qsa_qkv_proj",
    "k_qsa_qk_rope_cache",
    "k_qsa_gqa_decode",
    "k_moe_router_topk8",
    "k_moe_nvfp4_gate_up",
    "k_moe_nvfp4_down_hc",
    "k_shared_gate_up_silu",
    "k_sample_stage1",
    "k_sample_stage2",
    "k_b_init_res_hc",
    "k_b_hc_norm",
    "k_b_bf16_gemm",
    "k_b_hc_down_inject",
    "k_b_hc_up_mix",
    "k_b_bf16_gemm_hc_combine",
    "k_b_ple_fused",
    "k_b_gdn_in_proj",
    "k_b_gdn_conv_silu",
    "k_b_gdn_delta_rule",
    "k_b_qsa_qkv_proj",
    "k_b_qsa_qk_rope_cache",
    "k_b_qsa_gqa_prefill",
    "k_b_moe_router_topk8",
    "k_b_moe_nvfp4_gate_up",
    "k_b_moe_nvfp4_down_hc",
    "k_b_shared_gate_up_silu",
    "k_i8_matvec",
    "k_b_quant_i8",
    "k_b_tap_copy",
    "k_gdn_commit_conv_all",
    "k_gdn_commit_s_all",
    "k_ple_commit_conv",
    "k_df_init_block",
    "k_df_rms_norm_quant",
    "k_df_conv2_pre_quant",
    "k_df_conv2_post_add",
    "k_df_qk_rope_ring",
    "k_df_window_gqa",
    "k_df_swiglu_quant",
    "k_df_top16_stage2",
    "k_b_i8_gemm_1w",
    "k_b8_i8_gemm_head",
    "k_b_argmax_s1",
    "k_b_argmax_s2",
    "k_b_moe_group_experts",
    "k_b_moe_reduce_hc",
    "k_loop_copy_hc",
    "k_loop_entry_prep",
    "k_loop_entry_finish",
    "k_loop_mixer_stage1",
    "k_loop_mixer_finish",
    "k_mb_ple_fused",
    "k_mb_gdn_conv_silu",
    "k_mb_gdn_delta_rule",
    "k_mb_qsa_qk_rope_cache",
    "k_mb_qsa_gqa_decode",
    "k_mb_argmax_s1",
    "k_mb_gdn_commit_conv_all",
    "k_mb_gdn_commit_s_all",
    "k_mb_ple_commit_conv",
    "k_mb_df_init_block",
    "k_mb_df_qk_rope_ring",
    "k_mb_df_window_gqa",
    "k_mb_df_select_path",
    "k_tc_i8_gemm",
    "k_tc_bf16_gemm",
    "k_p_hc_mix_quant",
    "k_p_moe_group_csr",
    "k_p_moe_nvfp4_gate_up",
    "k_p_moe_nvfp4_down_acc",
    "k_p_moe_add_hc",
    "k_p_qsa_gqa_prefill",
    "k_p_gdn_chunk64_prep",
    "k_p_gdn_chunk64_recur",
    "k_p_gdn_chunk64_out",
    "k_b_i8_gemm_1w_mapped",
    "k_df_top16_stage1_mapped",
    "k_df_pair_scores",
    "k_df_select_walk",
    "k_quant_i8_to_nvfp4",
    "k_b_nvfp4_gemm_1w",
    "k_b_nvfp4_swiglu_1w",
    "k_df_check_accept",
    "k_mb_df_check_accept",
    "k_tc_i8_gemm_mapped",
    "k_tc_nvfp4_gemm",
    "k_tc_nvfp4_swiglu",
    "k_vit_bf16_to_f32",
    "k_vit_pos_add",
    "k_vit_layernorm",
    "k_vit_tc_gemm",
    "k_vit_flash_attn",
    "k_vit_f32_to_bf16",
    "k_lora_down_r16",
    "k_lora_up_add_r16",
    "k_tc_lora_down_r16",
    "k_tc_lora_up_add_r16",
    "k_b8_moe_nvfp4_gate_up",
    "k_b8_moe_nvfp4_down_hc",
    "k_loop_copy_norm_hc",
    "k_tc_bf16_splitk_reduce",
    "k_loop_mixer_stage2",
    "k_p_qsa_gqa_prefill_reduce",
    "k_gdn_s_snap_fp8",
    "k_gdn_in_proj_nvfp4",
    "k_gdn_out_proj_nvfp4_hc",
    "k_b_gdn_in_proj_nvfp4",
    "k_b_gdn_out_proj_nvfp4_hc",
    "k_pf_nvfp4_gemm",
    "k_p_gdn_chunk64_recur_v48",
    "k_qsa_hidraft_score",
    "k_hidraft_topk24",
    "k_df_hidraft_xfer",
    "k_q4_quant_i8_to_q2",
    "k_q4_q2_quant_x",
    "k_q4_lm_head_screen1_q2",
    "k_q4_lm_head_rescore_i8",
    "k_qsa_commit_kv_all",
    "k_q4_df_compact_ctx",
    "k_q4_pen_update",
]

# Canonical NemoChonk kernel order — MUST match `NcKernelId` in `crates/inference/src/nemochonk.rs`.
NEMOCHONK_KERNEL_NAMES: list[str] = [
    "k_nc_init_wide",
    "k_nc_wide_read_norm",
    "k_nc_wide_read_norm_dual",
    "k_nc_wide_write",
    "k_nc_bf16_matvec",
    "k_nc_bf16_gemm",
    "k_nc_mxfp8_matvec",
    "k_nc_quant_mxfp8",
    "k_nc_mxfp8_gemm",
    "k_nc_clamped_relu2",
    "k_nc_gdp_conv_silu",
    "k_nc_gdp_recur",
    "k_nc_gdp_gated_norm",
    "k_nc_layernorm",
    "k_nc_dsa_store_fp8",
    "k_nc_dsa_index_score_batch",
    "k_nc_dsa_topk2048_batch",
    "k_nc_dsa_mqa_splitk",
    "k_nc_dsa_mqa_reduce",
    "k_nc_moe_router_topk10",
    "k_nc_moe_mxfp4_up_decode",
    "k_nc_moe_mxfp4_down_decode",
    "k_nc_quant_mxfp4",
    "k_nc_moe_group_tiles",
    "k_nc_moe_mxfp4_up_tc",
    "k_nc_moe_mxfp4_down_tc",
    "k_nc_moe_mix_norm_batch",
    "k_nc_lm_head_sample1_i8",
    "k_nc_lm_head_sample2",
    "k_nc_mb_gdp_conv_silu",
    "k_nc_mb_gdp_recur",
    "k_nc_mb_dsa_store_fp8",
    "k_nc_mb_dsa_index_score",
    "k_nc_mb_dsa_topk2048",
    "k_nc_mb_dsa_mqa_splitk",
    "k_nc_wide_read_norm_raw",
    "k_nc_mtp_combine",
    "k_nc_rmsnorm_dual",
    "k_nc_add_residual_norm",
    "k_nc_gdp_conv_silu_snap",
    "k_nc_gdp_recur_snap",
    "k_nc_lm_head_sample1_i8_multi",
    "k_nc_bf16_to_f32",
    "k_nc_vis_rmsnorm",
    "k_nc_vis_rope2d",
    "k_nc_vis_mha",
    "k_nc_vis_swiglu",
    "k_nc_vis_patch_merge",
    "k_nc_vis_act_or_cast",
    "k_nc_bf16_matvec_multi",
    "k_nc_mxfp8_matvec_multi",
    "k_nc_quant_bf16_to_mxfp8",
    "k_nc_quant_i8_to_mxfp4",
    "k_nc_lm_head_sample1_mxfp4",
    "k_nc_moe_mxfp4_up_multi",
    "k_nc_moe_mxfp4_down_multi",
    "k_nc_quant_bf16_to_nvfp4",
    "k_nc_nvfp4_matvec",
    "k_nc_nvfp4_gemm_n32",
    "k_nc_nvfp4_gemm",
    "k_nc_bf16_tail_strided",
    "k_nc_embed_lookup",
    "k_nc_mtp_step_ctrl",
    "k_nc_mtp_check_accept",
    "k_nc_gdp_rollback",
    "k_nc_gdp_state_pack_fp8",
    "k_nc_gdp_state_unpack_fp8",
    "k_nc_gdp_conv_silu_par",
    "k_nc_gdp_hist_commit",
    "k_nc_mxfp8_gemm_n32",
    "k_nc_quant_nvfp4",
    "k_nc_quant_mxfp8_to_nvfp4",
    "k_nc_gdp_wy_prep",
    "k_nc_gdp_wy_recur",
    "k_nc_quant_i8_to_q2",
    "k_nc_lm_head_screen1_q2",
    "k_nc_lm_head_screen1_q2_multi",
    "k_nc_lm_head_screen2_i8",
    "k_nc_mb_gdp_conv_silu_snap",
    "k_nc_mb_gdp_recur_snap",
    "k_nc_nvfp4_gemm_pf",
    "k_nc_bf16_tail_m4",
    "k_nc_df_tap_copy",
    "k_nc_df_init_block",
    "k_nc_df_rmsnorm",
    "k_nc_df_conv4_pre",
    "k_nc_df_conv4_post_add_norm",
    "k_nc_df_qk_norm_rope_kv",
    "k_nc_df_window_gqa",
    "k_nc_df_swiglu",
    "k_nc_df_lm_head_top32_i8",
    "k_nc_df_select_walk",
    "k_nc_df_check_accept",
    "k_nc_wide_write_read_norm",
    "k_nc_nvfp4_gemm_n16",
    "k_nc_moe_mxfp4_up_tc_m8",
    "k_nc_moe_mxfp4_down_tc_m8",
    "k_nc_moe_route_and_group",
    "k_nc_nvfp4_gemm_pf128",
    "k_nc_dsa_index_topk_fused",
    "k_nc_dsa_mqa_group_pf",
    "k_nc_gdp_commit_factors",
    "k_nc_boot_ace_gsp",
    "k_nc_mtp_dsa_store_win",
    "k_nc_mtp_dsa_mqa_win",
    "k_nc_boot_damp_mask",
    "k_nc_tree_commit_aux",
    "k_nc_pen_update",
    "k_nc_dsa_topk2048_ties",
    "k_nc_mb_gdp_commit_factors",
    "k_nc_mb_mtp_ctrl",
    "k_nc_moe_rco_up_m8_iq3xxs",
    "k_nc_moe_rco_up_m8_iq3s",
    "k_nc_moe_rco_up_m8_iq2s",
    "k_nc_moe_rco_up_m8_iq2xs",
    "k_nc_moe_rco_up_m8_iq2xxs",
    "k_nc_moe_rco_down_m8_iq3xxs",
    "k_nc_moe_rco_down_m8_iq3s",
    "k_nc_moe_rco_down_m8_iq2s",
    "k_nc_moe_rco_down_m8_iq2xs",
    "k_nc_moe_rco_down_m8_iq2xxs",
    "k_nc_moe_rco_up_pf",
    "k_nc_moe_rco_down_pf",
    "k_nc_q2_quant_x",
    "k_nc_dsa_index_pf_emit",
    "k_nc_dsa_index_pf_ties",
    "k_nc_gdp_tree_wy_verify",
    "k_nc_gdp_tree_wy_ctrl",
    "k_nc_moe_mxcode_up_tc_m8",
    "k_nc_moe_mxcode_down_tc_m8",
    "k_nc_moe_mxcode_up_tc",
    "k_nc_moe_mxcode_down_tc",
    "k_nc_dash_dmtp_init",
    "k_nc_dash_gdp_read",
    "k_nc_dash_dfly2_attn",
    "k_nc_dash_slim_lm_head",
    "k_nc_lm_head_screen2_top64",
    "k_nc_gdp_wy_recur_tap",
]

# Canonical Muse Glimmer 1.5 30B kernel order — MUST match `GlKernelId` in `crates/inference/src/glimmer.rs`.
GLIMMER_KERNEL_NAMES = [
    "k_gl_embed_lookup_nvfp4",
    "k_gl_bf16_to_f32_norm",
    "k_gl_rms_norm",
    "k_gl_post_norm_add_pre_norm",
    "k_gl_tap_copy",
    "k_gl_quant_nvfp4",
    "k_gl_nvfp4_matvec",
    "k_gl_nvfp4_gemm_n32",
    "k_gl_nvfp4_gemm_pf",
    "k_gl_swiglu_quant_nvfp4",
    "k_gl_nvfp4_w4a16_gemm_b16",
    "k_gl_qk_norm_rope_cache",
    "k_gl_gqa_decode_splitk",
    "k_gl_gqa_reduce_gate",
    "k_gl_gqa_prefill",
    "k_gl_mb_qk_norm_rope_cache",
    "k_gl_mb_gqa_decode",
    "k_gl_lm_head_sample1_nvfp4",
    "k_gl_lm_head_sample2",
    "k_gl_mb_lm_head_sample1_nvfp4",
    "k_gl_df_init_block",
    "k_gl_df_conv2_proj_pre",
    "k_gl_df_conv2_post_add_norm",
    "k_gl_df_qk_rope_ring",
    "k_gl_df_window_gqa",
    "k_gl_df_top16_stage1_nvfp4",
    "k_gl_df_top16_stage2",
    "k_gl_df_hidden_proj_bf16",
    "k_gl_df_pair_scores",
    "k_gl_df_select_walk",
    "k_gl_df_check_accept",
    "k_gl_kv_copy",
    "k_gl_nvfp4_gemm_n64",
    "k_gl_nvfp4_gemm_n16",
    "k_gl_quant_nvfp4_to_q2",
    "k_gl_q2_quant_x",
    "k_gl_lm_head_screen1_q2",
    "k_gl_lm_head_rescore_nvfp4",
    "k_gl_df_conv2_apply",
    "k_gl_vis_init_meta",
    "k_gl_vis_bf16_gemm",
    "k_gl_vis_pos_ln_pre_perm",
    "k_gl_vis_layernorm_quant",
    "k_gl_vis_quant_mxfp8",
    "k_gl_vis_mxfp8_gemm",
    "k_gl_vis_rope2d",
    "k_gl_vis_mha",
    "k_gl_vis_w4a16_gemm",
    "k_gl_vis_post_ops",
    "k_gl_mb_ver_gqa",
    "k_gl_gqa_ver_splitk",
    "k_gl_df_tree_build",
    "k_gl_df_tree_accept",
    "k_gl_tree_kv_compact",
    "k_gl_pen_update",
    "k_gl_nvfp4_gemm_m64n64",
    "k_gl_nvfp4_gemm_m64n32",
    "k_gl_mb_df_accept_pack",
    "k_gl_lm_head_screen1_q2_32",
    "k_gl_lm_head_screen1_q2_16",
]

# Canonical MiniCPM-o kernel order — MUST match `McKernelId` in `crates/inference/src/minicpmo/kernels.rs`.
MINICPMO_KERNEL_NAMES = [
    "k_rmsnorm_i8",
    "k_mc_gdn_norm_quant",
    "k_mc_i8_matvec",
    "k_mc_gdn_in_proj",
    "k_mc_gdn_conv_silu",
    "k_gdn_delta_rule_silu",
    "k_mc_qsa_qkv",
    "k_mc_qsa_rope_cache",
    "k_mc_qsa_gqa_splitk",
    "k_mc_moe_router",
    "k_mc_moe_gate_up",
    "k_mc_moe_down_shared_res",
    "k_mc_shared_gate_up",
    "k_mc_qsa_gqa_reduce",
    "k_mc_embed_lookup",
    "k_mc_hidden_bf16",
    "k_mc_sample_tiles",
    "k_mc_sample_finish",
    "k_mc_bf16_to_f32",
    "k_mc_vit_bf16_to_f32",
    "k_mc_vit_pos_add",
    "k_mc_vit_layernorm",
    "k_mc_vit_tc_gemm",
    "k_mc_vit_flash_attn",
    "k_mc_vit_gather2x2",
    "k_mc_vit_win4_attn",
    "k_mc_vit_mean4",
    "k_mc_vit_f32_to_bf16",
    "k_mc_pf_rmsnorm_quant",
    "k_mc_tc_i8_gemm",
    "k_mc_pf_gdn_conv_norm",
    "k_mc_pf_gdn_delta_silu",
    "k_mc_pf_gdn_norm_gate_quant",
    "k_mc_pf_qsa_rope_cache",
    "k_mc_pf_qsa_gqa",
    "k_mc_pf_moe_router",
    "k_mc_pf_moe_group_csr",
    "k_mc_pf_moe_gate_up",
    "k_mc_pf_moe_down_acc",
    "k_mc_pf_swiglu_quant",
    "k_mc_pf_moe_add_res",
    "k_mc_pf_copy_last",
    "k_mc_apm_im2col1d",
    "k_mc_apm_pos_add",
    "k_mc_apm_flash_attn",
    "k_mc_apm_avgpool5_bf16",
    "k_mc_quant_i8_to_q2",
    "k_mc_lm_head_screen1_q2",
    "k_mc_lm_head_rescore_i8",
    "k_mc_quant_i8_to_nvfp4",
    "k_mc_gdn_in_proj_nvfp4",
    "k_mc_qsa_qkv_nvfp4",
    "k_mc_nvfp4_matvec",
    "k_mc_shared_gate_up_nvfp4",
    "k_mc_moe_down_shared_res_nvfp4",
]

KERNEL_NAMES = QWEN4_KERNEL_NAMES

TARGETS = {
    "qwen4": {
        "magic": b"CHQ4KERN",
        "version": 2,
        "kernels": QWEN4_KERNEL_NAMES,
        "cubin": "qwen4.cubin",
    },
    "nemochonk": {
        "magic": b"CHNCKERN",
        "version": 43,
        "kernels": NEMOCHONK_KERNEL_NAMES,
        "cubin": "nemochonk.cubin",
    },
    "glimmer": {
        "magic": b"CHGLKERN",
        "version": 16,
        "kernels": GLIMMER_KERNEL_NAMES,
        "cubin": "glimmer.cubin",
    },
    "minicpmo": {
        "magic": b"CHMCKERN",
        "version": 7,
        "kernels": MINICPMO_KERNEL_NAMES,
        "cubin": "minicpmo.cubin",
    },
}


def parse_elf64_sections(elf: bytes) -> dict[str, tuple[int, int, int, int]]:
    """Return {section_name: (sh_offset, sh_size, sh_info, sh_flags)}."""
    e_shoff = struct.unpack_from("<Q", elf, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", elf, 58)
    str_off = e_shoff + e_shstrndx * e_shentsize
    shstr_off, shstr_sz = struct.unpack_from("<QQ", elf, str_off + 24)
    shstr = elf[shstr_off : shstr_off + shstr_sz]

    out = {}
    for i in range(e_shnum):
        ent = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, _sh_addr, sh_offset, sh_size, _sh_link, sh_info = (
            struct.unpack_from("<IIQQQQII", elf, ent)
        )
        end = shstr.index(b"\0", sh_name)
        name = shstr[sh_name:end].decode("ascii", errors="replace")
        out[name] = (sh_offset, sh_size, sh_info, sh_flags)
    return out


def inspect_metadata(
    ptxas_log: str, cuobjdump: str, cubin_path: str, kernel_names: list[str]
) -> tuple[dict[str, dict], str]:
    """Parse ptxas -v output + cuobjdump -sass to verify zero relocations/calls/cmem."""
    sass_out = subprocess.check_output(
        [cuobjdump, "-sass", cubin_path], text=True, stderr=subprocess.STDOUT
    )

    meta: dict[str, dict] = {
        k: {"regs": 0, "smem": 0, "barriers": 0, "stack": 0, "has_call": False, "bad_cmem": []}
        for k in kernel_names
    }

    # Check global gmem usage (must be 0 bytes so no ELF relocations are needed)
    for line in ptxas_log.splitlines():
        gm = re.search(r"(\d+)\s+bytes gmem", line)
        if gm and int(gm.group(1)) != 0:
            raise RuntimeError(f"Unrelocated gmem detected in ptxas output: {line}")

    cur_fn = None
    for line in ptxas_log.splitlines():
        m = re.search(r"Compiling entry function '(\w+)'", line)
        if m:
            cur_fn = m.group(1) if m.group(1) in meta else None
            continue
        if cur_fn:
            sm = re.search(r"(\d+)\s+bytes stack frame", line)
            if sm:
                meta[cur_fn]["stack"] = int(sm.group(1))
            rm = re.search(r"Used\s+(\d+)\s+registers", line)
            if rm:
                meta[cur_fn]["regs"] = int(rm.group(1))
            bm = re.search(r"used\s+(\d+)\s+barriers", line)
            if bm:
                meta[cur_fn]["barriers"] = int(bm.group(1))
            sh = re.search(r"(\d+)\s+bytes smem", line)
            if sh:
                meta[cur_fn]["smem"] = int(sh.group(1))

    cur_fn = None
    for line in sass_out.splitlines():
        m = re.search(r"Function\s*:\s*(\w+)", line)
        if m:
            cur_fn = m.group(1) if m.group(1) in meta else None
            continue
        if cur_fn:
            if re.search(r"\bCALL\.(ABS|REL(?!\.NOINC))\b", line):
                meta[cur_fn]["has_call"] = True
            for cm in re.findall(r"c\[0x([1-9a-fA-F][0-9a-fA-F]*)\]", line):
                meta[cur_fn]["bad_cmem"].append(cm)
    return meta, sass_out


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    default_pdl_allow = os.path.join(here, "pdl_order.allow")
    default_uniform_allow = os.path.join(here, "uniform_clobber.allow")
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=sorted(TARGETS.keys()), default="qwen4")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nvcc", default="/usr/local/cuda-13.5/bin/nvcc")
    ap.add_argument("--cuobjdump", default="/usr/local/cuda-13.5/bin/cuobjdump")
    ap.add_argument(
        "--pdl-allow",
        default=default_pdl_allow if os.path.isfile(default_pdl_allow) else None,
        help="Optional path to PDL SASS allowlist (default: tools/pdl_order.allow if present)",
    )
    ap.add_argument(
        "--strict-pdl",
        dest="strict_pdl",
        action="store_true",
        default=None,
        help="Fail build if any unallowed pre-wait LDG*.CONSTANT load precedes ACQBULK (default: enabled when --pdl-allow is set)",
    )
    ap.add_argument(
        "--no-strict-pdl",
        dest="strict_pdl",
        action="store_false",
        help="Downgrade unallowed pre-wait LDG*.CONSTANT loads to warnings instead of failing the build",
    )
    ap.add_argument(
        "--uniform-allow",
        default=default_uniform_allow if os.path.isfile(default_uniform_allow) else None,
        help="Optional path to uniform-register clobber allowlist (default: tools/uniform_clobber.allow if present)",
    )
    ap.add_argument(
        "--strict-uniform",
        dest="strict_uniform",
        action="store_true",
        default=None,
        help="Fail build on any unallowed divergent UR* clobber (default: enabled when --uniform-allow is set; warn-only otherwise)",
    )
    ap.add_argument(
        "--no-strict-uniform",
        dest="strict_uniform",
        action="store_false",
        help="Downgrade unallowed divergent UR* clobbers to warnings instead of failing the build",
    )
    args = ap.parse_args()
    strict_pdl = (args.pdl_allow is not None) if args.strict_pdl is None else args.strict_pdl
    strict_uniform = (args.uniform_allow is not None) if args.strict_uniform is None else args.strict_uniform
    tcfg = TARGETS[args.target]
    magic: bytes = tcfg["magic"]
    version: int = tcfg["version"]
    kernel_names: list[str] = tcfg["kernels"]
    if not kernel_names:
        raise RuntimeError(f"Target '{args.target}' has no kernel table yet")

    with tempfile.TemporaryDirectory() as td:
        cubin = os.path.join(td, tcfg["cubin"])
        cmd = [
            args.nvcc,
            "-arch=sm_120a",
            "-cubin",
            "-O3",
            "--ptxas-options=-v",
            args.src,
            "-o",
            cubin,
        ]
        print("[build]", " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.stdout:
            print(proc.stdout)
        if proc.stderr:
            print(proc.stderr)
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)

        elf = open(cubin, "rb").read()
        sections = parse_elf64_sections(elf)
        meta, sass_out = inspect_metadata(
            (proc.stdout or "") + "\n" + (proc.stderr or ""),
            args.cuobjdump,
            cubin,
            kernel_names,
        )

        pdl_findings = check_pdl_order.scan_sass_text(sass_out)
        pdl_ok, pdl_violations = check_pdl_order.audit_sass_text(
            sass_out, args.pdl_allow, findings=pdl_findings
        )
        if pdl_findings:
            total_pre_wait = sum(len(v) for v in pdl_findings.values())
            if pdl_ok:
                print(
                    f"[pdl-audit] OK: {len(pdl_findings)} PDL kernel(s) ({total_pre_wait} pre-wait "
                    f"LDG*.CONSTANT load(s)), all allowed by {args.pdl_allow}"
                )
            else:
                print(
                    f"[pdl-audit] WARNING: {len(pdl_violations)} unallowed pre-wait LDG*.CONSTANT load(s) "
                    f"across {len(pdl_findings)} PDL kernel(s) (allowlist={args.pdl_allow or 'none'}):"
                )
                for vline in pdl_violations:
                    print(f"[pdl-audit]   {vline}")
                if strict_pdl:
                    raise RuntimeError(
                        f"PDL SASS audit failed: {len(pdl_violations)} unallowed pre-wait "
                        "LDG*.CONSTANT load(s) before ACQBULK"
                    )
        else:
            print("[pdl-audit] OK: 0 pre-wait LDG*.CONSTANT loads before ACQBULK")

        uniform_findings = check_uniform.scan_sass_text(sass_out)
        uniform_ok, uniform_violations = check_uniform.audit_sass_text(
            sass_out, args.uniform_allow, findings=uniform_findings
        )
        if uniform_findings:
            total_ur = sum(len(v) for v in uniform_findings.values())
            if uniform_ok:
                print(
                    f"[uniform-audit] OK: {len(uniform_findings)} kernel(s) ({total_ur} divergent "
                    f"UR* finding(s)), all allowed by {args.uniform_allow}"
                )
            else:
                print(
                    f"[uniform-audit] WARNING: {len(uniform_violations)} unallowed divergent UR* "
                    f"write(s) across {len(uniform_findings)} kernel(s) "
                    f"(allowlist={args.uniform_allow or 'none'}):"
                )
                for vline in uniform_violations:
                    print(f"[uniform-audit]   {vline}")
                if strict_uniform:
                    raise RuntimeError(
                        f"Uniform-register SASS audit failed: {len(uniform_violations)} unallowed "
                        "divergent UR* write(s)"
                    )
        else:
            print("[uniform-audit] OK: 0 divergent UR* clobber findings")

        # Header layout (256-byte aligned blobs):
        #   magic[8] = target magic ("CHQ4KERN" / "CHNCKERN" / "CHGLKERN")
        #   version: u32 = TARGETS[target]["version"]
        #   count: u32 = len(kernel_names)
        #   entries[count]: (code_offset: u32, code_size: u32, regs: u16, barriers: u8, pad: u8, smem_bytes: u32) = 16 B each
        hdr_size = 16 + len(kernel_names) * 16
        code_cursor = (hdr_size + 255) & ~255
        entries = []
        blobs = []

        for name in kernel_names:
            sec_name = f".text.{name}"
            if sec_name not in sections:
                raise RuntimeError(f"Missing section {sec_name} in cubin!")
            sh_off, sh_sz, sh_info, _ = sections[sec_name]
            code = elf[sh_off : sh_off + sh_sz]

            # Fallback regcount from ELF section sh_info high byte (NVIDIA cubin convention)
            elf_regs = (sh_info >> 24) & 0xFF
            regs = meta[name]["regs"] or elf_regs or 32
            smem = meta[name]["smem"]
            # Check `.nv.shared.<name>` as fallback for static shared memory
            sh_smem_name = f".nv.shared.{name}"
            if smem == 0 and sh_smem_name in sections:
                smem = sections[sh_smem_name][1]
            barriers = meta[name]["barriers"]
            if meta[name]["has_call"]:
                raise RuntimeError(f"Kernel {name} emitted external CALL instruction — must be fully inlined!")
            if meta[name]["bad_cmem"]:
                raise RuntimeError(f"Kernel {name} references non-zero constant bank(s): {set(meta[name]['bad_cmem'])}")
            if meta[name]["stack"] != 0:
                raise RuntimeError(f"Kernel {name} uses {meta[name]['stack']} B stack frame!")
            if smem > MAX_STATIC_SMEM_BYTES:
                raise RuntimeError(
                    f"Kernel {name} static shared memory {smem} B exceeds {MAX_STATIC_SMEM_BYTES} B limit!"
                )

            # Also warn if any constant bank other than c[0x0] is referenced
            entries.append((code_cursor, len(code), regs, barriers, smem))
            blobs.append((code_cursor, code))
            print(
                f"  [{len(entries)-1:2d}] {name:22s} off={code_cursor:#07x} sz={len(code):5d} B  "
                f"regs={regs:3d}  smem={smem:4d} B  bar={barriers}"
            )
            code_cursor = (code_cursor + len(code) + 255) & ~255

        buf = bytearray(code_cursor)
        struct.pack_into("<8sII", buf, 0, magic, version, len(kernel_names))
        for i, (off, sz, regs, bar, smem) in enumerate(entries):
            struct.pack_into("<IIHBxI", buf, 16 + i * 16, off, sz, regs, bar, smem)
        for off, code in blobs:
            buf[off : off + len(code)] = code

        with open(args.out, "wb") as f:
            f.write(buf)
        print(f"[build] WROTE {args.out} ({len(buf)} bytes, {len(kernel_names)} kernels, target={args.target})")


if __name__ == "__main__":
    main()
