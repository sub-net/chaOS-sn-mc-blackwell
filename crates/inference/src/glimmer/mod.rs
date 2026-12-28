//! Meta Muse Glimmer 1.5 30B (`CHGL4NV4` v1 / `CHGLKERN`) binary format and `sm_120a` kernel ABI.

pub mod format;
pub mod kernels;

pub use format::*;
pub use kernels::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_header_sizes_and_alignment() {
        assert_eq!(size_of::<GlimmerLayerOffsets>(), 120);
        assert_eq!(size_of::<GlimmerDfLayerOffsets>(), 144);
        assert_eq!(size_of::<GlimmerDFlash2Offsets>(), 824);
        assert_eq!(GlimmerHeader::SIZE, 7288);
        assert!(scratch::DF_CONV_PART + 512 * 1024 <= scratch::ARENA_BYTES);
        assert!(gl_vis::S_END <= scratch::ARENA_BYTES);
        assert_eq!(gl_vis::WEIGHTS_TOTAL_BYTES % 256, 0);
        assert_eq!(gl_vis::FULL_ATTN_MASK.count_ones(), 13);
        assert!(gl_vis::is_full_attn_layer(3));
        assert!(gl_vis::is_full_attn_layer(49));
        assert!(!gl_vis::is_full_attn_layer(0));
        assert!(!gl_vis::is_full_attn_layer(48));
        // Every CB0 param struct MUST fit in 128 bytes (`CB0_STRIDE - CB0_OFF_PARAM_BASE`).
        assert!(size_of::<PGlQuantNvfp4ToQ2>() <= 128);
        assert!(size_of::<PGlQ2QuantX>() <= 128);
        assert!(size_of::<PGlLmHeadScreen1Q2>() <= 128);
        assert!(size_of::<PGlLmHeadRescoreNvfp4>() <= 128);
        assert!(size_of::<PGlPostNormAddPreNorm>() <= 128);
        assert!(size_of::<PGlGqaPrefill>() <= 128);
        assert!(size_of::<PGlRmsNorm>() <= 128);
        assert!(size_of::<PGlDfConv2ProjPre>() <= 128);
        assert!(size_of::<PGlDfConv2Apply>() <= 128);
        assert!(size_of::<PGlDfConv2PostAddNorm>() <= 128);
        assert!(size_of::<PGlLmHeadSample1>() <= 128);
        assert!(size_of::<PGlLmHeadSample2>() <= 128);
        assert!(size_of::<PGlMbLmHeadSample1>() <= 128);
        assert!(scratch::SAMPLE_VALS + (GL_MAX_SAMPLE_BATCH * (LM_HEAD_GRID as usize) * 4 * 4) as u64 <= scratch::SAMPLE_IDS);
        assert!(scratch::SAMPLE_IDS + (GL_MAX_SAMPLE_BATCH * (LM_HEAD_GRID as usize) * 4 * 4) as u64 <= scratch::DF_TAPS);
        assert!(size_of::<PGlVisInitMeta>() <= 128);
        assert!(size_of::<PGlVisBf16Gemm>() <= 128);
        assert!(size_of::<PGlVisPosLnPrePerm>() <= 128);
        assert!(size_of::<PGlVisLayerNormQuant>() <= 128);
        assert!(size_of::<PGlVisQuantMxfp8>() <= 128);
        assert!(size_of::<PGlVisMxfp8Gemm>() <= 128);
        assert!(size_of::<PGlVisRope2d>() <= 128);
        assert!(size_of::<PGlVisMha>() <= 128);
        assert!(size_of::<PGlVisW4a16Gemm>() <= 128);
        assert!(size_of::<PGlVisPostOps>() <= 128);
        assert!(size_of::<PGlDfQkRopeRing>() <= 128);
        assert!(size_of::<PGlDfWindowGqa>() <= 128);
        assert!(size_of::<PGlDfSelectWalk>() <= 128);
        assert!(size_of::<PGlMbVerGqa>() <= 128);
        assert!(size_of::<PGlGqaReduceGate>() <= 128);
        assert!(size_of::<PGlGqaVerSplitk>() <= 128);
        assert!(size_of::<PGlDfTreeBuild>() <= 128);
        assert!(size_of::<PGlDfTreeAccept>() <= 128);
        assert!(size_of::<PGlTreeKvCompact>() <= 128);
        assert!(size_of::<PGlPenUpdate>() <= 128);
        assert!(size_of::<PGlNvfp4GemmSk>() <= 128);
        assert!(scratch::SK_FLAGS + 4096 <= scratch::ARENA_BYTES);
        assert!(scratch::SCALAR_MB_DF_Q2_CNT_HI + 4 <= scratch::EMBED_BF16);
        assert!(scratch::Q2_CAND32_ID + 512 * 1024 <= scratch::ARENA_BYTES);
    }
}
