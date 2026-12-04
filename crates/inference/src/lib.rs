#![no_std]

//! Bare-metal inference runtime for `Qwen4-35B-A3B-NVFP4` on Blackwell (`sm_120a`).

pub mod format;
pub mod kernels;

/// Target model family metadata for weight-file header validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelProfile {
    /// Early bring-up preview architecture.
    Qwen38FlashNext,
    /// Production sparse MoE + RAM-resident PLE target.
    Qwen4,
}
