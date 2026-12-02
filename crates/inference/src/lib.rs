#![no_std]

//! Bare-metal inference runtime scaffold.
//!
//! Populated in Milestone 4 with the `virtio-pmem` weight mapper, KV cache,
//! RAM-resident PLE embedding lookup tables, and precompiled `sm_120a` kernel
//! dispatch graph.

/// Target model family metadata for future weight-file header validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelProfile {
    /// Early bring-up preview architecture.
    Qwen38FlashNext,
    /// Production sparse MoE + RAM-resident PLE target.
    Qwen4,
}
