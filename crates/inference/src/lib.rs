#![no_std]

//! Clean-room `no_std` binary model format (`CHQ4NVF4`) and `sm_120a` kernel
//! descriptor ABI for bare-metal `Qwen4-35B-A3B-NVFP4` inference on Blackwell.

pub mod format;
pub mod kernels;
pub mod kv_pool;
