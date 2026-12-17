//! Mistral 5 NemoChonk (`CHNC4MX4` / `CHNCKERN`) binary format constants.
//!
//! Full header, GDP/DSA KV pool, and kernel descriptor structs land in Phase 2.

pub const MODEL_MAGIC: [u8; 8] = *b"CHNC4MX4";
pub const MODEL_VERSION: u32 = 1;

pub const KERNEL_MAGIC: [u8; 8] = *b"CHNCKERN";
pub const KERNEL_VERSION: u32 = 1;
