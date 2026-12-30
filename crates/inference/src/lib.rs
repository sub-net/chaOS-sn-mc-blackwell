#![no_std]

//! Clean-room `no_std` binary model formats, host<->guest IPC constants, and
//! `sm_120a` kernel descriptor ABIs for bare-metal Blackwell inference.

pub mod bundle;
pub mod glimmer;
pub mod ipc;
pub mod minicpmo;
pub mod nemochonk;
pub mod qwen4;
