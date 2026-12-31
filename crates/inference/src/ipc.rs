//! Model-agnostic host<->guest IPC constants and engine identification.

pub const PREFILL_MAX_BATCH: usize = 32;
pub const MAX_BATCH_SLOTS: usize = 8;

/// `MsgType::TokenStep` mode flags (carried in `payload[4..8]`).
pub const STEP_MODE_PREFILL: u32 = 0;
pub const STEP_MODE_SAMPLE: u32 = 1;
pub const STEP_MODE_DF_MASK_INIT: u32 = 2;
pub const STEP_MODE_DF_DRAFT: u32 = 3;
pub const STEP_MODE_DF_VERIFY: u32 = 4;
pub const STEP_MODE_CACHE_SAVE: u32 = 5;
pub const STEP_MODE_CACHE_RESTORE: u32 = 6;
pub const STEP_MODE_CACHE_INFO: u32 = 7;
pub const STEP_MODE_SLOT_RESET: u32 = 8;
pub const STEP_MODE_SLOT_CACHE_RESTORE: u32 = 9;
pub const STEP_MODE_MB_STEP: u32 = 10;
pub const STEP_MODE_MB_DF_DRAFT: u32 = 11;
pub const STEP_MODE_MB_DF_VERIFY: u32 = 12;
pub const STEP_MODE_SLOT_PREFILL: u32 = 13;
pub const STEP_MODE_PF_STAGE: u32 = 14;
pub const STEP_MODE_PF_EXEC: u32 = 15;
pub const STEP_MODE_SET_MROPE: u32 = 16;
pub const STEP_MODE_VIS_UPLOAD: u32 = 17;
pub const STEP_MODE_VIS_STAGE: u32 = 18;
pub const STEP_MODE_VIS_EXEC: u32 = 19;
pub const STEP_MODE_CACHE_EXPORT_META: u32 = 20;
pub const STEP_MODE_CACHE_EXPORT_CHUNK: u32 = 21;
pub const STEP_MODE_CACHE_IMPORT_BEGIN: u32 = 22;
pub const STEP_MODE_CACHE_IMPORT_CHUNK: u32 = 23;
pub const STEP_MODE_CACHE_EVICT: u32 = 24;
pub const STEP_MODE_SET_CLK_OFFSETS: u32 = 25;
pub const STEP_MODE_HIDRAFT_EXPORT: u32 = 26;
pub const STEP_MODE_HIDRAFT_INSTALL: u32 = 27;
pub const STEP_MODE_EMBED_UPLOAD: u32 = 28;
pub const STEP_MODE_NC_SPEC4: u32 = 29;
pub const STEP_MODE_NC_MB_SPEC4: u32 = 30;
pub const STEP_MODE_GL_DF16: u32 = 31;
pub const STEP_MODE_GL_MB_DF16: u32 = 32;
pub const STEP_MODE_NC_DF16: u32 = 33;
pub const STEP_MODE_SET_POWER_LIMIT: u32 = 34;
pub const STEP_MODE_Q4_TREE_DRAFT: u32 = 35;
pub const STEP_MODE_Q4_TREE_VERIFY: u32 = 36;
pub const STEP_MODE_SET_COPRUNE: u32 = 37;
pub const STEP_MODE_SET_FRSPEC: u32 = 38;
pub const STEP_MODE_NC_VERIFY_PLD: u32 = 39;
pub const STEP_MODE_SET_DRIFTGUARD: u32 = 40;
pub const STEP_MODE_NC_TEACHER_RUN: u32 = 41;
pub const STEP_MODE_NC_TEACHER_READ: u32 = 42;
/// MiniCPM-o mixed token/embedding prefill. Numeric id is the next free mode after 42.
pub const STEP_MODE_MINICPMO_PREFILL_MIXED: u32 = 43;
/// MiniCPM-o one-token decode with optional hidden-state and listen/speak logits.
pub const STEP_MODE_MINICPMO_DECODE: u32 = 44;
/// Ring-0 Audio Encoder (Whisper-medium APM) weight upload / mel stage / execute.
pub const STEP_MODE_AUD_UPLOAD: u32 = 45;
pub const STEP_MODE_AUD_STAGE: u32 = 46;
pub const STEP_MODE_AUD_EXEC: u32 = 47;

/// Hidden-ring record written at bulk `MINICPMO_HIDDEN_RING_OFF`.
pub const MINICPMO_HIDDEN_MAGIC: u32 = 0x4D43_4853;
pub const MINICPMO_HIDDEN_RING_OFF: usize = 0x0080_0000;
pub const MINICPMO_HIDDEN_SLOT_BYTES: usize = 4128;
pub const MINICPMO_HIDDEN_SLOTS: usize = 128;
pub const MINICPMO_REPLY_BYTES: usize = 48;
pub const MINICPMO_FLAG_HIDDEN: u32 = 1 << 0;
pub const MINICPMO_FLAG_LS: u32 = 1 << 1;
pub const MINICPMO_FLAG_CTX_NEAR: u32 = 1 << 2;
pub const MINICPMO_STATUS_OK: u32 = 0;
pub const MINICPMO_STATUS_CONTEXT: u32 = 4;

/// Select a MiniCPM-o TokenStep mode without treating `session_gen` as the mode word.
///
/// Other engines carry the mode in `payload[4..8]`. The MiniCPM-o ABI payloads start
/// with `slot_id` and `session_gen`, so modes 43 and 44 are taken from the unused
/// tail word of a 48-byte payload, or from the exact ABI lengths (40-byte prefill,
/// 44-byte decode). Shorter legacy commands such as cache-info return `None` so the
/// caller can keep reading the mode from offset 4.
pub fn minicpmo_token_step_mode(payload: &[u8]) -> Option<u32> {
    let mode4 = if payload.len() >= 8 {
        u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]])
    } else {
        0
    };
    if payload.len() >= 48 {
        let tail = u32::from_le_bytes([payload[44], payload[45], payload[46], payload[47]]);
        if tail == STEP_MODE_MINICPMO_PREFILL_MIXED || tail == STEP_MODE_MINICPMO_DECODE {
            return Some(tail);
        }
        if mode4 == STEP_MODE_SLOT_CACHE_RESTORE {
            return None;
        }
        return Some(STEP_MODE_MINICPMO_DECODE);
    }
    if payload.len() >= 44 {
        // Legacy 44-byte `CACHE_RESTORE` / `SLOT_RESET` carry `top_p` (f32 in (0, 1], bits >= 0x3800_0000)
        // at offset 24, whereas MiniCPM-o ABI decode carries `listen_id` (< 248_168) at offset 24.
        if mode4 == STEP_MODE_CACHE_RESTORE || mode4 == STEP_MODE_SLOT_RESET {
            let top_p = f32::from_le_bytes([payload[24], payload[25], payload[26], payload[27]]);
            if top_p.is_finite() && top_p > 0.0 && top_p <= 1.0 {
                return None;
            }
        }
        return Some(STEP_MODE_MINICPMO_DECODE);
    }
    if payload.len() >= 40 {
        return Some(STEP_MODE_MINICPMO_PREFILL_MIXED);
    }
    None
}

/// NemoChonk `CHNCFEAT` v1 teacher-dump binary schema constants (shared by unikernel & host-proxy).
pub const TEACHER_MAGIC: [u8; 8] = *b"CHNCFEAT";
pub const TEACHER_VERSION: u32 = 1;
pub const TEACHER_HEADER_BYTES: usize = 64;
pub const TEACHER_FLAG_TOP64: u32 = 1 << 0;
pub const TEACHER_FLAG_MTP: u32 = 1 << 1;
pub const TEACHER_FLAG_DSA_KV: u32 = 1 << 2;
pub const TEACHER_FLAG_GDP_S: u32 = 1 << 3;
pub const TEACHER_FLAG_DF_TAPS: u32 = 1 << 4;
pub const TEACHER_FLAGS_DEFAULT: u32 =
    TEACHER_FLAG_TOP64 | TEACHER_FLAG_MTP | TEACHER_FLAG_DSA_KV | TEACHER_FLAG_GDP_S;
pub const TEACHER_FLAGS_ALL: u32 = TEACHER_FLAGS_DEFAULT | TEACHER_FLAG_DF_TAPS;
pub const TEACHER_MIN_SEQ: usize = 17;
pub const TEACHER_MAX_SEQ: usize = 1024;
pub const TEACHER_MAX_ANCHORS: usize = 16;
pub const TEACHER_NUM_SLOTS: usize = 15;
pub const TEACHER_TOP_K: usize = 64;
pub const TEACHER_DSA_LAYERS: [u8; 3] = [1, 4, 7];
pub const TEACHER_GDP_LAYERS: [u8; 3] = [7, 18, 30];
pub const TEACHER_DF_TAP_LAYERS: [u8; 5] = [0, 10, 19, 29, 39];
pub const TEACHER_SECTION_DSA_KV: u32 = 0;
pub const TEACHER_SECTION_GDP_S: u32 = 1;
pub const TEACHER_SECTION_DF_TAPS: u32 = 2;
pub const TEACHER_SECTION_CLEANUP: u32 = 3;
/// `3 layers * 24 heads * 64 dv * 128 dk * 2 bytes (BF16) = 1,179,648 B` (`1.125 MiB` per anchor).
pub const TEACHER_GDP_ANCHOR_BYTES: usize = 3 * 24 * 64 * 128 * 2;
/// `5 tap blocks * 3072 hidden * 2 bytes (BF16) = 30,720 B` per token (`30.0 MiB` at `L=1024`).
pub const TEACHER_DF_TAPS_ROW_BF16_BYTES: usize = 5 * 3072 * 2;
/// `5 tap blocks * 3072 hidden * 4 bytes (FP32) = 61,440 B` per token (`60.0 MiB` at `L=1024` in VRAM).
pub const TEACHER_DF_TAPS_ROW_F32_BYTES: usize = 5 * 3072 * 4;
/// `15 slots * 64 * 4 B (u32 ids) = 3,840 B` per anchor.
pub const TEACHER_TOP64_IDS_ANCHOR_BYTES: usize = TEACHER_NUM_SLOTS * TEACHER_TOP_K * 4;
/// `15 slots * 64 * 2 B (f16 logits) = 1,920 B` per anchor.
pub const TEACHER_TOP64_LOGITS_ANCHOR_BYTES: usize = TEACHER_NUM_SLOTS * TEACHER_TOP_K * 2;

/// IEEE-754 round-to-nearest-even `f32 -> bf16` conversion (shared by unikernel & host-proxy).
#[inline]
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    bits.wrapping_add(0x7FFF + lsb).wrapping_shr(16) as u16
}

/// Per-request sampling parameters carried over host<->guest IPC on session/slot reset & restore.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }
}

impl SamplingParams {
    /// Serialized tail byte size (`top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`).
    pub const EXTRA_BYTES: usize = 20;

    #[inline]
    pub fn has_penalty(self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }

    #[inline]
    pub fn write_extra(self, out: &mut [u8; Self::EXTRA_BYTES]) {
        out[0..4].copy_from_slice(&self.top_p.to_le_bytes());
        out[4..8].copy_from_slice(&self.top_k.to_le_bytes());
        out[8..12].copy_from_slice(&self.min_p.to_le_bytes());
        out[12..16].copy_from_slice(&self.presence_penalty.to_le_bytes());
        out[16..20].copy_from_slice(&self.frequency_penalty.to_le_bytes());
    }

    /// Decode `(temperature, extra_20_bytes)` with safe defaults when `extra` is absent.
    #[inline]
    pub fn decode(temperature: f32, extra: &[u8]) -> Self {
        let temperature = if temperature.is_finite() && temperature >= 0.0 {
            temperature
        } else {
            0.0
        };
        if extra.len() >= Self::EXTRA_BYTES {
            let top_p = f32::from_le_bytes(extra[0..4].try_into().unwrap());
            let top_k = u32::from_le_bytes(extra[4..8].try_into().unwrap());
            let min_p = f32::from_le_bytes(extra[8..12].try_into().unwrap());
            let presence_penalty = f32::from_le_bytes(extra[12..16].try_into().unwrap());
            let frequency_penalty = f32::from_le_bytes(extra[16..20].try_into().unwrap());
            Self {
                temperature,
                top_p: if top_p.is_finite() && top_p > 0.0 && top_p <= 1.0 {
                    top_p
                } else {
                    1.0
                },
                top_k,
                min_p: if min_p.is_finite() && (0.0..=1.0).contains(&min_p) {
                    min_p
                } else {
                    0.0
                },
                presence_penalty: if presence_penalty.is_finite() {
                    presence_penalty.clamp(-2.0, 2.0)
                } else {
                    0.0
                },
                frequency_penalty: if frequency_penalty.is_finite() {
                    frequency_penalty.clamp(-2.0, 2.0)
                } else {
                    0.0
                },
            }
        } else {
            Self {
                temperature,
                ..Self::default()
            }
        }
    }
}

/// Engine architecture booted inside the Ring-0 unikernel.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineKind {
    Qwen4 = 1,
    NemoChonk = 2,
    Glimmer = 3,
    MiniCpmO = 4,
}

impl EngineKind {
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Qwen4),
            2 => Some(Self::NemoChonk),
            3 => Some(Self::Glimmer),
            4 => Some(Self::MiniCpmO),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4",
            Self::NemoChonk => "nemochonk",
            Self::Glimmer => "glimmer",
            Self::MiniCpmO => "minicpmo",
        }
    }

    #[inline]
    pub const fn kernel_tar_name(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4_kernels.bin",
            Self::NemoChonk => "nemochonk_kernels.bin",
            Self::Glimmer => "glimmer_kernels.bin",
            Self::MiniCpmO => "minicpmo_kernels.bin",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minicpmo_mode_does_not_consume_session_gen() {
        let mut prefill = [0u8; 48];
        prefill[4..8].copy_from_slice(&1u32.to_le_bytes());
        prefill[44..48].copy_from_slice(&STEP_MODE_MINICPMO_PREFILL_MIXED.to_le_bytes());
        assert_eq!(
            minicpmo_token_step_mode(&prefill),
            Some(STEP_MODE_MINICPMO_PREFILL_MIXED)
        );
        assert_eq!(
            minicpmo_token_step_mode(&prefill[..40]),
            Some(STEP_MODE_MINICPMO_PREFILL_MIXED)
        );

        let mut decode = [0u8; 48];
        decode[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            minicpmo_token_step_mode(&decode),
            Some(STEP_MODE_MINICPMO_DECODE)
        );
        assert_eq!(
            minicpmo_token_step_mode(&decode[..44]),
            Some(STEP_MODE_MINICPMO_DECODE)
        );

        let cache_info = [0u8, 0, 0, 0, 7, 0, 0, 0];
        assert_eq!(minicpmo_token_step_mode(&cache_info), None);

        // 44-byte CACHE_RESTORE (mode=9, top_p=0.95 at offset 24) must NOT be hijacked as mode 44.
        let mut cache_restore = [0u8; 44];
        cache_restore[4..8].copy_from_slice(&STEP_MODE_CACHE_RESTORE.to_le_bytes());
        cache_restore[24..28].copy_from_slice(&0.95f32.to_le_bytes());
        assert_eq!(minicpmo_token_step_mode(&cache_restore), None);

        // 44-byte MiniCPM-o decode with session_gen=9 and listen_id=248102 still dispatches mode 44.
        let mut mc_dec_gen9 = [0u8; 44];
        mc_dec_gen9[4..8].copy_from_slice(&9u32.to_le_bytes());
        mc_dec_gen9[24..28].copy_from_slice(&248_102u32.to_le_bytes());
        assert_eq!(
            minicpmo_token_step_mode(&mc_dec_gen9),
            Some(STEP_MODE_MINICPMO_DECODE)
        );

        // 48-byte SLOT_CACHE_RESTORE (mode=21) must NOT be hijacked as mode 44.
        let mut slot_restore = [0u8; 48];
        slot_restore[4..8].copy_from_slice(&STEP_MODE_SLOT_CACHE_RESTORE.to_le_bytes());
        assert_eq!(minicpmo_token_step_mode(&slot_restore), None);
    }

    #[test]
    fn teacher_df_taps_schema_and_bf16_rne() {
        assert_eq!(TEACHER_FLAG_DF_TAPS, 0x10);
        assert_eq!(TEACHER_FLAGS_DEFAULT, 0x0F);
        assert_eq!(TEACHER_FLAGS_ALL, 0x1F);
        assert_eq!(TEACHER_SECTION_DF_TAPS, 2);
        assert_eq!(TEACHER_SECTION_CLEANUP, 3);
        assert_eq!(TEACHER_DF_TAP_LAYERS, [0, 10, 19, 29, 39]);
        assert_eq!(TEACHER_DF_TAPS_ROW_BF16_BYTES, 30_720);
        assert_eq!(TEACHER_DF_TAPS_ROW_F32_BYTES, 61_440);

        // Exact ties-to-even, signed zero, infinities, and quiet NaN preservation
        assert_eq!(f32_to_bf16_rne(0.0), 0x0000);
        assert_eq!(f32_to_bf16_rne(-0.0), 0x8000);
        assert_eq!(f32_to_bf16_rne(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_rne(-1.0), 0xBF80);
        assert_eq!(f32_to_bf16_rne(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16_rne(f32::NEG_INFINITY), 0xFF80);
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_8000)), 0x3F80); // tie -> even (0)
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F81_8000)), 0x3F82); // tie -> even (2)
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_8001)), 0x3F81); // > half -> up
        let qnan = f32_to_bf16_rne(f32::from_bits(0x7F80_0001));
        assert_eq!(qnan & 0x7FC0, 0x7FC0);
    }
}
