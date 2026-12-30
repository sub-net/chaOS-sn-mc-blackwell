//! `CHMC0NV4` v1 MiniCPM-o 5.5 model image: 4096-byte header, 64-byte tensor table,
//! Region A VRAM backbone, Region B host/guest `embed_tokens`.

use core::mem::{align_of, size_of};

pub const MODEL_MAGIC: [u8; 8] = *b"CHMC0NV4";
pub const FORMAT_VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 4096;
pub const TABLE_OFF: usize = 4096;
pub const PAYLOAD_OFF: usize = 53248;
pub const NUM_TENSORS: usize = 733;
pub const NUM_LAYERS: usize = 40;
pub const HIDDEN: usize = 2048;
pub const VOCAB: usize = 248_168;
pub const NUM_EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const MOE_INTER: usize = 512;
pub const SHARED_INTER: usize = 512;
pub const Q_HEADS: usize = 16;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const GDN_K_HEADS: usize = 16;
pub const GDN_V_HEADS: usize = 32;
pub const GDN_HEAD_DIM: usize = 128;
pub const CONV_KERNEL: usize = 4;
pub const PARTIAL_ROTARY_DIMS: usize = 64;
pub const QSA_LAYER_MASK: u64 = 0x0088_8888_8888;
pub const UPSTREAM_SHA: [u8; 40] = *b"b2edea784972888c43d42ce5c76d97ea5814d4b9";
pub const NVFP4_BLOCK: u32 = 16;
pub const SCALE_UE4M3: u32 = 1;
pub const DENSE_ROW_INT8: u32 = 1;
pub const RMS_FOLDED: u32 = 1;
pub const FLAG_RMS_FOLDED: u8 = 1;
pub const FLAG_HOST_REGION: u8 = 2;
pub const MAX_SLOT_TOKENS: u32 = 32_768;
pub const ERR_CONTEXT_EXHAUSTED: u32 = 4;

pub const KIND_EMBED: u16 = 0;
pub const KIND_FINAL_NORM: u16 = 1;
pub const KIND_LM_HEAD: u16 = 2;
pub const KIND_INPUT_NORM: u16 = 3;
pub const KIND_POST_NORM: u16 = 4;
pub const KIND_GDN_QKV: u16 = 5;
pub const KIND_GDN_Z: u16 = 6;
pub const KIND_GDN_A: u16 = 7;
pub const KIND_GDN_B: u16 = 8;
pub const KIND_GDN_CONV: u16 = 9;
pub const KIND_GDN_ALOG: u16 = 10;
pub const KIND_GDN_DT: u16 = 11;
pub const KIND_GDN_NORM: u16 = 12;
pub const KIND_GDN_OUT: u16 = 13;
pub const KIND_QSA_Q: u16 = 14;
pub const KIND_QSA_K: u16 = 15;
pub const KIND_QSA_V: u16 = 16;
pub const KIND_QSA_O: u16 = 17;
pub const KIND_QSA_QN: u16 = 18;
pub const KIND_QSA_KN: u16 = 19;
pub const KIND_MOE_GATE: u16 = 20;
pub const KIND_EXP_GATE: u16 = 21;
pub const KIND_EXP_UP: u16 = 22;
pub const KIND_EXP_DOWN: u16 = 23;
pub const KIND_SH_GATE: u16 = 24;
pub const KIND_SH_UP: u16 = 25;
pub const KIND_SH_DOWN: u16 = 26;
pub const KIND_SH_SCALAR: u16 = 27;

pub const DT_BF16: u8 = 0;
pub const DT_FP32: u8 = 1;
pub const DT_I8: u8 = 2;
pub const DT_NVFP4: u8 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MiniCpmOHeader {
    pub magic: [u8; 8],
    pub format_version: u32,
    pub header_bytes: u32,
    pub upstream_sha: [u8; 40],
    pub num_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate: u32,
    pub shared_intermediate: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub gdn_k_heads: u32,
    pub gdn_v_heads: u32,
    pub gdn_head_dim: u32,
    pub conv_kernel: u32,
    pub partial_rotary_dims: u32,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub pad0: u32,
    pub qsa_layer_mask: u64,
    pub nvfp4_block_size: u32,
    pub nvfp4_scale_fmt: u32,
    pub dense_quant_fmt: u32,
    pub rmsnorm_plus_one_folded: u32,
    pub num_tensors: u32,
    pub pad1: u32,
    pub tensor_table_off: u64,
    pub payload_off: u64,
    pub total_payload_bytes: u64,
    pub sha256_manifest: [u8; 32],
    pub vram_payload_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MiniCpmOTensorDesc {
    pub layer_idx: i16,
    pub kind: u16,
    pub dtype: u8,
    pub flags: u8,
    pub ndims: u8,
    pub pad: u8,
    pub dims: [u32; 4],
    pub data_off: u64,
    pub data_bytes: u64,
    pub scale_off: u64,
    pub scale_bytes: u64,
    pub reserved: u64,
}

const _: () = {
    assert!(size_of::<MiniCpmOHeader>() == 224);
    assert!(align_of::<MiniCpmOHeader>() == 8);
    assert!(size_of::<MiniCpmOTensorDesc>() == 64);
    assert!(align_of::<MiniCpmOTensorDesc>() == 8);
};

#[inline]
pub const fn is_qsa_layer(layer: usize) -> bool {
    layer < 64 && ((QSA_LAYER_MASK >> layer) & 1) != 0
}

#[inline]
fn read_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

#[inline]
fn read_u64(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}

#[inline]
fn read_f32(b: &[u8], off: usize) -> Option<f32> {
    Some(f32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

impl MiniCpmOHeader {
    /// Decode the fixed header by ABI offsets. Rejects any field that is not the v1 constant.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < HEADER_BYTES {
            return None;
        }
        if bytes[0..8] != MODEL_MAGIC {
            return None;
        }
        if bytes[224..HEADER_BYTES].iter().any(|&b| b != 0) {
            return None;
        }
        let mut sha = [0u8; 40];
        sha.copy_from_slice(&bytes[16..56]);
        let mut manifest = [0u8; 32];
        manifest.copy_from_slice(&bytes[184..216]);
        let hdr = Self {
            magic: MODEL_MAGIC,
            format_version: read_u32(bytes, 8)?,
            header_bytes: read_u32(bytes, 12)?,
            upstream_sha: sha,
            num_layers: read_u32(bytes, 56)?,
            hidden_size: read_u32(bytes, 60)?,
            vocab_size: read_u32(bytes, 64)?,
            num_experts: read_u32(bytes, 68)?,
            num_experts_per_tok: read_u32(bytes, 72)?,
            moe_intermediate: read_u32(bytes, 76)?,
            shared_intermediate: read_u32(bytes, 80)?,
            q_heads: read_u32(bytes, 84)?,
            kv_heads: read_u32(bytes, 88)?,
            head_dim: read_u32(bytes, 92)?,
            gdn_k_heads: read_u32(bytes, 96)?,
            gdn_v_heads: read_u32(bytes, 100)?,
            gdn_head_dim: read_u32(bytes, 104)?,
            conv_kernel: read_u32(bytes, 108)?,
            partial_rotary_dims: read_u32(bytes, 112)?,
            rope_theta: read_f32(bytes, 116)?,
            rms_eps: read_f32(bytes, 120)?,
            pad0: read_u32(bytes, 124)?,
            qsa_layer_mask: read_u64(bytes, 128)?,
            nvfp4_block_size: read_u32(bytes, 136)?,
            nvfp4_scale_fmt: read_u32(bytes, 140)?,
            dense_quant_fmt: read_u32(bytes, 144)?,
            rmsnorm_plus_one_folded: read_u32(bytes, 148)?,
            num_tensors: read_u32(bytes, 152)?,
            pad1: read_u32(bytes, 156)?,
            tensor_table_off: read_u64(bytes, 160)?,
            payload_off: read_u64(bytes, 168)?,
            total_payload_bytes: read_u64(bytes, 176)?,
            sha256_manifest: manifest,
            vram_payload_bytes: read_u64(bytes, 216)?,
        };
        if hdr.format_version != FORMAT_VERSION
            || hdr.header_bytes != HEADER_BYTES as u32
            || hdr.upstream_sha != UPSTREAM_SHA
            || hdr.num_layers != NUM_LAYERS as u32
            || hdr.hidden_size != HIDDEN as u32
            || hdr.vocab_size != VOCAB as u32
            || hdr.num_experts != NUM_EXPERTS as u32
            || hdr.num_experts_per_tok != TOP_K as u32
            || hdr.moe_intermediate != MOE_INTER as u32
            || hdr.shared_intermediate != SHARED_INTER as u32
            || hdr.q_heads != Q_HEADS as u32
            || hdr.kv_heads != KV_HEADS as u32
            || hdr.head_dim != HEAD_DIM as u32
            || hdr.gdn_k_heads != GDN_K_HEADS as u32
            || hdr.gdn_v_heads != GDN_V_HEADS as u32
            || hdr.gdn_head_dim != GDN_HEAD_DIM as u32
            || hdr.conv_kernel != CONV_KERNEL as u32
            || hdr.partial_rotary_dims != PARTIAL_ROTARY_DIMS as u32
            || hdr.rope_theta.to_bits() != 10_000_000.0f32.to_bits()
            || hdr.rms_eps.to_bits() != 1e-6f32.to_bits()
            || hdr.pad0 != 0
            || hdr.qsa_layer_mask != QSA_LAYER_MASK
            || hdr.nvfp4_block_size != NVFP4_BLOCK
            || hdr.nvfp4_scale_fmt != SCALE_UE4M3
            || hdr.dense_quant_fmt != DENSE_ROW_INT8
            || hdr.rmsnorm_plus_one_folded != RMS_FOLDED
            || hdr.num_tensors != NUM_TENSORS as u32
            || hdr.pad1 != 0
            || hdr.tensor_table_off != TABLE_OFF as u64
            || hdr.payload_off != PAYLOAD_OFF as u64
            || hdr.vram_payload_bytes == 0
            || hdr.vram_payload_bytes % 4096 != 0
            || hdr.total_payload_bytes <= hdr.vram_payload_bytes
        {
            return None;
        }
        Some(hdr)
    }
}

pub fn parse_desc(bytes: &[u8]) -> Option<MiniCpmOTensorDesc> {
    if bytes.len() < 64 {
        return None;
    }
    let mut dims = [0u32; 4];
    for (i, slot) in dims.iter_mut().enumerate() {
        *slot = read_u32(bytes, 8 + i * 4)?;
    }
    Some(MiniCpmOTensorDesc {
        layer_idx: i16::from_le_bytes(bytes[0..2].try_into().ok()?),
        kind: u16::from_le_bytes(bytes[2..4].try_into().ok()?),
        dtype: bytes[4],
        flags: bytes[5],
        ndims: bytes[6],
        pad: bytes[7],
        dims,
        data_off: read_u64(bytes, 24)?,
        data_bytes: read_u64(bytes, 32)?,
        scale_off: read_u64(bytes, 40)?,
        scale_bytes: read_u64(bytes, 48)?,
        reserved: read_u64(bytes, 56)?,
    })
}

fn key(d: &MiniCpmOTensorDesc) -> (i16, u16) {
    (d.layer_idx, d.kind)
}

fn expected_kind_dtype(layer: i16, kind: u16) -> Option<(u8, u8)> {
    let folded = FLAG_RMS_FOLDED;
    match (layer, kind) {
        (-1, KIND_EMBED) => Some((DT_BF16, FLAG_HOST_REGION)),
        (-1, KIND_FINAL_NORM) => Some((DT_BF16, folded)),
        (-1, KIND_LM_HEAD) => Some((DT_I8, 0)),
        (0..=39, KIND_INPUT_NORM | KIND_POST_NORM) => Some((DT_BF16, folded)),
        (0..=39, KIND_MOE_GATE | KIND_SH_SCALAR) => Some((DT_BF16, 0)),
        (0..=39, KIND_EXP_GATE | KIND_EXP_UP | KIND_EXP_DOWN) => Some((DT_NVFP4, 0)),
        (0..=39, KIND_SH_GATE | KIND_SH_UP | KIND_SH_DOWN) => Some((DT_I8, 0)),
        (l, KIND_GDN_QKV | KIND_GDN_Z | KIND_GDN_OUT) if l >= 0 && !is_qsa_layer(l as usize) => {
            Some((DT_I8, 0))
        }
        (l, KIND_GDN_A | KIND_GDN_B | KIND_GDN_CONV) if l >= 0 && !is_qsa_layer(l as usize) => {
            Some((DT_BF16, 0))
        }
        (l, KIND_GDN_NORM) if l >= 0 && !is_qsa_layer(l as usize) => Some((DT_BF16, 0)),
        (l, KIND_GDN_ALOG | KIND_GDN_DT) if l >= 0 && !is_qsa_layer(l as usize) => {
            Some((DT_FP32, 0))
        }
        (l, KIND_QSA_Q | KIND_QSA_K | KIND_QSA_V | KIND_QSA_O)
            if l >= 0 && is_qsa_layer(l as usize) =>
        {
            Some((DT_I8, 0))
        }
        (l, KIND_QSA_QN | KIND_QSA_KN) if l >= 0 && is_qsa_layer(l as usize) => {
            Some((DT_BF16, folded))
        }
        _ => None,
    }
}

/// Validate header plus the 733-entry table. `image` must cover `[0, payload_off)`.
pub fn validate_header_table(image: &[u8]) -> Option<MiniCpmOHeader> {
    let hdr = MiniCpmOHeader::parse(image)?;
    if image.len() < PAYLOAD_OFF {
        return None;
    }
    let mut prev: Option<(i16, u16)> = None;
    let mut seen = 0usize;
    for i in 0..NUM_TENSORS {
        let off = TABLE_OFF + i * 64;
        let d = parse_desc(&image[off..off + 64])?;
        if d.pad != 0 || d.reserved != 0 || d.ndims == 0 || d.ndims > 4 {
            return None;
        }
        let (dtype, flags) = expected_kind_dtype(d.layer_idx, d.kind)?;
        if d.dtype != dtype || d.flags != flags {
            return None;
        }
        let k = key(&d);
        if let Some(p) = prev {
            if k <= p {
                return None;
            }
        }
        prev = Some(k);
        let align = if d.flags & FLAG_HOST_REGION != 0 {
            4096
        } else {
            256
        };
        if d.data_off % align != 0 || d.data_bytes == 0 {
            return None;
        }
        let data_end = d.data_off.checked_add(d.data_bytes)?;
        if d.flags & FLAG_HOST_REGION != 0 {
            if d.data_off < hdr.vram_payload_bytes || data_end > hdr.total_payload_bytes {
                return None;
            }
        } else if data_end > hdr.vram_payload_bytes {
            return None;
        }
        if d.dtype == DT_I8 || d.dtype == DT_NVFP4 {
            if d.scale_bytes == 0 || d.scale_off < d.data_off {
                return None;
            }
            let scale_end = d.scale_off.checked_add(d.scale_bytes)?;
            if scale_end > hdr.vram_payload_bytes {
                return None;
            }
        } else if d.scale_off != 0 || d.scale_bytes != 0 {
            return None;
        }
        seen += 1;
    }
    if seen != NUM_TENSORS {
        return None;
    }
    Some(hdr)
}

pub fn desc_at(image: &[u8], index: usize) -> Option<MiniCpmOTensorDesc> {
    let off = TABLE_OFF + index * 64;
    parse_desc(image.get(off..off + 64)?)
}

/// Linear scan. The table is small (733) and sorted, so this stays cheap at boot.
pub fn find_desc(image: &[u8], layer: i16, kind: u16) -> Option<MiniCpmOTensorDesc> {
    for i in 0..NUM_TENSORS {
        let d = desc_at(image, i)?;
        if d.layer_idx == layer && d.kind == kind {
            return Some(d);
        }
        if (d.layer_idx, d.kind) > (layer, kind) {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_header() -> [u8; HEADER_BYTES] {
        let mut b = [0u8; HEADER_BYTES];
        b[0..8].copy_from_slice(&MODEL_MAGIC);
        b[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        b[12..16].copy_from_slice(&(HEADER_BYTES as u32).to_le_bytes());
        b[16..56].copy_from_slice(&UPSTREAM_SHA);
        let fields = [
            NUM_LAYERS as u32,
            HIDDEN as u32,
            VOCAB as u32,
            NUM_EXPERTS as u32,
            TOP_K as u32,
            MOE_INTER as u32,
            SHARED_INTER as u32,
            Q_HEADS as u32,
            KV_HEADS as u32,
            HEAD_DIM as u32,
            GDN_K_HEADS as u32,
            GDN_V_HEADS as u32,
            GDN_HEAD_DIM as u32,
            CONV_KERNEL as u32,
            PARTIAL_ROTARY_DIMS as u32,
        ];
        for (i, v) in fields.iter().enumerate() {
            let off = 56 + i * 4;
            b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        b[116..120].copy_from_slice(&10_000_000.0f32.to_le_bytes());
        b[120..124].copy_from_slice(&1e-6f32.to_le_bytes());
        b[128..136].copy_from_slice(&QSA_LAYER_MASK.to_le_bytes());
        b[136..140].copy_from_slice(&NVFP4_BLOCK.to_le_bytes());
        b[140..144].copy_from_slice(&SCALE_UE4M3.to_le_bytes());
        b[144..148].copy_from_slice(&DENSE_ROW_INT8.to_le_bytes());
        b[148..152].copy_from_slice(&RMS_FOLDED.to_le_bytes());
        b[152..156].copy_from_slice(&(NUM_TENSORS as u32).to_le_bytes());
        b[160..168].copy_from_slice(&(TABLE_OFF as u64).to_le_bytes());
        b[168..176].copy_from_slice(&(PAYLOAD_OFF as u64).to_le_bytes());
        b[176..184].copy_from_slice(&8192u64.to_le_bytes());
        b[216..224].copy_from_slice(&4096u64.to_le_bytes());
        b
    }

    #[test]
    fn header_rejects_bad_recipe_and_accepts_v1_constants() {
        let good = blank_header();
        assert!(MiniCpmOHeader::parse(&good).is_some());
        let mut bad = good;
        bad[140..144].copy_from_slice(&16u32.to_le_bytes());
        assert!(MiniCpmOHeader::parse(&bad).is_none());
        let mut pad = good;
        pad[124] = 1;
        assert!(MiniCpmOHeader::parse(&pad).is_none());
        let mut magic = good;
        magic[0] = b'X';
        assert!(MiniCpmOHeader::parse(&magic).is_none());
    }
}
