//! Ring-0 MiniCPM-o 5.5 engine: CHMC0NV4 loader, 1-stream residual, SiLU GDN, Ring-0 ViT.

mod apm;
mod prefill;
mod vit;

use prefill::{PF_CAP, PfArena};

use chaos::dma::DmaAllocator;
use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::{BlackwellRuntime, GraphSlice};
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::ipc::SamplingParams;
use inference::minicpmo::format::*;
use inference::minicpmo::kernels::*;

const H: u32 = HIDDEN as u32;
const GDN_QKV: u32 = ((GDN_K_HEADS + GDN_K_HEADS + GDN_V_HEADS) * GDN_HEAD_DIM) as u32;
const GDN_VDIM: u32 = (GDN_V_HEADS * GDN_HEAD_DIM) as u32;
const NUM_PREFIX_SLOTS: usize = 4;
const MAX_MROPE_TOKENS: usize = 4096;

#[repr(C, align(8))]
struct ImageBuf([u8; PAYLOAD_OFF]);
static mut IMAGE_BUF: ImageBuf = ImageBuf([0u8; PAYLOAD_OFF]);
static mut LOGITS_BUF: [u8; VOCAB * 4] = [0u8; VOCAB * 4];
static mut MROPE_BUF: [[u32; 3]; MAX_MROPE_TOKENS] = [[0u32; 3]; MAX_MROPE_TOKENS];

#[derive(Clone, Copy, Default)]
struct PrefixSlot {
    gdn_s_va: u64,
    gdn_conv_va: u64,
    kv_k_va: u64,
    kv_v_va: u64,
    saved_pos: u32,
    valid: bool,
}

#[derive(Clone, Copy, Default)]
struct LayerW {
    input_norm: u64,
    post_norm: u64,
    gdn_qkv: u64,
    gdn_z: u64,
    gdn_a: u64,
    gdn_b: u64,
    gdn_conv: u64,
    gdn_alog: u64,
    gdn_dt: u64,
    gdn_norm: u64,
    gdn_out: u64,
    q_w: u64,
    k_w: u64,
    v_w: u64,
    o_w: u64,
    q_norm: u64,
    k_norm: u64,
    moe_gate: u64,
    exp_gate: u64,
    exp_up: u64,
    exp_down: u64,
    sh_gate: u64,
    sh_up: u64,
    sh_down: u64,
    sh_scalar: u64,
}

pub struct MiniCpmOStep {
    pub sampled: u32,
    pub hidden_bf16: [u8; HIDDEN * 2],
    pub logit_listen: f32,
    pub logit_speak: f32,
    pub pos: u32,
    pub gpu_ns: u64,
}

pub struct MiniCpmOEngine {
    pub rt: BlackwellRuntime,
    kernels_meta: [KernelMeta; NUM_KERNELS],
    kernel_vas: [u64; NUM_KERNELS],
    scratch_va: u64,
    weights_va: u64,
    weights_bytes: u64,
    embed_va: u64,
    gdn_s_va: u64,
    gdn_conv_va: u64,
    kv_k_va: u64,
    kv_v_va: u64,
    prefix_slots: [PrefixSlot; NUM_PREFIX_SLOTS],
    num_prefix_slots: usize,
    vis_weights_va: u64,
    vis_scratch_va: u64,
    vis_enabled: bool,
    aud_weights_va: u64,
    aud_enabled: bool,
    pf: PfArena,
    max_seq: u32,
    pos: u32,
    rope_delta: i32,
    mrope_active: bool,
    mrope_len: usize,
    mrope_cursor: usize,
    sampling: SamplingParams,
    rng_state: u64,
    layers: [LayerW; NUM_LAYERS],
    final_norm: u64,
    lm_head: u64,
    g_embed: GraphSlice,
    g_bf16: GraphSlice,
    g_layers: GraphSlice,
    g_head: GraphSlice,
    g_pf_body: GraphSlice,
    g_pf_last_to_res: GraphSlice,
    vit_body: GraphSlice,
    apm_body: GraphSlice,
    graph_ready: bool,
    recorded_qmds: usize,
    listen_id: u32,
    speak_id: u32,
}

impl MiniCpmOEngine {
    pub fn new(
        mut rt: BlackwellRuntime,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        kernel_bundle_bytes: &[u8],
    ) -> Result<Self, ExecError> {
        let bundle =
            parse_kernel_bundle(kernel_bundle_bytes).ok_or(ExecError::MissingStaticInfo)?;
        let code_alloc_sz = (((kernel_bundle_bytes.len() as u64) + 0xFFF) & !0xFFF) + 0x1000;
        let (_code_pa, code_va) = rt.alloc_vram_mapped_deferred(bar0, code_alloc_sz, 0x1000)?;
        let (_scr_pa, scratch_va) =
            rt.alloc_vram_mapped_deferred(bar0, scratch::ARENA_BYTES, 2 * 1024 * 1024)?;
        rt.flush_mmu(bar0)?;
        rt.upload_vram_dma(bar0, bar1, code_va, kernel_bundle_bytes)?;
        rt.memset_vram_dma(bar0, bar1, scratch_va, scratch::ARENA_BYTES, 0)?;
        let mut kernel_vas = [0u64; NUM_KERNELS];
        for (i, entry) in bundle.entries.iter().enumerate() {
            kernel_vas[i] = code_va + entry.code_offset as u64;
        }
        kprintln!(
            "[mc]   loaded {} sm_120a kernels ({} B)",
            NUM_KERNELS,
            kernel_bundle_bytes.len()
        );
        Ok(Self {
            rt,
            kernels_meta: bundle.entries,
            kernel_vas,
            scratch_va,
            weights_va: 0,
            weights_bytes: 0,
            embed_va: 0,
            gdn_s_va: 0,
            gdn_conv_va: 0,
            kv_k_va: 0,
            kv_v_va: 0,
            prefix_slots: [PrefixSlot::default(); NUM_PREFIX_SLOTS],
            num_prefix_slots: 0,
            vis_weights_va: 0,
            vis_scratch_va: 0,
            vis_enabled: false,
            aud_weights_va: 0,
            aud_enabled: false,
            pf: PfArena::default(),
            max_seq: MAX_SLOT_TOKENS,
            pos: 0,
            rope_delta: 0,
            mrope_active: false,
            mrope_len: 0,
            mrope_cursor: 0,
            sampling: SamplingParams::decode(0.0, &[]),
            rng_state: 1,
            layers: [LayerW::default(); NUM_LAYERS],
            final_norm: 0,
            lm_head: 0,
            g_embed: GraphSlice::default(),
            g_bf16: GraphSlice::default(),
            g_layers: GraphSlice::default(),
            g_head: GraphSlice::default(),
            g_pf_body: GraphSlice::default(),
            g_pf_last_to_res: GraphSlice::default(),
            vit_body: GraphSlice::default(),
            apm_body: GraphSlice::default(),
            graph_ready: false,
            recorded_qmds: 0,
            listen_id: 248_102,
            speak_id: 248_103,
        })
    }

    pub fn embed_bytes(&self) -> usize {
        HIDDEN * 2
    }
    pub fn pair_bytes(&self) -> usize {
        HIDDEN * 2
    }
    pub fn vis_out_hidden(&self) -> usize {
        if self.vis_enabled {
            mc_vis::OUT_HIDDEN
        } else {
            0
        }
    }
    pub fn aud_out_hidden(&self) -> usize {
        if self.aud_enabled {
            mc_aud::OUT_HIDDEN
        } else {
            0
        }
    }
    pub fn cache_info(&self) -> (u32, u32, u32, u32, u32, u32, u32) {
        let active = if self.graph_ready { 1 } else { 0 };
        let slots = if self.graph_ready {
            self.num_prefix_slots as u32
        } else {
            0
        };
        let pf_cap = if self.graph_ready { self.pf.cap } else { 0 };
        (
            slots,
            self.max_seq,
            (10 * KV_HEADS * HEAD_DIM * 2 * 2) as u32,
            self.max_seq,
            active,
            pf_cap,
            0,
        )
    }

    fn push_k<T: Copy>(
        &mut self,
        id: McKernelId,
        grid: [u32; 3],
        block: [u16; 3],
        params: &T,
    ) -> Result<(), ExecError> {
        self.push_k_w(id, grid, block, params, true)
    }

    pub(super) fn push_k_w<T: Copy>(
        &mut self,
        id: McKernelId,
        grid: [u32; 3],
        block: [u16; 3],
        params: &T,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let idx = id as usize;
        let meta = self.kernels_meta[idx];
        let slot = self.rt.push_kernel(
            self.kernel_vas[idx],
            grid,
            block,
            meta.regs,
            meta.smem_bytes,
            meta.barriers,
            param_bytes(params),
            wait_after,
        )?;
        self.rt
            .set_slot_program_prefetch(slot, self.kernel_vas[idx], meta.code_size);
        self.recorded_qmds += 1;
        Ok(())
    }

    fn va(&self, d: MiniCpmOTensorDesc) -> u64 {
        self.weights_va + d.data_off
    }

    fn quant_grid(n: u32) -> u32 {
        (n / 16).div_ceil(256)
    }

    pub fn init_model(
        &mut self,
        bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        _dma: &mut DmaAllocator,
        hdr_bytes: &[u8],
        requested_max_seq: u32,
        _loop_depth: u32,
        want_vision: bool,
        want_audio: bool,
    ) -> Result<(), ExecError> {
        if hdr_bytes.len() < PAYLOAD_OFF {
            return Err(ExecError::MissingStaticInfo);
        }
        let hdr = unsafe {
            let dst = core::ptr::addr_of_mut!(IMAGE_BUF.0) as *mut u8;
            core::ptr::copy_nonoverlapping(hdr_bytes.as_ptr(), dst, PAYLOAD_OFF);
            let image = core::slice::from_raw_parts(dst as *const u8, PAYLOAD_OFF);
            validate_header_table(image).ok_or(ExecError::MissingStaticInfo)?
        };
        let image = unsafe {
            core::slice::from_raw_parts(core::ptr::addr_of!(IMAGE_BUF.0) as *const u8, PAYLOAD_OFF)
        };
        self.max_seq = if requested_max_seq == 0 {
            MAX_SLOT_TOKENS
        } else {
            requested_max_seq.clamp(256, MAX_SLOT_TOKENS)
        };
        let gdn_layers = 30u64;
        let s_bytes = gdn_layers * (GDN_V_HEADS as u64) * 128 * 128 * 4;
        let conv_bytes = gdn_layers * (GDN_QKV as u64) * 3 * 4;
        let kv_bytes = 10u64 * (KV_HEADS as u64) * (self.max_seq as u64) * (HEAD_DIM as u64) * 2;
        if self.weights_va == 0 {
            let total = hdr.total_payload_bytes;
            let (_, weights_va) =
                self.rt
                    .alloc_vram_mapped_deferred(bar0, total, 2 * 1024 * 1024)?;
            self.weights_va = weights_va;
            self.weights_bytes = total;
            self.embed_va = weights_va + hdr.vram_payload_bytes;
            let (_, s_va) = self
                .rt
                .alloc_vram_mapped_deferred(bar0, s_bytes, 2 * 1024 * 1024)?;
            self.gdn_s_va = s_va;
            let (_, c_va) = self
                .rt
                .alloc_vram_mapped_deferred(bar0, conv_bytes, 0x1000)?;
            self.gdn_conv_va = c_va;
            let (_, k_va) = self
                .rt
                .alloc_vram_mapped_deferred(bar0, kv_bytes, 2 * 1024 * 1024)?;
            let (_, v_va) = self
                .rt
                .alloc_vram_mapped_deferred(bar0, kv_bytes, 2 * 1024 * 1024)?;
            self.kv_k_va = k_va;
            self.kv_v_va = v_va;
            if want_vision {
                let (_, vw_va) = self.rt.alloc_vram_mapped_deferred(
                    bar0,
                    mc_vis::WEIGHTS_TOTAL_BYTES,
                    2 * 1024 * 1024,
                )?;
                self.vis_weights_va = vw_va;
                self.vis_enabled = true;
            }
            if want_audio {
                let (_, aw_va) = self.rt.alloc_vram_mapped_deferred(
                    bar0,
                    mc_aud::WEIGHTS_TOTAL_BYTES,
                    2 * 1024 * 1024,
                )?;
                self.aud_weights_va = aw_va;
                self.aud_enabled = true;
            }
            if want_vision || want_audio {
                let (_, vs_va) = self.rt.alloc_vram_mapped_deferred(
                    bar0,
                    mc_vis::SCRATCH_BYTES,
                    2 * 1024 * 1024,
                )?;
                self.vis_scratch_va = vs_va;
            }
            let pf_bytes = PfArena::required_bytes(PF_CAP);
            let (_, pf_va) = self
                .rt
                .alloc_vram_mapped_deferred(bar0, pf_bytes, 2 * 1024 * 1024)?;
            self.pf = PfArena::layout(PF_CAP, pf_va);
            let mut allocated = 0usize;
            for ps in 0..NUM_PREFIX_SLOTS {
                let slot_need = s_bytes + conv_bytes + kv_bytes * 2 + (8 * 1024 * 1024);
                if self.rt.free_vram_bytes() < slot_need {
                    break;
                }
                let Ok((_, ps_s)) =
                    self.rt
                        .alloc_vram_mapped_deferred(bar0, s_bytes, 2 * 1024 * 1024)
                else {
                    break;
                };
                let Ok((_, ps_c)) = self.rt.alloc_vram_mapped_deferred(bar0, conv_bytes, 0x1000)
                else {
                    break;
                };
                let Ok((_, ps_k)) =
                    self.rt
                        .alloc_vram_mapped_deferred(bar0, kv_bytes, 2 * 1024 * 1024)
                else {
                    break;
                };
                let Ok((_, ps_v)) =
                    self.rt
                        .alloc_vram_mapped_deferred(bar0, kv_bytes, 2 * 1024 * 1024)
                else {
                    break;
                };
                self.prefix_slots[ps] = PrefixSlot {
                    gdn_s_va: ps_s,
                    gdn_conv_va: ps_c,
                    kv_k_va: ps_k,
                    kv_v_va: ps_v,
                    saved_pos: 0,
                    valid: false,
                };
                allocated += 1;
            }
            self.num_prefix_slots = allocated;
            self.rt.flush_mmu(bar0)?;
        }
        let mut gdn_i = 0usize;
        let mut qsa_i = 0usize;
        for li in 0..NUM_LAYERS {
            let l = li as i16;
            let mut w = LayerW::default();
            w.input_norm =
                self.va(find_desc(image, l, KIND_INPUT_NORM).ok_or(ExecError::MissingStaticInfo)?);
            w.post_norm =
                self.va(find_desc(image, l, KIND_POST_NORM).ok_or(ExecError::MissingStaticInfo)?);
            w.moe_gate =
                self.va(find_desc(image, l, KIND_MOE_GATE).ok_or(ExecError::MissingStaticInfo)?);
            w.exp_gate =
                self.va(find_desc(image, l, KIND_EXP_GATE).ok_or(ExecError::MissingStaticInfo)?);
            w.exp_up =
                self.va(find_desc(image, l, KIND_EXP_UP).ok_or(ExecError::MissingStaticInfo)?);
            w.exp_down =
                self.va(find_desc(image, l, KIND_EXP_DOWN).ok_or(ExecError::MissingStaticInfo)?);
            w.sh_gate =
                self.va(find_desc(image, l, KIND_SH_GATE).ok_or(ExecError::MissingStaticInfo)?);
            w.sh_up = self.va(find_desc(image, l, KIND_SH_UP).ok_or(ExecError::MissingStaticInfo)?);
            w.sh_down =
                self.va(find_desc(image, l, KIND_SH_DOWN).ok_or(ExecError::MissingStaticInfo)?);
            w.sh_scalar =
                self.va(find_desc(image, l, KIND_SH_SCALAR).ok_or(ExecError::MissingStaticInfo)?);
            if is_qsa_layer(li) {
                w.q_w =
                    self.va(find_desc(image, l, KIND_QSA_Q).ok_or(ExecError::MissingStaticInfo)?);
                w.k_w =
                    self.va(find_desc(image, l, KIND_QSA_K).ok_or(ExecError::MissingStaticInfo)?);
                w.v_w =
                    self.va(find_desc(image, l, KIND_QSA_V).ok_or(ExecError::MissingStaticInfo)?);
                w.o_w =
                    self.va(find_desc(image, l, KIND_QSA_O).ok_or(ExecError::MissingStaticInfo)?);
                w.q_norm =
                    self.va(find_desc(image, l, KIND_QSA_QN).ok_or(ExecError::MissingStaticInfo)?);
                w.k_norm =
                    self.va(find_desc(image, l, KIND_QSA_KN).ok_or(ExecError::MissingStaticInfo)?);
                qsa_i += 1;
            } else {
                w.gdn_qkv =
                    self.va(find_desc(image, l, KIND_GDN_QKV).ok_or(ExecError::MissingStaticInfo)?);
                w.gdn_z =
                    self.va(find_desc(image, l, KIND_GDN_Z).ok_or(ExecError::MissingStaticInfo)?);
                w.gdn_a =
                    self.va(find_desc(image, l, KIND_GDN_A).ok_or(ExecError::MissingStaticInfo)?);
                w.gdn_b =
                    self.va(find_desc(image, l, KIND_GDN_B).ok_or(ExecError::MissingStaticInfo)?);
                w.gdn_conv = self
                    .va(find_desc(image, l, KIND_GDN_CONV).ok_or(ExecError::MissingStaticInfo)?);
                w.gdn_alog = self
                    .va(find_desc(image, l, KIND_GDN_ALOG).ok_or(ExecError::MissingStaticInfo)?);
                w.gdn_dt =
                    self.va(find_desc(image, l, KIND_GDN_DT).ok_or(ExecError::MissingStaticInfo)?);
                w.gdn_norm = self
                    .va(find_desc(image, l, KIND_GDN_NORM).ok_or(ExecError::MissingStaticInfo)?);
                w.gdn_out =
                    self.va(find_desc(image, l, KIND_GDN_OUT).ok_or(ExecError::MissingStaticInfo)?);
                gdn_i += 1;
            }
            self.layers[li] = w;
        }
        if gdn_i != 30 || qsa_i != 10 {
            return Err(ExecError::MissingStaticInfo);
        }
        self.final_norm =
            self.va(find_desc(image, -1, KIND_FINAL_NORM).ok_or(ExecError::MissingStaticInfo)?);
        self.lm_head =
            self.va(find_desc(image, -1, KIND_LM_HEAD).ok_or(ExecError::MissingStaticInfo)?);
        self.graph_ready = false;
        kprintln!(
            "[mc]   ModelInit CHMC0NV4 v1 weights={} MiB max_seq={} vision={} audio={} prefix_slots={} pf_cap={}",
            self.weights_bytes / (1024 * 1024),
            self.max_seq,
            self.vis_enabled,
            self.aud_enabled,
            self.num_prefix_slots,
            self.pf.cap,
        );
        Ok(())
    }

    pub fn upload_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        if self.weights_va == 0 || vram_off.saturating_add(bytes.len() as u64) > self.weights_bytes
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt
            .upload_vram_dma(bar0, bar1, self.weights_va + vram_off, bytes)
    }

    pub fn upload_weight_chunk_async(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot: usize,
        vram_off: u64,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        if self.weights_va == 0 || vram_off.saturating_add(bytes.len() as u64) > self.weights_bytes
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        let _ = self.rt.submit_upload_vram_dma_async(
            bar0,
            bar1,
            slot,
            self.weights_va + vram_off,
            bytes,
        )?;
        Ok(())
    }

    fn record_body(&mut self) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        let mut gdn_i = 0u64;
        let mut qsa_i = 0u64;
        for li in 0..NUM_LAYERS {
            let w = self.layers[li];
            self.push_k(
                McKernelId::RmsNormI8,
                [1, 1, 1],
                [256, 1, 1],
                &PRmsNormI8 {
                    out_f32: sb + scratch::NORM,
                    out_i8: sb + scratch::XI8,
                    out_sc: sb + scratch::XSC,
                    x: sb + scratch::RES,
                    w_bf16: w.input_norm,
                    n: H,
                    eps: 1e-6,
                },
            )?;
            if is_qsa_layer(li) {
                self.push_k(
                    McKernelId::QsaQkv,
                    [(16 * 512 + 512 + 512) / 4, 1, 1],
                    [128, 1, 1],
                    &PQsaQkv {
                        out_q: sb + scratch::QGATE,
                        out_k: sb + scratch::KRAW,
                        out_v: sb + scratch::VRAW,
                        w_q: w.q_w,
                        w_k: w.k_w,
                        w_v: w.v_w,
                        x_i8: sb + scratch::XI8,
                        x_sc: sb + scratch::XSC,
                        hidden: H,
                        q_rows: 16 * 512,
                        kv_rows: 512,
                        _pad: 0,
                    },
                )?;
                let kv_stride = (KV_HEADS as u64) * (self.max_seq as u64) * (HEAD_DIM as u64) * 2;
                self.push_k(
                    McKernelId::QsaRopeCache,
                    [18, 1, 1],
                    [256, 1, 1],
                    &PQsaRope {
                        q_out: sb + scratch::Q,
                        gate_out: sb + scratch::GATE,
                        k_cache: self.kv_k_va + qsa_i * kv_stride,
                        v_cache: self.kv_v_va + qsa_i * kv_stride,
                        q_gate: sb + scratch::QGATE,
                        k_raw: sb + scratch::KRAW,
                        v_raw: sb + scratch::VRAW,
                        q_norm: w.q_norm,
                        k_norm: w.k_norm,
                        pos_ptr: sb + scratch::POS,
                        rope_delta_ptr: sb + scratch::ROPE_DELTA,
                        mrope_ptr: sb + scratch::MROPE,
                        max_seq: self.max_seq,
                        q_heads: 16,
                    },
                )?;
                self.push_k(
                    McKernelId::QsaGqa,
                    [16, 1, 1],
                    [256, 1, 1],
                    &PQsaGqa {
                        out_f32: sb + scratch::ATTN_OUT,
                        q: sb + scratch::Q,
                        gate: sb + scratch::GATE,
                        k_cache: self.kv_k_va + qsa_i * kv_stride,
                        v_cache: self.kv_v_va + qsa_i * kv_stride,
                        pos_ptr: sb + scratch::POS,
                        max_seq: self.max_seq,
                        q_heads: 16,
                    },
                )?;
                self.push_k(
                    McKernelId::QuantI8,
                    [Self::quant_grid(16 * 256), 1, 1],
                    [256, 1, 1],
                    &PQuantI8 {
                        dst_i8: sb + scratch::ATTN_I8,
                        dst_sc: sb + scratch::ATTN_SC,
                        src: sb + scratch::ATTN_OUT,
                        n: 16 * 256,
                        _pad: 0,
                    },
                )?;
                self.push_k(
                    McKernelId::I8Matvec,
                    [(H + 3) / 4, 1, 1],
                    [128, 1, 1],
                    &PI8Matvec {
                        out: sb + scratch::PROJ,
                        w: w.o_w,
                        x_i8: sb + scratch::ATTN_I8,
                        x_sc: sb + scratch::ATTN_SC,
                        m: H,
                        k: 4096,
                    },
                )?;
                qsa_i += 1;
            } else {
                self.push_k(
                    McKernelId::GdnInProj,
                    [(GDN_QKV + GDN_VDIM + 32 + 32) / 4, 1, 1],
                    [128, 1, 1],
                    &PGdnInProj {
                        out_qkv: sb + scratch::QKV,
                        out_z: sb + scratch::Z,
                        out_a: sb + scratch::AA,
                        out_b: sb + scratch::BB,
                        w_qkv: w.gdn_qkv,
                        w_z: w.gdn_z,
                        w_a: w.gdn_a,
                        w_b: w.gdn_b,
                        x_i8: sb + scratch::XI8,
                        x_sc: sb + scratch::XSC,
                        x_f32: sb + scratch::NORM,
                        hidden: H,
                        qkv: GDN_QKV,
                        vdim: GDN_VDIM,
                        vheads: 32,
                    },
                )?;
                let conv_stride = (GDN_QKV as u64) * 3 * 4;
                self.push_k(
                    McKernelId::GdnConvSilu,
                    [GDN_QKV.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &PGdnConv {
                        qkv: sb + scratch::QKV,
                        conv_w: w.gdn_conv,
                        conv_state: self.gdn_conv_va + gdn_i * conv_stride,
                        channels: GDN_QKV,
                        _pad: 0,
                    },
                )?;
                let s_stride = (GDN_V_HEADS as u64) * 128 * 128 * 4;
                self.push_k(
                    McKernelId::GdnDeltaRuleSilu,
                    [32, 1, 1],
                    [128, 1, 1],
                    &PGdnDeltaSilu {
                        out_f32: sb + scratch::ATTN_OUT,
                        qkv: sb + scratch::QKV,
                        z: sb + scratch::Z,
                        a_in: sb + scratch::AA,
                        b_in: sb + scratch::BB,
                        a_log: w.gdn_alog,
                        dt_bias: w.gdn_dt,
                        norm_w: w.gdn_norm,
                        state_s: self.gdn_s_va + gdn_i * s_stride,
                        k_heads: 16,
                        v_heads: 32,
                    },
                )?;
                self.push_k(
                    McKernelId::QuantI8,
                    [Self::quant_grid(GDN_VDIM), 1, 1],
                    [256, 1, 1],
                    &PQuantI8 {
                        dst_i8: sb + scratch::GDN_I8,
                        dst_sc: sb + scratch::GDN_SC,
                        src: sb + scratch::ATTN_OUT,
                        n: GDN_VDIM,
                        _pad: 0,
                    },
                )?;
                self.push_k(
                    McKernelId::I8Matvec,
                    [(H + 3) / 4, 1, 1],
                    [128, 1, 1],
                    &PI8Matvec {
                        out: sb + scratch::PROJ,
                        w: w.gdn_out,
                        x_i8: sb + scratch::GDN_I8,
                        x_sc: sb + scratch::GDN_SC,
                        m: H,
                        k: GDN_VDIM,
                    },
                )?;
                gdn_i += 1;
            }
            self.push_k(
                McKernelId::ResidualAddBf16,
                [H.div_ceil(256), 1, 1],
                [256, 1, 1],
                &PResidualAdd {
                    res: sb + scratch::RES,
                    delta: sb + scratch::PROJ,
                    n: H,
                    _pad: 0,
                },
            )?;
            self.push_k(
                McKernelId::RmsNormI8,
                [1, 1, 1],
                [256, 1, 1],
                &PRmsNormI8 {
                    out_f32: sb + scratch::NORM,
                    out_i8: sb + scratch::XI8,
                    out_sc: sb + scratch::XSC,
                    x: sb + scratch::RES,
                    w_bf16: w.post_norm,
                    n: H,
                    eps: 1e-6,
                },
            )?;
            self.push_k(
                McKernelId::Bf16Matvec,
                [(256 + 3) / 4, 1, 1],
                [128, 1, 1],
                &PBf16Matvec {
                    out: sb + scratch::ROUTER,
                    w: w.moe_gate,
                    x: sb + scratch::NORM,
                    m: 256,
                    k: H,
                },
            )?;
            self.push_k(
                McKernelId::MoeRouter,
                [1, 1, 1],
                [256, 1, 1],
                &PMoeRouter {
                    top_ids: sb + scratch::TOP_IDS,
                    top_w: sb + scratch::TOP_W,
                    logits: sb + scratch::ROUTER,
                    num_experts: 256,
                    top_k: 8,
                },
            )?;
            self.push_k(
                McKernelId::SharedGateUp,
                [(512 / 8) + 1, 1, 1],
                [256, 1, 1],
                &PSharedGateUp {
                    out_mid: sb + scratch::SH_MID,
                    out_scalar: sb + scratch::SH_SCALAR,
                    w_gate: w.sh_gate,
                    w_up: w.sh_up,
                    w_scalar: w.sh_scalar,
                    x: sb + scratch::NORM,
                    x_i8: sb + scratch::XI8,
                    x_sc: sb + scratch::XSC,
                    hidden: H,
                    inter: 512,
                },
            )?;
            self.push_k(
                McKernelId::QuantI8,
                [Self::quant_grid(512), 1, 1],
                [256, 1, 1],
                &PQuantI8 {
                    dst_i8: sb + scratch::SH_I8,
                    dst_sc: sb + scratch::SH_SC,
                    src: sb + scratch::SH_MID,
                    n: 512,
                    _pad: 0,
                },
            )?;
            self.push_k(
                McKernelId::I8Matvec,
                [(H + 3) / 4, 1, 1],
                [128, 1, 1],
                &PI8Matvec {
                    out: sb + scratch::SH_OUT,
                    w: w.sh_down,
                    x_i8: sb + scratch::SH_I8,
                    x_sc: sb + scratch::SH_SC,
                    m: H,
                    k: 512,
                },
            )?;
            self.push_k(
                McKernelId::MoeGateUp,
                [512 / 8, 8, 1],
                [256, 1, 1],
                &PMoeGateUp {
                    act_out: sb + scratch::MOE_ACT,
                    gate_base: w.exp_gate,
                    up_base: w.exp_up,
                    x: sb + scratch::NORM,
                    top_ids: sb + scratch::TOP_IDS,
                    hidden: H,
                    inter: 512,
                    experts: 256,
                    _pad: 0,
                },
            )?;
            self.push_k(
                McKernelId::MoeDownRes,
                [H / 4, 1, 1],
                [128, 1, 1],
                &PMoeDownRes {
                    out: sb + scratch::PROJ,
                    down_base: w.exp_down,
                    act: sb + scratch::MOE_ACT,
                    top_ids: sb + scratch::TOP_IDS,
                    top_w: sb + scratch::TOP_W,
                    shared: sb + scratch::SH_OUT,
                    shared_scalar: sb + scratch::SH_SCALAR,
                    hidden: H,
                    inter: 512,
                    experts: 256,
                    top_k: 8,
                },
            )?;
            self.push_k(
                McKernelId::ResidualAddBf16,
                [H.div_ceil(256), 1, 1],
                [256, 1, 1],
                &PResidualAdd {
                    res: sb + scratch::RES,
                    delta: sb + scratch::PROJ,
                    n: H,
                    _pad: 0,
                },
            )?;
        }
        Ok(())
    }

    fn record_head(&mut self) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::RmsNormI8,
            [1, 1, 1],
            [256, 1, 1],
            &PRmsNormI8 {
                out_f32: sb + scratch::NORM,
                out_i8: sb + scratch::XI8,
                out_sc: sb + scratch::XSC,
                x: sb + scratch::RES,
                w_bf16: self.final_norm,
                n: H,
                eps: 1e-6,
            },
        )?;
        self.push_k(
            McKernelId::HiddenBf16,
            [H.div_ceil(256), 1, 1],
            [256, 1, 1],
            &PHiddenBf16 {
                out_bf16: sb + scratch::HIDDEN,
                x: sb + scratch::NORM,
                n: H,
                _pad: 0,
            },
        )?;
        self.push_k(
            McKernelId::I8Matvec,
            [((VOCAB as u32) + 3) / 4, 1, 1],
            [128, 1, 1],
            &PI8Matvec {
                out: sb + scratch::LOGITS,
                w: self.lm_head,
                x_i8: sb + scratch::XI8,
                x_sc: sb + scratch::XSC,
                m: VOCAB as u32,
                k: H,
            },
        )?;
        Ok(())
    }

    pub fn finalize_graph(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<usize, ExecError> {
        if self.weights_va == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.flush_ce()?;
        self.recorded_qmds = 0;
        let sb = self.scratch_va;

        let start = self.rt.begin_chained_graph_slice();
        self.push_k(
            McKernelId::EmbedLookup,
            [8, 1, 1],
            [256, 1, 1],
            &PEmbedLookup {
                out_f32: sb + scratch::RES,
                table_bf16: self.embed_va,
                tok_ptr: sb + scratch::TOK_ID,
                hidden: H,
                vocab: VOCAB as u32,
            },
        )?;
        self.g_embed = self.rt.end_chained_graph_slice(start)?;

        let start = self.rt.begin_chained_graph_slice();
        self.push_k(
            McKernelId::Bf16ToF32,
            [H.div_ceil(256), 1, 1],
            [256, 1, 1],
            &PBf16ToF32 {
                out: sb + scratch::RES,
                src: sb + scratch::EMBED_BF16,
                n: H,
                _pad: 0,
            },
        )?;
        self.g_bf16 = self.rt.end_chained_graph_slice(start)?;

        let start = self.rt.begin_chained_graph_slice();
        self.record_body()?;
        self.g_layers = self.rt.end_chained_graph_slice(start)?;

        let start = self.rt.begin_chained_graph_slice();
        self.record_head()?;
        self.g_head = self.rt.end_chained_graph_slice(start)?;

        if self.pf.cap > 0 {
            self.rt
                .memset_vram_dma(bar0, bar1, self.pf.base_va, self.pf.total_bytes, 0)?;
            self.g_pf_body = self.record_pf_body()?;
            self.g_pf_last_to_res = self.record_pf_last_to_res()?;
        }

        if self.vis_enabled {
            self.vit_body = self.record_vit_body()?;
        }
        if self.aud_enabled {
            self.apm_body = self.record_apm_body()?;
        }

        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        self.graph_ready = true;
        self.reset_state(bar0, bar1)?;
        kprintln!(
            "[mc]   finalize_graph OK: {} QMDs (vision={}, audio={}, pf_cap={})",
            self.recorded_qmds,
            self.vis_enabled,
            self.aud_enabled,
            self.pf.cap,
        );
        Ok(self.recorded_qmds)
    }

    fn reset_state(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        self.pos = 0;
        self.rope_delta = 0;
        self.mrope_active = false;
        self.mrope_len = 0;
        self.mrope_cursor = 0;
        if self.gdn_s_va == 0 {
            return Ok(());
        }
        let s_bytes = 30u64 * (GDN_V_HEADS as u64) * 128 * 128 * 4;
        let conv_bytes = 30u64 * (GDN_QKV as u64) * 3 * 4;
        self.rt
            .memset_vram_dma(bar0, bar1, self.gdn_s_va, s_bytes, 0)?;
        self.rt
            .memset_vram_dma(bar0, bar1, self.gdn_conv_va, conv_bytes, 0)?;
        Ok(())
    }

    pub fn reset_session(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sampling: SamplingParams,
        seed: u64,
        _loop_depth: u32,
    ) -> Result<(), ExecError> {
        self.sampling = sampling;
        self.rng_state = seed.max(1);
        self.reset_state(bar0, bar1)
    }

    pub fn set_listen_speak(&mut self, listen_id: u32, speak_id: u32) {
        if listen_id < VOCAB as u32 {
            self.listen_id = listen_id;
        }
        if speak_id < VOCAB as u32 {
            self.speak_id = speak_id;
        }
    }

    pub fn set_rope_delta(&mut self, rope_delta: i32) {
        self.rope_delta = rope_delta;
    }

    pub fn set_mrope(
        &mut self,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        slot_id: u32,
        rope_delta: i32,
        pos_thw_bytes: &[u8],
    ) -> Result<(), ExecError> {
        if !self.graph_ready || slot_id != 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let count = pos_thw_bytes.len() / 12;
        if count > MAX_MROPE_TOKENS || pos_thw_bytes.len() % 12 != 0 {
            return Err(ExecError::InvalidArgument);
        }
        if count > 0 {
            unsafe {
                let dst = core::ptr::addr_of_mut!(MROPE_BUF) as *mut [u32; 3];
                for i in 0..count {
                    let o = i * 12;
                    let t = u32::from_le_bytes(pos_thw_bytes[o..o + 4].try_into().unwrap());
                    let h = u32::from_le_bytes(pos_thw_bytes[o + 4..o + 8].try_into().unwrap());
                    let w = u32::from_le_bytes(pos_thw_bytes[o + 8..o + 12].try_into().unwrap());
                    *dst.add(i) = [t, h, w];
                }
            }
            self.mrope_active = true;
            self.mrope_len = count;
            self.mrope_cursor = 0;
        } else {
            self.mrope_active = false;
            self.mrope_len = 0;
            self.mrope_cursor = 0;
        }
        self.rope_delta = rope_delta;
        Ok(())
    }

    pub fn save_prefix_slot_from_active(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        active_slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        let ps = slot_id as usize;
        if !self.graph_ready || ps >= self.num_prefix_slots || active_slot_id != 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.pos;
        if pos == 0 || pos > self.max_seq {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[ps];
        let s_bytes = 30u64 * (GDN_V_HEADS as u64) * 128 * 128 * 4;
        let conv_bytes = 30u64 * (GDN_QKV as u64) * 3 * 4;
        let head_stride = (self.max_seq as u64) * (HEAD_DIM as u64) * 2;
        let used_head_bytes = (pos as u64) * (HEAD_DIM as u64) * 2;

        let t0 = chaos::time::now_ns();
        let mut ops = [(0u64, 0u64, 0u64); 44];
        let mut n = 0usize;
        ops[n] = (slot.gdn_s_va, self.gdn_s_va, s_bytes);
        n += 1;
        ops[n] = (slot.gdn_conv_va, self.gdn_conv_va, conv_bytes);
        n += 1;
        for h in 0..(10 * KV_HEADS) {
            let off = (h as u64) * head_stride;
            ops[n] = (slot.kv_k_va + off, self.kv_k_va + off, used_head_bytes);
            n += 1;
            ops[n] = (slot.kv_v_va + off, self.kv_v_va + off, used_head_bytes);
            n += 1;
        }
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n])?;
        self.prefix_slots[ps].saved_pos = pos;
        self.prefix_slots[ps].valid = true;
        Ok((pos, chaos::time::now_ns().saturating_sub(t0)))
    }

    pub fn restore_prefix_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        self.restore_prefix_to_slot(bar0, bar1, 0, slot_id, sampling, seed, req_loop_depth)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn restore_prefix_to_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        active_slot_id: u32,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        _req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        let ps = slot_id as usize;
        if !self.graph_ready
            || active_slot_id != 0
            || ps >= self.num_prefix_slots
            || !self.prefix_slots[ps].valid
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[ps];
        let pos = slot.saved_pos;
        if pos == 0 || pos > self.max_seq {
            return Err(ExecError::MissingStaticInfo);
        }
        let s_bytes = 30u64 * (GDN_V_HEADS as u64) * 128 * 128 * 4;
        let conv_bytes = 30u64 * (GDN_QKV as u64) * 3 * 4;
        let head_stride = (self.max_seq as u64) * (HEAD_DIM as u64) * 2;
        let used_head_bytes = (pos as u64) * (HEAD_DIM as u64) * 2;

        let t0 = chaos::time::now_ns();
        let mut ops = [(0u64, 0u64, 0u64); 44];
        let mut n = 0usize;
        ops[n] = (self.gdn_s_va, slot.gdn_s_va, s_bytes);
        n += 1;
        ops[n] = (self.gdn_conv_va, slot.gdn_conv_va, conv_bytes);
        n += 1;
        for h in 0..(10 * KV_HEADS) {
            let off = (h as u64) * head_stride;
            ops[n] = (self.kv_k_va + off, slot.kv_k_va + off, used_head_bytes);
            n += 1;
            ops[n] = (self.kv_v_va + off, slot.kv_v_va + off, used_head_bytes);
            n += 1;
        }
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n])?;
        self.pos = pos;
        self.rope_delta = 0;
        self.mrope_active = false;
        self.mrope_len = 0;
        self.mrope_cursor = 0;
        self.sampling = sampling;
        self.rng_state = seed.max(1);
        Ok((pos, chaos::time::now_ns().saturating_sub(t0)))
    }

    pub fn evict_prefix_slot(&mut self, slot_id: u32) -> Result<u32, ExecError> {
        let ps = slot_id as usize;
        if ps >= self.num_prefix_slots {
            return Err(ExecError::InvalidArgument);
        }
        let prev = if self.prefix_slots[ps].valid {
            self.prefix_slots[ps].saved_pos
        } else {
            0
        };
        self.prefix_slots[ps].valid = false;
        self.prefix_slots[ps].saved_pos = 0;
        Ok(prev)
    }

    fn upload_step_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok: u32,
    ) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        let mut scalars = [0u8; 48];
        scalars[0..4].copy_from_slice(&self.pos.to_le_bytes());
        scalars[4..8].copy_from_slice(&self.rope_delta.to_le_bytes());
        if self.mrope_active && self.mrope_cursor < self.mrope_len {
            let [mt, mh, mw] = unsafe {
                let ptr = core::ptr::addr_of!(MROPE_BUF) as *const [u32; 3];
                *ptr.add(self.mrope_cursor)
            };
            self.mrope_cursor += 1;
            scalars[16..20].copy_from_slice(&mt.to_le_bytes());
            scalars[20..24].copy_from_slice(&mh.to_le_bytes());
            scalars[24..28].copy_from_slice(&mw.to_le_bytes());
            scalars[28..32].copy_from_slice(&1u32.to_le_bytes());
        }
        scalars[32..36].copy_from_slice(&tok.to_le_bytes());
        // POS is 0x0012_1020; MROPE is 0x0012_1030; TOK_ID is 0x0012_1040.
        self.rt
            .upload_vram_dma(bar0, bar1, sb + scratch::POS, &scalars)
    }

    fn next_rand_f32(&mut self) -> f32 {
        let mut x = self.rng_state.max(1);
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((r >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    fn sample_logits(&mut self, logits: &[u8], mask_controls: bool) -> u32 {
        let temp = self.sampling.temperature;
        if !(temp > 1e-5) {
            let mut best = 0u32;
            let mut bv = f32::NEG_INFINITY;
            for i in 0..VOCAB {
                let mut v = read_f32(logits, i);
                if mask_controls && (i as u32 == self.listen_id || i as u32 == self.speak_id) {
                    v = f32::NEG_INFINITY;
                }
                if v > bv {
                    bv = v;
                    best = i as u32;
                }
            }
            return best;
        }
        // Top-K (capped at 64) + min_p + top_p sampling in no_std
        const CAP: usize = 64;
        let k_limit = if self.sampling.top_k > 0 {
            (self.sampling.top_k as usize).clamp(1, CAP)
        } else {
            CAP
        };
        let mut top_v = [f32::NEG_INFINITY; CAP];
        let mut top_id = [0u32; CAP];
        let mut min_in_top = f32::NEG_INFINITY;
        let mut min_idx = 0usize;
        for i in 0..VOCAB {
            let mut v = read_f32(logits, i);
            if mask_controls && (i as u32 == self.listen_id || i as u32 == self.speak_id) {
                v = f32::NEG_INFINITY;
            }
            if v > min_in_top {
                top_v[min_idx] = v;
                top_id[min_idx] = i as u32;
                min_in_top = top_v[0];
                min_idx = 0;
                for j in 1..k_limit {
                    if top_v[j] < min_in_top {
                        min_in_top = top_v[j];
                        min_idx = j;
                    }
                }
            }
        }
        // Insertion sort descending
        for i in 1..k_limit {
            let kv = top_v[i];
            let ki = top_id[i];
            let mut j = i;
            while j > 0 && top_v[j - 1] < kv {
                top_v[j] = top_v[j - 1];
                top_id[j] = top_id[j - 1];
                j -= 1;
            }
            top_v[j] = kv;
            top_id[j] = ki;
        }
        let inv_t = 1.0 / temp;
        let max_v = top_v[0];
        if !max_v.is_finite() {
            return top_id[0];
        }
        let mut probs = [0.0f32; CAP];
        let mut sum = 0.0f32;
        for i in 0..k_limit {
            if !top_v[i].is_finite() {
                break;
            }
            let p = fast_exp_nonpos((top_v[i] - max_v) * inv_t);
            probs[i] = p;
            sum += p;
        }
        if !(sum > 0.0) {
            return top_id[0];
        }
        let min_p_cut = self.sampling.min_p.clamp(0.0, 1.0) * probs[0];
        let top_p = self.sampling.top_p.clamp(0.01, 1.0);
        let mut kept = 0usize;
        let mut cum = 0.0f32;
        let inv_sum = 1.0 / sum;
        for i in 0..k_limit {
            if probs[i] <= 0.0 || (i > 0 && probs[i] < min_p_cut) {
                break;
            }
            kept = i + 1;
            cum += probs[i] * inv_sum;
            if cum >= top_p {
                break;
            }
        }
        let mut kept_sum = 0.0f32;
        for i in 0..kept {
            kept_sum += probs[i];
        }
        let mut target = self.next_rand_f32() * kept_sum;
        for i in 0..kept {
            target -= probs[i];
            if target <= 0.0 {
                return top_id[i];
            }
        }
        top_id[0]
    }

    pub(super) fn finish_step(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        mask_controls: bool,
        gpu_ns: u64,
    ) -> Result<MiniCpmOStep, ExecError> {
        let sb = self.scratch_va;
        let mut hidden = [0u8; HIDDEN * 2];
        self.rt
            .download_vram_dma(bar0, bar1, sb + scratch::HIDDEN, &mut hidden)?;
        let logits = unsafe {
            let dst = core::ptr::addr_of_mut!(LOGITS_BUF) as *mut u8;
            let buf = core::slice::from_raw_parts_mut(dst, VOCAB * 4);
            self.rt
                .download_vram_dma(bar0, bar1, sb + scratch::LOGITS, buf)?;
            core::slice::from_raw_parts(dst as *const u8, VOCAB * 4)
        };
        let listen = read_f32(logits, self.listen_id as usize);
        let speak = read_f32(logits, self.speak_id as usize);
        let best = self.sample_logits(logits, mask_controls);
        self.pos = self.pos.saturating_add(1);
        Ok(MiniCpmOStep {
            sampled: best,
            hidden_bf16: hidden,
            logit_listen: listen,
            logit_speak: speak,
            pos: self.pos,
            gpu_ns,
        })
    }

    /// Rejects without mutating GDN/KV when the slot would exceed `max_seq`.
    pub fn step_token(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok: u32,
        mask_controls: bool,
    ) -> Result<MiniCpmOStep, ExecError> {
        if !self.graph_ready || tok >= VOCAB as u32 {
            return Err(ExecError::MissingStaticInfo);
        }
        if self.pos >= self.max_seq {
            return Err(ExecError::InvalidArgument);
        }
        self.upload_step_scalars(bar0, bar1, tok)?;
        let ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[self.g_embed, self.g_layers, self.g_head],
            4_000_000_000,
        )?;
        self.finish_step(bar0, bar1, mask_controls, ns)
    }

    fn step_embed(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        embed_bf16: &[u8],
        mask_controls: bool,
    ) -> Result<MiniCpmOStep, ExecError> {
        if !self.graph_ready || embed_bf16.len() < HIDDEN * 2 {
            return Err(ExecError::MissingStaticInfo);
        }
        if self.pos >= self.max_seq {
            return Err(ExecError::InvalidArgument);
        }
        self.upload_step_scalars(bar0, bar1, 0)?;
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &embed_bf16[..HIDDEN * 2],
        )?;
        let ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[self.g_bf16, self.g_layers, self.g_head],
            4_000_000_000,
        )?;
        self.finish_step(bar0, bar1, mask_controls, ns)
    }

    fn step_embed_layers_only(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        embed_bf16: &[u8],
    ) -> Result<u64, ExecError> {
        if !self.graph_ready || embed_bf16.len() < HIDDEN * 2 {
            return Err(ExecError::MissingStaticInfo);
        }
        if self.pos >= self.max_seq {
            return Err(ExecError::InvalidArgument);
        }
        self.upload_step_scalars(bar0, bar1, 0)?;
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &embed_bf16[..HIDDEN * 2],
        )?;
        let ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[self.g_bf16, self.g_layers],
            4_000_000_000,
        )?;
        self.pos = self.pos.saturating_add(1);
        Ok(ns)
    }

    pub fn step_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        let pb = self.pair_bytes();
        if token_count == 0 || pairs_bytes.len() < (token_count as usize).saturating_mul(pb) {
            return Err(ExecError::InvalidArgument);
        }
        if self.pos.saturating_add(token_count) > self.max_seq {
            return Err(ExecError::InvalidArgument);
        }
        if token_count > 1 && self.pf.cap > 0 {
            return self.step_tokens_batched(bar0, bar1, pairs_bytes, token_count, want_sample);
        }
        let mut last = 0u32;
        let mut ns = 0u64;
        let count = token_count as usize;
        for i in 0..count {
            let slice = &pairs_bytes[i * pb..(i + 1) * pb];
            if want_sample && i + 1 == count {
                let step = self.step_embed(bar0, bar1, slice, false)?;
                last = step.sampled;
                ns = ns.saturating_add(step.gpu_ns);
            } else {
                let dt = self.step_embed_layers_only(bar0, bar1, slice)?;
                ns = ns.saturating_add(dt);
            }
        }
        Ok((last, ns))
    }

    pub fn step_slot_prefill(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        if slot_id != 0 {
            return Err(ExecError::InvalidArgument);
        }
        self.step_tokens(bar0, bar1, pairs_bytes, token_count, want_sample)
    }

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::gb202::gsp::GspSession) {
        self.rt.shutdown(bar0, session);
    }
}

fn read_f32(logits: &[u8], i: usize) -> f32 {
    let o = i * 4;
    f32::from_le_bytes([logits[o], logits[o + 1], logits[o + 2], logits[o + 3]])
}

/// Fast `exp(x)` for `x <= 0.0` in `no_std` (range-reduced 2^k * exp(r), <1e-6 error).
fn fast_exp_nonpos(x: f32) -> f32 {
    if x <= -88.0 {
        return 0.0;
    }
    const LOG2E: f32 = 1.442_695_040_888_963_4;
    const LN2: f32 = 0.693_147_180_559_945_3;
    let kf = (x * LOG2E) - 0.5;
    let k = kf as i32;
    let r = x - (k as f32) * LN2;
    let poly = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    let exp_bits = ((k + 127).clamp(0, 255) as u32) << 23;
    poly * f32::from_bits(exp_bits)
}
