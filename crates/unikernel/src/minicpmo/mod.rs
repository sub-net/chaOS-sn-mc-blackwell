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
// Flip to `false` to keep QSA `q/k/v/o` on the exact INT8 decode path.
const QSA_NVFP4: bool = true;

#[repr(C, align(8))]
struct ImageBuf([u8; PAYLOAD_OFF]);
static mut IMAGE_BUF: ImageBuf = ImageBuf([0u8; PAYLOAD_OFF]);
const SAMPLE_CAP: usize = 64;
const Q2_TILES: u64 = (VOCAB as u64).div_ceil(32);
const Q2_GRID: u32 = 1020;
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
    gdn_qkv_fp4: u64,
    gdn_z_fp4: u64,
    gdn_out_fp4: u64,
    q_w_fp4: u64,
    k_w_fp4: u64,
    v_w_fp4: u64,
    o_w_fp4: u64,
    sh_gate_fp4: u64,
    sh_up_fp4: u64,
    sh_down_fp4: u64,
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
    kv_capacity: u32,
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
    lm_q2_wq_va: u64,
    lm_q2_sc_va: u64,
    lm_q2_built: bool,
    dense_nvfp4_va: u64,
    dense_nvfp4_built: bool,
    qsa_nvfp4: bool,
    g_decode: GraphSlice,
    g_hidden: GraphSlice,
    g_layers: GraphSlice,
    g_head: GraphSlice,
    g_pf_body: GraphSlice,
    g_pf_last_to_res: GraphSlice,
    vit_body: GraphSlice,
    apm_body: GraphSlice,
    graph_ready: bool,
    recorded_qmds: usize,
    pdl_active: bool,
    pdl_prev: Option<usize>,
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
            kv_capacity: 0,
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
            lm_q2_wq_va: 0,
            lm_q2_sc_va: 0,
            lm_q2_built: false,
            dense_nvfp4_va: 0,
            dense_nvfp4_built: false,
            qsa_nvfp4: QSA_NVFP4,
            g_decode: GraphSlice::default(),
            g_hidden: GraphSlice::default(),
            g_layers: GraphSlice::default(),
            g_head: GraphSlice::default(),
            g_pf_body: GraphSlice::default(),
            g_pf_last_to_res: GraphSlice::default(),
            vit_body: GraphSlice::default(),
            apm_body: GraphSlice::default(),
            graph_ready: false,
            recorded_qmds: 0,
            pdl_active: false,
            pdl_prev: None,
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
        if self.pdl_active {
            // Decode is one serial SKED chain. Never carry a latch across
            // the WAIT_FOR_IDLE at a slice boundary or into prefill waves.
            debug_assert!(wait_after);
            if let Some(prev) = self.pdl_prev.replace(slot) {
                self.rt.set_pdl_edge(prev, slot, self.recorded_qmds as u32, true);
            }
        }
        Ok(())
    }

    fn va(&self, d: MiniCpmOTensorDesc) -> u64 {
        self.weights_va + d.data_off
    }

    fn begin_decode_chain(&mut self) -> usize {
        self.pdl_prev = None;
        self.pdl_active = true;
        self.rt.begin_chained_graph_slice()
    }

    fn end_decode_chain(&mut self, start: usize) -> Result<GraphSlice, ExecError> {
        self.pdl_active = false;
        self.pdl_prev = None;
        self.rt.end_chained_graph_slice(start)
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
        let max_seq = if requested_max_seq == 0 {
            MAX_SLOT_TOKENS
        } else {
            requested_max_seq.clamp(256, MAX_SLOT_TOKENS)
        };
        // Reinitialization reuses the original allocations. Bound the profiler's
        // full-cache clears and the permanent graph strides to those allocations.
        if self.weights_va != 0 && max_seq > self.kv_capacity {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.max_seq = max_seq;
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
            let page = |bytes: u64| bytes.div_ceil(4096) * 4096;
            (_, self.lm_q2_wq_va) = self.rt.alloc_vram_mapped_deferred(
                bar0,
                page(Q2_TILES * 32 * 32 * 16),
                2 * 1024 * 1024,
            )?;
            (_, self.lm_q2_sc_va) = self.rt.alloc_vram_mapped_deferred(
                bar0,
                page(Q2_TILES * 16 * 32 * 4),
                2 * 1024 * 1024,
            )?;
            (_, self.dense_nvfp4_va) = self.rt.alloc_vram_mapped_deferred(
                bar0,
                page(dense_nvfp4_total_bytes()),
                2 * 1024 * 1024,
            )?;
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
            self.kv_capacity = max_seq;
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
        self.lm_q2_built = false;
        self.dense_nvfp4_built = false;
        self.graph_ready = false;
        self.bind_dense_nvfp4_layers();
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
        self.graph_ready = false;
        self.lm_q2_built = false;
        self.dense_nvfp4_built = false;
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
        self.graph_ready = false;
        self.lm_q2_built = false;
        self.dense_nvfp4_built = false;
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
        let mut gdn_i = 0;
        let mut qsa_i = 0;
        for li in 0..NUM_LAYERS {
            let w = self.layers[li];
            let qsa_i8 = is_qsa_layer(li) && !self.qsa_nvfp4;
            self.record_rmsnorm(w, qsa_i8)?;
            if is_qsa_layer(li) {
                if self.qsa_nvfp4 {
                    self.record_qsa_qkv(w)?;
                } else {
                    self.record_qsa_qkv_i8(w)?;
                }
                self.record_qsa_rope(w, qsa_i)?;
                self.record_qsa_gqa(qsa_i, self.qsa_nvfp4)?;
                if self.qsa_nvfp4 {
                    self.record_qsa_o(w)?;
                } else {
                    self.record_qsa_o_i8(w)?;
                }
                qsa_i += 1;
            } else {
                self.record_gdn_in_proj(w)?;
                self.record_gdn_conv(w, gdn_i)?;
                self.record_gdn_delta(w, gdn_i)?;
                self.record_gdn_normq(w, true)?;
                self.record_gdn_out(w)?;
                gdn_i += 1;
            }
            self.record_post_norm(w, false)?;
            self.record_sh_gate_up(w)?;
            self.record_moe_router(false)?;
            self.record_moe_gate_up(w)?;
            self.record_moe_down_shared(w)?;
        }
        Ok(())
    }

    fn record_rmsnorm(&mut self, w: LayerW, quant_i8: bool) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::RmsNormI8,
            [1, 1, 1],
            [256, 1, 1],
            &PRmsNormI8 {
                out_f32: sb + scratch::NORM,
                out_i8: if quant_i8 { sb + scratch::XI8 } else { 0 },
                out_sc: if quant_i8 { sb + scratch::XSC } else { 0 },
                x: sb + scratch::RES,
                delta: 0,
                w_bf16: w.input_norm,
                n: H,
                eps: 1e-6,
            },
        )
    }

    fn record_qsa_qkv(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::QsaQkvNvfp4,
            [(16 * 512 + 512 + 512) / 4, 1, 1],
            [128, 1, 1],
            &PQsaQkvNvfp4 {
                out_q: sb + scratch::QGATE,
                out_k: sb + scratch::KRAW,
                out_v: sb + scratch::VRAW,
                w_q: w.q_w_fp4,
                w_k: w.k_w_fp4,
                w_v: w.v_w_fp4,
                x_f32: sb + scratch::NORM,
                hidden: H,
                q_rows: 16 * 512,
                kv_rows: 512,
                _pad: 0,
            },
        )
    }

    fn record_qsa_qkv_i8(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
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
        )
    }

    fn record_qsa_rope(&mut self, w: LayerW, qsa_i: u64) -> Result<(), ExecError> {
        let sb = self.scratch_va;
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
        )
    }

    fn record_qsa_gqa(&mut self, qsa_i: u64, fp32_out: bool) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        let kv_stride = (KV_HEADS as u64) * (self.max_seq as u64) * (HEAD_DIM as u64) * 2;
        self.push_k(
            McKernelId::QsaGqaSplitK,
            [2, 64, 1],
            [256, 1, 1],
            &PQsaGqaSplitK {
                partial: sb + scratch::QSA_SPLITK_PARTIAL,
                q: sb + scratch::Q,
                k_cache: self.kv_k_va + qsa_i * kv_stride,
                v_cache: self.kv_v_va + qsa_i * kv_stride,
                pos_ptr: sb + scratch::POS,
                max_seq: self.max_seq,
                _pad: 0,
            },
        )?;
        self.push_k(
            McKernelId::QsaGqaReduce,
            [16, 1, 1],
            [256, 1, 1],
            &PQsaGqaReduce {
                dst_i8: if fp32_out { 0 } else { sb + scratch::ATTN_I8 },
                dst_sc: if fp32_out { 0 } else { sb + scratch::ATTN_SC },
                partial: sb + scratch::QSA_SPLITK_PARTIAL,
                gate: sb + scratch::GATE,
                pos_ptr: sb + scratch::POS,
                dst_f32: if fp32_out { sb + scratch::ATTN_OUT } else { 0 },
            },
        )
    }

    fn record_qsa_o(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::Nvfp4Matvec,
            [(H + 3) / 4, 1, 1],
            [128, 1, 1],
            &PNvfp4Matvec {
                out: sb + scratch::PROJ,
                w: w.o_w_fp4,
                x_f32: sb + scratch::ATTN_OUT,
                m: H,
                k: 4096,
            },
        )
    }

    fn record_qsa_o_i8(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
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
        )
    }

    fn record_gdn_in_proj(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::GdnInProjNvfp4,
            [(GDN_QKV + GDN_VDIM + 32 + 32) / 4, 1, 1],
            [128, 1, 1],
            &PGdnInProjNvfp4 {
                out_qkv: sb + scratch::QKV,
                out_z: sb + scratch::Z,
                out_a: sb + scratch::AA,
                out_b: sb + scratch::BB,
                w_qkv: w.gdn_qkv_fp4,
                w_z: w.gdn_z_fp4,
                w_a: w.gdn_a,
                w_b: w.gdn_b,
                x_f32: sb + scratch::NORM,
                hidden: H,
                qkv: GDN_QKV,
                vdim: GDN_VDIM,
                vheads: 32,
            },
        )
    }

    fn record_gdn_in_proj_i8(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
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
        )
    }

    fn record_gdn_conv(&mut self, w: LayerW, gdn_i: u64) -> Result<(), ExecError> {
        let sb = self.scratch_va;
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
        )
    }

    fn record_gdn_delta(&mut self, w: LayerW, gdn_i: u64) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        let s_stride = (GDN_V_HEADS as u64) * 128 * 128 * 4;
        self.push_k(
            McKernelId::GdnDeltaRuleSilu,
            [32, 4, 1],
            [256, 1, 1],
            &PGdnDeltaSilu {
                out_f32: sb + scratch::ATTN_OUT,
                qkv: sb + scratch::QKV,
                a_in: sb + scratch::AA,
                b_in: sb + scratch::BB,
                a_log: w.gdn_alog,
                dt_bias: w.gdn_dt,
                state_s: self.gdn_s_va + gdn_i * s_stride,
                k_heads: 16,
                v_heads: 32,
            },
        )
    }

    fn record_gdn_normq(&mut self, w: LayerW, fp32_out: bool) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::GdnNormQuant,
            [32, 1, 1],
            [128, 1, 1],
            &PGdnNormQuant {
                dst_i8: if fp32_out { 0 } else { sb + scratch::GDN_I8 },
                dst_sc: if fp32_out { 0 } else { sb + scratch::GDN_SC },
                src: sb + scratch::ATTN_OUT,
                z: sb + scratch::Z,
                norm_w: w.gdn_norm,
                dst_f32: if fp32_out { sb + scratch::ATTN_OUT } else { 0 },
            },
        )
    }

    fn record_gdn_out(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::Nvfp4Matvec,
            [(H + 3) / 4, 1, 1],
            [128, 1, 1],
            &PNvfp4Matvec {
                out: sb + scratch::PROJ,
                w: w.gdn_out_fp4,
                x_f32: sb + scratch::ATTN_OUT,
                m: H,
                k: GDN_VDIM,
            },
        )
    }

    fn record_gdn_out_i8(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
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
        )
    }

    fn record_post_norm(&mut self, w: LayerW, quant_i8: bool) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::RmsNormI8,
            [1, 1, 1],
            [256, 1, 1],
            &PRmsNormI8 {
                out_f32: sb + scratch::NORM,
                out_i8: if quant_i8 { sb + scratch::XI8 } else { 0 },
                out_sc: if quant_i8 { sb + scratch::XSC } else { 0 },
                x: sb + scratch::RES,
                delta: sb + scratch::PROJ,
                w_bf16: w.post_norm,
                n: H,
                eps: 1e-6,
            },
        )
    }

    fn record_sh_gate_up(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::SharedGateUpNvfp4,
            [(512 + 256 + 1u32).div_ceil(4), 1, 1],
            [128, 1, 1],
            &PSharedGateUpNvfp4 {
                out_mid: sb + scratch::SH_MID,
                out_scalar: sb + scratch::SH_SCALAR,
                w_gate: w.sh_gate_fp4,
                w_up: w.sh_up_fp4,
                w_scalar: w.sh_scalar,
                x: sb + scratch::NORM,
                w_router: w.moe_gate,
                logits: sb + scratch::ROUTER,
                hidden: H,
                inter: 512,
            },
        )
    }

    fn record_sh_gate_up_i8(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::SharedGateUp,
            [(512 + 256 + 1u32).div_ceil(4), 1, 1],
            [128, 1, 1],
            &PSharedGateUp {
                out_mid: sb + scratch::SH_MID,
                out_scalar: sb + scratch::SH_SCALAR,
                w_gate: w.sh_gate,
                w_up: w.sh_up,
                w_scalar: w.sh_scalar,
                x: sb + scratch::NORM,
                x_i8: sb + scratch::XI8,
                x_sc: sb + scratch::XSC,
                w_router: w.moe_gate,
                logits: sb + scratch::ROUTER,
                hidden: H,
                inter: 512,
            },
        )
    }

    fn record_moe_router(&mut self, quant_mid: bool) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::MoeRouter,
            [if quant_mid { 1 + 512 / 32 } else { 1 }, 1, 1],
            [32, 1, 1],
            &PMoeRouter {
                top_ids: sb + scratch::TOP_IDS,
                top_w: sb + scratch::TOP_W,
                logits: sb + scratch::ROUTER,
                mid: sb + scratch::SH_MID,
                mid_i8: if quant_mid { sb + scratch::SH_I8 } else { 0 },
                mid_sc: if quant_mid { sb + scratch::SH_SC } else { 0 },
            },
        )
    }

    fn record_moe_gate_up(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::MoeGateUp,
            [512 / 4, 8, 1],
            [128, 1, 1],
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
        )
    }

    fn record_moe_down_shared(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::MoeDownSharedResNvfp4,
            [H / 4, 1, 1],
            [128, 1, 1],
            &PMoeDownSharedResNvfp4 {
                residual: sb + scratch::RES,
                w_down: w.sh_down_fp4,
                sh_mid: sb + scratch::SH_MID,
                scalar: sb + scratch::SH_SCALAR,
                down_base: w.exp_down,
                act: sb + scratch::MOE_ACT,
                top_ids: sb + scratch::TOP_IDS,
                top_w: sb + scratch::TOP_W,
            },
        )
    }

    fn record_moe_down_shared_i8(&mut self, w: LayerW) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::MoeDownSharedRes,
            [H / 4, 1, 1],
            [128, 1, 1],
            &PMoeDownSharedRes {
                residual: sb + scratch::RES,
                w_down: w.sh_down,
                sh_i8: sb + scratch::SH_I8,
                sh_sc: sb + scratch::SH_SC,
                scalar: sb + scratch::SH_SCALAR,
                down_base: w.exp_down,
                act: sb + scratch::MOE_ACT,
                top_ids: sb + scratch::TOP_IDS,
                top_w: sb + scratch::TOP_W,
            },
        )
    }

    fn record_final_norm(&mut self) -> Result<(), ExecError> {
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
                delta: 0,
                w_bf16: self.final_norm,
                n: H,
                eps: 1e-6,
            },
        )
    }

    fn record_head(&mut self, config: u64) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.record_final_norm()?;
        self.push_k(
            McKernelId::LmHeadScreen1Q2,
            [Q2_GRID, 1, 1],
            [128, 1, 1],
            &PLmHeadScreen1Q2 {
                cand_vals: sb + scratch::Q2_CAND_VALS,
                cand_ids: sb + scratch::Q2_CAND_IDS,
                q2_bad: sb + scratch::Q2_BAD,
                x_final: sb + scratch::NORM,
                wq: self.lm_q2_wq_va,
                sc: self.lm_q2_sc_va,
                config,
            },
        )?;
        self.push_k(
            McKernelId::LmHeadRescoreI8,
            [1, 1, 1],
            [512, 1, 1],
            &PLmHeadRescoreI8 {
                result: sb + scratch::SAMPLE_RESULT,
                cand_vals: sb + scratch::Q2_CAND_VALS,
                cand_ids: sb + scratch::Q2_CAND_IDS,
                q2_bad: sb + scratch::Q2_BAD,
                w: self.lm_head,
                x_i8: sb + scratch::XI8,
                x_sc: sb + scratch::XSC,
                config,
            },
        )
    }

    fn record_i8_head(&mut self, config: u64) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.record_final_norm()?;
        self.push_k(
            McKernelId::I8Matvec,
            [(VOCAB as u32).div_ceil(8), 1, 1],
            [256, 1, 1],
            &PI8Matvec {
                out: sb + scratch::LOGITS,
                w: self.lm_head,
                x_i8: sb + scratch::XI8,
                x_sc: sb + scratch::XSC,
                m: VOCAB as u32,
                k: H,
            },
        )?;
        self.push_k(
            McKernelId::SampleTiles,
            [(VOCAB as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            &PSampleTiles {
                tiles: sb + scratch::SAMPLE_TILES,
                logits: sb + scratch::LOGITS,
                config,
                vocab: VOCAB as u32,
                _pad: 0,
            },
        )?;
        self.push_k(
            McKernelId::SampleFinish,
            [1, 1, 1],
            [256, 1, 1],
            &PSampleFinish {
                result: sb + scratch::SAMPLE_RESULT,
                tiles: sb + scratch::SAMPLE_TILES,
                logits: sb + scratch::LOGITS,
                config,
                vocab: VOCAB as u32,
                _pad: 0,
            },
        )?;
        Ok(())
    }

    fn record_embed(&mut self) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            McKernelId::EmbedLookup,
            [8, 1, 1],
            [256, 1, 1],
            &PEmbedLookup {
                out_f32: sb + scratch::RES,
                table_bf16: self.embed_va,
                tok_ptr: sb + scratch::TOK_ID,
                embed: sb + scratch::EMBED_BF16,
                hidden: H,
                vocab: VOCAB as u32,
            },
        )
    }

    fn begin_recording(&mut self) {
        self.rt.begin_compute_batch();
        self.recorded_qmds = 0;
        self.pdl_active = false;
        self.pdl_prev = None;
    }

    fn init_lm_head_q2(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        if self.lm_q2_built {
            return Ok(());
        }
        self.begin_recording();
        let start = self.rt.begin_chained_graph_slice();
        self.push_k(
            McKernelId::QuantI8ToQ2,
            [4096, 1, 1],
            [128, 1, 1],
            &PQuantI8ToQ2 {
                wq: self.lm_q2_wq_va,
                sc: self.lm_q2_sc_va,
                w: self.lm_head,
            },
        )?;
        let pack = self.rt.end_chained_graph_slice(start)?;
        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[pack], 4_000_000_000)?;
        self.lm_q2_built = true;
        Ok(())
    }

    fn bind_dense_nvfp4_layers(&mut self) {
        let mut off = 0u64;
        let base = self.dense_nvfp4_va;
        for li in 0..NUM_LAYERS {
            let w = &mut self.layers[li];
            if is_qsa_layer(li) {
                w.q_w_fp4 = base + off;
                off += nvfp4_dense_bytes(8192, 2048);
                w.k_w_fp4 = base + off;
                off += nvfp4_dense_bytes(512, 2048);
                w.v_w_fp4 = base + off;
                off += nvfp4_dense_bytes(512, 2048);
                w.o_w_fp4 = base + off;
                off += nvfp4_dense_bytes(2048, 4096);
            } else {
                w.gdn_qkv_fp4 = base + off;
                off += nvfp4_dense_bytes(8192, 2048);
                w.gdn_z_fp4 = base + off;
                off += nvfp4_dense_bytes(4096, 2048);
                w.gdn_out_fp4 = base + off;
                off += nvfp4_dense_bytes(2048, 4096);
            }
            w.sh_gate_fp4 = base + off;
            off += nvfp4_dense_bytes(512, 2048);
            w.sh_up_fp4 = base + off;
            off += nvfp4_dense_bytes(512, 2048);
            w.sh_down_fp4 = base + off;
            off += nvfp4_dense_bytes(2048, 512);
        }
    }

    fn pack_dense_nvfp4_one(
        &mut self,
        dst: u64,
        src: u64,
        m: u32,
        k: u32,
    ) -> Result<(), ExecError> {
        self.push_k(
            McKernelId::QuantI8ToNvfp4,
            [m, 1, 1],
            [256, 1, 1],
            &PQuantI8ToNvfp4 { dst, src, m, k },
        )
    }

    fn init_dense_nvfp4(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        if self.dense_nvfp4_built {
            return Ok(());
        }
        if self.dense_nvfp4_va == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        self.begin_recording();
        let start = self.rt.begin_chained_graph_slice();
        for li in 0..NUM_LAYERS {
            let w = self.layers[li];
            if is_qsa_layer(li) {
                self.pack_dense_nvfp4_one(w.q_w_fp4, w.q_w, 8192, 2048)?;
                self.pack_dense_nvfp4_one(w.k_w_fp4, w.k_w, 512, 2048)?;
                self.pack_dense_nvfp4_one(w.v_w_fp4, w.v_w, 512, 2048)?;
                self.pack_dense_nvfp4_one(w.o_w_fp4, w.o_w, 2048, 4096)?;
            } else {
                self.pack_dense_nvfp4_one(w.gdn_qkv_fp4, w.gdn_qkv, 8192, 2048)?;
                self.pack_dense_nvfp4_one(w.gdn_z_fp4, w.gdn_z, 4096, 2048)?;
                self.pack_dense_nvfp4_one(w.gdn_out_fp4, w.gdn_out, 2048, 4096)?;
            }
            self.pack_dense_nvfp4_one(w.sh_gate_fp4, w.sh_gate, 512, 2048)?;
            self.pack_dense_nvfp4_one(w.sh_up_fp4, w.sh_up, 512, 2048)?;
            self.pack_dense_nvfp4_one(w.sh_down_fp4, w.sh_down, 2048, 512)?;
        }
        let pack = self.rt.end_chained_graph_slice(start)?;
        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        let ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[pack], 4_000_000_000)?;
        self.dense_nvfp4_built = true;
        kprintln!(
            "[mc]   dense_nvfp4 pack={}us bytes={} MiB",
            ns / 1000,
            dense_nvfp4_total_bytes() / (1024 * 1024)
        );
        Ok(())
    }

    // Unlike a normal session reset, the profiler reads holes in the KV cache.
    fn clear_profile_state(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        let kv_bytes = 10 * KV_HEADS as u64 * self.max_seq as u64 * HEAD_DIM as u64 * 2;
        for va in [self.kv_k_va, self.kv_v_va] {
            self.rt.memset_vram_dma(bar0, bar1, va, kv_bytes, 0)?;
        }
        self.rt
            .memset_vram_dma(bar0, bar1, self.scratch_va, scratch::ARENA_BYTES, 0)?;
        self.reset_state(bar0, bar1)
    }

    // Upload directly so profiling never advances mRoPE, sampling, or position.
    fn profile_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pos: u32,
        k: u32,
    ) -> Result<(), ExecError> {
        let mut packet = [0u8; 48];
        packet[..4].copy_from_slice(&pos.to_le_bytes());
        packet[32..36].copy_from_slice(&1u32.to_le_bytes());
        packet[36..40].copy_from_slice(&self.listen_id.to_le_bytes());
        packet[40..44].copy_from_slice(&self.speak_id.to_le_bytes());
        packet[44..48].copy_from_slice(&((k << 1) | 1).to_le_bytes());
        self.rt
            .upload_vram_dma(bar0, bar1, self.scratch_va + scratch::POS, &packet)
    }

    fn warm_ns(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slice: GraphSlice,
    ) -> Result<u64, ExecError> {
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[slice], 4_000_000_000)?;
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[slice], 4_000_000_000)
    }

    fn profile_stages(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        const { assert!(!is_qsa_layer(0) && is_qsa_layer(3)) }
        self.begin_recording();
        // Reuse the production launch definitions, including the two-QMD GQA stage.
        macro_rules! slice {
            ($call:expr) => {{
                let start = self.begin_decode_chain();
                $call?;
                self.end_decode_chain(start)?
            }};
        }
        let gdn = self.layers[0];
        let qsa = self.layers[3];
        let embed = slice!(self.record_embed());
        let rms_i8 = slice!(self.record_rmsnorm(gdn, true));
        let rms_fp4 = slice!(self.record_rmsnorm(gdn, false));
        let gdn_in_i8 = slice!(self.record_gdn_in_proj_i8(gdn));
        let gdn_in_fp4 = slice!(self.record_gdn_in_proj(gdn));
        let recurrent = [
            ("gdn_conv", slice!(self.record_gdn_conv(gdn, 0))),
            ("gdn_delta", slice!(self.record_gdn_delta(gdn, 0))),
        ];
        let gdn_normq_i8 = slice!(self.record_gdn_normq(gdn, false));
        let gdn_normq_fp4 = slice!(self.record_gdn_normq(gdn, true));
        let gdn_out_i8 = slice!(self.record_gdn_out_i8(gdn));
        let gdn_out_fp4 = slice!(self.record_gdn_out(gdn));
        let post_i8 = slice!(self.record_post_norm(gdn, true));
        let post_fp4 = slice!(self.record_post_norm(gdn, false));
        let sh_i8 = slice!(self.record_sh_gate_up_i8(gdn));
        let sh_fp4 = slice!(self.record_sh_gate_up(gdn));
        let router_i8 = slice!(self.record_moe_router(true));
        let router_fp4 = slice!(self.record_moe_router(false));
        let moe_gate_up = slice!(self.record_moe_gate_up(gdn));
        let down_i8 = slice!(self.record_moe_down_shared_i8(gdn));
        let down_fp4 = slice!(self.record_moe_down_shared(gdn));
        let qnorm_i8 = slice!(self.record_rmsnorm(qsa, true));
        let qkv_i8 = slice!(self.record_qsa_qkv_i8(qsa));
        let qkv_fp4 = slice!(self.record_qsa_qkv(qsa));
        let rope = slice!(self.record_qsa_rope(qsa, 0));
        let gqa_i8 = slice!(self.record_qsa_gqa(0, false));
        let gqa_fp4 = slice!(self.record_qsa_gqa(0, true));
        let proj_i8 = slice!(self.record_qsa_o_i8(qsa));
        let proj_fp4 = slice!(self.record_qsa_o(qsa));
        let config = self.scratch_va + scratch::SAMPLE_CFG;
        let dense = slice!(self.record_i8_head(config));
        let screened = slice!(self.record_head(config));
        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        self.clear_profile_state(bar0, bar1)?;
        self.profile_scalars(bar0, bar1, 128, 0)?;
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[embed], 4_000_000_000)?;
        let rms_ns = self.warm_ns(bar0, bar1, rms_fp4)?;
        kprintln!("[mc]   stage-profile rmsnorm={}ns", rms_ns);
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[rms_i8], 4_000_000_000)?;
        let gdn_in_i8_ns = self.warm_ns(bar0, bar1, gdn_in_i8)?;
        let gdn_in_fp4_ns = self.warm_ns(bar0, bar1, gdn_in_fp4)?;
        kprintln!(
            "[mc]   stage-profile gdn_in_proj i8={}ns fp4={}ns",
            gdn_in_i8_ns,
            gdn_in_fp4_ns
        );
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[gdn_in_fp4], 4_000_000_000)?;
        for &(name, stage) in &recurrent {
            let ns = self.warm_ns(bar0, bar1, stage)?;
            kprintln!("[mc]   stage-profile {}={}ns", name, ns);
        }
        // Run non-mutating INT8 norm first, then single in-place FP4 norm so both
        // output projections see the same pre-norm ATTN_OUT activation.
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[gdn_normq_i8], 4_000_000_000)?;
        let gdn_out_i8_ns = self.warm_ns(bar0, bar1, gdn_out_i8)?;
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[gdn_normq_fp4], 4_000_000_000)?;
        let gdn_out_fp4_ns = self.warm_ns(bar0, bar1, gdn_out_fp4)?;
        let gdn_normq_ns = self.warm_ns(bar0, bar1, gdn_normq_fp4)?;
        kprintln!("[mc]   stage-profile gdn_normq={}ns", gdn_normq_ns);
        kprintln!(
            "[mc]   stage-profile gdn_out i8={}ns fp4={}ns",
            gdn_out_i8_ns,
            gdn_out_fp4_ns
        );
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[gdn_out_fp4], 4_000_000_000)?;
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[embed], 4_000_000_000)?;
        let post_ns = self.warm_ns(bar0, bar1, post_fp4)?;
        kprintln!("[mc]   stage-profile post_norm={}ns", post_ns);
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[embed], 4_000_000_000)?;
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[post_i8], 4_000_000_000)?;
        let sh_i8_ns = self.warm_ns(bar0, bar1, sh_i8)?;
        let sh_fp4_ns = self.warm_ns(bar0, bar1, sh_fp4)?;
        kprintln!(
            "[mc]   stage-profile sh_gate_up i8={}ns fp4={}ns",
            sh_i8_ns,
            sh_fp4_ns
        );
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[sh_fp4], 4_000_000_000)?;
        let router_ns = self.warm_ns(bar0, bar1, router_fp4)?;
        kprintln!("[mc]   stage-profile moe_router={}ns", router_ns);
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[router_i8], 4_000_000_000)?;
        let moe_ns = self.warm_ns(bar0, bar1, moe_gate_up)?;
        kprintln!("[mc]   stage-profile moe_gate_up={}ns", moe_ns);
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[embed], 4_000_000_000)?;
        let down_i8_ns = self.warm_ns(bar0, bar1, down_i8)?;
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[embed], 4_000_000_000)?;
        let down_fp4_ns = self.warm_ns(bar0, bar1, down_fp4)?;
        kprintln!(
            "[mc]   stage-profile moe_down_shared i8={}ns fp4={}ns",
            down_i8_ns,
            down_fp4_ns
        );
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[embed], 4_000_000_000)?;
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[qnorm_i8], 4_000_000_000)?;
        let qkv_i8_ns = self.warm_ns(bar0, bar1, qkv_i8)?;
        let qkv_fp4_ns = self.warm_ns(bar0, bar1, qkv_fp4)?;
        let rope_ns = self.warm_ns(bar0, bar1, rope)?;
        kprintln!(
            "[mc]   stage-profile qsa_qkv i8={}ns fp4={}ns qsa_rope={}ns",
            qkv_i8_ns,
            qkv_fp4_ns,
            rope_ns
        );
        for pos in [128, 512, 2048] {
            if pos >= self.max_seq {
                kprintln!("[mc]   stage-profile qsa_gqa pos={} exceeds slot", pos);
                continue;
            }
            self.profile_scalars(bar0, bar1, pos, 0)?;
            let ns = self.warm_ns(bar0, bar1, gqa_fp4)?;
            kprintln!("[mc]   stage-profile qsa_gqa pos={} {}ns", pos, ns);
        }
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[gqa_i8], 4_000_000_000)?;
        let proj_i8_ns = self.warm_ns(bar0, bar1, proj_i8)?;
        self.rt
            .submit_slices_and_wait(bar0, bar1, &[gqa_fp4], 4_000_000_000)?;
        let proj_fp4_ns = self.warm_ns(bar0, bar1, proj_fp4)?;
        kprintln!(
            "[mc]   stage-profile qsa_o i8={}ns fp4={}ns",
            proj_i8_ns,
            proj_fp4_ns
        );
        for k in [0, 64] {
            self.profile_scalars(bar0, bar1, 128, k)?;
            let mut reference = [0u8; 8 + SAMPLE_CAP * 8];
            let mut actual = [0u8; 8 + SAMPLE_CAP * 8];
            let len = 8 + k.max(1) as usize * 8;
            let result = self.scratch_va + scratch::SAMPLE_RESULT;
            let dense_ns = self.warm_ns(bar0, bar1, dense)?;
            self.rt
                .download_vram_dma(bar0, bar1, result, &mut reference[..len])?;
            let q2_ns = self.warm_ns(bar0, bar1, screened)?;
            self.rt
                .download_vram_dma(bar0, bar1, result, &mut actual[..len])?;
            // Dense top-k is unordered. Compare complete (logit bits, id) pairs.
            let matches = actual[8..len]
                .chunks_exact(8)
                .filter(|p| reference[8..len].chunks_exact(8).any(|r| r == *p))
                .count();
            kprintln!(
                "[mc]   stage-profile k={} lm_head_i8={}ns lm_head_q2={}ns controls_equal={} pairs_equal={}/{}",
                k,
                dense_ns,
                q2_ns,
                reference[..8] == actual[..8],
                matches,
                k.max(1)
            );
        }
        Ok(())
    }

    fn profile_graphs(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        for (pos, k) in [(128, 0), (128, 64), (512, 0)] {
            if pos >= self.max_seq {
                kprintln!("[mc]   e2e-profile decode pos={} exceeds slot", pos);
                continue;
            }
            self.profile_scalars(bar0, bar1, pos, k)?;
            let ns = self.warm_ns(bar0, bar1, self.g_decode)?;
            let mut bad = [0u8; 4];
            let mut top = [0u8; 8];
            self.rt
                .download_vram_dma(bar0, bar1, self.scratch_va + scratch::Q2_BAD, &mut bad)?;
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SAMPLE_RESULT + 8,
                &mut top,
            )?;
            let q2_bad = read_u32(&bad, 0);
            let top_logit = read_f32(&top, 0);
            let top_id = read_u32(&top, 1);
            kprintln!(
                "[mc]   e2e-profile decode pos={} k={} {}ns q2_bad={} top_id={} top_logit={:.2}",
                pos,
                k,
                ns,
                q2_bad,
                top_id,
                top_logit
            );
        }
        if self.pf.cap >= 8 {
            // The arena was zeroed before recording. Use the first eight embeddings
            // and leave pos0, rope_delta and mrope_count at zero.
            self.rt.copy_vram_dma(
                bar0,
                bar1,
                self.pf.pairs_bf16,
                self.embed_va,
                8 * H as u64 * 2,
            )?;
            self.rt
                .upload_vram_dma(bar0, bar1, self.pf.scalars, &8u32.to_le_bytes())?;
            let ns = self.warm_ns(bar0, bar1, self.g_pf_body)?;
            kprintln!("[mc]   e2e-profile pf_body B=8 {}ns", ns);
            self.rt
                .memset_vram_dma(bar0, bar1, self.pf.base_va, self.pf.total_bytes, 0)?;
        }
        self.clear_profile_state(bar0, bar1)
    }

    pub fn finalize_graph(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<usize, ExecError> {
        if self.lm_head == 0 || self.kv_capacity == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        self.graph_ready = false;
        self.rt.flush_ce()?;
        self.init_lm_head_q2(bar0, bar1)?;
        self.init_dense_nvfp4(bar0, bar1)?;
        self.profile_stages(bar0, bar1)?;
        // Rewind both rings. No pack or profiling QMD survives into the permanent batch.
        self.begin_recording();
        self.clear_profile_state(bar0, bar1)?;
        let sb = self.scratch_va;

        // A sentinel token selects the uploaded embedding. Both input
        // modes can therefore replay one uninterrupted decode chain.
        let start = self.begin_decode_chain();
        self.record_embed()?;
        self.record_body()?;
        self.record_head(sb + scratch::SAMPLE_CFG)?;
        self.g_decode = self.end_decode_chain(start)?;

        let start = self.rt.begin_chained_graph_slice();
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
        self.g_hidden = self.rt.end_chained_graph_slice(start)?;

        // The runtime hard-wires the successor in each QMD. Record a
        // second body for unsampled input so it can stop before the head.
        let start = self.begin_decode_chain();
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
        self.record_body()?;
        self.g_layers = self.end_decode_chain(start)?;

        if self.pf.cap > 0 {
            let start = self.begin_decode_chain();
            self.record_head(self.pf.scalars + 16)?;
            self.g_head = self.end_decode_chain(start)?;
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
        self.profile_graphs(bar0, bar1)?;
        self.graph_ready = true;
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

    fn sample_k(&self) -> usize {
        if self.sampling.temperature > 1e-5 {
            match self.sampling.top_k {
                0 => SAMPLE_CAP,
                k => (k as usize).min(SAMPLE_CAP),
            }
        } else {
            0
        }
    }

    fn write_sample_cfg(&self, dst: &mut [u8], mask_controls: bool) {
        let flags = (self.sample_k() as u32) << 1 | u32::from(mask_controls);
        dst[..4].copy_from_slice(&self.listen_id.to_le_bytes());
        dst[4..8].copy_from_slice(&self.speak_id.to_le_bytes());
        dst[8..12].copy_from_slice(&flags.to_le_bytes());
    }

    fn upload_step_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok: u32,
        mask_controls: bool,
        embed: Option<&[u8]>,
    ) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        let mut scalars = [0u8; 48 + HIDDEN * 2];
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
        self.write_sample_cfg(&mut scalars[36..48], mask_controls);
        let len = if let Some(bytes) = embed {
            scalars[48..].copy_from_slice(&bytes[..HIDDEN * 2]);
            scalars.len()
        } else {
            48
        };
        self.rt
            .upload_vram_dma(bar0, bar1, sb + scratch::POS, &scalars[..len])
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

    fn sample_candidates(&mut self, pairs: &[u8], k_limit: usize) -> u32 {
        let temp = self.sampling.temperature;
        let mut top_v = [f32::NEG_INFINITY; SAMPLE_CAP];
        let mut top_id = [0u32; SAMPLE_CAP];
        for i in 0..k_limit {
            top_v[i] = read_f32(pairs, 2 * i);
            top_id[i] = read_u32(pairs, 2 * i + 1);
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
        let mut probs = [0.0f32; SAMPLE_CAP];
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
        want_hidden: bool,
        gpu_ns: u64,
    ) -> Result<MiniCpmOStep, ExecError> {
        let sb = self.scratch_va;
        let mut hidden = [0u8; HIDDEN * 2];
        if want_hidden {
            self.rt
                .download_vram_dma(bar0, bar1, sb + scratch::HIDDEN, &mut hidden)?;
        }
        let k = self.sample_k();
        let mut result = [0u8; 8 + SAMPLE_CAP * 8];
        let len = 8 + k.max(1) * 8;
        self.rt
            .download_vram_dma(bar0, bar1, sb + scratch::SAMPLE_RESULT, &mut result[..len])?;
        let listen = read_f32(&result, 0);
        let speak = read_f32(&result, 1);
        let best = if k == 0 {
            read_u32(&result, 3)
        } else {
            self.sample_candidates(&result[8..len], k)
        };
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
        // The duplex token API can export the hidden vector to the IPC ring.
        // Ordinary host-proxy sampling takes step_embed and needs no export.
        self.upload_step_scalars(bar0, bar1, tok, mask_controls, None)?;
        let ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[self.g_decode, self.g_hidden],
            4_000_000_000,
        )?;
        self.finish_step(bar0, bar1, true, ns)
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
        self.upload_step_scalars(bar0, bar1, u32::MAX, mask_controls, Some(embed_bf16))?;
        let ns = self.rt.submit_slices_and_wait(bar0, bar1, &[self.g_decode], 4_000_000_000)?;
        self.finish_step(bar0, bar1, false, ns)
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
        self.upload_step_scalars(bar0, bar1, u32::MAX, false, Some(embed_bf16))?;
        let ns = self.rt.submit_slices_and_wait(bar0, bar1, &[self.g_layers], 4_000_000_000)?;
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

fn read_u32(bytes: &[u8], i: usize) -> u32 {
    let o = i * 4;
    u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

#[inline]
fn read_f32(bytes: &[u8], i: usize) -> f32 {
    f32::from_bits(read_u32(bytes, i))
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
