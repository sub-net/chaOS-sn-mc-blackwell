//! Ring-0 MiniCPM-o 5.5 engine: CHMC0NV4 loader, 1-stream residual, SiLU GDN.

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

#[repr(C, align(8))]
struct ImageBuf([u8; PAYLOAD_OFF]);
static mut IMAGE_BUF: ImageBuf = ImageBuf([0u8; PAYLOAD_OFF]);
static mut LOGITS_BUF: [u8; VOCAB * 4] = [0u8; VOCAB * 4];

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
    max_seq: u32,
    pos: u32,
    rope_delta: i32,
    layers: [LayerW; NUM_LAYERS],
    final_norm: u64,
    lm_head: u64,
    g_embed: GraphSlice,
    g_bf16: GraphSlice,
    g_body: GraphSlice,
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
            max_seq: MAX_SLOT_TOKENS,
            pos: 0,
            rope_delta: 0,
            layers: [LayerW::default(); NUM_LAYERS],
            final_norm: 0,
            lm_head: 0,
            g_embed: GraphSlice::default(),
            g_bf16: GraphSlice::default(),
            g_body: GraphSlice::default(),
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
        0
    }
    pub fn cache_info(&self) -> (u32, u32, u32, u32, u32, u32, u32) {
        let loaded = if self.graph_ready { 1 } else { 0 };
        (
            loaded,
            self.max_seq,
            (HIDDEN * 2) as u32,
            self.pos,
            loaded,
            0,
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
            true,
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
        _want_vision: bool,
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
        if self.weights_va == 0 {
            let total = hdr.total_payload_bytes;
            let (_, weights_va) =
                self.rt
                    .alloc_vram_mapped_deferred(bar0, total, 2 * 1024 * 1024)?;
            self.weights_va = weights_va;
            self.weights_bytes = total;
            self.embed_va = weights_va + hdr.vram_payload_bytes;
            let gdn_layers = 30u64;
            let s_bytes = gdn_layers * (GDN_V_HEADS as u64) * 128 * 128 * 4;
            let (_, s_va) = self
                .rt
                .alloc_vram_mapped_deferred(bar0, s_bytes, 2 * 1024 * 1024)?;
            self.gdn_s_va = s_va;
            let conv_bytes = gdn_layers * (GDN_QKV as u64) * 3 * 4;
            let (_, c_va) = self
                .rt
                .alloc_vram_mapped_deferred(bar0, conv_bytes, 0x1000)?;
            self.gdn_conv_va = c_va;
            let kv_bytes =
                10u64 * (KV_HEADS as u64) * (self.max_seq as u64) * (HEAD_DIM as u64) * 2;
            let (_, k_va) = self
                .rt
                .alloc_vram_mapped_deferred(bar0, kv_bytes, 2 * 1024 * 1024)?;
            let (_, v_va) = self
                .rt
                .alloc_vram_mapped_deferred(bar0, kv_bytes, 2 * 1024 * 1024)?;
            self.kv_k_va = k_va;
            self.kv_v_va = v_va;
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
            "[mc]   ModelInit CHMC0NV4 v1 weights={} MiB max_seq={}",
            self.weights_bytes / (1024 * 1024),
            self.max_seq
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
                        out_f32: sb + scratch::PROJ,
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
                        src: sb + scratch::PROJ,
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
                        out_f32: sb + scratch::PROJ,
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
                        src: sb + scratch::PROJ,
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
        self.g_body = self.rt.end_chained_graph_slice(start)?;

        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        self.graph_ready = true;
        self.reset_state(bar0, bar1)?;
        kprintln!("[mc]   finalize_graph OK: {} QMDs", self.recorded_qmds);
        Ok(self.recorded_qmds)
    }

    fn reset_state(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        self.pos = 0;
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
        _sampling: SamplingParams,
        _seed: u64,
        _loop_depth: u32,
    ) -> Result<(), ExecError> {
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
        scalars[32..36].copy_from_slice(&tok.to_le_bytes());
        // POS is 0x0012_1020; TOK_ID is 0x0012_1040. Upload the 48-byte window from POS.
        self.rt
            .upload_vram_dma(bar0, bar1, sb + scratch::POS, &scalars)
    }

    fn finish_step(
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
        let ns0 = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.g_embed], 2_000_000_000)?;
        let ns1 = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.g_body], 4_000_000_000)?;
        self.finish_step(bar0, bar1, mask_controls, ns0.saturating_add(ns1))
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
        let ns0 = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.g_bf16], 2_000_000_000)?;
        let ns1 = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.g_body], 4_000_000_000)?;
        self.finish_step(bar0, bar1, mask_controls, ns0.saturating_add(ns1))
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
        let mut last = 0u32;
        let mut ns = 0u64;
        for i in 0..token_count as usize {
            let step = self.step_embed(bar0, bar1, &pairs_bytes[i * pb..(i + 1) * pb], false)?;
            last = step.sampled;
            ns = ns.saturating_add(step.gpu_ns);
        }
        if !want_sample {
            last = 0;
        }
        Ok((last, ns))
    }

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::gb202::gsp::GspSession) {
        self.rt.shutdown(bar0, session);
    }
}

fn read_f32(logits: &[u8], i: usize) -> f32 {
    let o = i * 4;
    f32::from_le_bytes([logits[o], logits[o + 1], logits[o + 2], logits[o + 3]])
}
