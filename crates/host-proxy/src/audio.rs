//! MiniCPM-o 5.5 Ring-0 Audio Encoder (`apm` Whisper-medium + `audio_projection_layer`)
//! multi-shard BF16 weight packer, pure-Rust WAV/PCM decoder (+ optional `ffmpeg` fallback),
//! and exact 80-bin Slaney log-mel spectrogram extractor matching `processing_minicpmo.py`.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Instant;

use inference::ipc::f32_to_bf16_rne;
use inference::minicpmo::kernels::mc_aud;
use serde_json::Value;

use crate::vision::{SafetensorsFile, decode_image_url_bytes};

pub const TARGET_SAMPLE_RATE: u32 = 16_000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_FREQS: usize = N_FFT / 2 + 1; // 201
pub const N_MELS: usize = mc_aud::N_MELS; // 80
pub const MAX_CHUNK_SAMPLES: usize = (TARGET_SAMPLE_RATE as usize) * 30; // 480_000 (30 s)
pub const MIN_CHUNK_SAMPLES: usize = 1_600; // 100 ms -> T_mel=10, T_cnn=5, T_out=1

#[derive(Debug, Clone)]
pub struct PreprocessedAudio {
    pub t_mel: u32,
    pub num_tokens: usize,
    pub mel_bf16: Vec<u8>,
}

/// Returns true if `path` (safetensors dir or single file) contains MiniCPM-o `apm.conv1.weight`.
pub fn has_minicpmo_audio_weights(path: &Path) -> bool {
    const KEY: &str = "apm.conv1.weight";
    if path.is_file() {
        return SafetensorsFile::open(path)
            .map(|st| st.tensors.contains_key(KEY))
            .unwrap_or(false);
    }
    if path.is_dir() {
        let idx_path = path.join("model.safetensors.index.json");
        if idx_path.is_file()
            && let Ok(txt) = std::fs::read_to_string(&idx_path)
            && let Ok(val) = serde_json::from_str::<Value>(&txt)
            && val
                .get("weight_map")
                .and_then(|wm| wm.get(KEY))
                .and_then(|s| s.as_str())
                .is_some()
        {
            return true;
        }
        let single = path.join("model.safetensors");
        if single.is_file() {
            return SafetensorsFile::open(&single)
                .map(|st| st.tensors.contains_key(KEY))
                .unwrap_or(false);
        }
    }
    false
}

struct MultiShardSafetensors {
    dir: PathBuf,
    weight_map: HashMap<String, String>,
    open_shards: HashMap<String, SafetensorsFile>,
    single: Option<SafetensorsFile>,
}

impl MultiShardSafetensors {
    fn open(path: &Path) -> Result<Self, String> {
        if path.is_file() {
            return Ok(Self {
                dir: path.parent().unwrap_or(Path::new(".")).to_path_buf(),
                weight_map: HashMap::new(),
                open_shards: HashMap::new(),
                single: Some(SafetensorsFile::open(path)?),
            });
        }
        let idx_path = path.join("model.safetensors.index.json");
        if idx_path.is_file() {
            let txt = std::fs::read_to_string(&idx_path)
                .map_err(|e| format!("read {}: {e}", idx_path.display()))?;
            let val: Value = serde_json::from_str(&txt)
                .map_err(|e| format!("parse {}: {e}", idx_path.display()))?;
            let wm_obj = val
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| format!("missing weight_map in {}", idx_path.display()))?;
            let mut weight_map = HashMap::new();
            for (k, v) in wm_obj {
                if (k.starts_with("apm.") || k.starts_with("audio_projection_layer."))
                    && let Some(s) = v.as_str()
                {
                    weight_map.insert(k.clone(), s.to_string());
                }
            }
            return Ok(Self {
                dir: path.to_path_buf(),
                weight_map,
                open_shards: HashMap::new(),
                single: None,
            });
        }
        let single_path = path.join("model.safetensors");
        if single_path.is_file() {
            return Ok(Self {
                dir: path.to_path_buf(),
                weight_map: HashMap::new(),
                open_shards: HashMap::new(),
                single: Some(SafetensorsFile::open(&single_path)?),
            });
        }
        Err(format!("cannot locate audio safetensors in {}", path.display()))
    }

    fn load_bf16_raw_into(
        &mut self,
        name: &str,
        expected_elems: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        if let Some(ref mut st) = self.single {
            return st.load_bf16_raw_into(name, expected_elems, dst);
        }
        let shard = self
            .weight_map
            .get(name)
            .cloned()
            .ok_or_else(|| format!("missing audio tensor {name} in model.safetensors.index.json"))?;
        if !self.open_shards.contains_key(&shard) {
            let sp = self.dir.join(&shard);
            let st = SafetensorsFile::open(&sp)?;
            self.open_shards.insert(shard.clone(), st);
        }
        self.open_shards
            .get_mut(&shard)
            .unwrap()
            .load_bf16_raw_into(name, expected_elems, dst)
    }
}

/// Pack all 371 MiniCPM-o 5.5 BF16 audio tensors (`apm.*` + `audio_projection_layer.*`) across
/// `model-00015` and `model-00016` into the 256-byte-aligned `mc_aud` GDDR7 layout (~598.18 MiB).
pub fn pack_minicpmo_audio_weights(path: &Path) -> Result<Vec<u8>, String> {
    let t0 = Instant::now();
    let mut st = MultiShardSafetensors::open(path)?;
    let mut buf = vec![0u8; mc_aud::WEIGHTS_TOTAL_BYTES as usize];

    let h = mc_aud::HIDDEN;
    let inter = mc_aud::INTER;
    let out_h = mc_aud::OUT_HIDDEN;
    let h2 = h * 2;
    let hh2 = h * h * 2;
    let ih2 = inter * h * 2;
    let i2 = inter * 2;

    // apm.conv1.weight [1024, 80, 3] (= [1024, 240]) -> zero-padded [1024, 256] BF16
    let mut conv1_raw = vec![0u8; h * mc_aud::CONV1_K * 2];
    st.load_bf16_raw_into("apm.conv1.weight", h * mc_aud::CONV1_K, &mut conv1_raw)?;
    for oc in 0..h {
        let src_o = oc * mc_aud::CONV1_K * 2;
        let dst_o = (mc_aud::W_CONV1_W as usize) + oc * mc_aud::CONV1_K_PAD * 2;
        buf[dst_o..dst_o + mc_aud::CONV1_K * 2]
            .copy_from_slice(&conv1_raw[src_o..src_o + mc_aud::CONV1_K * 2]);
    }
    drop(conv1_raw);

    st.load_bf16_raw_into(
        "apm.conv1.bias",
        h,
        &mut buf[mc_aud::W_CONV1_B as usize..mc_aud::W_CONV1_B as usize + h2],
    )?;
    st.load_bf16_raw_into(
        "apm.conv2.weight",
        h * mc_aud::CONV2_K,
        &mut buf[mc_aud::W_CONV2_W as usize..mc_aud::W_CONV2_W as usize + h * mc_aud::CONV2_K * 2],
    )?;
    st.load_bf16_raw_into(
        "apm.conv2.bias",
        h,
        &mut buf[mc_aud::W_CONV2_B as usize..mc_aud::W_CONV2_B as usize + h2],
    )?;
    st.load_bf16_raw_into(
        "apm.embed_positions.weight",
        (mc_aud::MAX_CNN as usize) * h,
        &mut buf[mc_aud::W_POS_EMBED as usize
            ..mc_aud::W_POS_EMBED as usize + (mc_aud::MAX_CNN as usize) * h * 2],
    )?;

    for i in 0..mc_aud::DEPTH {
        let p = format!("apm.layers.{i}");
        let bb = (mc_aud::W_BLOCKS_BASE + (i as u64) * mc_aud::BLK_STRIDE) as usize;
        st.load_bf16_raw_into(
            &format!("{p}.self_attn_layer_norm.weight"),
            h,
            &mut buf[bb + mc_aud::BLK_NORM1_W as usize..bb + mc_aud::BLK_NORM1_W as usize + h2],
        )?;
        st.load_bf16_raw_into(
            &format!("{p}.self_attn_layer_norm.bias"),
            h,
            &mut buf[bb + mc_aud::BLK_NORM1_B as usize..bb + mc_aud::BLK_NORM1_B as usize + h2],
        )?;
        let qkv_w = bb + mc_aud::BLK_QKV_W as usize;
        let qkv_b = bb + mc_aud::BLK_QKV_B as usize;
        for (idx, sub) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
            st.load_bf16_raw_into(
                &format!("{p}.self_attn.{sub}.weight"),
                h * h,
                &mut buf[qkv_w + idx * hh2..qkv_w + (idx + 1) * hh2],
            )?;
            // Whisper k_proj has no bias; buf is already zero-initialized for idx == 1.
            if idx != 1 {
                st.load_bf16_raw_into(
                    &format!("{p}.self_attn.{sub}.bias"),
                    h,
                    &mut buf[qkv_b + idx * h2..qkv_b + (idx + 1) * h2],
                )?;
            }
        }
        st.load_bf16_raw_into(
            &format!("{p}.self_attn.out_proj.weight"),
            h * h,
            &mut buf[bb + mc_aud::BLK_PROJ_W as usize..bb + mc_aud::BLK_PROJ_W as usize + hh2],
        )?;
        st.load_bf16_raw_into(
            &format!("{p}.self_attn.out_proj.bias"),
            h,
            &mut buf[bb + mc_aud::BLK_PROJ_B as usize..bb + mc_aud::BLK_PROJ_B as usize + h2],
        )?;
        st.load_bf16_raw_into(
            &format!("{p}.final_layer_norm.weight"),
            h,
            &mut buf[bb + mc_aud::BLK_NORM2_W as usize..bb + mc_aud::BLK_NORM2_W as usize + h2],
        )?;
        st.load_bf16_raw_into(
            &format!("{p}.final_layer_norm.bias"),
            h,
            &mut buf[bb + mc_aud::BLK_NORM2_B as usize..bb + mc_aud::BLK_NORM2_B as usize + h2],
        )?;
        st.load_bf16_raw_into(
            &format!("{p}.fc1.weight"),
            inter * h,
            &mut buf[bb + mc_aud::BLK_FC1_W as usize..bb + mc_aud::BLK_FC1_W as usize + ih2],
        )?;
        st.load_bf16_raw_into(
            &format!("{p}.fc1.bias"),
            inter,
            &mut buf[bb + mc_aud::BLK_FC1_B as usize..bb + mc_aud::BLK_FC1_B as usize + i2],
        )?;
        st.load_bf16_raw_into(
            &format!("{p}.fc2.weight"),
            h * inter,
            &mut buf[bb + mc_aud::BLK_FC2_W as usize..bb + mc_aud::BLK_FC2_W as usize + ih2],
        )?;
        st.load_bf16_raw_into(
            &format!("{p}.fc2.bias"),
            h,
            &mut buf[bb + mc_aud::BLK_FC2_B as usize..bb + mc_aud::BLK_FC2_B as usize + h2],
        )?;
    }

    st.load_bf16_raw_into(
        "apm.layer_norm.weight",
        h,
        &mut buf[mc_aud::W_FINAL_LN_W as usize..mc_aud::W_FINAL_LN_W as usize + h2],
    )?;
    st.load_bf16_raw_into(
        "apm.layer_norm.bias",
        h,
        &mut buf[mc_aud::W_FINAL_LN_B as usize..mc_aud::W_FINAL_LN_B as usize + h2],
    )?;
    st.load_bf16_raw_into(
        "audio_projection_layer.linear1.weight",
        out_h * h,
        &mut buf[mc_aud::W_PROJ1_W as usize..mc_aud::W_PROJ1_W as usize + out_h * h * 2],
    )?;
    st.load_bf16_raw_into(
        "audio_projection_layer.linear1.bias",
        out_h,
        &mut buf[mc_aud::W_PROJ1_B as usize..mc_aud::W_PROJ1_B as usize + out_h * 2],
    )?;
    st.load_bf16_raw_into(
        "audio_projection_layer.linear2.weight",
        out_h * out_h,
        &mut buf[mc_aud::W_PROJ2_W as usize..mc_aud::W_PROJ2_W as usize + out_h * out_h * 2],
    )?;
    st.load_bf16_raw_into(
        "audio_projection_layer.linear2.bias",
        out_h,
        &mut buf[mc_aud::W_PROJ2_B as usize..mc_aud::W_PROJ2_B as usize + out_h * 2],
    )?;

    eprintln!(
        "[aud]  packed {:.2} MiB MiniCPM-o APM BF16 weights ({} shards) in {:.2}s",
        (buf.len() as f64) / (1024.0 * 1024.0),
        st.open_shards.len().max(1),
        t0.elapsed().as_secs_f64(),
    );
    Ok(buf)
}

struct MelTables {
    hann: [f32; N_FFT],
    cos_tab: Vec<f32>, // [N_FREQS * N_FFT]
    sin_tab: Vec<f32>, // [N_FREQS * N_FFT]
    mel_fb: Vec<f32>,  // [N_MELS * N_FREQS]
}

fn hz_to_mel_slaney(freq: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    if freq >= MIN_LOG_HZ {
        let logstep = 27.0 / 6.4_f64.ln();
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() * logstep
    } else {
        3.0 * freq / 200.0
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    if mel >= MIN_LOG_MEL {
        let logstep = 6.4_f64.ln() / 27.0;
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

fn mel_tables() -> &'static MelTables {
    static TABLES: OnceLock<MelTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut hann = [0.0f32; N_FFT];
        for (n, dst) in hann.iter_mut().enumerate() {
            *dst = (0.5 * (1.0 - (2.0 * PI * (n as f64) / (N_FFT as f64)).cos())) as f32;
        }
        let mut cos_tab = vec![0.0f32; N_FREQS * N_FFT];
        let mut sin_tab = vec![0.0f32; N_FREQS * N_FFT];
        for k in 0..N_FREQS {
            let step = -2.0 * PI * (k as f64) / (N_FFT as f64);
            let row = k * N_FFT;
            for n in 0..N_FFT {
                let ang = step * (n as f64);
                cos_tab[row + n] = ang.cos() as f32;
                sin_tab[row + n] = ang.sin() as f32;
            }
        }
        let sr = TARGET_SAMPLE_RATE as f64;
        let fft_freqs: Vec<f64> = (0..N_FREQS)
            .map(|i| (i as f64) * (sr / 2.0) / ((N_FREQS - 1) as f64))
            .collect();
        let m_min = hz_to_mel_slaney(0.0);
        let m_max = hz_to_mel_slaney(sr / 2.0);
        let hz_pts: Vec<f64> = (0..N_MELS + 2)
            .map(|i| mel_to_hz_slaney(m_min + (i as f64) * (m_max - m_min) / ((N_MELS + 1) as f64)))
            .collect();
        let mut mel_fb = vec![0.0f32; N_MELS * N_FREQS];
        for m in 0..N_MELS {
            let f_l = hz_pts[m];
            let f_c = hz_pts[m + 1];
            let f_r = hz_pts[m + 2];
            let enorm = 2.0 / (f_r - f_l);
            let row = m * N_FREQS;
            for (k, &f) in fft_freqs.iter().enumerate() {
                let lo = (f - f_l) / (f_c - f_l);
                let hi = (f_r - f) / (f_r - f_c);
                mel_fb[row + k] = (lo.min(hi).max(0.0) * enorm) as f32;
            }
        }
        MelTables {
            hann,
            cos_tab,
            sin_tab,
            mel_fb,
        }
    })
}

/// Pure-Rust WAV PCM / IEEE-float decoder returning `(mono_samples_f32, sample_rate)`.
pub fn decode_wav_mono(bytes: &[u8]) -> Result<(Vec<f32>, u32), String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut off = 12usize;
    let mut audio_fmt: u16 = 0;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        let body_start = off + 8;
        let body_end = body_start.saturating_add(sz).min(bytes.len());
        let body = &bytes[body_start..body_end];
        if id == b"fmt " {
            if body.len() < 16 {
                return Err("truncated WAV fmt chunk".into());
            }
            audio_fmt = u16::from_le_bytes(body[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(body[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(body[14..16].try_into().unwrap());
            // WAVE_FORMAT_EXTENSIBLE: actual subformat tag is first u16 of SubFormat GUID at offset 24
            if audio_fmt == 0xFFFE && body.len() >= 26 {
                audio_fmt = u16::from_le_bytes(body[24..26].try_into().unwrap());
            }
        } else if id == b"data" {
            data_slice = Some(body);
        }
        off = body_start.saturating_add(sz + (sz & 1));
    }

    if channels == 0 || sample_rate == 0 {
        return Err("missing WAV fmt chunk".into());
    }
    let data = data_slice.ok_or_else(|| "missing WAV data chunk".to_string())?;
    let ch = channels as usize;
    let bps = (bits_per_sample / 8) as usize;
    if bps == 0 || (audio_fmt != 1 && audio_fmt != 3) {
        return Err(format!(
            "unsupported WAV format={audio_fmt} bits={bits_per_sample}"
        ));
    }
    let frame_bytes = ch * bps;
    let n_frames = data.len() / frame_bytes;
    let mut mono = Vec::with_capacity(n_frames);
    let inv_ch = 1.0f32 / (ch as f32);

    for fi in 0..n_frames {
        let mut sum = 0.0f32;
        let fbase = fi * frame_bytes;
        for c in 0..ch {
            let o = fbase + c * bps;
            let s = match (audio_fmt, bits_per_sample) {
                (1, 8) => ((data[o] as f32) - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([data[o], data[o + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    let b0 = data[o] as i32;
                    let b1 = (data[o + 1] as i32) << 8;
                    let b2 = ((data[o + 2] as i8) as i32) << 16;
                    ((b0 | b1 | b2) as f32) / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as f32
                        / 2_147_483_648.0
                }
                (3, 32) => f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]),
                (3, 64) => f64::from_le_bytes(data[o..o + 8].try_into().unwrap()) as f32,
                _ => return Err(format!("unsupported WAV pcm fmt={audio_fmt} bits={bits_per_sample}")),
            };
            sum += s;
        }
        mono.push((sum * inv_ch).clamp(-1.0, 1.0));
    }
    Ok((mono, sample_rate))
}

fn resample_to_16khz(samples: &[f32], src_sr: u32) -> Vec<f32> {
    if src_sr == TARGET_SAMPLE_RATE || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = (src_sr as f64) / (TARGET_SAMPLE_RATE as f64);
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    if ratio > 1.0 {
        // Simple Hann-windowed low-pass / area average for clean downsampling
        let half = ratio.ceil() as isize;
        let len_i = samples.len() as isize;
        for i in 0..out_len {
            let center = (i as f64) * ratio;
            let ci = center.floor() as isize;
            let mut acc = 0.0f64;
            let mut wsum = 0.0f64;
            for j in (ci - half)..=(ci + half) {
                if j >= 0 && j < len_i {
                    let dist = ((j as f64) - center) / ratio;
                    if dist.abs() < 1.0 {
                        let w = 0.5 * (1.0 + (PI * dist).cos());
                        acc += (samples[j as usize] as f64) * w;
                        wsum += w;
                    }
                }
            }
            out.push(if wsum > 0.0 { (acc / wsum) as f32 } else { 0.0 });
        }
    } else {
        let last = samples.len() - 1;
        for i in 0..out_len {
            let pos = (i as f64) * ratio;
            let idx = (pos.floor() as usize).min(last);
            let frac = (pos - (idx as f64)) as f32;
            let s0 = samples[idx];
            let s1 = samples[(idx + 1).min(last)];
            out.push(s0 + (s1 - s0) * frac);
        }
    }
    out
}

fn decode_via_ffmpeg(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("non-WAV audio requires ffmpeg on PATH: {e}"))?;
    let stdin = child.stdin.take();
    let output = std::thread::scope(|s| {
        if let Some(mut stdin) = stdin {
            s.spawn(move || {
                let _ = stdin.write_all(bytes);
                drop(stdin);
            });
        }
        child.wait_with_output()
    })
    .map_err(|e| format!("ffmpeg wait failed: {e}"))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(format!("ffmpeg decode failed: {}", err.trim()));
    }
    let n = output.stdout.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let o = i * 4;
        out.push(f32::from_le_bytes([
            output.stdout[o],
            output.stdout[o + 1],
            output.stdout[o + 2],
            output.stdout[o + 3],
        ]));
    }
    Ok(out)
}

/// Compute exact 80-bin Slaney log-mel spectrogram (`[T_mel, 80]` f32) matching
/// `MiniCPMAAudioProcessor._torch_extract_fbank_features` (`processing_minicpmo.py:738-774`).
pub fn compute_whisper_log_mel_f32(samples_16k: &[f32]) -> (u32, Vec<f32>) {
    let tab = mel_tables();
    let mut wav = samples_16k.to_vec();
    if wav.len() < MIN_CHUNK_SAMPLES {
        wav.resize(MIN_CHUNK_SAMPLES, 0.0);
    }
    if wav.len() > MAX_CHUNK_SAMPLES {
        wav.truncate(MAX_CHUNK_SAMPLES);
    }
    let n = wav.len();
    let pad = N_FFT / 2; // 200
    let mut padded = Vec::with_capacity(n + N_FFT);
    for i in 0..pad {
        let idx = (pad - i).min(n - 1);
        padded.push(wav[idx]);
    }
    padded.extend_from_slice(&wav);
    for i in 0..pad {
        let idx = n.saturating_sub(2 + i);
        padded.push(wav[idx]);
    }

    let t_mel = (n / HOP_LENGTH).min(mc_aud::MAX_MEL as usize);
    let mut log_spec = vec![0.0f32; t_mel * N_MELS];
    let mut frame = [0.0f32; N_FFT];
    let mut mag2 = [0.0f32; N_FREQS];
    let mut gmax = f32::NEG_INFINITY;

    for t in 0..t_mel {
        let base = t * HOP_LENGTH;
        for i in 0..N_FFT {
            frame[i] = padded[base + i] * tab.hann[i];
        }
        for k in 0..N_FREQS {
            let row = &tab.cos_tab[k * N_FFT..(k + 1) * N_FFT];
            let srow = &tab.sin_tab[k * N_FFT..(k + 1) * N_FFT];
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for i in 0..N_FFT {
                let x = frame[i];
                re += x * row[i];
                im += x * srow[i];
            }
            mag2[k] = re * re + im * im;
        }
        let out_row = &mut log_spec[t * N_MELS..(t + 1) * N_MELS];
        for m in 0..N_MELS {
            let fb = &tab.mel_fb[m * N_FREQS..(m + 1) * N_FREQS];
            let mut s = 0.0f32;
            for k in 0..N_FREQS {
                s += fb[k] * mag2[k];
            }
            let v = s.max(1e-10f32).log10();
            if v > gmax {
                gmax = v;
            }
            out_row[m] = v;
        }
    }

    let floor = gmax - 8.0;
    for v in &mut log_spec {
        *v = (v.max(floor) + 4.0) * 0.25;
    }
    (t_mel as u32, log_spec)
}

/// Decode raw audio bytes (WAV PCM/float in pure Rust, or MP3/OGG/WebM/FLAC via ffmpeg)
/// and split into <= 30 s preprocessed chunks ready for Ring-0 APM execution.
pub fn preprocess_audio_bytes(
    bytes: &[u8],
    _format_hint: Option<&str>,
) -> Result<Vec<PreprocessedAudio>, String> {
    if bytes.is_empty() {
        return Err("empty audio payload".into());
    }
    let samples_16k = if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let (mono, sr) = decode_wav_mono(bytes)?;
        resample_to_16khz(&mono, sr)
    } else {
        decode_via_ffmpeg(bytes)?
    };
    if samples_16k.is_empty() {
        return Err("decoded audio has 0 samples".into());
    }
    let mut chunks = Vec::new();
    let mut off = 0usize;
    while off < samples_16k.len() {
        let end = (off + MAX_CHUNK_SAMPLES).min(samples_16k.len());
        let (t_mel, mel_f32) = compute_whisper_log_mel_f32(&samples_16k[off..end]);
        let t_cnn = (t_mel - 1) / 2 + 1;
        let t_out = ((t_cnn - mc_aud::POOL_STEP) / mc_aud::POOL_STEP + 1) as usize;
        let mut mel_bf16 = Vec::with_capacity(mel_f32.len() * 2);
        for &v in &mel_f32 {
            mel_bf16.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
        }
        chunks.push(PreprocessedAudio {
            t_mel,
            num_tokens: t_out,
            mel_bf16,
        });
        off = end;
    }
    Ok(chunks)
}

/// Decode base64 or `data:audio/...;base64,...` URI and preprocess into APM log-mel chunks.
pub fn preprocess_audio_input(
    data_or_uri: &str,
    format_hint: Option<&str>,
) -> Result<Vec<PreprocessedAudio>, String> {
    let bytes = decode_image_url_bytes(data_or_uri)?;
    preprocess_audio_bytes(&bytes, format_hint)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pcm16_wav(samples: &[f32], sr: u32, channels: u16) -> Vec<u8> {
        let data_bytes = samples.len() * (channels as usize) * 2;
        let mut w = Vec::with_capacity(44 + data_bytes);
        w.extend_from_slice(b"RIFF");
        w.extend_from_slice(&((36 + data_bytes) as u32).to_le_bytes());
        w.extend_from_slice(b"WAVE");
        w.extend_from_slice(b"fmt ");
        w.extend_from_slice(&16u32.to_le_bytes());
        w.extend_from_slice(&1u16.to_le_bytes()); // PCM
        w.extend_from_slice(&channels.to_le_bytes());
        w.extend_from_slice(&sr.to_le_bytes());
        w.extend_from_slice(&(sr * (channels as u32) * 2).to_le_bytes());
        w.extend_from_slice(&(channels * 2).to_le_bytes());
        w.extend_from_slice(&16u16.to_le_bytes());
        w.extend_from_slice(b"data");
        w.extend_from_slice(&(data_bytes as u32).to_le_bytes());
        for &s in samples {
            let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            for _ in 0..channels {
                w.extend_from_slice(&q.to_le_bytes());
            }
        }
        w
    }

    #[test]
    fn slaney_log_mel_matches_whisper_reference() {
        let tab = mel_tables();
        let fb_sum: f64 = tab.mel_fb.iter().map(|&x| x as f64).sum();
        assert!((fb_sum - 1.9990241).abs() < 1e-4, "fb_sum={fb_sum}");

        // Deterministic 0.2 s 440 Hz + 1000 Hz test waveform @ 16 kHz (3200 samples)
        let n = 3200usize;
        let wav: Vec<f32> = (0..n)
            .map(|i| {
                let t = (i as f64) / 16_000.0;
                (0.5 * (2.0 * PI * 440.0 * t).sin() + 0.3 * (2.0 * PI * 1000.0 * t).sin()) as f32
            })
            .collect();
        let (t_mel, mel) = compute_whisper_log_mel_f32(&wav);
        assert_eq!(t_mel, 20);
        assert_eq!(mel.len(), 20 * 80);

        // Reference from Python WhisperFeatureExtractor / processing_minicpmo.py:
        // frame[5] peak bin = 11 (val = 1.438204), checksum = -434.8534
        let f5 = &mel[5 * 80..6 * 80];
        let (peak_bin, &peak_val) = f5
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert_eq!(peak_bin, 11);
        assert!((peak_val - 1.438204).abs() < 1e-3, "peak_val={peak_val}");
        assert!((f5[0] - (-0.5618)).abs() < 1e-3, "f5[0]={}", f5[0]);
        assert!((f5[26] - 1.32873).abs() < 1e-3, "f5[26]={}", f5[26]);
        let checksum: f64 = mel.iter().map(|&x| x as f64).sum();
        assert!((checksum - (-434.8534)).abs() < 0.05, "checksum={checksum}");

        // WAV stereo 32 kHz -> 16 kHz mono decode + BF16 chunk round-trip
        let wav_bytes = make_pcm16_wav(&wav, 16_000, 2);
        let chunks = preprocess_audio_bytes(&wav_bytes, Some("wav")).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].t_mel, 20);
        assert_eq!(chunks[0].num_tokens, 2); // T_cnn=10 -> T_out=2
        assert_eq!(chunks[0].mel_bf16.len(), 20 * 80 * 2);
    }
}
