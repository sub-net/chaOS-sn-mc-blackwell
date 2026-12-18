//! Clean-room Qwen4 `tiktoken.model` BPE tokenizer + chat template formatter.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use inference::ipc::EngineKind;

pub const TOK_ENDOFTEXT: u32 = 248_044;
pub const TOK_IM_START: u32 = 248_045;
pub const TOK_IM_END: u32 = 248_046;
pub const TOK_VISION_START: u32 = 248_053;
pub const TOK_VISION_END: u32 = 248_054;
pub const TOK_IMAGE_PAD: u32 = 248_056;
pub const TOK_TOOL_CALL_START: u32 = 248_058;
pub const TOK_TOOL_CALL_END: u32 = 248_059;
pub const TOK_THINK_START: u32 = 248_068;
pub const TOK_THINK_END: u32 = 248_069;

const SPECIAL_TOKENS: &[(&str, u32)] = &[
    ("<|endoftext|>", 248_044),
    ("<|im_start|>", 248_045),
    ("<|im_end|>", 248_046),
    ("<|object_ref_start|>", 248_047),
    ("<|object_ref_end|>", 248_048),
    ("<|box_start|>", 248_049),
    ("<|box_end|>", 248_050),
    ("<|quad_start|>", 248_051),
    ("<|quad_end|>", 248_052),
    ("<|vision_start|>", 248_053),
    ("<|vision_end|>", 248_054),
    ("<|vision_pad|>", 248_055),
    ("<|image_pad|>", 248_056),
    ("<|video_pad|>", 248_057),
    ("<tool_call>", 248_058),
    ("</tool_call>", 248_059),
    ("<|fim_prefix|>", 248_060),
    ("<|fim_middle|>", 248_061),
    ("<|fim_suffix|>", 248_062),
    ("<|fim_pad|>", 248_063),
    ("<|repo_name|>", 248_064),
    ("<|file_sep|>", 248_065),
    ("<tool_response>", 248_066),
    ("</tool_response>", 248_067),
    ("<think>", 248_068),
    ("</think>", 248_069),
    ("<|audio_start|>", 248_070),
    ("<|audio_end|>", 248_071),
    ("<tts_pad>", 248_072),
    ("<tts_text_bos>", 248_073),
];

pub struct Qwen4Tokenizer {
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
    special_dec: HashMap<u32, String>,
}

/// Decode standard or URL-safe base64, ignoring ASCII whitespace and stopping at padding.
pub(crate) fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let val = |c: u8| -> Result<u32, String> {
        match c {
            b'A'..=b'Z' => Ok((c - b'A') as u32),
            b'a'..=b'z' => Ok((c - b'a' + 26) as u32),
            b'0'..=b'9' => Ok((c - b'0' + 52) as u32),
            b'+' | b'-' => Ok(62),
            b'/' | b'_' => Ok(63),
            _ => Err(format!("invalid base64 byte {c}")),
        }
    };
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut it = input.bytes().filter(|b| !b.is_ascii_whitespace());
    while let Some(c0) = it.next() {
        if c0 == b'=' {
            break;
        }
        let v0 = val(c0)?;
        let Some(c1) = it.next() else {
            return Err("truncated base64 payload".into());
        };
        if c1 == b'=' {
            return Err("truncated base64 payload".into());
        }
        let v1 = val(c1)?;
        out.push(((v0 << 2) | (v1 >> 4)) as u8);
        let Some(c2) = it.next() else {
            break;
        };
        if c2 == b'=' {
            let _ = it.next();
            continue;
        }
        let v2 = val(c2)?;
        out.push((((v1 & 0xF) << 4) | (v2 >> 2)) as u8);
        let Some(c3) = it.next() else {
            break;
        };
        if c3 != b'=' {
            let v3 = val(c3)?;
            out.push((((v2 & 0x3) << 6) | v3) as u8);
        }
    }
    Ok(out)
}

impl Qwen4Tokenizer {
    pub fn from_tiktoken_file(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let reader = BufReader::new(f);
        let mut encoder = HashMap::with_capacity(260_000);
        let mut decoder: Vec<Vec<u8>> = Vec::with_capacity(248_100);

        for (lineno, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|e| format!("read {}: {e}", path.display()))?;
            let line = line.trim_end_matches(&['\r', '\n'][..]);
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split(' ');
            let b64 = parts
                .next()
                .ok_or_else(|| format!("line {}: missing b64", lineno + 1))?;
            let rank_str = parts
                .next()
                .ok_or_else(|| format!("line {}: missing rank", lineno + 1))?;
            let rank: u32 = rank_str
                .parse()
                .map_err(|e| format!("line {}: bad rank: {e}", lineno + 1))?;
            let bytes = base64_decode(b64)?;
            let idx = rank as usize;
            if idx >= decoder.len() {
                decoder.resize(idx + 1, Vec::new());
            }
            decoder[idx] = bytes.clone();
            encoder.insert(bytes, rank);
        }

        let mut special_dec = HashMap::new();
        for &(tok, id) in SPECIAL_TOKENS {
            special_dec.insert(id, tok.to_string());
        }

        Ok(Self {
            encoder,
            decoder,
            special_dec,
        })
    }

    pub fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        for chunk in pretokenize_chunks(text) {
            if let Some(&id) = self.encoder.get(chunk.as_bytes()) {
                out.push(id);
            } else {
                self.bpe_encode_bytes(chunk.as_bytes(), out);
            }
        }
    }

    fn bpe_encode_bytes(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if piece.len() == 1 {
            if let Some(&id) = self.encoder.get(piece) {
                out.push(id);
            }
            return;
        }

        // Standard tiktoken byte-pair merge loop: list of (start_idx, rank_of_pair_with_next).
        let mut parts: Vec<(usize, u32)> = (0..=piece.len()).map(|i| (i, u32::MAX)).collect();
        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 2 < parts.len() {
                let slice = &piece[parts[i].0..parts[i + 2].0];
                self.encoder.get(slice).copied().unwrap_or(u32::MAX)
            } else {
                u32::MAX
            }
        };
        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = get_rank(&parts, i);
        }

        while parts.len() > 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = 0usize;
            for (i, &(_, r)) in parts.iter().enumerate().take(parts.len() - 2) {
                if r < best_rank {
                    best_rank = r;
                    best_idx = i;
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            // Merge parts[best_idx] and parts[best_idx + 1]
            parts.remove(best_idx + 1);
            parts[best_idx].1 = get_rank(&parts, best_idx);
            if best_idx > 0 {
                parts[best_idx - 1].1 = get_rank(&parts, best_idx - 1);
            }
        }

        for i in 0..parts.len() - 1 {
            let slice = &piece[parts[i].0..parts[i + 1].0];
            if let Some(&id) = self.encoder.get(slice) {
                out.push(id);
            }
        }
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        if let Some(s) = self.special_dec.get(&id) {
            return s.as_bytes();
        }
        self.decoder
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        id == TOK_IM_END || id == TOK_ENDOFTEXT
    }

    /// Return the token ID of ASCII `'0'` if `'0'`..=`'9'` exist as 10 consecutive token IDs `d0..d0+10`.
    pub fn digit0_token_id(&self) -> Option<u32> {
        let d0 = *self.encoder.get(b"0".as_slice())?;
        for offset in 1u32..10 {
            let byte = b'0' + (offset as u8);
            let expected = d0.checked_add(offset)?;
            if self.encoder.get([byte].as_slice()).copied() != Some(expected) {
                return None;
            }
        }
        Some(d0)
    }

    /// Unified chat encoder for both text-only and multimodal OpenAI conversations.
    /// Emits exact `<|im_start|>`/`<|im_end|>` control tokens while encoding untrusted message
    /// bodies via `encode_ordinary` (blocking special-token/role injection and keeping text and
    /// multimodal prefixes byte-identical for GDDR7 prefix caching).
    pub fn encode_chat(
        &self,
        messages: &[(String, Vec<ChatPart>)],
        enable_thinking: bool,
        tools_json: &[String],
    ) -> (Vec<u32>, Vec<usize>) {
        let effort = if enable_thinking { "high" } else { "off" };
        let mut sys = String::with_capacity(256);
        sys.push_str("system\nReasoning effort is set to ");
        sys.push_str(effort);
        sys.push('.');
        if !tools_json.is_empty() {
            sys.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for tj in tools_json {
                sys.push_str(tj);
                sys.push('\n');
            }
            sys.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        }

        let mut tokens = Vec::with_capacity(256);
        tokens.push(TOK_IM_START);
        self.encode_ordinary(&sys, &mut tokens);
        if !tools_json.is_empty() {
            tokens.push(TOK_TOOL_CALL_START);
            self.encode_ordinary(
                "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
                &mut tokens,
            );
            tokens.push(TOK_TOOL_CALL_END);
        }
        tokens.push(TOK_IM_END);
        self.encode_ordinary("\n", &mut tokens);

        let mut image_starts = Vec::new();
        for (role, parts) in messages {
            let eff_role = if role == "system" || role == "developer" {
                "developer"
            } else {
                role.as_str()
            };
            tokens.push(TOK_IM_START);
            let mut role_hdr = String::with_capacity(eff_role.len() + 1);
            role_hdr.push_str(eff_role);
            role_hdr.push('\n');
            self.encode_ordinary(&role_hdr, &mut tokens);
            for part in parts {
                match part {
                    ChatPart::Text(t) => {
                        if !t.is_empty() {
                            self.encode_ordinary(t, &mut tokens);
                        }
                    }
                    ChatPart::Special(id) => tokens.push(*id),
                    ChatPart::ImageTokens { llm_h, llm_w } => {
                        tokens.push(TOK_VISION_START);
                        image_starts.push(tokens.len());
                        tokens.resize(tokens.len() + (*llm_h) * (*llm_w), TOK_IMAGE_PAD);
                        tokens.push(TOK_VISION_END);
                    }
                }
            }
            tokens.push(TOK_IM_END);
            self.encode_ordinary("\n", &mut tokens);
        }

        tokens.push(TOK_IM_START);
        self.encode_ordinary("assistant\n", &mut tokens);
        tokens.push(TOK_THINK_START);
        if !enable_thinking {
            tokens.push(TOK_THINK_END);
        }
        (tokens, image_starts)
    }
}

/// Chat prompt/response dialect for the active model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatDialect {
    Qwen4,
    MistralV7,
}

// Tekken v15 (Mistral 5 NemoChonk) control token IDs (0..1000).
pub const TEKKEN_BOS: u32 = 1;
pub const TEKKEN_EOS: u32 = 2;
pub const TEKKEN_INST_START: u32 = 3;
pub const TEKKEN_INST_END: u32 = 4;
pub const TEKKEN_TOOLS_START: u32 = 5;
pub const TEKKEN_TOOLS_END: u32 = 6;
pub const TEKKEN_TOOL_RESULTS_START: u32 = 7;
pub const TEKKEN_TOOL_RESULTS_END: u32 = 8;
pub const TEKKEN_TOOL_CALLS: u32 = 9;
pub const TEKKEN_IMG: u32 = 10;
pub const TEKKEN_IMG_BREAK: u32 = 12;
pub const TEKKEN_IMG_END: u32 = 13;
pub const TEKKEN_SYS_START: u32 = 17;
pub const TEKKEN_SYS_END: u32 = 18;
pub const TEKKEN_ARGS: u32 = 32;
pub const TEKKEN_THINK_START: u32 = 34;
pub const TEKKEN_THINK_END: u32 = 35;
pub const TEKKEN_SETTINGS_START: u32 = 36;
pub const TEKKEN_SETTINGS_END: u32 = 37;

pub struct TekkenTokenizer {
    num_special: u32,
    encoder: HashMap<Vec<u8>, u32>, // bytes -> raw BPE rank (0..261144); token_id = rank + num_special
    decoder: Vec<Vec<u8>>,          // indexed by token_id (0..262144)
    special_dec: HashMap<u32, String>,
}

impl TekkenTokenizer {
    pub fn from_tekken_json(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let root: serde_json::Value =
            serde_json::from_slice(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        let cfg = root
            .get("config")
            .ok_or_else(|| format!("{}: missing config object", path.display()))?;
        let num_special = cfg
            .get("default_num_special_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(1000) as u32;
        let vocab_size = cfg
            .get("default_vocab_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(262_144) as usize;

        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); vocab_size];
        let mut special_dec = HashMap::new();
        if let Some(arr) = root.get("special_tokens").and_then(|v| v.as_array()) {
            for item in arr {
                let rank = item.get("rank").and_then(|v| v.as_u64()).unwrap_or(u64::MAX) as u32;
                if let Some(s) = item.get("token_str").and_then(|v| v.as_str())
                    && (rank as usize) < vocab_size
                {
                    special_dec.insert(rank, s.to_string());
                    decoder[rank as usize] = s.as_bytes().to_vec();
                }
            }
        }

        let vocab_arr = root
            .get("vocab")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("{}: missing vocab array", path.display()))?;
        let mut encoder = HashMap::with_capacity(vocab_arr.len());
        for item in vocab_arr {
            let Some(rank) = item.get("rank").and_then(|v| v.as_u64()) else {
                continue;
            };
            let Some(b64) = item.get("token_bytes").and_then(|v| v.as_str()) else {
                continue;
            };
            let bytes = base64_decode(b64)?;
            let tid = (rank as usize) + (num_special as usize);
            if tid < vocab_size {
                decoder[tid] = bytes.clone();
                encoder.insert(bytes, rank as u32);
            }
        }

        Ok(Self {
            num_special,
            encoder,
            decoder,
            special_dec,
        })
    }

    pub fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        for chunk in pretokenize_tekken_chunks(text) {
            if let Some(&rank) = self.encoder.get(chunk.as_bytes()) {
                out.push(rank + self.num_special);
            } else {
                self.bpe_encode_bytes(chunk.as_bytes(), out);
            }
        }
    }

    fn bpe_encode_bytes(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if piece.len() == 1 {
            if let Some(&rank) = self.encoder.get(piece) {
                out.push(rank + self.num_special);
            }
            return;
        }
        let mut parts: Vec<(usize, u32)> = (0..=piece.len()).map(|i| (i, u32::MAX)).collect();
        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 2 < parts.len() {
                let slice = &piece[parts[i].0..parts[i + 2].0];
                self.encoder.get(slice).copied().unwrap_or(u32::MAX)
            } else {
                u32::MAX
            }
        };
        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = get_rank(&parts, i);
        }
        while parts.len() > 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = 0usize;
            for (i, &(_, r)) in parts.iter().enumerate().take(parts.len() - 2) {
                if r < best_rank {
                    best_rank = r;
                    best_idx = i;
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            parts.remove(best_idx + 1);
            parts[best_idx].1 = get_rank(&parts, best_idx);
            if best_idx > 0 {
                parts[best_idx - 1].1 = get_rank(&parts, best_idx - 1);
            }
        }
        for i in 0..parts.len() - 1 {
            let slice = &piece[parts[i].0..parts[i + 1].0];
            if let Some(&rank) = self.encoder.get(slice) {
                out.push(rank + self.num_special);
            }
        }
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        if let Some(s) = self.special_dec.get(&id) {
            return s.as_bytes();
        }
        self.decoder
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        id == TEKKEN_EOS
    }

    pub fn digit0_token_id(&self) -> Option<u32> {
        let r0 = *self.encoder.get(b"0".as_slice())?;
        for offset in 1u32..10 {
            let byte = b'0' + (offset as u8);
            let expected = r0.checked_add(offset)?;
            if self.encoder.get([byte].as_slice()).copied() != Some(expected) {
                return None;
            }
        }
        Some(r0 + self.num_special)
    }

    /// Tekken v15 chat encoder matching `mistralai/NemoChonk-Nano-95B-A7B-Preview`.
    pub fn encode_chat(
        &self,
        messages: &[(String, Vec<ChatPart>)],
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
        tools_json: &[String],
    ) -> (Vec<u32>, Vec<usize>) {
        let effort = match reasoning_effort {
            Some(e) if e.eq_ignore_ascii_case("low") => "low",
            Some(e) if e.eq_ignore_ascii_case("max") => "max",
            Some(e) if e.eq_ignore_ascii_case("high") => "high",
            _ if !enable_thinking => "low",
            _ => "high",
        };
        let mut tokens = Vec::with_capacity(256);
        let mut image_starts = Vec::new();
        tokens.push(TEKKEN_BOS);
        let mut first_user = true;

        for (role, parts) in messages {
            match role.as_str() {
                "system" | "developer" => {
                    tokens.push(TEKKEN_SYS_START);
                    for p in parts {
                        match p {
                            ChatPart::Text(t) if !t.is_empty() => self.encode_ordinary(t, &mut tokens),
                            ChatPart::Special(id) => tokens.push(*id),
                            _ => {}
                        }
                    }
                    tokens.push(TEKKEN_SYS_END);
                }
                "user" => {
                    if first_user {
                        if !tools_json.is_empty() {
                            tokens.push(TEKKEN_TOOLS_START);
                            let mut arr = String::from("[");
                            for (i, tj) in tools_json.iter().enumerate() {
                                if i > 0 {
                                    arr.push(',');
                                }
                                arr.push_str(tj);
                            }
                            arr.push(']');
                            self.encode_ordinary(&arr, &mut tokens);
                            tokens.push(TEKKEN_TOOLS_END);
                        }
                        tokens.push(TEKKEN_SETTINGS_START);
                        self.encode_ordinary(
                            &format!("{{\"reasoning_effort\":\"{effort}\"}}"),
                            &mut tokens,
                        );
                        tokens.push(TEKKEN_SETTINGS_END);
                        first_user = false;
                    }
                    tokens.push(TEKKEN_INST_START);
                    for p in parts {
                        match p {
                            ChatPart::Text(t) if !t.is_empty() => self.encode_ordinary(t, &mut tokens),
                            ChatPart::Special(id) => tokens.push(*id),
                            ChatPart::ImageTokens { llm_h, llm_w } => {
                                image_starts.push(tokens.len());
                                for r in 0..*llm_h {
                                    tokens.resize(tokens.len() + *llm_w, TEKKEN_IMG);
                                    tokens.push(if r + 1 < *llm_h {
                                        TEKKEN_IMG_BREAK
                                    } else {
                                        TEKKEN_IMG_END
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                    tokens.push(TEKKEN_INST_END);
                }
                "assistant" => {
                    for p in parts {
                        match p {
                            ChatPart::Text(t) if !t.is_empty() => self.encode_ordinary(t, &mut tokens),
                            ChatPart::Special(id) => tokens.push(*id),
                            _ => {}
                        }
                    }
                    tokens.push(TEKKEN_EOS);
                }
                "tool" => {
                    tokens.push(TEKKEN_TOOL_RESULTS_START);
                    for p in parts {
                        match p {
                            ChatPart::Text(t) if !t.is_empty() => self.encode_ordinary(t, &mut tokens),
                            ChatPart::Special(id) => tokens.push(*id),
                            _ => {}
                        }
                    }
                    tokens.push(TEKKEN_TOOL_RESULTS_END);
                }
                _ => {
                    tokens.push(TEKKEN_INST_START);
                    for p in parts {
                        if let ChatPart::Text(t) = p
                            && !t.is_empty()
                        {
                            self.encode_ordinary(t, &mut tokens);
                        }
                    }
                    tokens.push(TEKKEN_INST_END);
                }
            }
        }
        // Empty reasoning block skips thinking cleanly when `enable_thinking == false`.
        if !enable_thinking {
            tokens.push(TEKKEN_THINK_START);
            tokens.push(TEKKEN_THINK_END);
        }
        (tokens, image_starts)
    }
}

/// Multi-engine tokenizer facade (Qwen4 tiktoken + Mistral 5 Tekken v15).
pub enum Tokenizer {
    Qwen4(Qwen4Tokenizer),
    Tekken(TekkenTokenizer),
}

const QWEN4_STOP_TOKENS: &[u32] = &[TOK_IM_END, TOK_ENDOFTEXT];
const TEKKEN_STOP_TOKENS: &[u32] = &[TEKKEN_EOS];

impl Tokenizer {
    pub fn from_path(engine: EngineKind, path: &Path) -> Result<Self, String> {
        match engine {
            EngineKind::Qwen4 => Ok(Self::Qwen4(Qwen4Tokenizer::from_tiktoken_file(path)?)),
            EngineKind::NemoChonk => Ok(Self::Tekken(TekkenTokenizer::from_tekken_json(path)?)),
        }
    }

    #[inline]
    pub const fn dialect(&self) -> ChatDialect {
        match self {
            Self::Qwen4(_) => ChatDialect::Qwen4,
            Self::Tekken(_) => ChatDialect::MistralV7,
        }
    }

    #[inline]
    pub const fn starts_in_think(&self, enable_thinking: bool) -> bool {
        match self {
            // Qwen4 prompt ends with `<think>` when enabled; Mistral 5 emits `[THINK]` itself.
            Self::Qwen4(_) => enable_thinking,
            Self::Tekken(_) => false,
        }
    }

    #[inline]
    pub const fn eos_token_id(&self) -> u32 {
        match self {
            Self::Qwen4(_) => TOK_ENDOFTEXT,
            Self::Tekken(_) => TEKKEN_EOS,
        }
    }

    #[inline]
    pub const fn turn_boundary_token_id(&self) -> u32 {
        match self {
            Self::Qwen4(_) => TOK_IM_START,
            Self::Tekken(_) => TEKKEN_INST_START,
        }
    }

    #[inline]
    pub const fn think_start_token_id(&self) -> Option<u32> {
        match self {
            Self::Qwen4(_) => Some(TOK_THINK_START),
            Self::Tekken(_) => Some(TEKKEN_THINK_START),
        }
    }

    #[inline]
    pub const fn think_end_token_id(&self) -> Option<u32> {
        match self {
            Self::Qwen4(_) => Some(TOK_THINK_END),
            Self::Tekken(_) => Some(TEKKEN_THINK_END),
        }
    }

    #[inline]
    pub const fn stop_token_ids(&self) -> &'static [u32] {
        match self {
            Self::Qwen4(_) => QWEN4_STOP_TOKENS,
            Self::Tekken(_) => TEKKEN_STOP_TOKENS,
        }
    }

    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        match self {
            Self::Qwen4(t) => t.is_stop_token(id),
            Self::Tekken(t) => t.is_stop_token(id),
        }
    }

    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        match self {
            Self::Qwen4(t) => t.token_bytes(id),
            Self::Tekken(t) => t.token_bytes(id),
        }
    }

    #[inline]
    pub fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        match self {
            Self::Qwen4(t) => t.encode_ordinary(text, out),
            Self::Tekken(t) => t.encode_ordinary(text, out),
        }
    }

    #[inline]
    pub fn digit0_token_id(&self) -> Option<u32> {
        match self {
            Self::Qwen4(t) => t.digit0_token_id(),
            Self::Tekken(t) => t.digit0_token_id(),
        }
    }

    pub fn encode_chat(
        &self,
        messages: &[(String, Vec<ChatPart>)],
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
        tools_json: &[String],
    ) -> (Vec<u32>, Vec<usize>) {
        match self {
            Self::Qwen4(t) => t.encode_chat(messages, enable_thinking, tools_json),
            Self::Tekken(t) => t.encode_chat(messages, enable_thinking, reasoning_effort, tools_json),
        }
    }
}

pub enum ChatPart {
    Text(String),
    Special(u32),
    ImageTokens { llm_h: usize, llm_w: usize },
}

/// Streaming UTF-8 decoder that buffers incomplete multi-byte sequences across tokens.
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(16),
        }
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(valid) => {
                let out = valid.to_string();
                self.pending.clear();
                out
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                let mut out = String::new();
                if valid_up_to > 0 {
                    out.push_str(
                        std::str::from_utf8(&self.pending[..valid_up_to]).unwrap_or_default(),
                    );
                    self.pending.drain(..valid_up_to);
                }
                if let Some(bad_len) = err.error_len() {
                    out.push('\u{FFFD}');
                    self.pending.drain(..bad_len.min(self.pending.len()));
                }
                out
            }
        }
    }

    pub fn flush(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

/// Fast UTF-8 pre-tokenizer matching Qwen4/GPT-4 `pat_str`:
/// contractions | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+
fn pretokenize_chunks(s: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let rest = &s[i..];
        // 1. English contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if rest.starts_with('\'') {
            let lc = rest.as_bytes();
            let clen = if lc.len() >= 3
                && matches!(
                    (lc[1].to_ascii_lowercase(), lc[2].to_ascii_lowercase()),
                    (b'r', b'e') | (b'v', b'e') | (b'l', b'l')
                ) {
                3
            } else if lc.len() >= 2
                && matches!(
                    lc[1].to_ascii_lowercase(),
                    b's' | b't' | b'm' | b'd'
                ) {
                2
            } else {
                0
            };
            if clen > 0 {
                chunks.push(&s[i..i + clen]);
                i += clen;
                continue;
            }
        }

        let ch = rest.chars().next().unwrap();
        let ch_len = ch.len_utf8();

        // 2. Single digit (\p{N} — Qwen splits each digit individually!)
        if ch.is_numeric() {
            chunks.push(&s[i..i + ch_len]);
            i += ch_len;
            continue;
        }

        // 3. Optional non-\r\n/letter/digit prefix + letters (\p{L}+)
        if ch.is_alphabetic() {
            let start = i;
            i += ch_len;
            while i < s.len() {
                let c = s[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&s[start..i]);
            continue;
        }

        if ch != '\r'
            && ch != '\n'
            && let Some(next_c) = s[i + ch_len..].chars().next()
            && next_c.is_alphabetic()
        {
            let start = i;
            i += ch_len + next_c.len_utf8();
            while i < s.len() {
                let c = s[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&s[start..i]);
            continue;
        }

        // 4. Optional single space + non-whitespace/non-letter/non-digit punctuation + optional [\r\n]*
        if (ch == ' ' && s[i + 1..].chars().next().is_some_and(|c| !c.is_whitespace() && !c.is_alphanumeric()))
            || (!ch.is_whitespace() && !ch.is_alphanumeric())
        {
            let start = i;
            if ch == ' ' {
                i += 1;
            }
            while i < s.len() {
                let c = s[i..].chars().next().unwrap();
                if !c.is_whitespace() && !c.is_alphanumeric() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            while i < s.len() {
                let b = bytes[i];
                if b == b'\r' || b == b'\n' {
                    i += 1;
                } else {
                    break;
                }
            }
            chunks.push(&s[start..i]);
            continue;
        }

        // 5. Whitespace / newlines
        let start = i;
        while i < s.len() {
            let c = s[i..].chars().next().unwrap();
            if c == '\r' || c == '\n' {
                i += 1;
                while i < s.len() && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                    i += 1;
                }
                break;
            } else if c.is_whitespace() {
                // Keep last space attached to next word/punctuation if followed by non-whitespace
                let next_i = i + c.len_utf8();
                if next_i < s.len() && i > start {
                    let nc = s[next_i..].chars().next().unwrap();
                    if !nc.is_whitespace() {
                        break;
                    }
                }
                i = next_i;
            } else {
                break;
            }
        }
        if i == start {
            i += ch_len;
        }
        chunks.push(&s[start..i]);
    }
    chunks
}

/// Fast UTF-8 pre-tokenizer matching Tekken v15 `config.pattern`:
/// cased letter runs | right-aligned 3-digit numbers | punctuation+`[\r\n/]*` | whitespace.
fn pretokenize_tekken_chunks(s: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;

    let is_upper_like = |c: char| c.is_uppercase() || (!c.is_lowercase() && c.is_alphabetic());
    let is_lower_like = |c: char| c.is_lowercase() || (!c.is_uppercase() && c.is_alphabetic());

    while i < bytes.len() {
        let rest = &s[i..];
        let ch = rest.chars().next().unwrap();
        let ch_len = ch.len_utf8();

        // 1. Right-aligned 3-digit numeric runs: 12345 -> "12", "345"
        if ch.is_numeric() {
            let start = i;
            let mut end = i + ch_len;
            let mut dig_offsets = vec![start];
            while end < s.len() {
                let c = s[end..].chars().next().unwrap();
                if c.is_numeric() {
                    dig_offsets.push(end);
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            let n = dig_offsets.len();
            let first = match n % 3 {
                0 => 3,
                r => r,
            };
            let mut k = 0;
            while k < n {
                let step = if k == 0 { first } else { 3 };
                let s0 = dig_offsets[k];
                let s1 = if k + step < n { dig_offsets[k + step] } else { end };
                chunks.push(&s[s0..s1]);
                k += step;
            }
            i = end;
            continue;
        }

        // 2. Cased letter runs with optional 1 leading non-\r\n/letter/digit char
        let letter_start = if ch.is_alphabetic() {
            Some((i, i))
        } else if ch != '\r'
            && ch != '\n'
            && s[i + ch_len..].chars().next().is_some_and(|c| c.is_alphabetic())
        {
            Some((i, i + ch_len))
        } else {
            None
        };
        if let Some((start, mut cur)) = letter_start {
            // Consume leading uppercase-like chars
            let mut saw_upper = false;
            while cur < s.len() {
                let c = s[cur..].chars().next().unwrap();
                if c.is_uppercase() {
                    saw_upper = true;
                    cur += c.len_utf8();
                } else {
                    break;
                }
            }
            // Consume following lowercase/caseless letters
            let mut saw_lower = false;
            while cur < s.len() {
                let c = s[cur..].chars().next().unwrap();
                if is_lower_like(c) && !c.is_uppercase() {
                    saw_lower = true;
                    cur += c.len_utf8();
                } else {
                    break;
                }
            }
            if !saw_upper && !saw_lower {
                while cur < s.len() {
                    let c = s[cur..].chars().next().unwrap();
                    if is_upper_like(c) {
                        cur += c.len_utf8();
                    } else {
                        break;
                    }
                }
            }
            chunks.push(&s[start..cur]);
            i = cur;
            continue;
        }

        // 3. Optional single space + non-whitespace/non-alnum punctuation + [\r\n/]*
        if (ch == ' ' && s[i + 1..].chars().next().is_some_and(|c| !c.is_whitespace() && !c.is_alphanumeric()))
            || (!ch.is_whitespace() && !ch.is_alphanumeric())
        {
            let start = i;
            if ch == ' ' {
                i += 1;
            }
            while i < s.len() {
                let c = s[i..].chars().next().unwrap();
                if !c.is_whitespace() && !c.is_alphanumeric() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            while i < s.len() && matches!(bytes[i], b'\r' | b'\n' | b'/') {
                i += 1;
            }
            chunks.push(&s[start..i]);
            continue;
        }

        // 4. Whitespace / newlines
        let start = i;
        while i < s.len() {
            let c = s[i..].chars().next().unwrap();
            if c == '\r' || c == '\n' {
                i += 1;
                while i < s.len() && matches!(bytes[i], b'\r' | b'\n') {
                    i += 1;
                }
                break;
            } else if c.is_whitespace() {
                let next_i = i + c.len_utf8();
                if next_i < s.len() && i > start {
                    let nc = s[next_i..].chars().next().unwrap();
                    if !nc.is_whitespace() {
                        break;
                    }
                }
                i = next_i;
            } else {
                break;
            }
        }
        if i == start {
            i += ch_len;
        }
        chunks.push(&s[start..i]);
    }
    chunks
}

#[cfg(test)]
mod tekken_tests {
    use super::*;

    #[test]
    fn tekken_pretokenizer_splits_right3_numbers_and_cased_words() {
        assert_eq!(pretokenize_tekken_chunks("12345"), vec!["12", "345"]);
        assert_eq!(pretokenize_tekken_chunks("287663"), vec!["287", "663"]);
        assert_eq!(pretokenize_tekken_chunks("HelloWorld"), vec!["Hello", "World"]);
    }
}
