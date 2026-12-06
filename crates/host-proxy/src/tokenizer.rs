//! Clean-room Qwen4 `tiktoken.model` BPE tokenizer + chat template formatter.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const TOK_ENDOFTEXT: u32 = 248_044;
pub const TOK_IM_START: u32 = 248_045;
pub const TOK_IM_END: u32 = 248_046;
pub const TOK_VISION_START: u32 = 248_053;
pub const TOK_VISION_END: u32 = 248_054;
pub const TOK_IMAGE_PAD: u32 = 248_056;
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

fn b64_val(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn decode_base64(s: &str) -> Result<Vec<u8>, String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity((b.len() * 3) / 4);
    let mut i = 0;
    while i < b.len() {
        let v0 = b64_val(b[i]).ok_or_else(|| format!("bad b64 byte {}", b[i]))? as u32;
        let v1 = b64_val(*b.get(i + 1).ok_or("truncated b64")?)
            .ok_or("bad b64")? as u32;
        let c2 = *b.get(i + 2).unwrap_or(&b'=');
        let c3 = *b.get(i + 3).unwrap_or(&b'=');
        out.push(((v0 << 2) | (v1 >> 4)) as u8);
        if c2 != b'=' {
            let v2 = b64_val(c2).ok_or("bad b64")? as u32;
            out.push((((v1 & 0xF) << 4) | (v2 >> 2)) as u8);
            if c3 != b'=' {
                let v3 = b64_val(c3).ok_or("bad b64")? as u32;
                out.push((((v2 & 0x3) << 6) | v3) as u8);
            }
        }
        i += 4;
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
            let bytes = decode_base64(b64)?;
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

    /// Encode text with special token recognition + Qwen4 GPT-4-style pre-tokenization + BPE.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Find earliest matching special token.
            let mut earliest: Option<(usize, &str, u32)> = None;
            for &(tok, id) in SPECIAL_TOKENS {
                if let Some(pos) = rest.find(tok)
                    && earliest.is_none_or(|(bp, _, _)| pos < bp)
                {
                    earliest = Some((pos, tok, id));
                }
            }
            if let Some((pos, tok, id)) = earliest {
                if pos > 0 {
                    self.encode_ordinary(&rest[..pos], &mut out);
                }
                out.push(id);
                rest = &rest[pos + tok.len()..];
            } else {
                self.encode_ordinary(rest, &mut out);
                break;
            }
        }
        out
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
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

    /// Format OpenAI chat messages using Qwen4's exact `<|im_start|>` template
    /// (including `Reasoning effort is set to ...` system preamble and optional `# Tools` XML).
    pub fn format_chat_prompt(
        &self,
        messages: &[(String, String)],
        enable_thinking: bool,
        tools_json: &[String],
    ) -> String {
        let effort = if enable_thinking { "high" } else { "off" };
        let mut s = String::new();
        s.push_str("<|im_start|>system\nReasoning effort is set to ");
        s.push_str(effort);
        s.push('.');
        if !tools_json.is_empty() {
            s.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for tj in tools_json {
                s.push_str(tj);
                s.push('\n');
            }
            s.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        }
        s.push_str("<|im_end|>\n");

        for (role, content) in messages {
            if role == "system" || role == "developer" {
                s.push_str("<|im_start|>developer\n");
                s.push_str(content);
                s.push_str("<|im_end|>\n");
            } else {
                s.push_str("<|im_start|>");
                s.push_str(role);
                s.push('\n');
                s.push_str(content);
                s.push_str("<|im_end|>\n");
            }
        }
        s.push_str("<|im_start|>assistant\n<think>");
        if !enable_thinking {
            s.push_str("</think>");
        }
        s
    }

    /// Encode a multimodal OpenAI conversation where each message holds a sequence of
    /// text segments and pre-encoded image token counts (`Some(n_img_tokens)`), emitting
    /// exact `<|vision_start|><|image_pad|>×N<|vision_end|>` token spans and returning
    /// `(prompt_tokens, image_start_indices)`.
    pub fn encode_multimodal_chat(
        &self,
        messages: &[(String, Vec<ChatPart>)],
        enable_thinking: bool,
        tools_json: &[String],
    ) -> (Vec<u32>, Vec<usize>) {
        let effort = if enable_thinking { "high" } else { "off" };
        let mut sys = String::new();
        sys.push_str("<|im_start|>system\nReasoning effort is set to ");
        sys.push_str(effort);
        sys.push('.');
        if !tools_json.is_empty() {
            sys.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for tj in tools_json {
                sys.push_str(tj);
                sys.push('\n');
            }
            sys.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        }
        sys.push_str("<|im_end|>\n");

        let mut tokens = self.encode(&sys);
        let mut image_starts = Vec::new();

        for (role, parts) in messages {
            let eff_role = if role == "system" || role == "developer" {
                "developer"
            } else {
                role.as_str()
            };
            tokens.extend(self.encode(&format!("<|im_start|>{eff_role}\n")));
            for part in parts {
                match part {
                    ChatPart::Text(t) => {
                        if !t.is_empty() {
                            self.encode_ordinary(t, &mut tokens);
                        }
                    }
                    ChatPart::ImageTokens(n_tok) => {
                        tokens.push(TOK_VISION_START);
                        image_starts.push(tokens.len());
                        tokens.resize(tokens.len() + *n_tok, TOK_IMAGE_PAD);
                        tokens.push(TOK_VISION_END);
                    }
                }
            }
            tokens.extend(self.encode("<|im_end|>\n"));
        }

        let tail = if enable_thinking {
            "<|im_start|>assistant\n<think>"
        } else {
            "<|im_start|>assistant\n<think></think>"
        };
        tokens.extend(self.encode(tail));
        (tokens, image_starts)
    }
}

pub enum ChatPart {
    Text(String),
    ImageTokens(usize),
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
