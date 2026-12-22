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
                    ChatPart::Text(t) | ChatPart::EscapedText(t) => {
                        if !t.is_empty() {
                            self.encode_ordinary(t, &mut tokens);
                        }
                    }
                    ChatPart::Special(id) => tokens.push(*id),
                    ChatPart::ToolName(_) => {}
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
    MuseGlimmer,
}

// Muse Glimmer 1.5 special control token IDs (200,000..202,048).
pub const GLIMMER_BOS: u32 = 200_000;
pub const GLIMMER_EOS: u32 = 200_001;
pub const GLIMMER_EOM: u32 = 200_007;
pub const GLIMMER_EOT: u32 = 200_008;
pub const GLIMMER_START: u32 = 200_022;
pub const GLIMMER_MESSAGE: u32 = 200_023;
pub const GLIMMER_IMAGE_START: u32 = 200_080;
pub const GLIMMER_IMAGE_END: u32 = 200_081;
pub const GLIMMER_PATCH: u32 = 200_092;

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
                            ChatPart::Text(t) | ChatPart::EscapedText(t) if !t.is_empty() => {
                                self.encode_ordinary(t, &mut tokens)
                            }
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
                            ChatPart::Text(t) | ChatPart::EscapedText(t) if !t.is_empty() => {
                                self.encode_ordinary(t, &mut tokens)
                            }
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
                            ChatPart::Text(t) | ChatPart::EscapedText(t) if !t.is_empty() => {
                                self.encode_ordinary(t, &mut tokens)
                            }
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
                            ChatPart::Text(t) | ChatPart::EscapedText(t) if !t.is_empty() => {
                                self.encode_ordinary(t, &mut tokens)
                            }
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

/// GPT-2 ByteLevel `bytes_to_unicode` reverse mapping (`char -> u8`).
fn build_gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b);
        }
    }
    map
}

fn decode_gpt2_piece(s: &str, u2b: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        if let Some(&b) = u2b.get(&ch) {
            out.push(b);
        } else {
            let mut tmp = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
        }
    }
    out
}

/// Clean-room Muse Glimmer 1.5 GPT-2 ByteLevel BPE tokenizer (`tokenizer.json`, 202,048 vocab).
pub struct GlimmerTokenizer {
    byte_to_id: [u32; 256],
    piece_to_id: HashMap<Vec<u8>, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>, // (a, b) -> (rank, merged_id)
    decoder: Vec<Vec<u8>>,
    special_dec: HashMap<u32, String>,
}

impl GlimmerTokenizer {
    pub fn from_tokenizer_json(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let root: serde_json::Value =
            serde_json::from_slice(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        let u2b = build_gpt2_unicode_to_byte();

        let model = root
            .get("model")
            .ok_or_else(|| format!("{}: missing model object", path.display()))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| format!("{}: missing model.vocab", path.display()))?;

        let mut max_id = 202_047usize;
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(|v| v.as_u64()) {
                    max_id = max_id.max(id as usize);
                }
            }
        }
        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); max_id + 1];
        let mut piece_to_id: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_obj.len());
        let mut str_to_id: HashMap<String, u32> = HashMap::with_capacity(vocab_obj.len());
        let mut byte_to_id = [0u32; 256];

        for (tok_str, id_val) in vocab_obj {
            let Some(id_u64) = id_val.as_u64() else {
                continue;
            };
            let id = id_u64 as u32;
            let bytes = decode_gpt2_piece(tok_str, &u2b);
            if bytes.len() == 1 {
                byte_to_id[bytes[0] as usize] = id;
            }
            if (id as usize) < decoder.len() {
                decoder[id as usize] = bytes.clone();
            }
            piece_to_id.insert(bytes, id);
            str_to_id.insert(tok_str.clone(), id);
        }

        let mut special_dec = HashMap::new();
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in arr {
                let Some(id_u64) = item.get("id").and_then(|v| v.as_u64()) else {
                    continue;
                };
                let Some(content) = item.get("content").and_then(|v| v.as_str()) else {
                    continue;
                };
                let id = id_u64 as u32;
                special_dec.insert(id, content.to_string());
                if (id as usize) < decoder.len() && decoder[id as usize].is_empty() {
                    decoder[id as usize] = content.as_bytes().to_vec();
                }
            }
        }

        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("{}: missing model.merges", path.display()))?;
        let mut merges: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(merges_arr.len());
        for (rank, entry) in merges_arr.iter().enumerate() {
            let (a_str, b_str) = if let Some(s) = entry.as_str() {
                let Some((a, b)) = s.split_once(' ') else {
                    continue;
                };
                (a, b)
            } else if let Some(pair) = entry.as_array()
                && pair.len() == 2
                && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
            {
                (a, b)
            } else {
                continue;
            };
            if let (Some(&a_id), Some(&b_id)) = (str_to_id.get(a_str), str_to_id.get(b_str)) {
                let mut merged = String::with_capacity(a_str.len() + b_str.len());
                merged.push_str(a_str);
                merged.push_str(b_str);
                if let Some(&m_id) = str_to_id.get(&merged) {
                    merges.insert((a_id, b_id), (rank as u32, m_id));
                }
            }
        }

        Ok(Self {
            byte_to_id,
            piece_to_id,
            merges,
            decoder,
            special_dec,
        })
    }

    pub fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        for chunk in pretokenize_glimmer_chunks(text) {
            if let Some(&id) = self.piece_to_id.get(chunk.as_bytes()) {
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
        let mut ids: Vec<u32> = piece.iter().map(|&b| self.byte_to_id[b as usize]).collect();
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pos = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[i + 1]))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pos = i;
                    best_merged = merged;
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            ids[best_pos] = best_merged;
            ids.remove(best_pos + 1);
        }
        out.extend_from_slice(&ids);
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        if self.special_dec.contains_key(&id) {
            return &[];
        }
        self.decoder.get(id as usize).map(|v| v.as_slice()).unwrap_or(&[])
    }

    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        id == GLIMMER_EOT || id == GLIMMER_EOS
    }

    pub fn digit0_token_id(&self) -> Option<u32> {
        self.piece_to_id.get(b"0".as_slice()).copied()
    }

    fn push_escaped_text(&self, text: &str, out: &mut Vec<u32>) {
        let escaped = text
            .replace("<|", "< |")
            .replace("<image>", "< image>")
            .replace("<video>", "< video>");
        self.encode_ordinary(&escaped, out);
    }

    fn render_tool_defs_text(tools_json: &[String]) -> (String, Vec<String>) {
        let mut out = String::new();
        out.push_str(
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
             You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
             <atem:function_calls>\n\
             <atem:invoke name=\"$FUNCTION_NAME\">\n\
             <atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n\
             ...\n\
             </atem:invoke>\n\
             </atem:function_calls>\n\n\
             String and scalar parameters should be specified as is, while lists and objects should use JSON format. \
             Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
             Here are the functions available in JSONSchema format:\n\
             // Tool metadata\n\
             {\"name\": \"\", \"description\": \"\"}\n\
             // Function schemas",
        );
        let mut names = Vec::new();
        for tj in tools_json {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(tj) else {
                continue;
            };
            let f = v.get("function").unwrap_or(&v);
            let name = f.get("name").and_then(|s| s.as_str()).unwrap_or("");
            if name.is_empty() {
                continue;
            }
            names.push(name.to_string());
            let desc = f.get("description").and_then(|s| s.as_str()).unwrap_or("");
            let mut params = f
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}}));
            if let Some(obj) = params.as_object_mut() {
                if obj.is_empty() {
                    obj.insert("type".into(), serde_json::json!("object"));
                    obj.insert("properties".into(), serde_json::json!({}));
                }
                if !obj.contains_key("additionalProperties") {
                    obj.insert("additionalProperties".into(), serde_json::json!(false));
                }
            }
            let name_j = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".into());
            let desc_j = serde_json::to_string(desc).unwrap_or_else(|_| "\"\"".into());
            let params_j = serde_json::to_string(&params).unwrap_or_else(|_| "{}".into());
            out.push_str(&format!(
                "\n{{\"name\": {name_j}, \"description\": {desc_j}, \"parameters\": {params_j}}}"
            ));
        }
        out.push_str(
            "\n\nTool Use Constraints:\n\
             You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
        );
        (out, names)
    }

    /// Encode OpenAI chat messages using Meta Muse Glimmer 1.5 `chat_template.jinja`.
    pub fn encode_chat(
        &self,
        messages: &[(String, Vec<ChatPart>)],
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
        current_date: Option<&str>,
        tools_json: &[String],
    ) -> (Vec<u32>, Vec<usize>) {
        let mut tokens = Vec::with_capacity(512);
        let mut image_starts = Vec::new();
        tokens.push(GLIMMER_BOS);

        let effort_strength: u32 = match reasoning_effort.map(|s| s.to_ascii_lowercase()).as_deref()
        {
            Some("low") | Some("none") | Some("off") => 8,
            Some("medium") => 32,
            Some("high") => 256,
            Some("xhigh") => 512,
            _ => if enable_thinking { 256 } else { 8 },
        };

        let mut sys_instructions = String::new();
        let mut rest_start = 0usize;
        if let Some((role, parts)) = messages.first()
            && (role == "system" || role == "developer")
        {
            for p in parts {
                if let ChatPart::Text(t) = p {
                    sys_instructions.push_str(t);
                }
            }
            rest_start = 1;
        }

        let date_line = if let Some(d) = current_date.filter(|s| !s.trim().is_empty()) {
            format!("Current date: {}.", d.trim())
        } else {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            // Howard Hinnant civil-from-days (UTC YYYY-MM-DD).
            let z = secs.div_euclid(86_400) + 719_468;
            let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
            let doe = (z - era * 146_097) as u64;
            let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
            let y = (yoe as i64) + era * 400;
            let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
            let mp = (5 * doy + 2) / 153;
            let d = doy - (153 * mp + 2) / 5 + 1;
            let m = if mp < 10 { mp + 3 } else { mp - 9 };
            let y = if m <= 2 { y + 1 } else { y };
            format!("Current date: {y:04}-{m:02}-{d:02}.")
        };
        let mut sys_parts: Vec<String> = vec![
            "You are an open source large language model trained by Meta Superintelligence Labs"
                .into(),
            "Knowledge cutoff: 2026-02-28.".into(),
            date_line,
        ];
        if !sys_instructions.is_empty() {
            sys_parts.push(
                sys_instructions
                    .replace("Reasoning effort", "Reasoning strength")
                    .replace("Reasoning Effort", "Reasoning Strength")
                    .replace("reasoning effort", "reasoning strength")
                    .replace("REASONING EFFORT", "REASONING STRENGTH"),
            );
        }
        let mut tool_names = Vec::new();
        if !tools_json.is_empty() {
            let (defs, names) = Self::render_tool_defs_text(tools_json);
            sys_parts.push(defs);
            tool_names = names;
        }
        if !sys_instructions.to_ascii_lowercase().contains("reasoning strength:") {
            sys_parts.push(format!("Reasoning strength: {effort_strength}."));
        }
        let mut recipients = String::from(
            "Use the appropriate recipient for each message:\n\n\
             - \"self\": private reasoning and tool planning.\n\
             - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
        );
        let mut valid_list = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
        if let Some(first_tool) = tool_names.first() {
            recipients.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
            valid_list.push(format!("\"[func_name] (e.g., {first_tool})\""));
        }
        recipients.push_str(
            "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
             # Valid recipients: ",
        );
        valid_list.push("\"user\"".to_string());
        recipients.push_str(&valid_list.join(", "));
        recipients.push('.');
        sys_parts.push(recipients);

        tokens.push(GLIMMER_START);
        self.encode_ordinary("system", &mut tokens);
        tokens.push(GLIMMER_MESSAGE);
        self.push_escaped_text(&sys_parts.join("\n\n"), &mut tokens);
        tokens.push(GLIMMER_EOT);

        for (role, parts) in &messages[rest_start..] {
            match role.as_str() {
                "system" | "developer" => {
                    tokens.push(GLIMMER_START);
                    self.encode_ordinary(role, &mut tokens);
                    tokens.push(GLIMMER_MESSAGE);
                    for p in parts {
                        if let ChatPart::Text(t) = p {
                            self.push_escaped_text(t, &mut tokens);
                        }
                    }
                    tokens.push(GLIMMER_EOT);
                }
                "user" => {
                    tokens.push(GLIMMER_START);
                    self.encode_ordinary("user", &mut tokens);
                    tokens.push(GLIMMER_MESSAGE);
                    for p in parts {
                        match p {
                            ChatPart::Text(t) | ChatPart::EscapedText(t) => {
                                self.push_escaped_text(t, &mut tokens)
                            }
                            ChatPart::Special(id) => tokens.push(*id),
                            ChatPart::ImageTokens { llm_h, llm_w } => {
                                tokens.push(GLIMMER_IMAGE_START);
                                image_starts.push(tokens.len());
                                tokens.resize(tokens.len() + llm_h * llm_w, GLIMMER_PATCH);
                                tokens.push(GLIMMER_IMAGE_END);
                            }
                            ChatPart::ToolName(_) => {}
                        }
                    }
                    tokens.push(GLIMMER_EOT);
                }
                "tool" => {
                    let tname = parts
                        .iter()
                        .find_map(|p| match p {
                            ChatPart::ToolName(n) if !n.is_empty() => Some(n.as_str()),
                            _ => None,
                        })
                        .unwrap_or("tool");
                    let hdr_name = esc_glimmer_header(tname);
                    let attr_name = esc_glimmer_attr(tname);
                    tokens.push(GLIMMER_START);
                    self.encode_ordinary(&format!("tool {hdr_name}"), &mut tokens);
                    tokens.push(GLIMMER_MESSAGE);
                    self.encode_ordinary(
                        &format!("<tool_output name=\"{attr_name}\">\n"),
                        &mut tokens,
                    );
                    for p in parts {
                        if let ChatPart::Text(t) | ChatPart::EscapedText(t) = p {
                            self.push_escaped_text(t, &mut tokens);
                        }
                    }
                    self.encode_ordinary("\n</tool_output>", &mut tokens);
                    tokens.push(GLIMMER_EOT);
                }
                "assistant" => {
                    // Check if assistant parts already contain explicit `<|start|>` / `<|eom|>` / `<|eot|>` structure
                    let has_special = parts.iter().any(|p| matches!(p, ChatPart::Special(_)));
                    if has_special {
                        for p in parts {
                            match p {
                                ChatPart::Special(id) => tokens.push(*id),
                                ChatPart::Text(t) => self.encode_ordinary(t, &mut tokens),
                                ChatPart::EscapedText(t) => self.push_escaped_text(t, &mut tokens),
                                ChatPart::ImageTokens { .. } | ChatPart::ToolName(_) => {}
                            }
                        }
                        if !matches!(tokens.last().copied(), Some(GLIMMER_EOT | GLIMMER_EOM)) {
                            tokens.push(GLIMMER_EOT);
                        }
                    } else {
                        tokens.push(GLIMMER_START);
                        self.encode_ordinary("assistant to=user", &mut tokens);
                        tokens.push(GLIMMER_MESSAGE);
                        for p in parts {
                            if let ChatPart::Text(t) | ChatPart::EscapedText(t) = p {
                                self.push_escaped_text(t, &mut tokens);
                            }
                        }
                        tokens.push(GLIMMER_EOT);
                    }
                }
                _ => {
                    tokens.push(GLIMMER_START);
                    self.encode_ordinary(role, &mut tokens);
                    tokens.push(GLIMMER_MESSAGE);
                    for p in parts {
                        if let ChatPart::Text(t) = p {
                            self.push_escaped_text(t, &mut tokens);
                        }
                    }
                    tokens.push(GLIMMER_EOT);
                }
            }
        }

        // Generation prompt: `<|start|>assistant` (prefill ` to=user<|message|>` only when
        // thinking is disabled AND no tools are offered — otherwise locking `to=user` blocks tool calls!).
        tokens.push(GLIMMER_START);
        if enable_thinking || !tool_names.is_empty() {
            self.encode_ordinary("assistant", &mut tokens);
        } else {
            self.encode_ordinary("assistant to=user", &mut tokens);
            tokens.push(GLIMMER_MESSAGE);
        }

        (tokens, image_starts)
    }
}

/// Pretokenizer matching Muse Glimmer 1.5 `o200k` regex (`\p{N}{1,3}`, word-attached contractions).
fn pretokenize_glimmer_chunks(s: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;

    let match_contraction = |rest: &str| -> usize {
        if !rest.starts_with('\'') {
            return 0;
        }
        let lc = rest.as_bytes();
        if lc.len() >= 3
            && matches!(
                (lc[1].to_ascii_lowercase(), lc[2].to_ascii_lowercase()),
                (b'r', b'e') | (b'v', b'e') | (b'l', b'l')
            )
        {
            3
        } else if lc.len() >= 2
            && matches!(lc[1].to_ascii_lowercase(), b's' | b't' | b'm' | b'd')
        {
            2
        } else {
            0
        }
    };

    while i < bytes.len() {
        let rest = &s[i..];
        let ch = rest.chars().next().unwrap();
        let ch_len = ch.len_utf8();

        // 1. 1..=3 consecutive digits (\p{N}{1,3})
        if ch.is_numeric() {
            let start = i;
            let mut count = 1;
            i += ch_len;
            while i < s.len() && count < 3 {
                let c = s[i..].chars().next().unwrap();
                if c.is_numeric() {
                    i += c.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            chunks.push(&s[start..i]);
            continue;
        }

        // 2. Letters (+ optional English contraction)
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
            i += match_contraction(&s[i..]);
            chunks.push(&s[start..i]);
            continue;
        }

        // 3. Optional non-\r\n/letter/digit prefix + letters (+ optional contraction)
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
            i += match_contraction(&s[i..]);
            chunks.push(&s[start..i]);
            continue;
        }

        // 4. Optional single space + non-ws/letter/digit punctuation + trailing [\r\n/]*
        if ch == ' '
            && let Some(next_c) = s[i + ch_len..].chars().next()
            && !next_c.is_whitespace()
            && !next_c.is_alphabetic()
            && !next_c.is_numeric()
        {
            let start = i;
            i += ch_len + next_c.len_utf8();
            while i < s.len() {
                let c = s[i..].chars().next().unwrap();
                if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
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
        if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
            let start = i;
            i += ch_len;
            while i < s.len() {
                let c = s[i..].chars().next().unwrap();
                if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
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

        // 5. Whitespace / newlines
        let start = i;
        let mut last_nl = None;
        while i < s.len() {
            let c = s[i..].chars().next().unwrap();
            if !c.is_whitespace() {
                break;
            }
            i += c.len_utf8();
            if c == '\r' || c == '\n' {
                last_nl = Some(i);
            }
        }
        if let Some(nl_end) = last_nl {
            chunks.push(&s[start..nl_end]);
            i = nl_end;
        } else if i < s.len() && i - start > 1 {
            // \s+(?!\S): leave last space attached to next word/punctuation
            let prev = s[start..i].char_indices().next_back().map(|(p, _)| start + p).unwrap_or(start);
            if prev > start {
                chunks.push(&s[start..prev]);
                i = prev;
            } else {
                chunks.push(&s[start..i]);
            }
        } else {
            chunks.push(&s[start..i]);
        }
    }
    chunks
}

/// Multi-engine tokenizer facade (Qwen4 tiktoken + Mistral 5 Tekken v15 + Muse Glimmer 1.5 BPE).
pub enum Tokenizer {
    Qwen4(Qwen4Tokenizer),
    Tekken(TekkenTokenizer),
    Glimmer(GlimmerTokenizer),
}

const QWEN4_STOP_TOKENS: &[u32] = &[TOK_IM_END, TOK_ENDOFTEXT];
const TEKKEN_STOP_TOKENS: &[u32] = &[TEKKEN_EOS];
const GLIMMER_STOP_TOKENS: &[u32] = &[GLIMMER_EOT, GLIMMER_EOS];

impl Tokenizer {
    pub fn from_path(engine: EngineKind, path: &Path) -> Result<Self, String> {
        match engine {
            EngineKind::Qwen4 => Ok(Self::Qwen4(Qwen4Tokenizer::from_tiktoken_file(path)?)),
            EngineKind::NemoChonk => Ok(Self::Tekken(TekkenTokenizer::from_tekken_json(path)?)),
            EngineKind::Glimmer => Ok(Self::Glimmer(GlimmerTokenizer::from_tokenizer_json(path)?)),
        }
    }

    #[inline]
    pub const fn dialect(&self) -> ChatDialect {
        match self {
            Self::Qwen4(_) => ChatDialect::Qwen4,
            Self::Tekken(_) => ChatDialect::MistralV7,
            Self::Glimmer(_) => ChatDialect::MuseGlimmer,
        }
    }

    #[inline]
    pub const fn starts_in_think(&self, enable_thinking: bool) -> bool {
        match self {
            // Qwen4 prompt ends with `<think>` when enabled; Mistral 5 & Glimmer emit their own tags.
            Self::Qwen4(_) => enable_thinking,
            Self::Tekken(_) | Self::Glimmer(_) => false,
        }
    }

    #[inline]
    pub const fn eos_token_id(&self) -> u32 {
        match self {
            Self::Qwen4(_) => TOK_ENDOFTEXT,
            Self::Tekken(_) => TEKKEN_EOS,
            Self::Glimmer(_) => GLIMMER_EOT,
        }
    }

    #[inline]
    pub const fn turn_boundary_token_id(&self) -> u32 {
        match self {
            Self::Qwen4(_) => TOK_IM_START,
            Self::Tekken(_) => TEKKEN_INST_START,
            Self::Glimmer(_) => GLIMMER_START,
        }
    }

    #[inline]
    pub const fn think_start_token_id(&self) -> Option<u32> {
        match self {
            Self::Qwen4(_) => Some(TOK_THINK_START),
            Self::Tekken(_) => Some(TEKKEN_THINK_START),
            Self::Glimmer(_) => None,
        }
    }

    #[inline]
    pub const fn think_end_token_id(&self) -> Option<u32> {
        match self {
            Self::Qwen4(_) => Some(TOK_THINK_END),
            Self::Tekken(_) => Some(TEKKEN_THINK_END),
            Self::Glimmer(_) => None,
        }
    }

    #[inline]
    pub const fn stop_token_ids(&self) -> &'static [u32] {
        match self {
            Self::Qwen4(_) => QWEN4_STOP_TOKENS,
            Self::Tekken(_) => TEKKEN_STOP_TOKENS,
            Self::Glimmer(_) => GLIMMER_STOP_TOKENS,
        }
    }

    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        match self {
            Self::Qwen4(t) => t.is_stop_token(id),
            Self::Tekken(t) => t.is_stop_token(id),
            Self::Glimmer(t) => t.is_stop_token(id),
        }
    }

    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        match self {
            Self::Qwen4(t) => t.token_bytes(id),
            Self::Tekken(t) => t.token_bytes(id),
            Self::Glimmer(t) => t.token_bytes(id),
        }
    }

    #[inline]
    pub fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        match self {
            Self::Qwen4(t) => t.encode_ordinary(text, out),
            Self::Tekken(t) => t.encode_ordinary(text, out),
            Self::Glimmer(t) => t.encode_ordinary(text, out),
        }
    }

    #[inline]
    pub fn digit0_token_id(&self) -> Option<u32> {
        match self {
            Self::Qwen4(t) => t.digit0_token_id(),
            Self::Tekken(t) => t.digit0_token_id(),
            Self::Glimmer(t) => t.digit0_token_id(),
        }
    }

    pub fn encode_chat(
        &self,
        messages: &[(String, Vec<ChatPart>)],
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
        current_date: Option<&str>,
        tools_json: &[String],
    ) -> (Vec<u32>, Vec<usize>) {
        match self {
            Self::Qwen4(t) => t.encode_chat(messages, enable_thinking, tools_json),
            Self::Tekken(t) => t.encode_chat(messages, enable_thinking, reasoning_effort, tools_json),
            Self::Glimmer(t) => {
                t.encode_chat(messages, enable_thinking, reasoning_effort, current_date, tools_json)
            }
        }
    }
}

pub fn esc_glimmer_header(s: &str) -> String {
    s.replace("<|", "<\\|")
        .replace("|>", "\\|>")
        .replace(['\r', '\n'], " ")
}

pub fn esc_glimmer_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

pub enum ChatPart {
    Text(String),
    EscapedText(String),
    Special(u32),
    ToolName(String),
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
    fn glimmer_pretokenizer_and_optional_hf_parity() {
        let chunks = pretokenize_glimmer_chunks("I don't think we'll have 2026-12-18 issues!");
        assert_eq!(chunks, vec!["I", " don't", " think", " we'll", " have", " ", "202", "6", "-", "12", "-", "18", " issues", "!"]);
        if let Ok(p) = std::env::var("GLIMMER_TOK_PATH") {
            let tok = GlimmerTokenizer::from_tokenizer_json(Path::new(&p)).expect("load glimmer tokenizer");
            let cases: &[(&str, &[u32])] = &[
                ("The capital of France is", &[954, 7963, 323, 11698, 373]),
                ("fn main() -> Result<(), String> { println!(\"hello 1234567\n\"); }", &[14899, 3081, 504, 2572, 7817, 147962, 1458, 42, 367, 32086, 29875, 25681, 220, 7235, 19596, 35, 198, 11061, 404]),
                ("I don't think we'll have 2026-12-18 issues!", &[53, 5863, 3865, 31519, 847, 220, 837, 34, 25, 738, 25, 941, 8221, 13]),
                ("   leading spaces   and\n\nnewlines\t\ttabs", &[256, 10855, 15174, 256, 341, 368, 1590, 12073, 197, 8275, 5799]),
            ];
            for (text, expected) in cases {
                let mut got = Vec::new();
                tok.encode_ordinary(text, &mut got);
                assert_eq!(&got[..], *expected, "mismatch on {text:?}");
            }
        }
    }

    #[test]
    fn tekken_pretokenizer_splits_right3_numbers_and_cased_words() {
        assert_eq!(pretokenize_tekken_chunks("12345"), vec!["12", "345"]);
        assert_eq!(pretokenize_tekken_chunks("287663"), vec!["287", "663"]);
        assert_eq!(pretokenize_tekken_chunks("HelloWorld"), vec!["Hello", "World"]);
    }
}
