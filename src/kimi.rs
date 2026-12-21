//! Kimi K3 / K3.1: tiktoken.model + the pattern, special tokens and chunking of `tokenization_kimi.py`.
//!
//! The reference is `TikTokenTokenizer.encode(text, allow_special_tokens)`:
//! - the text is cut into blocks of 400,000 code points (`TIKTOKEN_MAX_ENCODE_CHARS`), and each block into
//!   slices with no run of more than 25,000 consecutive whitespace or non-whitespace code points
//!   (`MAX_NO_WHITESPACES_CHARS`, Python `str.isspace`); every slice is encoded by tiktoken on its own;
//! - `allow_special_tokens=True` → `allowed_special="all"` (all 256 reserved ids are matched in the text);
//!   `False` → `disallowed_special=()` (special-token text is ordinary text);
//! - tiktoken: whole-piece lookup, else byte-pair merging by the rank of the concatenated bytes, lowest rank
//!   first, leftmost on ties.

use std::ops::Range;

/// The pattern exactly as `tokenization_kimi.py` builds it (`"|".join([...])`).
pub const KIMI_PATTERN_PARTS: [&str; 8] = [
    r"[\p{Han}]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"\p{N}{1,3}",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"\s*[\r\n]+",
    r"\s+(?!\S)",
    r"\s+",
];

/// `TIKTOKEN_MAX_ENCODE_CHARS`: code points per block.
pub const BLOCK_CHARS: usize = 400_000;
/// `MAX_NO_WHITESPACES_CHARS`: the longest run of whitespace or of
/// non-whitespace code points one piece may hold.
pub const MAX_RUN_CHARS: usize = 25_000;

const _: () = assert!(MAX_RUN_CHARS >= 64 && BLOCK_CHARS >= 64);

/// Python's `str.isspace`: Unicode `White_Space` plus the four ASCII
/// information separators U+001C..U+001F, which Python counts as
/// whitespace (bidirectional class B or S) and Unicode does not.
#[cfg(test)]
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Checks whether the valid UTF-8 code point starting at `pos` (known to have lead byte in
/// `{0xC2, 0xE1, 0xE2, 0xE3}`) is one of the 19 non-ASCII Python `str.isspace` code points:
/// U+0085, U+00A0, U+1680, U+2000..=U+200A, U+2028, U+2029, U+202F, U+205F, U+3000.
#[inline(always)]
fn is_nonascii_cand_space(bytes: &[u8], pos: usize) -> bool {
    match bytes.get(pos).copied() {
        Some(0xC2) => matches!(bytes.get(pos + 1).copied(), Some(0x85 | 0xA0)),
        Some(0xE1) => bytes.get(pos + 1..pos + 3) == Some(&[0x9A, 0x80]),
        Some(0xE2) => match bytes.get(pos + 1..pos + 3) {
            Some(&[0x80, b2]) => (0x80..=0x8A).contains(&b2) || matches!(b2, 0xA8 | 0xA9 | 0xAF),
            Some(&[0x81, 0x9F]) => true,
            _ => false,
        },
        Some(0xE3) => bytes.get(pos + 1..pos + 3) == Some(&[0x80, 0x80]),
        _ => false,
    }
}

/// Classifies the valid UTF-8 code point starting at `bytes[i]` and returns `(is_space, byte_len)`.
/// On ASCII (`0x00..=0x7F`), `py_isspace` is true iff `b in 0x09..=0x0D || b in 0x1C..=0x20`,
/// two contiguous 5-byte ranges tested via `min(b - 9, b - 28) <= 4`.
#[inline(always)]
fn decode_py_isspace(bytes: &[u8], i: usize) -> (bool, usize) {
    let b0 = bytes[i];
    if b0 < 0x80 {
        let d1 = b0.wrapping_sub(9);
        let d2 = b0.wrapping_sub(28);
        (d1.min(d2) <= 4, 1)
    } else if b0 < 0xE0 {
        (b0 == 0xC2 && is_nonascii_cand_space(bytes, i), 2)
    } else if b0 < 0xF0 {
        (
            matches!(b0, 0xE1..=0xE3) && is_nonascii_cand_space(bytes, i),
            3,
        )
    } else {
        (false, 4)
    }
}

#[derive(Clone, Copy)]
struct RunState {
    block_chars: usize,
    run: usize,
    run_is_space: bool,
}

#[cold]
#[inline(never)]
fn push_chunk(chunks: &mut Vec<Range<usize>>, start: &mut usize, cut: usize) {
    chunks.push(*start..cut);
    *start = cut;
}

#[inline(always)]
fn push_char(
    chunks: &mut Vec<Range<usize>>,
    start: &mut usize,
    rs: &mut RunState,
    at: usize,
    space: bool,
) {
    if rs.block_chars == BLOCK_CHARS {
        push_chunk(chunks, start, at);
        rs.block_chars = 0;
    }
    if rs.block_chars == 0 {
        // Each block starts its first run fresh.
        rs.run = 0;
        rs.run_is_space = space;
    }
    rs.block_chars += 1;
    if space == rs.run_is_space {
        rs.run += 1;
        if rs.run > MAX_RUN_CHARS {
            push_chunk(chunks, start, at);
            rs.run = 1;
        }
    } else {
        rs.run = 1;
        rs.run_is_space = space;
    }
}

#[inline(always)]
fn step_one(
    chunks: &mut Vec<Range<usize>>,
    start: &mut usize,
    rs: &mut RunState,
    bytes: &[u8],
    i: usize,
) -> usize {
    let (space, step) = decode_py_isspace(bytes, i);
    push_char(chunks, start, rs, i, space);
    i + step
}

/// Rare cold fallback when a >25,000-char run cut occurs inside a non-ASCII 64-byte window.
/// Takes and returns `RunState` by value so `rs` stays register-resident in the hot SIMD loops.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
#[cold]
#[inline(never)]
fn step_bytes_range(
    chunks: &mut Vec<Range<usize>>,
    start: &mut usize,
    mut rs: RunState,
    bytes: &[u8],
    mut pos: usize,
    end: usize,
) -> (usize, RunState) {
    while pos < end {
        pos = step_one(chunks, start, &mut rs, bytes, pos);
    }
    (pos, rs)
}

/// O(1) update for a 64-byte all-ASCII window at byte offset `i`.
/// Preconditions: `rs.block_chars + 64 <= BLOCK_CHARS`, and if `rs.block_chars == 0`
/// then `rs.run == 0` and `rs.run_is_space == (ws_mask & 1 != 0)`.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
#[inline(always)]
fn update_ascii_64(
    chunks: &mut Vec<Range<usize>>,
    start: &mut usize,
    rs: &mut RunState,
    i: usize,
    ws_mask: u64,
) {
    if ws_mask.wrapping_add(1) > 1 {
        // Mixed whitespace and non-whitespace (both 0 and 1 bits present).
        // Since the first run ends within 63 bytes and every subsequent run within this
        // window has length <= 63 < MAX_RUN_CHARS, at most one cut can occur in the prefix.
        if rs.run > MAX_RUN_CHARS - 64 {
            let first_run =
                (if rs.run_is_space { !ws_mask } else { ws_mask }).trailing_zeros() as usize;
            if rs.run + first_run > MAX_RUN_CHARS {
                push_chunk(chunks, start, i + (MAX_RUN_CHARS - rs.run));
            }
        }
        let end_space = (ws_mask as i64) < 0;
        rs.run_is_space = end_space;
        rs.run = (if end_space { !ws_mask } else { ws_mask }).leading_zeros() as usize;
    } else {
        // Uniform 64 bytes: all space (`u64::MAX`) or all non-space (`0`).
        let space = ws_mask != 0;
        if space == rs.run_is_space {
            if rs.run + 64 > MAX_RUN_CHARS {
                let k = MAX_RUN_CHARS - rs.run;
                push_chunk(chunks, start, i + k);
                rs.run = 64 - k;
            } else {
                rs.run += 64;
            }
        } else {
            rs.run_is_space = space;
            rs.run = 64;
        }
    }
    rs.block_chars += 64;
}

/// O(1) update for a 64-byte UTF-8 window containing non-ASCII bytes, trimmed back to a
/// complete UTF-8 character boundary (`len` in `61..=64`).
/// Preconditions: `i` is a UTF-8 char boundary, `i + 64 <= bytes.len()`,
/// `rs.block_chars + 64 <= BLOCK_CHARS`, and if `rs.block_chars == 0` then
/// `rs.run == 0` and `rs.run_is_space == py_isspace(char at i)`.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn update_utf8_window(
    chunks: &mut Vec<Range<usize>>,
    start: &mut usize,
    rs: &mut RunState,
    bytes: &[u8],
    i: usize,
    lead_mask: u64,
    ascii_ws: u64,
    cand_mask: u64,
) -> usize {
    let (len, valid_mask) = if i + 64 < bytes.len() && (bytes[i + 64] & 0xC0) == 0x80 {
        // `bytes[i + 64]` continues a multi-byte UTF-8 char whose lead byte is the highest set
        // bit of `lead_mask` (at offset 61, 62, or 63 since `i` is a valid char boundary).
        let len = 63 - lead_mask.leading_zeros() as usize;
        (len, (1u64 << len) - 1)
    } else {
        (64, u64::MAX)
    };

    let lead = lead_mask & valid_mask;
    let mut ws = ascii_ws & valid_mask;
    let mut cand = cand_mask & valid_mask;
    while cand != 0 {
        let k = cand.trailing_zeros() as usize;
        cand &= cand - 1;
        if is_nonascii_cand_space(bytes, i + k) {
            ws |= 1u64 << k;
        }
    }

    let n_chars = lead.count_ones() as usize;
    let nonws = lead ^ ws;

    if ws == 0 || nonws == 0 {
        let space = ws != 0;
        if space == rs.run_is_space {
            if rs.run + n_chars > MAX_RUN_CHARS {
                let (next_i, next_rs) = step_bytes_range(chunks, start, *rs, bytes, i, i + len);
                *rs = next_rs;
                return next_i;
            }
            rs.run += n_chars;
        } else {
            rs.run_is_space = space;
            rs.run = n_chars;
        }
    } else {
        if rs.run > MAX_RUN_CHARS - 64 {
            let flip_pos = (if rs.run_is_space { nonws } else { ws }).trailing_zeros();
            let first_run = (lead & ((1u64 << flip_pos) - 1)).count_ones() as usize;
            if rs.run + first_run > MAX_RUN_CHARS {
                let (next_i, next_rs) = step_bytes_range(chunks, start, *rs, bytes, i, i + len);
                *rs = next_rs;
                return next_i;
            }
        }
        // `ws` and `nonws` are nonzero and disjoint, so the higher value has the higher MSB,
        // i.e., the class of the final code point in this window. `other_mask` cannot have
        // bit 63 set, so `1 <= other_mask.leading_zeros() <= 63`.
        let end_space = ws > nonws;
        let (last_mask, other_mask) = if end_space { (ws, nonws) } else { (nonws, ws) };
        let tail_run = (last_mask >> (64 - other_mask.leading_zeros())).count_ones() as usize;
        rs.run_is_space = end_space;
        rs.run = tail_run;
    }

    rs.block_chars += n_chars;
    i + len
}

/// O(1) update for an 8-byte all-ASCII SWAR word where `ws` has bit `7 + 8*k` set iff
/// byte `k` is Python whitespace.
#[inline(always)]
fn update_ascii_8(
    chunks: &mut Vec<Range<usize>>,
    start: &mut usize,
    rs: &mut RunState,
    i: usize,
    ws: u64,
) {
    const HI: u64 = 0x8080_8080_8080_8080;
    if ws == 0 || ws == HI {
        let space = ws != 0;
        if space == rs.run_is_space {
            if rs.run + 8 > MAX_RUN_CHARS {
                let k = MAX_RUN_CHARS - rs.run;
                push_chunk(chunks, start, i + k);
                rs.run = 8 - k;
            } else {
                rs.run += 8;
            }
        } else {
            rs.run_is_space = space;
            rs.run = 8;
        }
    } else {
        if rs.run > MAX_RUN_CHARS - 8 {
            let first_run =
                ((if rs.run_is_space { ws ^ HI } else { ws }).trailing_zeros() >> 3) as usize;
            if rs.run + first_run > MAX_RUN_CHARS {
                push_chunk(chunks, start, i + (MAX_RUN_CHARS - rs.run));
            }
        }
        let end_space = (ws as i64) < 0;
        rs.run_is_space = end_space;
        rs.run = ((if end_space { ws ^ HI } else { ws }).leading_zeros() >> 3) as usize;
    }
    rs.block_chars += 8;
}

#[inline(always)]
fn finish_chunks(
    mut chunks: Vec<Range<usize>>,
    mut start: usize,
    mut rs: RunState,
    bytes: &[u8],
    mut i: usize,
) -> Vec<Range<usize>> {
    while i < bytes.len() {
        i = step_one(&mut chunks, &mut start, &mut rs, bytes, i);
    }
    chunks.push(start..bytes.len());
    chunks
}

/// 8-byte SWAR Python whitespace mask for an all-ASCII word (`w & HI == 0`):
/// bit `7 + 8*k` is 1 iff byte `k` is in `0x09..=0x0D` or `0x1C..=0x20`.
#[inline(always)]
fn ascii_ws_swar(w: u64) -> u64 {
    const HI: u64 = 0x8080_8080_8080_8080;
    // For ASCII b in 0..=127: lo <= b <= hi iff ((b + (128 - lo)) & !(b + (127 - hi))) & 0x80 != 0.
    // Range 1: 0x09..=0x0D (128 - 9 = 119 = 0x77, 127 - 13 = 114 = 0x72).
    // Range 2: 0x1C..=0x20 (128 - 28 = 100 = 0x64, 127 - 32 = 95 = 0x5F).
    const C119: u64 = 0x7777_7777_7777_7777;
    const C114: u64 = 0x7272_7272_7272_7272;
    const C100: u64 = 0x6464_6464_6464_6464;
    const C95: u64 = 0x5F5F_5F5F_5F5F_5F5F;
    (((w + C119) & !(w + C114)) | ((w + C100) & !(w + C95))) & HI
}

/// Portable 64-bit SWAR scanner (safe Rust; fallback for CPUs without AVX2/AVX-512/NEON and Miri).
fn scan_swar(text: &str) -> Vec<Range<usize>> {
    const HI: u64 = 0x8080_8080_8080_8080;

    let bytes = text.as_bytes();
    let mut chunks = Vec::with_capacity(bytes.len() / BLOCK_CHARS + 2);
    let mut start = 0usize;
    let mut rs = RunState {
        block_chars: 0,
        run: 0,
        run_is_space: false,
    };
    let mut i = 0;

    if bytes.len() >= 8 {
        let max_i64 = bytes.len().saturating_sub(64);
        let max_bc64 = BLOCK_CHARS - 64;
        let max_run64 = MAX_RUN_CHARS - 64;
        let max_i = bytes.len() - 8;
        let max_bc = BLOCK_CHARS - 8;
        while i <= max_i {
            if rs.block_chars == BLOCK_CHARS {
                push_chunk(&mut chunks, &mut start, i);
                rs.block_chars = 0;
            }
            if rs.block_chars > max_bc {
                while i < bytes.len() && rs.block_chars < BLOCK_CHARS {
                    i = step_one(&mut chunks, &mut start, &mut rs, bytes, i);
                }
                continue;
            }
            if rs.block_chars == 0 {
                let (space, _) = decode_py_isspace(bytes, i);
                rs.run = 0;
                rs.run_is_space = space;
            }
            // Fast 64-byte all-ASCII stride: while `rs.run <= MAX_RUN_CHARS - 64`, any class flip
            // inside the 64-byte window proves zero run cuts can occur and fixes the trailing run
            // solely from the highest flipped word (skipping `ascii_ws_swar` on `w0..w6` whenever
            // `w7` itself contains both whitespace and non-whitespace).
            while bytes.len() >= 64
                && i <= max_i64
                && rs.block_chars <= max_bc64
                && rs.run <= max_run64
            {
                let blk: &[u8; 64] = bytes[i..i + 64].try_into().unwrap();
                let w = [
                    u64::from_le_bytes(blk[0..8].try_into().unwrap()),
                    u64::from_le_bytes(blk[8..16].try_into().unwrap()),
                    u64::from_le_bytes(blk[16..24].try_into().unwrap()),
                    u64::from_le_bytes(blk[24..32].try_into().unwrap()),
                    u64::from_le_bytes(blk[32..40].try_into().unwrap()),
                    u64::from_le_bytes(blk[40..48].try_into().unwrap()),
                    u64::from_le_bytes(blk[48..56].try_into().unwrap()),
                    u64::from_le_bytes(blk[56..64].try_into().unwrap()),
                ];
                let or_all = (w[0] | w[1]) | (w[2] | w[3]) | (w[4] | w[5]) | (w[6] | w[7]);
                if (or_all & HI) != 0 {
                    break;
                }
                let ws7 = ascii_ws_swar(w[7]);
                if ws7 != 0 && ws7 != HI {
                    let end_space = (ws7 as i64) < 0;
                    rs.run_is_space = end_space;
                    rs.run =
                        ((if end_space { ws7 ^ HI } else { ws7 }).leading_zeros() >> 3) as usize;
                } else {
                    let end_space = ws7 != 0;
                    let mut found = false;
                    let mut k = 7usize;
                    while k > 0 {
                        k -= 1;
                        let wsk = ascii_ws_swar(w[k]);
                        if wsk != ws7 {
                            let diff = if end_space { wsk ^ HI } else { wsk };
                            rs.run_is_space = end_space;
                            rs.run = 8 * (7 - k) + (diff.leading_zeros() >> 3) as usize;
                            found = true;
                            break;
                        }
                    }
                    if !found {
                        if end_space == rs.run_is_space {
                            rs.run += 64;
                        } else {
                            rs.run_is_space = end_space;
                            rs.run = 64;
                        }
                    }
                }
                rs.block_chars += 64;
                i += 64;
            }
            if i > max_i || rs.block_chars > max_bc {
                continue;
            }
            let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            if w & HI == 0 {
                let ws = ascii_ws_swar(w);
                update_ascii_8(&mut chunks, &mut start, &mut rs, i, ws);
                i += 8;
            } else {
                i = step_one(&mut chunks, &mut start, &mut rs, bytes, i);
            }
        }
    }

    finish_chunks(chunks, start, rs, bytes, i)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f,popcnt,bmi1,lzcnt")]
unsafe fn scan_avx512(text: &str) -> Vec<Range<usize>> {
    use std::arch::x86_64::*;

    let bytes = text.as_bytes();
    let mut chunks = Vec::with_capacity(bytes.len() / BLOCK_CHARS + 2);
    let mut start = 0usize;
    let mut rs = RunState {
        block_chars: 0,
        run: 0,
        run_is_space: false,
    };
    let mut i = 0;

    if bytes.len() >= 64 {
        let ptr = bytes.as_ptr();
        let max_i = bytes.len() - 64;
        let max_bc = BLOCK_CHARS - 64;
        let c9 = _mm512_set1_epi8(9);
        let c28 = _mm512_set1_epi8(28);
        let c4 = _mm512_set1_epi8(4);
        let neg65 = _mm512_set1_epi8(-65);
        let c_c2 = _mm512_set1_epi8(0xC2u8 as i8);
        let c_e1 = _mm512_set1_epi8(0xE1u8 as i8);
        let c2 = _mm512_set1_epi8(2);

        while i <= max_i {
            if rs.block_chars == BLOCK_CHARS {
                push_chunk(&mut chunks, &mut start, i);
                rs.block_chars = 0;
            }
            if rs.block_chars > max_bc {
                while i < bytes.len() && rs.block_chars < BLOCK_CHARS {
                    i = step_one(&mut chunks, &mut start, &mut rs, bytes, i);
                }
                continue;
            }
            if rs.block_chars == 0 {
                let (space, _) = decode_py_isspace(bytes, i);
                rs.run = 0;
                rs.run_is_space = space;
            }
            while i <= max_i && rs.block_chars <= max_bc {
                // SAFETY: `i <= max_i = bytes.len() - 64`, so `ptr.add(i)` points to 64 readable
                // bytes within `bytes`. Caller verified AVX-512F/BW, POPCNT, BMI1, and LZCNT.
                let v = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
                let non_ascii = _mm512_movepi8_mask(v);
                let d1 = _mm512_sub_epi8(v, c9);
                let d2 = _mm512_sub_epi8(v, c28);
                let ascii_ws = _mm512_cmple_epu8_mask(_mm512_min_epu8(d1, d2), c4);
                if non_ascii == 0 {
                    update_ascii_64(&mut chunks, &mut start, &mut rs, i, ascii_ws);
                    i += 64;
                } else {
                    let lead_mask = _mm512_cmpgt_epi8_mask(v, neg65);
                    let cand_mask = _mm512_cmpeq_epi8_mask(v, c_c2)
                        | _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, c_e1), c2);
                    i = update_utf8_window(
                        &mut chunks,
                        &mut start,
                        &mut rs,
                        bytes,
                        i,
                        lead_mask,
                        ascii_ws,
                        cand_mask,
                    );
                }
            }
        }
    }

    finish_chunks(chunks, start, rs, bytes, i)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,bmi1,lzcnt")]
unsafe fn scan_avx2(text: &str) -> Vec<Range<usize>> {
    use std::arch::x86_64::*;

    let bytes = text.as_bytes();
    let mut chunks = Vec::with_capacity(bytes.len() / BLOCK_CHARS + 2);
    let mut start = 0usize;
    let mut rs = RunState {
        block_chars: 0,
        run: 0,
        run_is_space: false,
    };
    let mut i = 0;

    if bytes.len() >= 64 {
        let ptr = bytes.as_ptr();
        let max_i = bytes.len() - 64;
        let max_bc = BLOCK_CHARS - 64;
        let c9 = _mm256_set1_epi8(9);
        let c28 = _mm256_set1_epi8(28);
        let c4 = _mm256_set1_epi8(4);
        let neg65 = _mm256_set1_epi8(-65);
        let c_c2 = _mm256_set1_epi8(0xC2u8 as i8);
        let c_e1 = _mm256_set1_epi8(0xE1u8 as i8);
        let c2 = _mm256_set1_epi8(2);

        while i <= max_i {
            if rs.block_chars == BLOCK_CHARS {
                push_chunk(&mut chunks, &mut start, i);
                rs.block_chars = 0;
            }
            if rs.block_chars > max_bc {
                while i < bytes.len() && rs.block_chars < BLOCK_CHARS {
                    i = step_one(&mut chunks, &mut start, &mut rs, bytes, i);
                }
                continue;
            }
            if rs.block_chars == 0 {
                let (space, _) = decode_py_isspace(bytes, i);
                rs.run = 0;
                rs.run_is_space = space;
            }
            while i <= max_i && rs.block_chars <= max_bc {
                // SAFETY: `i <= max_i = bytes.len() - 64`, so `ptr.add(i)` and `ptr.add(i + 32)`
                // each point to 32 readable bytes within `bytes`. Caller verified AVX2, POPCNT,
                // BMI1, and LZCNT.
                let (v0, v1) = unsafe {
                    (
                        _mm256_loadu_si256(ptr.add(i) as *const __m256i),
                        _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i),
                    )
                };
                let m0 = _mm256_min_epu8(_mm256_sub_epi8(v0, c9), _mm256_sub_epi8(v0, c28));
                let m1 = _mm256_min_epu8(_mm256_sub_epi8(v1, c9), _mm256_sub_epi8(v1, c28));
                let ws0 =
                    _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(m0, c4), m0)) as u32;
                let ws1 =
                    _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(m1, c4), m1)) as u32;
                let ascii_ws = (ws0 as u64) | ((ws1 as u64) << 32);

                if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) == 0 {
                    update_ascii_64(&mut chunks, &mut start, &mut rs, i, ascii_ws);
                    i += 64;
                } else {
                    let lead0 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v0, neg65)) as u32;
                    let lead1 = _mm256_movemask_epi8(_mm256_cmpgt_epi8(v1, neg65)) as u32;
                    let lead_mask = (lead0 as u64) | ((lead1 as u64) << 32);

                    let d0 = _mm256_sub_epi8(v0, c_e1);
                    let d1 = _mm256_sub_epi8(v1, c_e1);
                    let c0 = _mm256_or_si256(
                        _mm256_cmpeq_epi8(v0, c_c2),
                        _mm256_cmpeq_epi8(_mm256_min_epu8(d0, c2), d0),
                    );
                    let c1 = _mm256_or_si256(
                        _mm256_cmpeq_epi8(v1, c_c2),
                        _mm256_cmpeq_epi8(_mm256_min_epu8(d1, c2), d1),
                    );
                    let cand0 = _mm256_movemask_epi8(c0) as u32;
                    let cand1 = _mm256_movemask_epi8(c1) as u32;
                    let cand_mask = (cand0 as u64) | ((cand1 as u64) << 32);

                    i = update_utf8_window(
                        &mut chunks,
                        &mut start,
                        &mut rs,
                        bytes,
                        i,
                        lead_mask,
                        ascii_ws,
                        cand_mask,
                    );
                }
            }
        }
    }

    finish_chunks(chunks, start, rs, bytes, i)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn scan_sse128(text: &str) -> Vec<Range<usize>> {
    use std::arch::x86_64::*;

    let bytes = text.as_bytes();
    let mut chunks = Vec::with_capacity(bytes.len() / BLOCK_CHARS + 2);
    let mut start = 0usize;
    let mut rs = RunState {
        block_chars: 0,
        run: 0,
        run_is_space: false,
    };
    let mut i = 0;

    if bytes.len() >= 64 {
        let ptr = bytes.as_ptr();
        let max_i = bytes.len() - 64;
        let max_bc = BLOCK_CHARS - 64;
        let c9 = _mm_set1_epi8(9);
        let c28 = _mm_set1_epi8(28);
        let c4 = _mm_set1_epi8(4);
        let neg65 = _mm_set1_epi8(-65);
        let c_c2 = _mm_set1_epi8(0xC2u8 as i8);
        let c_e1 = _mm_set1_epi8(0xE1u8 as i8);
        let c2 = _mm_set1_epi8(2);

        while i <= max_i {
            if rs.block_chars == BLOCK_CHARS {
                push_chunk(&mut chunks, &mut start, i);
                rs.block_chars = 0;
            }
            if rs.block_chars > max_bc {
                while i < bytes.len() && rs.block_chars < BLOCK_CHARS {
                    i = step_one(&mut chunks, &mut start, &mut rs, bytes, i);
                }
                continue;
            }
            if rs.block_chars == 0 {
                let (space, _) = decode_py_isspace(bytes, i);
                rs.run = 0;
                rs.run_is_space = space;
            }
            while i <= max_i && rs.block_chars <= max_bc {
                // SAFETY: `i <= max_i = bytes.len() - 64`, so `ptr.add(i..i+64)` is readable.
                // SSE2 is baseline on x86_64.
                let (v0, v1, v2, v3) = unsafe {
                    (
                        _mm_loadu_si128(ptr.add(i) as *const __m128i),
                        _mm_loadu_si128(ptr.add(i + 16) as *const __m128i),
                        _mm_loadu_si128(ptr.add(i + 32) as *const __m128i),
                        _mm_loadu_si128(ptr.add(i + 48) as *const __m128i),
                    )
                };
                let ws_lane = |v: __m128i| -> u64 {
                    let m = _mm_min_epu8(_mm_sub_epi8(v, c9), _mm_sub_epi8(v, c28));
                    _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(m, c4), m)) as u32 as u64
                };
                let ascii_ws =
                    ws_lane(v0) | (ws_lane(v1) << 16) | (ws_lane(v2) << 32) | (ws_lane(v3) << 48);

                let any_hi = _mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3));
                if _mm_movemask_epi8(any_hi) == 0 {
                    update_ascii_64(&mut chunks, &mut start, &mut rs, i, ascii_ws);
                    i += 64;
                } else {
                    let lead_lane = |v: __m128i| -> u64 {
                        _mm_movemask_epi8(_mm_cmpgt_epi8(v, neg65)) as u32 as u64
                    };
                    let lead_mask = lead_lane(v0)
                        | (lead_lane(v1) << 16)
                        | (lead_lane(v2) << 32)
                        | (lead_lane(v3) << 48);

                    let cand_lane = |v: __m128i| -> u64 {
                        let d = _mm_sub_epi8(v, c_e1);
                        let c = _mm_or_si128(
                            _mm_cmpeq_epi8(v, c_c2),
                            _mm_cmpeq_epi8(_mm_min_epu8(d, c2), d),
                        );
                        _mm_movemask_epi8(c) as u32 as u64
                    };
                    let cand_mask = cand_lane(v0)
                        | (cand_lane(v1) << 16)
                        | (cand_lane(v2) << 32)
                        | (cand_lane(v3) << 48);

                    i = update_utf8_window(
                        &mut chunks,
                        &mut start,
                        &mut rs,
                        bytes,
                        i,
                        lead_mask,
                        ascii_ws,
                        cand_mask,
                    );
                }
            }
        }
    }

    finish_chunks(chunks, start, rs, bytes, i)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn scan_neon(text: &str) -> Vec<Range<usize>> {
    use std::arch::aarch64::*;

    const LANE_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    macro_rules! pack_neon {
        ($m:expr, $bits:expr) => {{
            let m = $m;
            let t0 = vandq_u8(m[0], $bits);
            let t1 = vandq_u8(m[1], $bits);
            let t2 = vandq_u8(m[2], $bits);
            let t3 = vandq_u8(m[3], $bits);
            let p0 = vpaddq_u8(t0, t1);
            let p1 = vpaddq_u8(t2, t3);
            let p2 = vpaddq_u8(p0, p1);
            vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(p2, p2)))
        }};
    }

    let bytes = text.as_bytes();
    let mut chunks = Vec::with_capacity(bytes.len() / BLOCK_CHARS + 2);
    let mut start = 0usize;
    let mut rs = RunState {
        block_chars: 0,
        run: 0,
        run_is_space: false,
    };
    let mut i = 0;

    if bytes.len() >= 64 {
        let ptr = bytes.as_ptr();
        let max_i = bytes.len() - 64;
        let max_bc = BLOCK_CHARS - 64;
        // SAFETY: `LANE_BITS` is a 16-byte array; caller verified NEON.
        let (c9, c28, c4, neg65, c_c2, c_e1, c2, lane_bits) = unsafe {
            (
                vdupq_n_u8(9),
                vdupq_n_u8(28),
                vdupq_n_u8(4),
                vdupq_n_s8(-65),
                vdupq_n_u8(0xC2),
                vdupq_n_u8(0xE1),
                vdupq_n_u8(2),
                vld1q_u8(LANE_BITS.as_ptr()),
            )
        };

        while i <= max_i {
            if rs.block_chars == BLOCK_CHARS {
                push_chunk(&mut chunks, &mut start, i);
                rs.block_chars = 0;
            }
            if rs.block_chars > max_bc {
                while i < bytes.len() && rs.block_chars < BLOCK_CHARS {
                    i = step_one(&mut chunks, &mut start, &mut rs, bytes, i);
                }
                continue;
            }
            if rs.block_chars == 0 {
                let (space, _) = decode_py_isspace(bytes, i);
                rs.run = 0;
                rs.run_is_space = space;
            }
            while i <= max_i && rs.block_chars <= max_bc {
                // SAFETY: `i <= max_i = bytes.len() - 64`, so `ptr.add(i..i+64)` is 64 readable
                // bytes within `bytes`. Caller verified NEON.
                let (ascii_ws, utf8_masks) = unsafe {
                    let v = [
                        vld1q_u8(ptr.add(i)),
                        vld1q_u8(ptr.add(i + 16)),
                        vld1q_u8(ptr.add(i + 32)),
                        vld1q_u8(ptr.add(i + 48)),
                    ];
                    let ws_v = [
                        vcleq_u8(vminq_u8(vsubq_u8(v[0], c9), vsubq_u8(v[0], c28)), c4),
                        vcleq_u8(vminq_u8(vsubq_u8(v[1], c9), vsubq_u8(v[1], c28)), c4),
                        vcleq_u8(vminq_u8(vsubq_u8(v[2], c9), vsubq_u8(v[2], c28)), c4),
                        vcleq_u8(vminq_u8(vsubq_u8(v[3], c9), vsubq_u8(v[3], c28)), c4),
                    ];
                    let ascii_ws = pack_neon!(ws_v, lane_bits);
                    let any_hi = vorrq_u8(vorrq_u8(v[0], v[1]), vorrq_u8(v[2], v[3]));
                    if vmaxvq_u8(any_hi) < 0x80 {
                        (ascii_ws, None)
                    } else {
                        let lead_v = [
                            vcgtq_s8(vreinterpretq_s8_u8(v[0]), neg65),
                            vcgtq_s8(vreinterpretq_s8_u8(v[1]), neg65),
                            vcgtq_s8(vreinterpretq_s8_u8(v[2]), neg65),
                            vcgtq_s8(vreinterpretq_s8_u8(v[3]), neg65),
                        ];
                        let lead_mask = pack_neon!(lead_v, lane_bits);
                        let cand_v = [
                            vorrq_u8(vceqq_u8(v[0], c_c2), vcleq_u8(vsubq_u8(v[0], c_e1), c2)),
                            vorrq_u8(vceqq_u8(v[1], c_c2), vcleq_u8(vsubq_u8(v[1], c_e1), c2)),
                            vorrq_u8(vceqq_u8(v[2], c_c2), vcleq_u8(vsubq_u8(v[2], c_e1), c2)),
                            vorrq_u8(vceqq_u8(v[3], c_c2), vcleq_u8(vsubq_u8(v[3], c_e1), c2)),
                        ];
                        let any_cand = vorrq_u8(
                            vorrq_u8(cand_v[0], cand_v[1]),
                            vorrq_u8(cand_v[2], cand_v[3]),
                        );
                        let cand_mask = if vmaxvq_u8(any_cand) == 0 {
                            0
                        } else {
                            pack_neon!(cand_v, lane_bits)
                        };
                        (ascii_ws, Some((lead_mask, cand_mask)))
                    }
                };
                match utf8_masks {
                    None => {
                        update_ascii_64(&mut chunks, &mut start, &mut rs, i, ascii_ws);
                        i += 64;
                    }
                    Some((lead_mask, cand_mask)) => {
                        i = update_utf8_window(
                            &mut chunks,
                            &mut start,
                            &mut rs,
                            bytes,
                            i,
                            lead_mask,
                            ascii_ws,
                            cand_mask,
                        );
                    }
                }
            }
        }
    }

    finish_chunks(chunks, start, rs, bytes, i)
}

/// Byte ranges of `text` that the reference encodes separately, in order.
/// They tile `text`; empty text is one empty range.
pub fn encode_chunks(text: &str) -> Vec<Range<usize>> {
    encode_chunks_with_cap(text, crate::SimdCap::Native)
}

/// Like [`encode_chunks`], honoring the runtime [`crate::SimdCap`].
pub fn encode_chunks_with_cap(text: &str, cap: crate::SimdCap) -> Vec<Range<usize>> {
    // A text of at most MAX_RUN_CHARS bytes has at most that many code
    // points, so neither limit can cut it.
    if text.len() <= MAX_RUN_CHARS {
        return std::iter::once(0..text.len()).collect();
    }
    if cap == crate::SimdCap::Scalar {
        return scan_swar(text);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if cap == crate::SimdCap::Native {
            if std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("popcnt")
                && std::is_x86_feature_detected!("bmi1")
                && std::is_x86_feature_detected!("lzcnt")
            {
                // SAFETY: CPU feature detection above verified AVX-512BW, AVX-512F, POPCNT, BMI1,
                // and LZCNT support before entering the target-specialized scan loop.
                return unsafe { scan_avx512(text) };
            }
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("popcnt")
                && std::is_x86_feature_detected!("bmi1")
                && std::is_x86_feature_detected!("lzcnt")
            {
                // SAFETY: CPU feature detection above verified AVX2, POPCNT, BMI1, and LZCNT support
                // before entering the target-specialized scan loop.
                return unsafe { scan_avx2(text) };
            }
        }
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { scan_sse128(text) };
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: CPU feature detection above verified NEON support before entering the
            // target-specialized scan loop.
            return unsafe { scan_neon(text) };
        }
    }
    #[allow(unreachable_code)]
    scan_swar(text)
}

/// Contiguous decoded token arena for `tiktoken.model` (ranks `0..n` in rank order).
/// `offsets` has length `n + 1`; token `r` is `&bytes[offsets[r] as usize..offsets[r + 1] as usize]`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct TiktokenArena {
    pub(crate) bytes: Vec<u8>,
    pub(crate) offsets: Vec<u32>,
}

impl TiktokenArena {
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline(always)]
    pub(crate) fn get(&self, rank: usize) -> &[u8] {
        let start = self.offsets[rank] as usize;
        let end = self.offsets[rank + 1] as usize;
        &self.bytes[start..end]
    }
}

const B64_INVALID: u8 = 0xFF;

const fn build_b64_lut() -> [u8; 256] {
    let mut t = [B64_INVALID; 256];
    let mut i = 0u8;
    while i < 26 {
        t[(b'A' + i) as usize] = i;
        t[(b'a' + i) as usize] = i + 26;
        i += 1;
    }
    let mut d = 0u8;
    while d < 10 {
        t[(b'0' + d) as usize] = d + 52;
        d += 1;
    }
    t[b'+' as usize] = 62;
    t[b'/' as usize] = 63;
    t
}

const B64_LUT: [u8; 256] = build_b64_lut();

/// Decode RFC 4648 base64 bytes directly into `out` using a 256-entry LUT (zero per-token heap
/// allocation). Rejects non-multiple-of-4 lengths, invalid characters, padding in non-final
/// 4-byte quanta, interior `'='`, and `>= 3` padding bytes.
#[inline]
fn b64_decode_into(s: &[u8], out: &mut Vec<u8>) -> Option<()> {
    let n = s.len();
    if n == 0 {
        return Some(());
    }
    if (n & 3) != 0 {
        return None;
    }
    out.reserve((n >> 2) * 3);
    let body_end = n - 4;
    let mut i = 0usize;
    while i < body_end {
        let v0 = B64_LUT[s[i] as usize];
        let v1 = B64_LUT[s[i + 1] as usize];
        let v2 = B64_LUT[s[i + 2] as usize];
        let v3 = B64_LUT[s[i + 3] as usize];
        if ((v0 | v1 | v2 | v3) & 0xC0) != 0 {
            return None;
        }
        let acc = ((v0 as u32) << 18) | ((v1 as u32) << 12) | ((v2 as u32) << 6) | (v3 as u32);
        out.extend_from_slice(&[(acc >> 16) as u8, (acc >> 8) as u8, acc as u8]);
        i += 4;
    }
    let v0 = B64_LUT[s[body_end] as usize];
    let v1 = B64_LUT[s[body_end + 1] as usize];
    if ((v0 | v1) & 0xC0) != 0 {
        return None;
    }
    let c2 = s[body_end + 2];
    let c3 = s[body_end + 3];
    if c3 == b'=' {
        if c2 == b'=' {
            out.push((v0 << 2) | (v1 >> 4));
        } else {
            let v2 = B64_LUT[c2 as usize];
            if (v2 & 0xC0) != 0 {
                return None;
            }
            let acc = ((v0 as u32) << 18) | ((v1 as u32) << 12) | ((v2 as u32) << 6);
            out.extend_from_slice(&[(acc >> 16) as u8, (acc >> 8) as u8]);
        }
    } else {
        let v2 = B64_LUT[c2 as usize];
        let v3 = B64_LUT[c3 as usize];
        if ((v2 | v3) & 0xC0) != 0 {
            return None;
        }
        let acc = ((v0 as u32) << 18) | ((v1 as u32) << 12) | ((v2 as u32) << 6) | (v3 as u32);
        out.extend_from_slice(&[(acc >> 16) as u8, (acc >> 8) as u8, acc as u8]);
    }
    Some(())
}

/// Fast ASCII `usize` parser matching `str::parse::<usize>()` (including optional leading `'+'`).
#[inline(always)]
fn parse_rank_usize(s: &[u8]) -> Option<usize> {
    if s.is_empty() {
        return None;
    }
    let mut i = 0usize;
    if s[0] == b'+' {
        i = 1;
        if i == s.len() {
            return None;
        }
    }
    let mut val = 0usize;
    while i < s.len() {
        let d = s[i].wrapping_sub(b'0');
        if d >= 10 {
            return None;
        }
        val = val.checked_mul(10)?.checked_add(d as usize)?;
        i += 1;
    }
    Some(val)
}

/// Parse `tiktoken.model` into a contiguous byte arena (zero per-token `Vec<u8>` allocations).
/// Ranks must be `0..n` for the file's `n` non-empty records; a rank beyond `n` is refused before
/// anything is sized by it. When ranks arrive in order `0..n` (all real models), decoded bytes
/// land directly in rank order and `offsets` is built in a single pass.
pub(crate) fn load_tiktoken_arena(text: &str) -> Result<TiktokenArena, String> {
    let est_records = (text.len() / 16).clamp(16, 262_144);
    let est_bytes = text.len().saturating_mul(2) / 5 + 64;
    let mut bytes = Vec::with_capacity(est_bytes);
    let mut offsets = Vec::with_capacity(est_records + 1);
    offsets.push(0u32);
    let mut in_order = true;
    let mut raw_records: Vec<(usize, u32, u32)> = Vec::new();

    for (ln, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let lb = line.as_bytes();
        let Some(sp) = memchr::memchr(b' ', lb) else {
            return Err(format!("tiktoken.model line {ln}: bad format"));
        };
        let b64 = &lb[..sp];
        let rank_bytes = &lb[sp + 1..];
        if memchr::memchr(b' ', rank_bytes).is_some() {
            return Err(format!("tiktoken.model line {ln}: bad format"));
        }
        let r = parse_rank_usize(rank_bytes).ok_or_else(|| format!("line {ln}: rank"))?;
        let start = bytes.len();
        b64_decode_into(b64, &mut bytes).ok_or_else(|| format!("line {ln}: base64"))?;
        let end = bytes.len();
        if end >= u32::MAX as usize {
            return Err("tiktoken.model decoded bytes exceed u32".to_string());
        }
        let end_u32 = end as u32;
        if in_order && r == offsets.len() - 1 {
            offsets.push(end_u32);
        } else {
            if in_order {
                in_order = false;
                let prefix = offsets.len() - 1;
                raw_records.reserve(prefix + 16);
                for k in 0..prefix {
                    let s = offsets[k];
                    raw_records.push((k, s, offsets[k + 1] - s));
                }
                offsets = Vec::new();
            }
            raw_records.push((r, start as u32, (end - start) as u32));
        }
    }

    if in_order {
        return Ok(TiktokenArena { bytes, offsets });
    }

    let n = raw_records.len();
    let mut spans = vec![(u32::MAX, 0u32); n];
    for (r, start, len) in raw_records {
        let slot = spans
            .get_mut(r)
            .ok_or_else(|| format!("rank {r} beyond the file's ranks"))?;
        if slot.0 != u32::MAX {
            return Err(format!("duplicate rank {r}"));
        }
        *slot = (start, len);
    }
    let mut ordered_bytes = Vec::with_capacity(bytes.len());
    let mut ordered_offsets = Vec::with_capacity(n + 1);
    ordered_offsets.push(0u32);
    for (r, &(start, len)) in spans.iter().enumerate() {
        if start == u32::MAX {
            return Err(format!("rank {r} missing"));
        }
        ordered_bytes.extend_from_slice(&bytes[start as usize..start as usize + len as usize]);
        ordered_offsets.push(ordered_bytes.len() as u32);
    }
    Ok(TiktokenArena {
        bytes: ordered_bytes,
        offsets: ordered_offsets,
    })
}

/// Parse `tiktoken.model`: one `base64(bytes) rank` per line. Returns bytes by rank. The ranks
/// must be 0..n for the file's n records; a rank beyond them is refused before anything is sized
/// by it.
pub fn load_tiktoken(text: &str) -> Result<Vec<Vec<u8>>, String> {
    let arena = load_tiktoken_arena(text)?;
    Ok((0..arena.len()).map(|r| arena.get(r).to_vec()).collect())
}

/// Extract `pat_str`'s parts from `tokenization_kimi.py` (the raw-string list inside `"|".join([...])`).
pub fn pattern_from_py(py: &str) -> Option<Vec<String>> {
    let start = py.find("pat_str = \"|\".join([")?;
    let rest = &py[start..];
    let end = rest.find("])")?;
    let body = &rest[..end];
    let mut parts = vec![];
    let mut q = body;
    while let Some(a) = q.find("r\"\"\"") {
        let r = &q[a + 4..];
        let e = r.find("\"\"\"")?;
        parts.push(r[..e].to_string());
        q = &r[e + 3..];
    }
    Some(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ranges as code-point offsets, the form the expectations below were
    /// produced in: the reference's own `_encode_text_piece` slicing
    /// (Kimi-K3.1-Pro `d9e99b0792a5`), run on each input with tiktoken's
    /// encode replaced by a recorder. The reference makes no call for empty
    /// text; one empty range encodes to the same nothing.
    fn char_spans(text: &str) -> Vec<(usize, usize)> {
        let to_char = |byte: usize| text[..byte].chars().count();
        encode_chunks(text)
            .into_iter()
            .map(|range| (to_char(range.start), to_char(range.end)))
            .collect()
    }

    #[test]
    fn py_isspace_matches_python_str_isspace() {
        // `[c for c in range(0x110000) if chr(c).isspace()]`, Python 3.12.
        let python: Vec<u32> = vec![
            0x9, 0xa, 0xb, 0xc, 0xd, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680, 0x2000,
            0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028,
            0x2029, 0x202f, 0x205f, 0x3000,
        ];
        let ours: Vec<u32> = (0..=0x10ffff)
            .filter_map(char::from_u32)
            .filter(|&c| py_isspace(c))
            .map(u32::from)
            .collect();
        assert_eq!(ours, python);
    }

    /// Ranks are 0..n for n records: a gap, a duplicate or a rank past the records is refused,
    /// and a rank far past them is refused without sizing anything by it.
    #[test]
    fn tiktoken_ranks_must_number_the_records() {
        assert_eq!(
            load_tiktoken("YQ== 0\nYg== 1\n"),
            Ok(vec![b"a".to_vec(), b"b".to_vec()])
        );
        for text in [
            "YQ== 1\n",
            "YQ== 0\nYg== 0\n",
            "YQ== 400000000\n",
            "YQ== 4294967296\n",
            "YQ== 18446744073709551615\n",
        ] {
            assert!(load_tiktoken(text).is_err(), "{text:?}");
        }
    }

    #[test]
    fn short_text_is_one_chunk() {
        assert_eq!(encode_chunks(""), vec![0..0]);
        assert_eq!(encode_chunks("hello world"), vec![0..11]);
        let at_limit = "a".repeat(MAX_RUN_CHARS);
        assert_eq!(encode_chunks(&at_limit), vec![0..MAX_RUN_CHARS]);
    }

    #[test]
    fn long_runs_are_cut_like_the_reference() {
        let cases: Vec<(String, Vec<(usize, usize)>)> = vec![
            (
                "a".repeat(60_000),
                vec![(0, 25_000), (25_000, 50_000), (50_000, 60_000)],
            ),
            ("a".repeat(25_001), vec![(0, 25_000), (25_000, 25_001)]),
            (
                format!("{}x", " ".repeat(30_000)),
                vec![(0, 25_000), (25_000, 30_001)],
            ),
            // U+001C is whitespace to Python, so it runs with the spaces.
            (
                format!("{}{}", " ".repeat(20_000), "\u{1c}".repeat(10_000)),
                vec![(0, 25_000), (25_000, 30_000)],
            ),
            // Multi-byte code points count once.
            (
                "\u{3000}".repeat(30_000),
                vec![(0, 25_000), (25_000, 30_000)],
            ),
            ("水".repeat(30_000), vec![(0, 25_000), (25_000, 30_000)]),
            // A run restarts at every switch between whitespace and not.
            (
                format!("{} {}", "a".repeat(20_000), "b".repeat(20_000)),
                vec![(0, 40_001)],
            ),
            // A special token's text straddling the cut is split by it.
            (
                format!("{}<|end_of_msg|>{}", "a".repeat(24_995), "a".repeat(10)),
                vec![(0, 25_000), (25_000, 25_019)],
            ),
        ];
        for (text, want) in cases {
            let head: String = text.chars().take(8).collect();
            assert_eq!(char_spans(&text), want, "{head:?}");
        }
    }

    #[test]
    fn blocks_of_400k_code_points_restart_the_run() {
        // A 40,000-code-point run of 'b' starts at 380,000. The block cut
        // at 400,000 restarts it, so neither half exceeds 25,000.
        let text = format!("{}{}", "a ".repeat(190_000), "b".repeat(40_000));
        assert_eq!(char_spans(&text), vec![(0, 400_000), (400_000, 420_000)]);
        // Mixed text crossing two block boundaries, with multi-byte code
        // points so bytes and code points differ.
        let text = "Grüße aus Köln, 水の沸点. ".repeat(40_000);
        assert_eq!(
            char_spans(&text),
            vec![(0, 400_000), (400_000, 800_000), (800_000, 880_000)]
        );
    }

    #[test]
    fn chunks_tile_the_text_on_char_boundaries() {
        let text = format!("{}é{}", "x".repeat(30_000), " ".repeat(30_000));
        let chunks = encode_chunks(&text);
        assert_eq!(chunks.first().unwrap().start, 0);
        assert_eq!(chunks.last().unwrap().end, text.len());
        for pair in chunks.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
            assert!(text.is_char_boundary(pair[0].end));
        }
    }

    /// Exact copy of the original scalar `encode_chunks` implementation, used as differential
    /// oracle for all SIMD/SWAR backends.
    fn encode_chunks_scalar(text: &str) -> Vec<Range<usize>> {
        let mut chunks = Vec::new();
        let mut start = 0;
        if text.len() > MAX_RUN_CHARS {
            let mut block_chars = 0;
            let mut run = 0;
            let mut run_is_space = false;
            for (at, c) in text.char_indices() {
                if block_chars == BLOCK_CHARS {
                    chunks.push(start..at);
                    start = at;
                    block_chars = 0;
                }
                let space = py_isspace(c);
                if block_chars == 0 {
                    run = 0;
                    run_is_space = space;
                }
                block_chars += 1;
                if space == run_is_space {
                    run += 1;
                    if run > MAX_RUN_CHARS {
                        chunks.push(start..at);
                        start = at;
                        run = 1;
                    }
                } else {
                    run = 1;
                    run_is_space = space;
                }
            }
        }
        chunks.push(start..text.len());
        chunks
    }

    /// Asserts that `encode_chunks` and every compiled/supported SIMD & SWAR backend match
    /// `encode_chunks_scalar` identically and tile `text` on UTF-8 char boundaries.
    fn assert_all_backends_match(text: &str, label: &str) {
        let want = encode_chunks_scalar(text);
        let check = |got: Vec<Range<usize>>, backend: &str| {
            assert_eq!(got, want, "{label}: {backend} mismatch");
            assert_eq!(got.first().unwrap().start, 0, "{label}: {backend} start");
            assert_eq!(
                got.last().unwrap().end,
                text.len(),
                "{label}: {backend} end"
            );
            for pair in got.windows(2) {
                assert_eq!(
                    pair[0].end, pair[1].start,
                    "{label}: {backend} non-contiguous"
                );
                assert!(
                    text.is_char_boundary(pair[0].end),
                    "{label}: {backend} non-char-boundary"
                );
            }
        };

        check(encode_chunks(text), "encode_chunks");
        check(
            encode_chunks_with_cap(text, crate::SimdCap::Scalar),
            "cap_scalar",
        );
        check(
            encode_chunks_with_cap(text, crate::SimdCap::Bits128),
            "cap_bits128",
        );
        check(
            encode_chunks_with_cap(text, crate::SimdCap::Native),
            "cap_native",
        );
        check(scan_swar(text), "swar");

        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: SSE2 is baseline on x86_64.
            check(unsafe { scan_sse128(text) }, "sse128");
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("popcnt")
                && std::is_x86_feature_detected!("bmi1")
                && std::is_x86_feature_detected!("lzcnt")
            {
                // SAFETY: Feature flags verified directly above.
                check(unsafe { scan_avx2(text) }, "avx2");
            }
            if std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("popcnt")
                && std::is_x86_feature_detected!("bmi1")
                && std::is_x86_feature_detected!("lzcnt")
            {
                // SAFETY: Feature flags verified directly above.
                check(unsafe { scan_avx512(text) }, "avx512");
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON feature flag verified directly above.
                check(unsafe { scan_neon(text) }, "neon");
            }
        }
    }

    #[test]
    fn decode_py_isspace_matches_all_unicode_scalars() {
        let mut buf = [0u8; 4];
        for cp in 0..=0x10_FFFFu32 {
            let Some(c) = char::from_u32(cp) else {
                continue;
            };
            let s = c.encode_utf8(&mut buf);
            let got = decode_py_isspace(s.as_bytes(), 0);
            assert_eq!(got, (py_isspace(c), c.len_utf8()), "mismatch at U+{cp:04X}");
        }
    }

    #[test]
    fn every_ascii_byte_repeated_and_mixed() {
        for b in 0u8..128 {
            let c = b as char;
            // Pure run of 25,001 copies triggers a cut on every byte value.
            let mut pure = String::with_capacity(MAX_RUN_CHARS + 1);
            for _ in 0..=MAX_RUN_CHARS {
                pure.push(c);
            }
            assert_all_backends_match(&pure, &format!("ascii_pure_0x{b:02x}"));

            // Mixed with 'a' and ' ': distinguishes space bytes from non-space bytes across
            // every 64-byte window and at run cut boundaries.
            let mut with_nonspace = "a".repeat(MAX_RUN_CHARS);
            with_nonspace.push(c);
            with_nonspace.push_str(&"a".repeat(128));
            assert_all_backends_match(&with_nonspace, &format!("ascii_after_a_0x{b:02x}"));

            let mut with_space = " ".repeat(MAX_RUN_CHARS);
            with_space.push(c);
            with_space.push_str(&" ".repeat(128));
            assert_all_backends_match(&with_space, &format!("ascii_after_sp_0x{b:02x}"));
        }
    }

    #[test]
    fn boundary_stress_every_mod64_alignment() {
        // Exact lengths around 25k and 50k for both non-space and space runs.
        for &len in &[
            MAX_RUN_CHARS - 1,
            MAX_RUN_CHARS,
            MAX_RUN_CHARS + 1,
            2 * MAX_RUN_CHARS - 1,
            2 * MAX_RUN_CHARS,
            2 * MAX_RUN_CHARS + 1,
        ] {
            assert_all_backends_match(&"a".repeat(len), &format!("nonspace_{len}"));
            assert_all_backends_match(&" ".repeat(len), &format!("space_{len}"));
        }

        // Cuts landing at every mod-64 alignment 0..64:
        // - uniform run continuing through cut (`a^25001`)
        // - mixed window where cut occurs inside prefix (`a^25000 + a^m + ' ' + a^64`)
        // - exact 25,000 run followed immediately by flip (NO cut!) at every mod-64 offset
        for align in 0..64usize {
            let prefix = format!("{} ", "x".repeat(align));
            // Uniform cut at offset (align + 1 + 25_000) mod 64
            let s_cut = format!("{prefix}{}", "a".repeat(MAX_RUN_CHARS + 65));
            assert_all_backends_match(&s_cut, &format!("uniform_cut_align_{align}"));

            // Mixed window cut: run hits 25,000 inside a window that also contains a flip
            let s_mixed_cut = format!("{prefix}{} bbbbb", "a".repeat(MAX_RUN_CHARS + 1));
            assert_all_backends_match(&s_mixed_cut, &format!("mixed_cut_align_{align}"));

            // Exact 25,000 followed by immediate flip: must NOT cut
            let s_exact_flip = format!("{prefix}{} {}", "a".repeat(MAX_RUN_CHARS), "b".repeat(128));
            assert_all_backends_match(&s_exact_flip, &format!("exact_flip_align_{align}"));

            // Space run version
            let sp_prefix = format!("{}x", " ".repeat(align));
            let s_sp_cut = format!("{sp_prefix}{}x", "\t".repeat(MAX_RUN_CHARS + 1));
            assert_all_backends_match(&s_sp_cut, &format!("sp_cut_align_{align}"));
        }

        // Block boundaries at 399_999, 400_000, 400_001, 799_999, 800_000, 800_001.
        let pattern_800k = "ab ".repeat(266_670); // 800,010 ASCII chars
        for &chars in &[
            BLOCK_CHARS - 1,
            BLOCK_CHARS,
            BLOCK_CHARS + 1,
            BLOCK_CHARS + 64,
            2 * BLOCK_CHARS - 1,
            2 * BLOCK_CHARS,
            2 * BLOCK_CHARS + 1,
        ] {
            assert_all_backends_match(&pattern_800k[..chars], &format!("block_ascii_{chars}"));
        }

        // Run of exact length MAX_RUN_CHARS ending at char 400_000, followed by same class at
        // char 400_001: block cut restarts run, so only ONE cut at 400_000 (not two).
        let exact_25k_at_block = format!(
            "{}{}",
            "a ".repeat((BLOCK_CHARS - MAX_RUN_CHARS) / 2),
            "b".repeat(MAX_RUN_CHARS + 100)
        );
        assert_all_backends_match(&exact_25k_at_block, "exact_25k_at_400k_block");

        // Multi-byte prefixes shifting block_chars out of mod-64 sync before 400_000.
        for shift in [1usize, 3, 17, 31, 63] {
            let mut s = "水".repeat(shift);
            let rem = BLOCK_CHARS - shift;
            for k in 0..(rem + 70) {
                s.push(if k % 5 == 0 { ' ' } else { 'a' });
            }
            assert_all_backends_match(&s, &format!("block_nonascii_shift_{shift}"));
        }
    }

    #[test]
    fn unicode_whitespace_and_neighbors_every_alignment() {
        let unicode_spaces: &[char] = &[
            '\u{0085}', '\u{00A0}', '\u{1680}', '\u{2000}', '\u{2001}', '\u{2002}', '\u{2003}',
            '\u{2004}', '\u{2005}', '\u{2006}', '\u{2007}', '\u{2008}', '\u{2009}', '\u{200A}',
            '\u{2028}', '\u{2029}', '\u{202F}', '\u{205F}', '\u{3000}',
        ];
        let unicode_neighbors: &[char] = &[
            '\u{0084}', '\u{0086}', '\u{009F}', '\u{00A1}', '\u{167F}', '\u{1681}', '\u{1FFF}',
            '\u{200B}', '\u{2027}', '\u{202A}', '\u{202E}', '\u{2030}', '\u{205E}', '\u{2060}',
            '\u{2FFF}', '\u{3001}', '\u{3002}', '\u{4E00}', '😀',
        ];

        // Place every Unicode whitespace and neighbor char at exact mod-64 window offsets
        // (window start, middle, and all 3 straddling positions 61, 62, 63) right at the
        // 25,000-char run boundary.
        for &c in unicode_spaces.iter().chain(unicode_neighbors.iter()) {
            let mut s = String::new();
            for &target in &[0usize, 1, 31, 60, 61, 62, 63] {
                let pad = (target + 64 - ((MAX_RUN_CHARS + 1) % 64)) % 64;
                debug_assert_eq!((pad + 1 + MAX_RUN_CHARS) % 64, target);
                s.clear();
                for _ in 0..pad {
                    s.push('a');
                }
                s.push(' ');
                for _ in 0..MAX_RUN_CHARS {
                    s.push('b');
                }
                s.push(c);
                for _ in 0..64 {
                    s.push('b');
                }
                assert_all_backends_match(
                    &s,
                    &format!("u_{:04x}_after_nonsp_off{target}", c as u32),
                );

                s.clear();
                for _ in 0..pad {
                    s.push(' ');
                }
                s.push('x');
                for _ in 0..MAX_RUN_CHARS {
                    s.push(' ');
                }
                s.push(c);
                for _ in 0..64 {
                    s.push(' ');
                }
                assert_all_backends_match(&s, &format!("u_{:04x}_after_sp_off{target}", c as u32));
            }
        }

        // Long pure non-ASCII runs of 2-byte, 3-byte (space & non-space), and 4-byte chars.
        for &c in &[
            '\u{00A0}', '\u{1680}', '\u{2000}', '\u{205F}', '\u{3000}', '。', '水', '😀',
        ] {
            let s: String = std::iter::repeat_n(c, MAX_RUN_CHARS + 130).collect();
            assert_all_backends_match(&s, &format!("long_u_{:04x}", c as u32));
        }

        // Mixed CJK + ASCII + U+3000 crossing a 400,000-code-point block boundary.
        let cjk_block = "中文测试，句号。全角空格\u{3000}ASCII 123\n😀".repeat(20_000);
        assert_all_backends_match(&cjk_block, "cjk_block_crossing");
    }

    #[test]
    fn deterministic_differential_fuzz() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let pool: &[char] = &[
            'a', 'Z', '0', '!', '\x00', '\x08', '\t', '\n', '\x0b', '\x0c', '\r', '\x0e', '\x1b',
            '\x1c', '\x1d', '\x1e', '\x1f', ' ', '\x7f', '\u{0085}', '\u{00A0}', 'é', 'ß',
            '\u{1680}', '\u{2000}', '\u{200A}', '\u{200B}', '\u{2028}', '\u{2029}', '\u{202F}',
            '\u{205F}', '\u{2FFF}', '\u{3000}', '、', '。', '水', '汉', '한', '😀', '🚀',
        ];

        // 1. Short/medium strings (0..300 chars) exercising tail & single-window transitions
        //    directly on every backend (including below MAX_RUN_CHARS!).
        for case in 0..300usize {
            let len = (next_u64() as usize) % 280;
            let mut s = String::with_capacity(len * 3);
            for _ in 0..len {
                s.push(pool[(next_u64() as usize) % pool.len()]);
            }
            assert_all_backends_match(&s, &format!("fuzz_short_{case}"));
        }

        // 2. Long run-boundary fuzz strings (24,900..52,000 chars) with bursts of long runs,
        //    single-char flips, and mixed ASCII/UTF-8 windows.
        for case in 0..40usize {
            let mut s = String::with_capacity(60_000);
            let target_chars = 25_000 + ((next_u64() as usize) % 30_000);
            let mut count = 0;
            while count < target_chars {
                let mode = (next_u64() as usize) % 5;
                match mode {
                    0 => {
                        // Long same-class run near 25,000 (sometimes slightly under, exact, or over)
                        let run_len = (MAX_RUN_CHARS - 80) + ((next_u64() as usize) % 160);
                        let c = pool[(next_u64() as usize) % pool.len()];
                        for _ in 0..run_len {
                            s.push(c);
                        }
                        count += run_len;
                    }
                    1 => {
                        // Pure ASCII burst
                        let n = 1 + ((next_u64() as usize) % 200);
                        for _ in 0..n {
                            let b = (next_u64() as u8) & 0x7F;
                            s.push(b as char);
                        }
                        count += n;
                    }
                    2 => {
                        // Pure CJK + occasional U+3000/punctuation
                        let cjk = ['水', '汉', '字', '。', '、', '\u{3000}', '\n', ' '];
                        let n = 1 + ((next_u64() as usize) % 200);
                        for _ in 0..n {
                            s.push(cjk[(next_u64() as usize) % cjk.len()]);
                        }
                        count += n;
                    }
                    3 => {
                        // 2/3/4-byte Unicode whitespace & neighbor stress
                        let n = 1 + ((next_u64() as usize) % 128);
                        for _ in 0..n {
                            s.push(pool[(next_u64() as usize) % pool.len()]);
                        }
                        count += n;
                    }
                    _ => {
                        // Rapid alternating space/non-space
                        let n = 1 + ((next_u64() as usize) % 150);
                        for k in 0..n {
                            s.push(if k % 2 == 0 { ' ' } else { 'x' });
                        }
                        count += n;
                    }
                }
            }
            assert_all_backends_match(&s, &format!("fuzz_long_{case}"));
        }
    }

    #[test]
    fn scan_swar_64b_stride_miri() {
        // Exercises every branch of `scan_swar`'s 64-byte all-ASCII stride (mixed w[7],
        // uniform w[7] with backward flip in w[0..6], uniform 64-byte spaces/non-spaces,
        // non-ASCII break into step_one, and <64-byte tail) while staying fast under Miri.
        let mut s = String::new();
        // 64B mixed w[7]
        s.push_str("the quick brown fox jumps over the lazy dog and runs away fast! ");
        // 64B uniform w[7] ("aaaaaaaa") with flip in w[3]
        s.push_str("hello world foo bar baz 12345678aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
        // 64B uniform spaces
        s.push_str(&" ".repeat(64));
        // 64B uniform non-spaces
        s.push_str(&"x".repeat(64));
        // Non-ASCII inside a 64B chunk + tail < 64B
        s.push_str("prefix 水\u{3000}é suffix 1234567890 tail");
        assert_eq!(scan_swar(&s), vec![0..s.len()]);
    }

    /// Reference RFC 4648 base64 encoder used only in unit tests to generate test fixtures.
    fn b64_encode_ref(input: &[u8]) -> String {
        const ALPHA: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        for chunk in input.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(ALPHA[((n >> 18) & 63) as usize] as char);
            out.push(ALPHA[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                ALPHA[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                ALPHA[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    #[test]
    fn load_tiktoken_arena_padding_alphabet_empty_lines_and_ordering() {
        // Empty input and blank-lines-only input.
        for empty in ["", "\n", "\r\n\n\r\n"] {
            let arena = load_tiktoken_arena(empty).unwrap();
            assert_eq!(arena.len(), 0);
            assert_eq!(load_tiktoken(empty).unwrap(), Vec::<Vec<u8>>::new());
        }

        // Exercise every single byte 0..=255, all padding cases (0, 1, 2), empty token, and multi-quad
        // payloads covering all 64 base64 alphabet characters (`A-Z`, `a-z`, `0-9`, `+`, `/`).
        let mut payloads: Vec<Vec<u8>> = vec![
            vec![],
            vec![0x00],
            vec![0xFF],
            vec![0x00, 0x10],
            vec![0xFB, 0xEF, 0xBF], // encodes to "+/+/"
            b"Hello, world!".to_vec(),
            (0u8..=255).collect(),
        ];
        for b in 0u8..=255 {
            payloads.push(vec![b]);
        }
        for len in 1..=20usize {
            payloads.push(
                (0..len)
                    .map(|j| ((len * 37 + j * 13) & 0xFF) as u8)
                    .collect(),
            );
        }

        // 1. In-order with blank lines, CRLF, and optional '+' rank prefix.
        let mut in_order_text = String::from("\n\r\n");
        for (r, p) in payloads.iter().enumerate() {
            let b64 = b64_encode_ref(p);
            if r % 17 == 0 {
                in_order_text.push_str(&format!("{b64} +{r}\r\n\n"));
            } else {
                in_order_text.push_str(&format!("{b64} {r}\n"));
            }
        }
        let arena_in = load_tiktoken_arena(&in_order_text).unwrap();
        let vec_in = load_tiktoken(&in_order_text).unwrap();
        assert_eq!(arena_in.len(), payloads.len());
        assert_eq!(vec_in, payloads);
        for (r, want) in payloads.iter().enumerate() {
            assert_eq!(arena_in.get(r), want.as_slice(), "in-order rank {r}");
        }

        // 2. Out-of-order: in-order prefix (0..10), then reversed tail -> exercises prefix backfill.
        let mut mixed_text = String::new();
        for (r, p) in payloads.iter().enumerate().take(10) {
            mixed_text.push_str(&format!("{} {r}\n", b64_encode_ref(p)));
        }
        for (r, p) in payloads.iter().enumerate().skip(10).rev() {
            mixed_text.push_str(&format!("{} {r}\n", b64_encode_ref(p)));
        }
        let arena_mixed = load_tiktoken_arena(&mixed_text).unwrap();
        let vec_mixed = load_tiktoken(&mixed_text).unwrap();
        assert_eq!(arena_mixed, arena_in);
        assert_eq!(vec_mixed, payloads);

        // 3. Fully reversed from line 0.
        let mut rev_text = String::new();
        for (r, p) in payloads.iter().enumerate().rev() {
            rev_text.push_str(&format!("{} {r}\n", b64_encode_ref(p)));
        }
        let arena_rev = load_tiktoken_arena(&rev_text).unwrap();
        assert_eq!(arena_rev, arena_in);
        assert_eq!(load_tiktoken(&rev_text).unwrap(), payloads);
    }

    #[test]
    fn load_tiktoken_arena_rejects_malformed_base64_ranks_and_format() {
        let bad_cases = [
            // Malformed line format (missing space, extra space, leading/trailing space)
            "YQ==",
            "YQ== 0 ",
            " YQ== 0",
            "YQ==  0",
            "YQ== 0 extra",
            // Malformed base64 lengths (not multiple of 4)
            "A 0",
            "YQ 0",
            "YQ= 0",
            "YWJjZ 0",
            // Invalid base64 characters
            "!!!! 0",
            "YQ@= 0",
            "YQ\t= 0",
            "Y\u{00e9}== 0",
            "YWJj!!!! 0",
            // Invalid base64 padding (pad >= 3, interior '=', non-final quantum padding)
            "==== 0",
            "A=== 0",
            "AB=C 0",
            "A=BC 0",
            "=ABC 0",
            "YQ==YQ== 0",
            "YWI=YWJj 0",
            // Malformed / overflowing / negative ranks
            "YQ== ",
            "YQ== +",
            "YQ== -1",
            "YQ== 1a",
            "YQ== 18446744073709551616",
            "YQ== 99999999999999999999999999999",
            // Non-contiguous / beyond-n / duplicate ranks (both in-order prefix and out-of-order)
            "YQ== 1\n",
            "YQ== 0\nYg== 2\n",
            "Yg== 2\nYQ== 0\n",
            "YQ== 0\nYg== 0\n",
            "YQ== 0\nYg== 1\nYw== 0\n",
            "Yg== 1\nYQ== 0\nYw== 1\n",
            "YQ== 400000000\n",
            "YQ== 4294967296\n",
            "YQ== 18446744073709551615\n",
        ];
        for bad in bad_cases {
            assert!(
                load_tiktoken_arena(bad).is_err(),
                "arena should reject {bad:?}"
            );
            assert!(load_tiktoken(bad).is_err(), "vec should reject {bad:?}");
        }
    }
}
