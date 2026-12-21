//! The normalizer of a `tokenizer.json`: none, or Unicode NFC (Qwen3.5, Qwen3.6 and Qwen3.8).
//!
//! HF normalizes each stretch of text between the added tokens its first pass matches, and then
//! pre-tokenizes the normalized text. rtok does the same in [`crate::Tokenizer::encode_plain`], which
//! every encode reaches once for each such stretch.
//!
//! NFC here is HF's own. HF tokenizers normalizes with `unicode-normalization-alignments` (Unicode
//! 9.0, not the Unicode of the day), and so does rtok: Cargo resolves the two dependencies to one
//! crate in any build that links both.
//!
//! Most text is already NFC, so rtok builds normalized text only where NFC can change it. NFC never
//! acts across a *stable* character: one of combining class 0 that never combines with the
//! character before it (`NFC_Quick_Check=Yes`), such as any ASCII character. Canonical reordering
//! stops at it, it blocks every composition across it, and it composes with nothing before it. So
//! the text splits before each stable character into runs that normalize independently. A run whose
//! characters are all `NFC_Quick_Check=Yes` and in canonical order is NFC already (UAX #15's quick
//! check); only the other runs go through the crate's NFC.
use crate::Error;
use serde_json::Value;
use unicode_normalization_alignments::{
    IsNormalized, UnicodeNormalization, char::canonical_combining_class, is_nfc_quick,
};

/// What a `tokenizer.json` normalizer does to the text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalizer {
    /// None: `null`, or a `Sequence` of none.
    None,
    /// `NFC`, alone or as the one member of a `Sequence`.
    Nfc,
}

impl Normalizer {
    /// The normalizer `tokenizer.json` names; any other is refused. NFC's table is built here, at
    /// load, rather than on the first request.
    pub(crate) fn from_json(v: &Value) -> Result<Self, Error> {
        let one = |n: &Value| match n["type"].as_str() {
            Some("NFC") => {
                stable_bmp();
                Some(Normalizer::Nfc)
            }
            _ => None,
        };
        if v.is_null() {
            return Ok(Normalizer::None);
        }
        if v["type"] == "Sequence" {
            match v["normalizers"].as_array().map(Vec::as_slice) {
                Some([]) => return Ok(Normalizer::None),
                Some([n]) => {
                    if let Some(n) = one(n) {
                        return Ok(n);
                    }
                }
                _ => {}
            }
        } else if let Some(n) = one(v) {
            return Ok(n);
        }
        Err(Error("unsupported: normalizer".into()))
    }

    /// `s` normalized, or `None` when the normalizer leaves it as it is. HF normalizes only text
    /// (`&str`); bytes that are not UTF-8 are left as they are.
    #[inline]
    pub fn apply(self, s: &[u8]) -> Option<String> {
        self.apply_with_cap(s, crate::SimdCap::Native)
    }

    /// Like [`Self::apply`], honoring the runtime [`crate::SimdCap`].
    #[inline]
    pub fn apply_with_cap(self, s: &[u8], cap: crate::SimdCap) -> Option<String> {
        match self {
            Normalizer::None => None,
            Normalizer::Nfc => std::str::from_utf8(s)
                .ok()
                .and_then(|t| nfc_with_cap(t, cap)),
        }
    }

    /// Like [`Self::apply_with_cap`] for already-validated UTF-8 `&str`, skipping `from_utf8`.
    #[inline]
    pub fn apply_str_with_cap(self, s: &str, cap: crate::SimdCap) -> Option<String> {
        match self {
            Normalizer::None => None,
            Normalizer::Nfc => nfc_with_cap(s, cap),
        }
    }
}

/// Whether NFC never acts across `c` (see the module docs), from the crate's own data.
fn stable_slow(c: char) -> bool {
    c.is_ascii()
        || (canonical_combining_class(c) == 0
            && is_nfc_quick(std::iter::once(c)) == IsNormalized::Yes)
}

/// [`stable_slow`] for the Basic Multilingual Plane as a bitmap (8 KiB, built on first use), where
/// almost all text is.
fn stable_bmp() -> &'static [u64; 1024] {
    static BMP: std::sync::OnceLock<Box<[u64; 1024]>> = std::sync::OnceLock::new();
    BMP.get_or_init(|| {
        let mut bits = Box::new([0u64; 1024]);
        for c in (0..0x10000).filter_map(char::from_u32) {
            if stable_slow(c) {
                bits[c as usize >> 6] |= 1 << (c as usize & 63);
            }
        }
        bits
    })
}

#[cfg(test)]
#[inline]
fn stable(c: char, bmp: &[u64; 1024]) -> bool {
    match c as usize {
        cp @ 0..0x10000 => bmp[cp >> 6] >> (cp & 63) & 1 != 0,
        _ => stable_slow(c),
    }
}

/// Portable SWAR scan for the first byte `>= 0xCC` at or after `from`.
///
/// In valid UTF-8, every byte `< 0xCC` belongs to either ASCII (`0x00..=0x7F`), a 2-byte character
/// `< U+0300` (lead `0xC2..=0xCB`, cont `0x80..=0xBF`), or a continuation byte (`0x80..=0xBF`).
/// Every Unicode 9.0 scalar `< U+0300` has `CCC == 0` and `NFC_Quick_Check == Yes` (tested
/// exhaustively below), so NFC can leave any span of bytes `< 0xCC` untouched unless a byte
/// `>= 0xCC` follows immediately after it.
#[inline]
fn next_ge_cc_swar(b: &[u8], mut from: usize) -> Option<usize> {
    const HI: u64 = 0x8080_8080_8080_8080;
    const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    // For any byte `x >= 0x80`: `(x & 0x7F) + 0x34` sets bit 7 iff `x >= 0xCC` (max `0xB3`, zero
    // inter-byte carry). Masking with `w & HI` rejects bytes `< 0x80`.
    const ADD: u64 = 0x3434_3434_3434_3434;
    while let Some(block) = b.get(from..).and_then(<[u8]>::first_chunk::<32>) {
        let w0 = u64::from_le_bytes(block[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(block[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(block[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(block[24..32].try_into().unwrap());
        if ((w0 | w1 | w2 | w3) & HI) != 0 {
            let h0 = w0 & ((w0 & LO7) + ADD) & HI;
            if h0 != 0 {
                return Some(from + (h0.trailing_zeros() >> 3) as usize);
            }
            let h1 = w1 & ((w1 & LO7) + ADD) & HI;
            if h1 != 0 {
                return Some(from + 8 + (h1.trailing_zeros() >> 3) as usize);
            }
            let h2 = w2 & ((w2 & LO7) + ADD) & HI;
            if h2 != 0 {
                return Some(from + 16 + (h2.trailing_zeros() >> 3) as usize);
            }
            let h3 = w3 & ((w3 & LO7) + ADD) & HI;
            if h3 != 0 {
                return Some(from + 24 + (h3.trailing_zeros() >> 3) as usize);
            }
        }
        from += 32;
    }
    while let Some(word) = b.get(from..).and_then(<[u8]>::first_chunk::<8>) {
        let w = u64::from_le_bytes(*word);
        if (w & HI) != 0 {
            let hit = w & ((w & LO7) + ADD) & HI;
            if hit != 0 {
                return Some(from + (hit.trailing_zeros() >> 3) as usize);
            }
        }
        from += 8;
    }
    b[from..]
        .iter()
        .position(|&x| x >= 0xCC)
        .map(|at| from + at)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f")]
unsafe fn next_ge_cc_avx512(b: &[u8], mut from: usize) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = b.len();
    // SAFETY: caller verified AVX-512BW/F support; each load reads 64 bytes inside `b`.
    unsafe {
        let cc = _mm512_set1_epi8(0xCCu8 as i8);
        let ptr = b.as_ptr();
        while from + 64 <= len {
            let v = _mm512_loadu_si512(ptr.add(from) as *const __m512i);
            let mask = _mm512_cmpge_epu8_mask(v, cc);
            if mask != 0 {
                return Some(from + mask.trailing_zeros() as usize);
            }
            from += 64;
        }
    }
    next_ge_cc_swar(b, from)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn next_ge_cc_avx2(b: &[u8], mut from: usize) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = b.len();
    // SAFETY: caller verified AVX2 support; each load reads 32/64 bytes inside `b`.
    unsafe {
        let cc = _mm256_set1_epi8(0xCCu8 as i8);
        let ptr = b.as_ptr();
        while from + 64 <= len {
            let v0 = _mm256_loadu_si256(ptr.add(from) as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add(from + 32) as *const __m256i);
            let mx = _mm256_max_epu8(v0, v1);
            if _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(mx, cc), mx)) != 0 {
                let m0 =
                    _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(v0, cc), v0)) as u32;
                if m0 != 0 {
                    return Some(from + m0.trailing_zeros() as usize);
                }
                let m1 =
                    _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(v1, cc), v1)) as u32;
                return Some(from + 32 + m1.trailing_zeros() as usize);
            }
            from += 64;
        }
        while from + 32 <= len {
            let v = _mm256_loadu_si256(ptr.add(from) as *const __m256i);
            let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(v, cc), v)) as u32;
            if m != 0 {
                return Some(from + m.trailing_zeros() as usize);
            }
            from += 32;
        }
    }
    next_ge_cc_swar(b, from)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn next_ge_cc_sse128(b: &[u8], mut from: usize) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = b.len();
    // SAFETY: SSE2 is baseline on x86_64; each load reads 16/64 bytes inside `b`.
    unsafe {
        let cc = _mm_set1_epi8(0xCCu8 as i8);
        let ptr = b.as_ptr();
        while from + 64 <= len {
            let v0 = _mm_loadu_si128(ptr.add(from) as *const __m128i);
            let v1 = _mm_loadu_si128(ptr.add(from + 16) as *const __m128i);
            let v2 = _mm_loadu_si128(ptr.add(from + 32) as *const __m128i);
            let v3 = _mm_loadu_si128(ptr.add(from + 48) as *const __m128i);
            let mx = _mm_max_epu8(_mm_max_epu8(v0, v1), _mm_max_epu8(v2, v3));
            if _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(mx, cc), mx)) != 0 {
                break;
            }
            from += 64;
        }
        while from + 16 <= len {
            let v = _mm_loadu_si128(ptr.add(from) as *const __m128i);
            let m = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(v, cc), v)) as u32;
            if m != 0 {
                return Some(from + m.trailing_zeros() as usize);
            }
            from += 16;
        }
    }
    next_ge_cc_swar(b, from)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn next_ge_cc_neon(b: &[u8], mut from: usize) -> Option<usize> {
    use std::arch::aarch64::*;
    let len = b.len();
    // SAFETY: caller verified NEON support; each load reads 64 bytes inside `b`.
    unsafe {
        let ptr = b.as_ptr();
        while from + 64 <= len {
            let v0 = vld1q_u8(ptr.add(from));
            let v1 = vld1q_u8(ptr.add(from + 16));
            let v2 = vld1q_u8(ptr.add(from + 32));
            let v3 = vld1q_u8(ptr.add(from + 48));
            let mx = vmaxq_u8(vmaxq_u8(v0, v1), vmaxq_u8(v2, v3));
            if vmaxvq_u8(mx) >= 0xCC {
                break;
            }
            from += 64;
        }
    }
    next_ge_cc_swar(b, from)
}

/// The first byte at or after `from` that is `>= 0xCC` (i.e. starts a UTF-8 character `>= U+0300`).
/// Checks 8 bytes inline via SWAR first so short ASCII gaps between non-ASCII characters (e.g.
/// NFD-dense text) avoid out-of-line SIMD dispatch and `vzeroupper` overhead.
#[inline]
pub(crate) fn next_ge_cc(b: &[u8], mut from: usize, cap: crate::SimdCap) -> Option<usize> {
    const HI: u64 = 0x8080_8080_8080_8080;
    const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const ADD: u64 = 0x3434_3434_3434_3434;
    if let Some(word) = b.get(from..).and_then(<[u8]>::first_chunk::<8>) {
        let w = u64::from_le_bytes(*word);
        let hit = w & ((w & LO7) + ADD) & HI;
        if hit != 0 {
            return Some(from + (hit.trailing_zeros() / 8) as usize);
        }
        from += 8;
    } else {
        return b[from..]
            .iter()
            .position(|&x| x >= 0xCC)
            .map(|at| from + at);
    }
    if cap == crate::SimdCap::Scalar {
        return next_ge_cc_swar(b, from);
    }
    #[cfg(target_arch = "x86_64")]
    if b.len() - from >= 64 {
        if cap == crate::SimdCap::Native {
            if std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512f")
            {
                // SAFETY: AVX-512BW and AVX-512F support checked above.
                return unsafe { next_ge_cc_avx512(b, from) };
            }
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 support checked above.
                return unsafe { next_ge_cc_avx2(b, from) };
            }
        }
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { next_ge_cc_sse128(b, from) };
    }
    #[cfg(target_arch = "aarch64")]
    if b.len() - from >= 64 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON support checked above.
        return unsafe { next_ge_cc_neon(b, from) };
    }
    next_ge_cc_swar(b, from)
}

/// Start of the UTF-8 character immediately preceding byte index `at` (or 0 when `at == 0`).
#[inline(always)]
fn prev_char_start(b: &[u8], at: usize) -> usize {
    if at == 0 {
        return 0;
    }
    let mut p = at - 1;
    while p > 0 && b[p] & 0xC0 == 0x80 {
        p -= 1;
    }
    p
}

/// Cold fallback for rare 4-byte non-BMP scalars outside the fast-stable ranges.
#[cold]
#[inline(never)]
fn stable_non_bmp_slow(b0: u8, b1: u8, b2: u8, b3: u8) -> bool {
    let cp = (((b0 & 0x07) as u32) << 18)
        | (((b1 & 0x3F) as u32) << 12)
        | (((b2 & 0x3F) as u32) << 6)
        | ((b3 & 0x3F) as u32);
    char::from_u32(cp).is_some_and(stable_slow)
}

/// Whether valid UTF-8 byte sequence starting at `b[at]` (with `b[at] >= 0xCC` and
/// `b[at] not in 0xE4..=0xE9`) is Unicode 9.0 NFC-stable (`CCC == 0 && NFC_Quick_Check == Yes`).
///
/// Covers >99.5% of Chinese, Japanese, Korean, English punctuation, and emoji without touching the
/// 8 KiB `bmp` bitmap or calling `unicode-normalization-alignments` lookup tables (exhaustively
/// verified over all 1,112,064 Unicode scalars in `tests`).
#[inline(always)]
fn is_stable_suspect_at(b: &[u8], at: usize, bmp: &[u64; 1024]) -> bool {
    let b0 = b[at];
    if b0 < 0xE0 {
        if at + 2 > b.len() {
            return false;
        }
        // `0xCF..=0xD1` (Greek/Cyrillic) and `0xD3..=0xD5` are 100% Unicode 9.0 NFC-stable.
        if b0.wrapping_sub(0xCF) <= 2 || b0.wrapping_sub(0xD3) <= 2 {
            return true;
        }
        let cp = (((b0 & 0x1F) as usize) << 6) | ((b[at + 1] & 0x3F) as usize);
        return (bmp[cp >> 6] >> (cp & 63)) & 1 != 0;
    }
    if b0 < 0xF0 {
        if at + 3 > b.len() {
            return false;
        }
        let b1 = b[at + 1];
        // Fast-stable 3-byte Unicode 9.0 ranges (zero bitmap load):
        // - `EF B9..=BF xx` (`U+FE40..=U+FFFF`): all Fullwidth Forms (`，！？（）：；`) & halfwidth
        // - `E3 80 80..=A9` (`U+3000..=U+3029`), `E3 81 xx` (`U+3040..=U+307F`),
        //   `E3 83..=BF xx` (`U+30C0..=U+3FFF`): CJK punct (`。、「」《》【】`), Kana, CJK Ext A
        // - `E2 80 82..=BF` (`U+2002..=U+203F`): smart quotes, dashes, ellipsis (`‘’“”–—…`)
        // - `EB..=EE xx xx` (`U+B000..=U+EFFF`): Hangul Syllables & Private Use Area
        if (b0 == 0xEF && b1 >= 0xB9)
            || (b0 == 0xE3 && ((b1 == 0x80 && b[at + 2] < 0xAA) || b1 == 0x81 || b1 >= 0x83))
            || (b0 == 0xE2 && b1 == 0x80 && b[at + 2] >= 0x82)
            || b0.wrapping_sub(0xEB) <= 3
        {
            return true;
        }
        let cp = (((b0 & 0x0F) as usize) << 12)
            | (((b1 & 0x3F) as usize) << 6)
            | ((b[at + 2] & 0x3F) as usize);
        return (bmp[cp >> 6] >> (cp & 63)) & 1 != 0;
    }
    if at + 4 > b.len() {
        return false;
    }
    // All `F1..=F4` (Planes 4..16) and `F0 9F..=AE` (emoji `U+1F000..=U+1FFFF` and
    // CJK Ext B..E `U+20000..=U+2EFFF`) are Unicode 9.0 NFC-stable.
    let b1 = b[at + 1];
    if b0 > 0xF0 || b1.wrapping_sub(0x9F) <= (0xAE - 0x9F) {
        return true;
    }
    stable_non_bmp_slow(b0, b1, b[at + 2], b[at + 3])
}

/// Portable SWAR mask: bit `7 + 8*k` is 1 iff byte `k` of `w` is `>= 0xCC` and NOT in `0xE4..=0xE9`.
///
/// Every byte `< 0xCC` (ASCII, UTF-8 continuations, 2-byte `< U+0300`) and every lead byte in
/// `0xE4..=0xE9` (`U+4000..=U+9FFF`: CJK Ext A, Yijing, all BMP Han) is unconditionally Unicode 9.0
/// NFC-stable. Zero inter-byte carry because `v = w & 0x7F` satisfies `v + 0x34 <= 0xB3`.
#[inline(always)]
fn suspect_swar(w: u64) -> u64 {
    const HI: u64 = 0x8080_8080_8080_8080;
    const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const ADD_CC: u64 = 0x3434_3434_3434_3434;
    const ADD_E4: u64 = 0x1C1C_1C1C_1C1C_1C1C;
    const ADD_E9: u64 = 0x1616_1616_1616_1616;
    let v = w & LO7;
    let ge_cc = w & (v + ADD_CC) & HI;
    let e4_e9 = (v + ADD_E4) & !(v + ADD_E9);
    ge_cc & !e4_e9
}

#[inline(always)]
fn scan_suspect_swar_word(
    b: &[u8],
    base: usize,
    mut mask: u64,
    bmp: &[u64; 1024],
) -> Option<usize> {
    while mask != 0 {
        let tz = (mask.trailing_zeros() >> 3) as usize;
        mask &= mask - 1;
        let pos = base + tz;
        if !is_stable_suspect_at(b, pos, bmp) {
            return Some(pos);
        }
    }
    None
}

/// Pure-scalar 64-bit SWAR scan of valid UTF-8 `b[from..]` for the earliest NFC-unstable character,
/// bulk-skipping ASCII, `< U+0300`, and `U+4000..=U+9FFF` (`0xE4..=0xE9`) at 32 bytes/iter.
#[inline]
fn next_unstable_swar(b: &[u8], mut from: usize, bmp: &[u64; 1024]) -> Option<usize> {
    const HI: u64 = 0x8080_8080_8080_8080;
    while let Some(block) = b.get(from..).and_then(<[u8]>::first_chunk::<32>) {
        let w0 = u64::from_le_bytes(block[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(block[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(block[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(block[24..32].try_into().unwrap());
        if ((w0 | w1 | w2 | w3) & HI) != 0 {
            let s0 = suspect_swar(w0);
            let s1 = suspect_swar(w1);
            let s2 = suspect_swar(w2);
            let s3 = suspect_swar(w3);
            if (s0 | s1 | s2 | s3) != 0 {
                if s0 != 0
                    && let Some(p) = scan_suspect_swar_word(b, from, s0, bmp)
                {
                    return Some(p);
                }
                if s1 != 0
                    && let Some(p) = scan_suspect_swar_word(b, from + 8, s1, bmp)
                {
                    return Some(p);
                }
                if s2 != 0
                    && let Some(p) = scan_suspect_swar_word(b, from + 16, s2, bmp)
                {
                    return Some(p);
                }
                if s3 != 0
                    && let Some(p) = scan_suspect_swar_word(b, from + 24, s3, bmp)
                {
                    return Some(p);
                }
            }
        }
        from += 32;
    }
    while let Some(word) = b.get(from..).and_then(<[u8]>::first_chunk::<8>) {
        let w = u64::from_le_bytes(*word);
        if (w & HI) != 0 {
            let s = suspect_swar(w);
            if s != 0
                && let Some(p) = scan_suspect_swar_word(b, from, s, bmp)
            {
                return Some(p);
            }
        }
        from += 8;
    }
    while from < b.len() {
        let x = b[from];
        if x >= 0xCC && x.wrapping_sub(0xE4) > 5 && !is_stable_suspect_at(b, from, bmp) {
            return Some(from);
        }
        from += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f")]
unsafe fn next_unstable_avx512(b: &[u8], mut from: usize, bmp: &[u64; 1024]) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = b.len();
    // SAFETY: caller verified AVX-512BW/F support; each load reads 64 bytes inside `b`.
    unsafe {
        let cc = _mm512_set1_epi8(0xCCu8 as i8);
        let e4 = _mm512_set1_epi8(0xE4u8 as i8);
        let five = _mm512_set1_epi8(5);
        let ptr = b.as_ptr();
        while from + 64 <= len {
            let v = _mm512_loadu_si512(ptr.add(from) as *const __m512i);
            let ge_cc = _mm512_cmpge_epu8_mask(v, cc);
            if ge_cc != 0 {
                let in_han = _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, e4), five);
                let mut suspect = ge_cc & !in_han;
                while suspect != 0 {
                    let tz = suspect.trailing_zeros() as usize;
                    suspect &= suspect - 1;
                    let pos = from + tz;
                    if !is_stable_suspect_at(b, pos, bmp) {
                        return Some(pos);
                    }
                }
            }
            from += 64;
        }
    }
    next_unstable_swar(b, from, bmp)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn next_unstable_avx2(b: &[u8], mut from: usize, bmp: &[u64; 1024]) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = b.len();
    // SAFETY: caller verified AVX2 support; each load reads 32/64 bytes inside `b`.
    unsafe {
        let cc = _mm256_set1_epi8(0xCCu8 as i8);
        // `sub(v, 0x64)` maps `0xE4..=0xE9` to `-128..=-123` (`i8`), so `cmpgt(-122, sub(v, 0x64))`
        // is `0xFF` iff `v in 0xE4..=0xE9`.
        let c64 = _mm256_set1_epi8(0x64);
        let c_neg122 = _mm256_set1_epi8(-122);
        let ptr = b.as_ptr();
        while from + 64 <= len {
            let v0 = _mm256_loadu_si256(ptr.add(from) as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add(from + 32) as *const __m256i);
            let mx = _mm256_max_epu8(v0, v1);
            if _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(mx, cc), mx)) != 0 {
                let g0 = _mm256_cmpeq_epi8(_mm256_max_epu8(v0, cc), v0);
                let g1 = _mm256_cmpeq_epi8(_mm256_max_epu8(v1, cc), v1);
                let h0 = _mm256_cmpgt_epi8(c_neg122, _mm256_sub_epi8(v0, c64));
                let h1 = _mm256_cmpgt_epi8(c_neg122, _mm256_sub_epi8(v1, c64));
                let s0 = _mm256_andnot_si256(h0, g0);
                let s1 = _mm256_andnot_si256(h1, g1);
                let any = _mm256_or_si256(s0, s1);
                if _mm256_testz_si256(any, any) == 0 {
                    let mut suspect = (_mm256_movemask_epi8(s0) as u32 as u64)
                        | ((_mm256_movemask_epi8(s1) as u32 as u64) << 32);
                    while suspect != 0 {
                        let tz = suspect.trailing_zeros() as usize;
                        suspect &= suspect - 1;
                        let pos = from + tz;
                        if !is_stable_suspect_at(b, pos, bmp) {
                            return Some(pos);
                        }
                    }
                }
            }
            from += 64;
        }
        while from + 32 <= len {
            let v = _mm256_loadu_si256(ptr.add(from) as *const __m256i);
            let g = _mm256_cmpeq_epi8(_mm256_max_epu8(v, cc), v);
            let h = _mm256_cmpgt_epi8(c_neg122, _mm256_sub_epi8(v, c64));
            let mut suspect = _mm256_movemask_epi8(_mm256_andnot_si256(h, g)) as u32;
            while suspect != 0 {
                let tz = suspect.trailing_zeros() as usize;
                suspect &= suspect - 1;
                let pos = from + tz;
                if !is_stable_suspect_at(b, pos, bmp) {
                    return Some(pos);
                }
            }
            from += 32;
        }
    }
    next_unstable_swar(b, from, bmp)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn next_unstable_sse128(b: &[u8], mut from: usize, bmp: &[u64; 1024]) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = b.len();
    // SAFETY: SSE2 is baseline on x86_64; each load reads 16/64 bytes inside `b`.
    unsafe {
        let cc = _mm_set1_epi8(0xCCu8 as i8);
        let c64 = _mm_set1_epi8(0x64);
        let c_neg122 = _mm_set1_epi8(-122);
        let ptr = b.as_ptr();
        while from + 64 <= len {
            let v0 = _mm_loadu_si128(ptr.add(from) as *const __m128i);
            let v1 = _mm_loadu_si128(ptr.add(from + 16) as *const __m128i);
            let v2 = _mm_loadu_si128(ptr.add(from + 32) as *const __m128i);
            let v3 = _mm_loadu_si128(ptr.add(from + 48) as *const __m128i);
            let mx = _mm_max_epu8(_mm_max_epu8(v0, v1), _mm_max_epu8(v2, v3));
            if _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(mx, cc), mx)) != 0 {
                let s0 = _mm_andnot_si128(
                    _mm_cmpgt_epi8(c_neg122, _mm_sub_epi8(v0, c64)),
                    _mm_cmpeq_epi8(_mm_max_epu8(v0, cc), v0),
                );
                let s1 = _mm_andnot_si128(
                    _mm_cmpgt_epi8(c_neg122, _mm_sub_epi8(v1, c64)),
                    _mm_cmpeq_epi8(_mm_max_epu8(v1, cc), v1),
                );
                let s2 = _mm_andnot_si128(
                    _mm_cmpgt_epi8(c_neg122, _mm_sub_epi8(v2, c64)),
                    _mm_cmpeq_epi8(_mm_max_epu8(v2, cc), v2),
                );
                let s3 = _mm_andnot_si128(
                    _mm_cmpgt_epi8(c_neg122, _mm_sub_epi8(v3, c64)),
                    _mm_cmpeq_epi8(_mm_max_epu8(v3, cc), v3),
                );
                let any = _mm_or_si128(_mm_or_si128(s0, s1), _mm_or_si128(s2, s3));
                if _mm_movemask_epi8(any) != 0 {
                    let mut suspect = (_mm_movemask_epi8(s0) as u32 as u64)
                        | ((_mm_movemask_epi8(s1) as u32 as u64) << 16)
                        | ((_mm_movemask_epi8(s2) as u32 as u64) << 32)
                        | ((_mm_movemask_epi8(s3) as u32 as u64) << 48);
                    while suspect != 0 {
                        let tz = suspect.trailing_zeros() as usize;
                        suspect &= suspect - 1;
                        let pos = from + tz;
                        if !is_stable_suspect_at(b, pos, bmp) {
                            return Some(pos);
                        }
                    }
                }
            }
            from += 64;
        }
        while from + 16 <= len {
            let v = _mm_loadu_si128(ptr.add(from) as *const __m128i);
            let s = _mm_andnot_si128(
                _mm_cmpgt_epi8(c_neg122, _mm_sub_epi8(v, c64)),
                _mm_cmpeq_epi8(_mm_max_epu8(v, cc), v),
            );
            let mut suspect = _mm_movemask_epi8(s) as u32;
            while suspect != 0 {
                let tz = suspect.trailing_zeros() as usize;
                suspect &= suspect - 1;
                let pos = from + tz;
                if !is_stable_suspect_at(b, pos, bmp) {
                    return Some(pos);
                }
            }
            from += 16;
        }
    }
    next_unstable_swar(b, from, bmp)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn next_unstable_neon(b: &[u8], mut from: usize, bmp: &[u64; 1024]) -> Option<usize> {
    use std::arch::aarch64::*;
    const LANE_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let len = b.len();
    // SAFETY: caller verified NEON support; each load reads 64 bytes inside `b`.
    unsafe {
        let bits = vld1q_u8(LANE_BITS.as_ptr());
        let cc = vdupq_n_u8(0xCC);
        let e4 = vdupq_n_u8(0xE4);
        let five = vdupq_n_u8(5);
        let ptr = b.as_ptr();
        while from + 64 <= len {
            let v0 = vld1q_u8(ptr.add(from));
            let v1 = vld1q_u8(ptr.add(from + 16));
            let v2 = vld1q_u8(ptr.add(from + 32));
            let v3 = vld1q_u8(ptr.add(from + 48));
            let s0 = vbicq_u8(vcgeq_u8(v0, cc), vcleq_u8(vsubq_u8(v0, e4), five));
            let s1 = vbicq_u8(vcgeq_u8(v1, cc), vcleq_u8(vsubq_u8(v1, e4), five));
            let s2 = vbicq_u8(vcgeq_u8(v2, cc), vcleq_u8(vsubq_u8(v2, e4), five));
            let s3 = vbicq_u8(vcgeq_u8(v3, cc), vcleq_u8(vsubq_u8(v3, e4), five));
            let any = vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3));
            if vmaxvq_u8(any) != 0 {
                let p01 = vpaddq_u8(vandq_u8(s0, bits), vandq_u8(s1, bits));
                let p23 = vpaddq_u8(vandq_u8(s2, bits), vandq_u8(s3, bits));
                let p = vpaddq_u8(p01, p23);
                let mut suspect =
                    vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(p, p))).to_le();
                while suspect != 0 {
                    let tz = suspect.trailing_zeros() as usize;
                    suspect &= suspect - 1;
                    let pos = from + tz;
                    if !is_stable_suspect_at(b, pos, bmp) {
                        return Some(pos);
                    }
                }
            }
            from += 64;
        }
    }
    next_unstable_swar(b, from, bmp)
}

/// First byte index `>= from` of a Unicode 9.0 NFC-unstable character in valid UTF-8 `s`, or `None`
/// when every character in `s[from..]` is NFC-stable (hence already NFC).
///
/// When `LAZY_PREFIX` is true (used after an unstable island in `nfc_from_unstable`), scans up to
/// 64 bytes lazily in 8-byte SWAR words before dispatching to out-of-line SIMD, avoiding SIMD setup
/// and `vzeroupper` overhead on dense multilingual / NFD text while still accelerating long clean
/// tails after sparse NFD islands.
#[inline]
fn next_unstable<const LAZY_PREFIX: bool>(
    s: &str,
    mut from: usize,
    bmp: &[u64; 1024],
    cap: crate::SimdCap,
) -> Option<usize> {
    const HI: u64 = 0x8080_8080_8080_8080;
    let b = s.as_bytes();
    if from >= b.len() {
        return None;
    }
    if LAZY_PREFIX {
        let limit = (from + 64).min(b.len());
        while from + 8 <= limit {
            let word: &[u8; 8] = b[from..from + 8].try_into().unwrap();
            let w = u64::from_le_bytes(*word);
            if (w & HI) != 0 {
                let m = suspect_swar(w);
                if m != 0
                    && let Some(p) = scan_suspect_swar_word(b, from, m, bmp)
                {
                    return Some(p);
                }
            }
            from += 8;
        }
        if from >= b.len() {
            return None;
        }
    }
    if cap == crate::SimdCap::Scalar || b.len() - from < 64 {
        return next_unstable_swar(b, from, bmp);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if cap == crate::SimdCap::Native {
            if std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512f")
            {
                // SAFETY: AVX-512BW and AVX-512F support checked above.
                return unsafe { next_unstable_avx512(b, from, bmp) };
            }
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 support checked above.
                return unsafe { next_unstable_avx2(b, from, bmp) };
            }
        }
        // SAFETY: SSE2 is baseline on x86_64.
        return unsafe { next_unstable_sse128(b, from, bmp) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON support checked above.
        return unsafe { next_unstable_neon(b, from, bmp) };
    }
    #[allow(unreachable_code)]
    next_unstable_swar(b, from, bmp)
}

/// HF's NFC of `s` (`NormalizedString::nfc`), or `None` when NFC leaves `s` as it is.
pub fn nfc(s: &str) -> Option<String> {
    nfc_with_cap(s, crate::SimdCap::Native)
}

/// Like [`nfc`], honoring the runtime [`crate::SimdCap`].
pub fn nfc_with_cap(s: &str, cap: crate::SimdCap) -> Option<String> {
    let at = next_ge_cc(s.as_bytes(), 0, cap)?;
    nfc_from(s, at, cap)
}

/// Like [`nfc_with_cap`] when the caller already located `at`, the earliest byte `>= 0xCC` in `s`.
#[inline(never)]
pub(crate) fn nfc_from(s: &str, at: usize, cap: crate::SimdCap) -> Option<String> {
    let b = s.as_bytes();
    debug_assert!(at < b.len() && b[at] >= 0xCC);
    let bmp = stable_bmp();
    // Bulk-skip ASCII, `< U+0300`, BMP Han (`U+4000..=U+9FFF`), CJK/fullwidth punctuation, Hangul,
    // emoji, and all other stable characters at SIMD/SWAR speed. Real text that is already NFC
    // returns `None` here with zero allocation and zero per-character bookkeeping.
    let first_unstable = next_unstable::<false>(s, at, bmp, cap)?;
    nfc_from_unstable(s, first_unstable, bmp, cap)
}

/// Byte length of the UTF-8 character starting at `b[at]` in valid UTF-8.
#[inline(always)]
fn utf8_char_len(b0: u8) -> usize {
    if b0 < 0x80 {
        1
    } else if b0 < 0xE0 {
        2
    } else if b0 < 0xF0 {
        3
    } else {
        4
    }
}

/// Whether the UTF-8 character starting at `b[at]` in valid UTF-8 is NFC-stable.
#[cfg(test)]
#[inline(always)]
fn is_stable_char_at(b: &[u8], at: usize, bmp: &[u64; 1024]) -> bool {
    let b0 = b[at];
    b0 < 0xCC || b0.wrapping_sub(0xE4) <= 5 || is_stable_suspect_at(b, at, bmp)
}

/// Cold island-only NFC normalization starting at the first NFC-unstable character `u`.
///
/// Normalizes only minimal stable-to-stable islands `s[run..end]`, skipping `is_nfc_quick` and
/// `canonical_combining_class` lookups as soon as an island is marked `!normal`, and streaming
/// directly into `out` once any earlier island changed (zero intermediate `buf` copy).
#[cold]
#[inline(never)]
fn nfc_from_unstable(
    s: &str,
    mut u: usize,
    bmp: &[u64; 1024],
    cap: crate::SimdCap,
) -> Option<String> {
    let b = s.as_bytes();
    let mut copied = 0usize;
    let mut out: Option<String> = None;
    let mut buf = String::new();

    loop {
        // The character immediately before `u` is stable (or `u == 0`), so nothing before `run`
        // can compose with or reorder across `s[run..]`.
        let run = prev_char_start(b, u);

        // Scan the minimal unstable island `s[run..end]` until the next stable character.
        let mut at = u;
        let mut normal = true;
        let mut last_class = 0u8;
        while at < b.len() {
            let b0 = b[at];
            if b0 < 0xCC || b0.wrapping_sub(0xE4) <= 5 {
                break;
            }
            if is_stable_suspect_at(b, at, bmp) {
                break;
            }
            let clen = utf8_char_len(b0);
            if normal {
                let c = if b0 < 0xE0 {
                    let cp = (((b0 & 0x1F) as u32) << 6) | ((b[at + 1] & 0x3F) as u32);
                    char::from_u32(cp)
                } else if b0 < 0xF0 {
                    let cp = (((b0 & 0x0F) as u32) << 12)
                        | (((b[at + 1] & 0x3F) as u32) << 6)
                        | ((b[at + 2] & 0x3F) as u32);
                    char::from_u32(cp)
                } else {
                    s[at..].chars().next()
                };
                if let Some(c) = c {
                    if is_nfc_quick(std::iter::once(c)) != IsNormalized::Yes {
                        normal = false;
                    } else {
                        // `!stable(c)` with `is_nfc_quick == Yes` implies `CCC(c) != 0`.
                        let class = canonical_combining_class(c);
                        if last_class > class {
                            normal = false;
                        }
                        last_class = class;
                    }
                }
            }
            at += clen;
        }

        if !normal {
            if let Some(o) = out.as_mut() {
                o.push_str(&s[copied..run]);
                o.extend(s[run..at].nfc().map(|(c, _)| c));
                copied = at;
            } else {
                buf.clear();
                buf.extend(s[run..at].nfc().map(|(c, _)| c));
                if buf != s[run..at] {
                    let o = out.get_or_insert_with(|| String::with_capacity(s.len() + 16));
                    o.push_str(&s[copied..run]);
                    o.push_str(&buf);
                    copied = at;
                }
            }
        }
        if at >= b.len() {
            break;
        }
        // `b[at]` is guaranteed stable; start searching immediately after it.
        let next_start = at + utf8_char_len(b[at]);
        let Some(next_u) = next_unstable::<true>(s, next_start, bmp, cap) else {
            break;
        };
        u = next_u;
    }

    let mut out = out?;
    out.push_str(&s[copied..]);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The whole text through the crate, as HF normalizes it.
    fn hf_nfc(s: &str) -> String {
        s.nfc().map(|(c, _)| c).collect()
    }

    fn check(s: &str) {
        let want = hf_nfc(s);
        match nfc(s) {
            Some(got) => {
                assert_eq!(got, want, "{s:?}");
                assert_ne!(got, s, "{s:?}: reported a change that is none");
            }
            None => assert_eq!(want, s, "{s:?}: missed a change"),
        }
    }

    #[test]
    fn matches_the_crate_on_text_nfc_changes_and_text_it_does_not() {
        for s in [
            "",
            "plain ascii",
            "e\u{301}",
            "x\u{301}",
            "\u{301}leading mark",
            "a\u{316}\u{301}",
            "a\u{301}\u{316}",
            "=\u{338} <\u{338} >\u{338}",
            "\u{915}\u{93c} \u{958} \u{928}\u{94d}\u{928}",
            "\u{1100}\u{1161}\u{11a8} \u{ac00}\u{11a8}",
            "\u{645}\u{651}\u{64e} \u{645}\u{64e}\u{651}",
            "\u{212b} \u{2126} \u{f900} \u{2f800}",
            "\u{3b1}\u{313}\u{301} \u{1f04}",
            "\u{b47}\u{b3e} \u{b4b}",
            "\u{304b}\u{3099} \u{304c}",
            "Ｆｕｌｌ ½ ﬁ ſt",
            "水的沸点是一百摄氏度。今天天气怎么样？",
            "👨‍👩‍👧 🇺🇸 👍🏽",
            "tail\u{301}",
            "mid\u{301}dle and e\u{301}nd e\u{301}",
        ] {
            check(s);
        }
    }

    /// Every character NFC composes from parts: no part after the first is stable. Splitting
    /// before stable characters rests on this.
    #[test]
    fn no_character_composes_with_a_stable_one_before_it() {
        for c in (0x80u32..0x110000).filter_map(char::from_u32) {
            let parts: Vec<char> = std::iter::once(c).nfd().map(|(c, _)| c).collect();
            if parts.len() < 2 || hf_nfc(&c.to_string()) != c.to_string() {
                continue;
            }
            for &part in &parts[1..] {
                assert!(
                    !stable_slow(part),
                    "{c:?} composes from {parts:?}, and {part:?} is stable"
                );
            }
        }
    }

    /// Every character in front of and behind every kind of neighbour, including 2-byte Latin-1 /
    /// Extended-A (`< 0xCC`) bases immediately before combining marks and BMP Han bases.
    #[test]
    fn matches_the_crate_on_every_character_in_context() {
        let contexts = [
            "{}",
            "a{}",
            "ê{}",
            "é{}",
            "水{}",
            "{}\u{301}",
            "e{}\u{316}",
            "\u{1100}{}",
            "{}\u{3099}",
        ];
        for c in (0x80u32..0x110000).filter_map(char::from_u32) {
            for context in contexts {
                check(&context.replace("{}", c.encode_utf8(&mut [0; 4])));
            }
        }
    }

    /// Proof over all 1,112,064 Unicode 9.0 scalars that:
    /// - every scalar whose UTF-8 lead byte is `< 0xCC` (`< U+0300`) is NFC-stable (CCC == 0 and
    ///   `NFC_Quick_Check == Yes`), and every scalar `>= U+0300` has lead byte `>= 0xCC`;
    /// - every scalar whose UTF-8 lead byte is in `0xE4..=0xE9` (`U+4000..=U+9FFF`) is NFC-stable;
    /// - `is_stable_char_at` and `is_stable_suspect_at` agree with `stable_slow` for EVERY scalar;
    /// - `suspect_swar` matches `x >= 0xCC && !(0xE4..=0xE9)` for EVERY byte value `0..=255`.
    #[test]
    fn fast_skip_ranges_are_nfc_stable_for_all_unicode_scalars() {
        let bmp = stable_bmp();
        let mut buf = [0u8; 4];
        for b in 0u8..=255 {
            let w = u64::from_le_bytes([b; 8]);
            let want = if b >= 0xCC && !(0xE4..=0xE9).contains(&b) {
                0x8080_8080_8080_8080
            } else {
                0
            };
            assert_eq!(suspect_swar(w), want, "suspect_swar(0x{b:02X})");
        }
        for cp in 0u32..0x110000 {
            let Some(c) = char::from_u32(cp) else {
                continue;
            };
            let bytes = c.encode_utf8(&mut buf).as_bytes();
            let lt_cc = bytes[0] < 0xCC;
            assert_eq!(lt_cc, cp < 0x0300, "U+{cp:04X} bytes={bytes:02x?}");
            if lt_cc {
                assert!(stable_slow(c), "U+{cp:04X} (< 0xCC) is not NFC-stable");
                assert!(
                    bytes.iter().all(|&x| x < 0xCC),
                    "U+{cp:04X} has byte >= 0xCC"
                );
            } else {
                assert!(bytes[0] >= 0xCC, "U+{cp:04X} lead byte < 0xCC");
                assert!(
                    bytes[1..].iter().all(|&x| x < 0xCC),
                    "U+{cp:04X} continuation byte >= 0xCC"
                );
            }
            if (0xE4..=0xE9).contains(&bytes[0]) {
                assert!(
                    (0x4000..=0x9FFF).contains(&cp),
                    "U+{cp:04X} has lead 0xE4..=0xE9"
                );
                assert!(stable_slow(c), "U+{cp:04X} (E4..=E9) is not NFC-stable");
            }
            let fast = is_stable_char_at(bytes, 0, bmp);
            assert_eq!(fast, stable_slow(c), "is_stable_char_at U+{cp:04X}");
        }
    }

    #[test]
    fn next_unstable_and_dense_nfd_match_crate_all_caps() {
        let bmp = stable_bmp();
        // Exercise 64-byte SIMD boundaries, straddling 3/4-byte chars, pure Han + CJK punct,
        // dense NFD triggering exponential streaming batches, and trailing clean spans.
        let mut dense = String::new();
        for _ in 0..40 {
            dense.push_str("e\u{0301}a\u{0308}");
        }
        dense.push_str(&"水的沸点是一百摄氏度。今天天气怎么样？（测试），".repeat(10));
        for _ in 0..30 {
            dense.push_str("\u{1100}\u{1161}\u{11a8}");
        }
        let mut zalgo = String::from("prefix\n");
        for _ in 0..200 {
            zalgo.push('\u{0301}');
        }
        zalgo.push_str("水的沸点。");
        let mut straddle = "a".repeat(63);
        straddle.push('，'); // EF BC 8C straddling byte 63..66
        straddle.push_str("水的沸点。");
        straddle.push_str(&"b".repeat(50));
        straddle.push_str("e\u{0301}");

        for s in [dense.as_str(), zalgo.as_str(), straddle.as_str()] {
            let want = hf_nfc(s);
            let want_opt = (want != s).then_some(want);
            let want_first_u = s
                .char_indices()
                .find(|&(_, c)| !stable_slow(c))
                .map(|(i, _)| i);
            for cap in [
                crate::SimdCap::Scalar,
                crate::SimdCap::Bits128,
                crate::SimdCap::Native,
            ] {
                assert_eq!(
                    next_unstable::<false>(s, 0, bmp, cap),
                    want_first_u,
                    "{cap:?}"
                );
                assert_eq!(
                    next_unstable::<true>(s, 0, bmp, cap),
                    want_first_u,
                    "lazy {cap:?}"
                );
                assert_eq!(nfc_with_cap(s, cap), want_opt, "{cap:?}");
            }
        }
    }

    /// `next_ge_cc` and `next_ge_cc_swar` agree with byte-by-byte scan for every byte value at
    /// every position across buffers up to 140 bytes (exercising AVX-512, AVX2, NEON, SWAR, tail).
    #[test]
    fn next_ge_cc_matches_scalar_at_all_positions_and_bytes() {
        for len in [0usize, 1, 7, 8, 15, 31, 32, 63, 64, 65, 96, 128, 137] {
            let mut buf = vec![0xCB; len];
            for cap in [
                crate::SimdCap::Scalar,
                crate::SimdCap::Bits128,
                crate::SimdCap::Native,
            ] {
                assert_eq!(next_ge_cc(&buf, 0, cap), None, "all 0xCB {cap:?} len={len}");
            }
            assert_eq!(next_ge_cc_swar(&buf, 0), None, "swar all 0xCB len={len}");
            for pos in 0..len {
                for b in [0x00u8, 0x7F, 0x80, 0xBF, 0xCB, 0xCC, 0xCD, 0xE4, 0xF4, 0xFF] {
                    buf[pos] = b;
                    let want = (b >= 0xCC).then_some(pos);
                    for cap in [
                        crate::SimdCap::Scalar,
                        crate::SimdCap::Bits128,
                        crate::SimdCap::Native,
                    ] {
                        assert_eq!(
                            next_ge_cc(&buf, 0, cap),
                            want,
                            "{cap:?} len={len} pos={pos} b=0x{b:02X}"
                        );
                    }
                    assert_eq!(
                        next_ge_cc_swar(&buf, 0),
                        want,
                        "swar len={len} pos={pos} b=0x{b:02X}"
                    );
                }
                buf[pos] = 0xCB;
            }
        }
    }

    #[test]
    fn the_bitmap_is_the_crate_data() {
        let bmp = stable_bmp();
        for c in (0..0x110000).filter_map(char::from_u32) {
            assert_eq!(stable(c, bmp), stable_slow(c), "{c:?}");
        }
    }

    #[test]
    fn reads_the_normalizers_hf_writes() {
        let read = |v: Value| Normalizer::from_json(&v).ok();
        assert_eq!(read(Value::Null), Some(Normalizer::None));
        assert_eq!(
            read(serde_json::json!({"type": "Sequence", "normalizers": []})),
            Some(Normalizer::None)
        );
        assert_eq!(
            read(serde_json::json!({"type": "NFC"})),
            Some(Normalizer::Nfc)
        );
        assert_eq!(
            read(serde_json::json!({"type": "Sequence", "normalizers": [{"type": "NFC"}]})),
            Some(Normalizer::Nfc)
        );
        for other in [
            serde_json::json!({"type": "NFD"}),
            serde_json::json!({"type": "NFKC"}),
            serde_json::json!({"type": "Lowercase"}),
            serde_json::json!({"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Lowercase"}]}),
        ] {
            assert_eq!(read(other), None);
        }
    }

    #[test]
    fn apply_str_with_cap_and_nfc_from_match_all_caps() {
        let samples = [
            "",
            "plain ascii longer than sixty four bytes so every SIMD and 32-byte SWAR lane runs cleanly!",
            "café naïve résumé — Latin-1 < 0xCC bytes mixed with ASCII before an em-dash",
            "水的沸点是一百摄氏度。今天天气怎么样？（测试），顿号、书名号《规范》！",
            "水的沸点，e\u{0301}与汉字混合，再加一点😀👨‍👩‍👧emoji和tail e\u{0301}",
            "e\u{0301}",
            "a\u{0316}\u{0301} and \u{0301}leading and \u{1100}\u{1161}\u{11a8}",
        ];
        for s in samples {
            let want = hf_nfc(s);
            let want_opt = (want != s).then_some(want);
            for cap in [
                crate::SimdCap::Scalar,
                crate::SimdCap::Bits128,
                crate::SimdCap::Native,
            ] {
                assert_eq!(Normalizer::None.apply_str_with_cap(s, cap), None);
                assert_eq!(
                    Normalizer::Nfc.apply_str_with_cap(s, cap),
                    want_opt,
                    "{cap:?}: {s:?}"
                );
                assert_eq!(
                    Normalizer::Nfc.apply_with_cap(s.as_bytes(), cap),
                    want_opt,
                    "{cap:?} bytes: {s:?}"
                );
                let first_cc = next_ge_cc(s.as_bytes(), 0, cap);
                let from_cc = first_cc.and_then(|at| nfc_from(s, at, cap));
                assert_eq!(from_cc, want_opt, "nfc_from {cap:?}: {s:?}");
            }
        }
    }
}
