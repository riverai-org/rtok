//! The hand-written matcher for the Llama-3 pattern (GLM-5.3), kept as an alternative
//! scalar engine and as the SIMD front end's fallback for non-ASCII text:
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
use crate::pretok::decode_at;
use crate::tables::llama3_classes::*;

const F_S: u8 = 1;
const F_T: u8 = 2;
const F_M: u8 = 4;
const F_D: u8 = 8;
const F_R: u8 = 16;
const F_V: u8 = 32;
const F_E: u8 = 64;
const F_L: u8 = 128;

#[inline(always)]
pub fn class_of(cp: u32) -> u8 {
    STAGE2[STAGE1[(cp >> 8) as usize] as usize][(cp & 0xFF) as usize]
}

#[inline(always)]
fn fold_of(cp: u32) -> u8 {
    if cp < 128 {
        FOLD_ASCII[cp as usize]
    } else {
        FOLD_EXTRA
            .iter()
            .find(|(c, _)| *c == cp)
            .map(|(_, m)| *m)
            .unwrap_or(0)
    }
}

#[inline(always)]
fn class_at(s: &[u8], i: usize) -> (u8, usize, u32) {
    let b = s[i];
    if b < 0x80 {
        (STAGE2[STAGE1[0] as usize][b as usize], 1, b as u32)
    } else {
        let (cp, l) = decode_at(s, i);
        (class_of(cp), l, cp)
    }
}

#[inline(always)]
fn letters_end(s: &[u8], mut i: usize) -> usize {
    while i < s.len() {
        let (c, l, _) = class_at(s, i);
        if c & CL_L == 0 {
            break;
        }
        i += l;
    }
    i
}

/// End (exclusive) of the pre-token starting at `i`.
#[inline]
pub fn piece_end(s: &[u8], i: usize) -> usize {
    let n = s.len();
    let b = s[i];
    let (c, l, _) = class_at(s, i);
    // 1. contractions
    if b == b'\'' && i + 1 < n {
        let (_, l1, cp1) = class_at(s, i + 1);
        let m1 = fold_of(cp1);
        if m1 & (F_S | F_T | F_M | F_D) != 0 {
            return i + 1 + l1;
        }
        if m1 & (F_R | F_V | F_L) != 0 && i + 1 + l1 < n {
            let (_, l2, cp2) = class_at(s, i + 1 + l1);
            let m2 = fold_of(cp2);
            if (m1 & (F_R | F_V) != 0 && m2 & F_E != 0) || (m1 & F_L != 0 && m2 & F_L != 0) {
                return i + 1 + l1 + l2;
            }
        }
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if c & CL_L != 0 {
        return letters_end(s, i + l);
    }
    if c & CL_N == 0 && b != b'\r' && b != b'\n' && i + l < n {
        let (c1, l1, _) = class_at(s, i + l);
        if c1 & CL_L != 0 {
            return letters_end(s, i + l + l1);
        }
    }
    // 3. \p{N}{1,3}
    if c & CL_N != 0 {
        let mut j = i + l;
        for _ in 0..2 {
            if j < n {
                let (c1, l1, _) = class_at(s, j);
                if c1 & CL_N != 0 {
                    j += l1;
                    continue;
                }
            }
            break;
        }
        return j;
    }
    // 4. ' '?[^\s\p{L}\p{N}]+[\r\n]*
    {
        let mut j = if b == b' ' { i + 1 } else { i };
        if j < n {
            let (c1, l1, _) = class_at(s, j);
            if c1 & (CL_L | CL_N | CL_S) == 0 {
                j += l1;
                while j < n {
                    let (c2, l2, _) = class_at(s, j);
                    if c2 & (CL_L | CL_N | CL_S) != 0 {
                        break;
                    }
                    j += l2;
                }
                while j < n && (s[j] == b'\r' || s[j] == b'\n') {
                    j += 1;
                }
                return j;
            }
        }
    }
    // s[i] is whitespace. 5. \s*[\r\n]+  6. \s+(?!\S)  7. \s+
    let mut w = i;
    let mut last_start = i;
    let mut after_nl = 0usize;
    while w < n {
        let (c1, l1, _) = class_at(s, w);
        if c1 & CL_S == 0 {
            break;
        }
        if s[w] == b'\r' || s[w] == b'\n' {
            after_nl = w + 1;
        }
        last_start = w;
        w += l1;
    }
    if after_nl != 0 {
        return after_nl;
    }
    if w == n || last_start == i {
        return w;
    }
    last_start
}

#[inline(always)]
pub fn for_each_piece<F: FnMut(usize, usize)>(s: &[u8], mut f: F) {
    let mut i = 0;
    while i < s.len() {
        let e = piece_end(s, i);
        f(i, e);
        i = e;
    }
}
