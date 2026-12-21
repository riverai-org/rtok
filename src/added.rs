//! Added/special-token matching with HF's semantics: leftmost-longest over a set of literal strings
//! (aho-corasick `LeftmostLongest`, non-overlapping).
//!
//! Architecture:
//! 1. **Leaf SIMD 2-byte candidate prefilter (`Scanner`)**:
//!    Every SIMD scanner is a pure leaf function (zero out-of-line calls inside the scan loop, so
//!    vector constants stay pinned in registers with zero stack spills) that filters out 1-byte
//!    false positives inside the SIMD loop before returning a candidate position `p`:
//!    - Common prefix of length `>= 3` (`Lcp`): `memchr::memmem::Finder`.
//!    - `1..=3` distinct first bytes (`Pair1x1..3`, `First1`, `First2`, `First3`): 32-byte aligned
//!      128-byte unrolled 1-load/chunk SIMD first-byte scan (`AVX2` / `NEON`, `memchr` fallback),
//!      with inline exact 2nd-byte / unique-second-byte SIMD filter (e.g. `0xEF -> 0xBD`,
//!      `'/' -> 'n'`) and 8 KiB L1-resident `pair_ok` bitset filtering.
//!    - `firsts.len() > 3` with `min_len >= 2` and low 2-byte density (`Teddy2`): 2-byte nibble-
//!      shuffle Teddy SIMD filter (`AVX-512` / `AVX2` / `NEON`) + `pair_ok` verification.
//!    - `firsts.len() > 3` general (`Shufti1` / `Shufti2`): exact 1-byte SHUFTI SIMD nibble filter
//!      (1 table pair for `<= 8` high nibbles, 2 table pairs covering all 16 high nibbles with
//!      zero 1-byte false positives for any subset of all 256 bytes) + inline `pair_ok` bitset.
//! 2. **Verification (`longest_at`)**:
//!    - Tokens of length `>= 4`: open-addressed L1-resident 4-byte prefix table (`h4`) mapping each
//!      4-byte prefix directly to either a single-token tail inline compare (unique prefix fast
//!      path) or a path-compressed compact radix subtree rooted at depth 4 (SoA sorted
//!      `edge_bytes` + flat compressed `labels` arena).
//!    - Tokens of length `1..=3` (when present): compact radix subtree rooted by first byte.

use std::collections::BTreeMap;

const H4_EMPTY: u32 = u32::MAX;
const NO_TERM: u32 = u32::MAX;
const H4_HASH_MUL: u32 = 0x9E37_79B1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimdLevel {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Sse128,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl SimdLevel {
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx2")
            {
                return SimdLevel::Avx512;
            }
            if std::is_x86_feature_detected!("avx2") {
                return SimdLevel::Avx2;
            }
            if std::is_x86_feature_detected!("ssse3") {
                return SimdLevel::Sse128;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return SimdLevel::Neon;
            }
        }
        SimdLevel::Scalar
    }

    fn for_cap(cap: crate::SimdCap) -> Self {
        match cap {
            crate::SimdCap::Native => Self::detect(),
            crate::SimdCap::Bits128 => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("ssse3") {
                    return SimdLevel::Sse128;
                }
                #[cfg(target_arch = "aarch64")]
                if std::arch::is_aarch64_feature_detected!("neon") {
                    return SimdLevel::Neon;
                }
                SimdLevel::Scalar
            }
            crate::SimdCap::Scalar => SimdLevel::Scalar,
        }
    }

    #[inline(always)]
    fn to_cap(self) -> crate::SimdCap {
        match self {
            SimdLevel::Scalar => crate::SimdCap::Scalar,
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Sse128 => crate::SimdCap::Bits128,
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 | SimdLevel::Avx512 => crate::SimdCap::Native,
            #[cfg(target_arch = "aarch64")]
            SimdLevel::Neon => crate::SimdCap::Native,
        }
    }
}

#[derive(Clone, Copy)]
struct First1Spec {
    b0: u8,
    mode: u8,
    secs: [u8; 3],
}

/// Result of scanning `s[from..]` simultaneously for the next [`AddedSet`] match and the earliest
/// byte `>= 0xCC` (NFC quick-check trigger) strictly before that match (or up to `s.len()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FindWithCc {
    pub hit: Option<(usize, usize, u32)>,
    pub first_cc: Option<usize>,
}

/// Result of scanning `s[from..]` simultaneously for the earliest match of a primary (`added_a`)
/// or subsuming secondary (`added_b`) set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FirstAny {
    None,
    Primary(usize, usize, u32),
    Secondary(usize, usize, u32),
}

#[derive(Clone, Copy)]
struct H4Slot {
    prefix4: u32,
    /// `H4_EMPTY` if unoccupied; `(idx << 1)` for `singles[idx]`; `(node << 1) | 1` for
    /// `radix_nodes[node]` at depth 4.
    payload: u32,
}

#[derive(Clone, Copy)]
struct SingleTail {
    label_off: u32,
    tail_len: u32,
    id: u32,
}

#[derive(Clone, Copy)]
struct RadixNode {
    label_off: u32,
    label_len: u16,
    edge_count: u16,
    edge_off: u32,
    term: u32,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct Teddy2Tables {
    lo0: [u8; 16],
    hi0: [u8; 16],
    lo1: [u8; 16],
    hi1: [u8; 16],
    /// True iff `(lo0[b0&15] & hi0[b0>>4]) & (lo1[b1&15] & hi1[b1>>4]) != 0` matches `pair_ok`
    /// with zero false positives.
    exact: bool,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct Shufti1Tables {
    lo: [u8; 16],
    hi: [u8; 16],
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct Shufti2Tables {
    lo_a: [u8; 16],
    hi_a: [u8; 16],
    lo_b: [u8; 16],
    hi_b: [u8; 16],
}

#[derive(Clone, Copy)]
struct First2Spec {
    b0: u8,
    b1: u8,
    /// When `Some(s1)`, `b1` only ever pairs with `s1` (and `min_len >= 2`).
    b1_unique_sec: Option<u8>,
}

#[derive(Clone, Copy)]
struct First3Spec {
    bs: [u8; 3],
    /// When `Some(s2)`, `bs[2]` only ever pairs with `s2` (and `min_len >= 2`).
    b2_unique_sec: Option<u8>,
}

enum Scanner {
    Empty,
    Lcp {
        lcp: Box<[u8]>,
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        finder: Box<memchr::memmem::Finder<'static>>,
    },
    /// `min_len >= 2`, 1 first byte, 1..=3 exact second bytes.
    Pair1x1(u8, u8),
    Pair1x2(u8, u8, u8),
    Pair1x3(u8, [u8; 3]),
    /// `1..=3` distinct first bytes with inline `pair_ok` check.
    First1(u8),
    First2(First2Spec),
    First3(First3Spec),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Teddy2(Teddy2Tables),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Shufti1(Shufti1Tables),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Shufti2(Shufti2Tables),
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    Scalar1b,
}

pub struct AddedSet {
    scanner: Scanner,
    simd: SimdLevel,
    min_len: usize,
    has_len_lt4: bool,
    /// 256-bit exact first-byte mask (used in scalar fallbacks and 1-byte EOF checks).
    first_mask: [u64; 4],
    /// 8 KiB L1-resident 2-byte prefix bitset: bit `(b0 << 8) | b1` is set if any token starts
    /// with `[b0, b1]` or if a 1-byte token `[b0]` exists.
    pair_ok: Box<[u64; 1024]>,
    /// 128-byte inline 1,024-bit Bloom filter over 4-byte prefixes (all 1s when `has_len_lt4` is
    /// true, so leaf SIMD scanners can reject 4-byte near-misses inline without leaving the loop).
    h4_bloom: [u64; 16],
    /// Open-addressed 4-byte prefix hash table (`<= 25%` load factor).
    h4: Vec<H4Slot>,
    h4_mask: usize,
    h4_shift: u32,
    /// Unique `len >= 4` token tails referenced by `h4` entries with tag bit 0.
    singles: Vec<SingleTail>,
    /// Path-compressed radix nodes (used by multi-token `h4` buckets and `short_root`).
    radix_nodes: Vec<RadixNode>,
    /// Flat byte arena storing compressed edge labels and `singles` tails.
    labels: Vec<u8>,
    /// Sorted child dispatch bytes, contiguous per `RadixNode`.
    edge_bytes: Vec<u8>,
    /// Child `RadixNode` indices parallel to `edge_bytes`.
    edge_children: Vec<u32>,
    /// Root radix node per first byte for tokens of length `1..=3` (empty when `!has_len_lt4`).
    short_root: Vec<u32>,
    pub len: usize,
}

#[derive(Default)]
struct TmpNode {
    ch: BTreeMap<u8, usize>,
    term: Option<u32>,
}

fn build_radix_subtree(
    entries: &[(&[u8], u32)],
    radix_nodes: &mut Vec<RadixNode>,
    labels: &mut Vec<u8>,
    edge_bytes: &mut Vec<u8>,
    edge_children: &mut Vec<u32>,
) -> u32 {
    let mut tmp = vec![TmpNode::default()];
    for &(tail, id) in entries {
        let mut cur = 0usize;
        for &c in tail {
            cur = match tmp[cur].ch.get(&c) {
                Some(&next) => next,
                None => {
                    let next = tmp.len();
                    tmp.push(TmpNode::default());
                    tmp[cur].ch.insert(c, next);
                    next
                }
            };
        }
        tmp[cur].term = Some(id);
    }
    compress_and_emit(&tmp, 0, radix_nodes, labels, edge_bytes, edge_children)
}

fn compress_and_emit(
    tmp: &[TmpNode],
    root: usize,
    radix_nodes: &mut Vec<RadixNode>,
    labels: &mut Vec<u8>,
    edge_bytes: &mut Vec<u8>,
    edge_children: &mut Vec<u32>,
) -> u32 {
    let root_id = radix_nodes.len() as u32;
    radix_nodes.push(RadixNode {
        label_off: 0,
        label_len: 0,
        edge_count: 0,
        edge_off: 0,
        term: NO_TERM,
    });
    let mut stack = vec![(root, root_id)];
    while let Some((mut u, node_id)) = stack.pop() {
        let label_off = labels.len() as u32;
        let mut label_len = 0usize;
        while tmp[u].term.is_none() && tmp[u].ch.len() == 1 && label_len < u16::MAX as usize {
            let (&byte, &next) = tmp[u].ch.iter().next().unwrap();
            labels.push(byte);
            label_len += 1;
            u = next;
        }

        let n_ch = tmp[u].ch.len();
        let edge_off = edge_bytes.len() as u32;
        edge_bytes.reserve(n_ch);
        edge_children.reserve(n_ch);
        radix_nodes.reserve(n_ch);
        for (&byte, &child) in &tmp[u].ch {
            let cid = radix_nodes.len() as u32;
            radix_nodes.push(RadixNode {
                label_off: 0,
                label_len: 0,
                edge_count: 0,
                edge_off: 0,
                term: NO_TERM,
            });
            edge_bytes.push(byte);
            edge_children.push(cid);
            stack.push((child, cid));
        }

        radix_nodes[node_id as usize] = RadixNode {
            label_off,
            label_len: label_len as u16,
            edge_count: n_ch as u16,
            edge_off,
            term: tmp[u].term.unwrap_or(NO_TERM),
        };
    }
    root_id
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn build_teddy2(pairs: &[(u8, u8)]) -> Option<Teddy2Tables> {
    let mut by_b0_hi1: BTreeMap<(u8, u8), Vec<(u8, u8)>> = BTreeMap::new();
    for &(b0, b1) in pairs {
        by_b0_hi1.entry((b0, b1 >> 4)).or_default().push((b0, b1));
    }
    if by_b0_hi1.len() <= 8 {
        let mut lo0 = [0u8; 16];
        let mut hi0 = [0u8; 16];
        let mut lo1 = [0u8; 16];
        let mut hi1 = [0u8; 16];
        for (k, group) in by_b0_hi1.values().enumerate() {
            let bit = 1u8 << k;
            for &(b0, b1) in group {
                lo0[(b0 & 0x0F) as usize] |= bit;
                hi0[(b0 >> 4) as usize] |= bit;
                lo1[(b1 & 0x0F) as usize] |= bit;
                hi1[(b1 >> 4) as usize] |= bit;
            }
        }
        return Some(Teddy2Tables {
            lo0,
            hi0,
            lo1,
            hi1,
            exact: true,
        });
    }

    let mut by_hi0_b1: BTreeMap<(u8, u8), Vec<(u8, u8)>> = BTreeMap::new();
    for &(b0, b1) in pairs {
        by_hi0_b1.entry((b0 >> 4, b1)).or_default().push((b0, b1));
    }
    if by_hi0_b1.len() <= 8 {
        let mut lo0 = [0u8; 16];
        let mut hi0 = [0u8; 16];
        let mut lo1 = [0u8; 16];
        let mut hi1 = [0u8; 16];
        for (k, group) in by_hi0_b1.values().enumerate() {
            let bit = 1u8 << k;
            for &(b0, b1) in group {
                lo0[(b0 & 0x0F) as usize] |= bit;
                hi0[(b0 >> 4) as usize] |= bit;
                lo1[(b1 & 0x0F) as usize] |= bit;
                hi1[(b1 >> 4) as usize] |= bit;
            }
        }
        return Some(Teddy2Tables {
            lo0,
            hi0,
            lo1,
            hi1,
            exact: true,
        });
    }

    let groups: Vec<&Vec<(u8, u8)>> = if by_b0_hi1.len() <= by_hi0_b1.len() {
        by_b0_hi1.values().collect()
    } else {
        by_hi0_b1.values().collect()
    };
    if groups.len() > 24 {
        return None;
    }

    let mut b_lo0 = [0u16; 8];
    let mut b_hi0 = [0u16; 8];
    let mut b_lo1 = [0u16; 8];
    let mut b_hi1 = [0u16; 8];
    for group in groups {
        let mut g_lo0 = 0u16;
        let mut g_hi0 = 0u16;
        let mut g_lo1 = 0u16;
        let mut g_hi1 = 0u16;
        for &(b0, b1) in group {
            g_lo0 |= 1u16 << (b0 & 0x0F);
            g_hi0 |= 1u16 << (b0 >> 4);
            g_lo1 |= 1u16 << (b1 & 0x0F);
            g_hi1 |= 1u16 << (b1 >> 4);
        }
        let mut best_k = 0usize;
        let mut best_delta = u32::MAX;
        for k in 0..8 {
            let old_area = b_lo0[k].count_ones()
                * b_hi0[k].count_ones()
                * b_lo1[k].count_ones()
                * b_hi1[k].count_ones();
            let new_area = (b_lo0[k] | g_lo0).count_ones()
                * (b_hi0[k] | g_hi0).count_ones()
                * (b_lo1[k] | g_lo1).count_ones()
                * (b_hi1[k] | g_hi1).count_ones();
            let delta = new_area - old_area;
            if delta < best_delta {
                best_delta = delta;
                best_k = k;
            }
        }
        b_lo0[best_k] |= g_lo0;
        b_hi0[best_k] |= g_hi0;
        b_lo1[best_k] |= g_lo1;
        b_hi1[best_k] |= g_hi1;
    }

    let mut total_area = 0u32;
    for k in 0..8 {
        total_area += b_lo0[k].count_ones()
            * b_hi0[k].count_ones()
            * b_lo1[k].count_ones()
            * b_hi1[k].count_ones();
    }
    if total_area > 512 {
        return None;
    }

    let mut lo0 = [0u8; 16];
    let mut hi0 = [0u8; 16];
    let mut lo1 = [0u8; 16];
    let mut hi1 = [0u8; 16];
    for k in 0..8 {
        let bit = 1u8 << k;
        for nib in 0..16 {
            if (b_lo0[k] >> nib) & 1 != 0 {
                lo0[nib] |= bit;
            }
            if (b_hi0[k] >> nib) & 1 != 0 {
                hi0[nib] |= bit;
            }
            if (b_lo1[k] >> nib) & 1 != 0 {
                lo1[nib] |= bit;
            }
            if (b_hi1[k] >> nib) & 1 != 0 {
                hi1[nib] |= bit;
            }
        }
    }
    Some(Teddy2Tables {
        lo0,
        hi0,
        lo1,
        hi1,
        exact: false,
    })
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn build_shufti(firsts: &[u8]) -> Scanner {
    let mut hi_present = [false; 16];
    for &b in firsts {
        hi_present[(b >> 4) as usize] = true;
    }
    let n_hi = hi_present.iter().filter(|&&x| x).count();
    if n_hi <= 8 {
        let mut lo = [0u8; 16];
        let mut hi = [0u8; 16];
        let mut hi_bit = [0u8; 16];
        let mut next_bit = 0u8;
        for (h, &present) in hi_present.iter().enumerate() {
            if present {
                let bit = 1u8 << next_bit;
                hi[h] = bit;
                hi_bit[h] = bit;
                next_bit += 1;
            }
        }
        for &b in firsts {
            lo[(b & 0x0F) as usize] |= hi_bit[(b >> 4) as usize];
        }
        Scanner::Shufti1(Shufti1Tables { lo, hi })
    } else {
        let mut lo_a = [0u8; 16];
        let mut hi_a = [0u8; 16];
        let mut lo_b = [0u8; 16];
        let mut hi_b = [0u8; 16];
        for h in 0..8 {
            if hi_present[h] {
                hi_a[h] = 1u8 << h;
            }
        }
        for h in 8..16 {
            if hi_present[h] {
                hi_b[h] = 1u8 << (h - 8);
            }
        }
        for &b in firsts {
            let h = (b >> 4) as usize;
            let l = (b & 0x0F) as usize;
            if h < 8 {
                lo_a[l] |= 1u8 << h;
            } else {
                lo_b[l] |= 1u8 << (h - 8);
            }
        }
        Scanner::Shufti2(Shufti2Tables {
            lo_a,
            hi_a,
            lo_b,
            hi_b,
        })
    }
}

fn unique_second_byte(pairs: &[(u8, u8)], b0: u8) -> Option<u8> {
    let mut found: Option<u8> = None;
    for &(x0, x1) in pairs {
        if x0 == b0 {
            match found {
                None => found = Some(x1),
                Some(prev) if prev != x1 => return None,
                Some(_) => {}
            }
        }
    }
    found
}

#[inline(always)]
fn load_u32_le_slice(s: &[u8]) -> u32 {
    u32::from_le_bytes([s[0], s[1], s[2], s[3]])
}

/// Inline short-slice byte equality: avoids indirect `bcmp@PLT` calls for the 1–16 byte tails and
/// radix labels that cover >99% of added-token comparisons.
#[inline(always)]
fn bytes_eq_short(a: &[u8], b: &[u8]) -> bool {
    let n = a.len();
    debug_assert_eq!(n, b.len());
    if n >= 8 {
        if n <= 16 {
            let a0 = u64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]);
            let b0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            let a_hi = &a[n - 8..];
            let b_hi = &b[n - 8..];
            let a1 = u64::from_le_bytes([
                a_hi[0], a_hi[1], a_hi[2], a_hi[3], a_hi[4], a_hi[5], a_hi[6], a_hi[7],
            ]);
            let b1 = u64::from_le_bytes([
                b_hi[0], b_hi[1], b_hi[2], b_hi[3], b_hi[4], b_hi[5], b_hi[6], b_hi[7],
            ]);
            return (a0 == b0) & (a1 == b1);
        }
        return a == b;
    }
    if n >= 4 {
        let a0 = u32::from_le_bytes([a[0], a[1], a[2], a[3]]);
        let b0 = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let a_hi = &a[n - 4..];
        let b_hi = &b[n - 4..];
        let a1 = u32::from_le_bytes([a_hi[0], a_hi[1], a_hi[2], a_hi[3]]);
        let b1 = u32::from_le_bytes([b_hi[0], b_hi[1], b_hi[2], b_hi[3]]);
        return (a0 == b0) & (a1 == b1);
    }
    if n >= 2 {
        return a[0] == b[0] && a[1] == b[1] && a[n - 1] == b[n - 1];
    }
    if n == 1 {
        return a[0] == b[0];
    }
    true
}

impl AddedSet {
    pub fn new(tokens: &[(Vec<u8>, u32)]) -> AddedSet {
        Self::new_with_simd(tokens, SimdLevel::detect())
    }

    pub fn set_simd_cap(&mut self, cap: crate::SimdCap) {
        self.simd = SimdLevel::for_cap(cap);
    }

    fn new_with_simd(tokens: &[(Vec<u8>, u32)], simd: SimdLevel) -> AddedSet {
        for (b, _) in tokens {
            assert!(!b.is_empty());
        }
        if tokens.is_empty() {
            return AddedSet {
                scanner: Scanner::Empty,
                simd,
                min_len: 0,
                has_len_lt4: false,
                first_mask: [0; 4],
                pair_ok: Box::new([0u64; 1024]),
                h4_bloom: [0; 16],
                h4: Vec::new(),
                h4_mask: 0,
                h4_shift: 0,
                singles: Vec::new(),
                radix_nodes: Vec::new(),
                labels: Vec::new(),
                edge_bytes: Vec::new(),
                edge_children: Vec::new(),
                short_root: Vec::new(),
                len: 0,
            };
        }

        let mut dedup: BTreeMap<&[u8], u32> = BTreeMap::new();
        for (b, id) in tokens {
            dedup.insert(b.as_slice(), *id);
        }

        let mut min_len = usize::MAX;
        let mut first_mask = [0u64; 4];
        let mut pair_ok = Box::new([0u64; 1024]);
        let mut short_by_b0: BTreeMap<u8, Vec<(&[u8], u32)>> = BTreeMap::new();
        let mut long_by_p4: BTreeMap<u32, Vec<(&[u8], u32)>> = BTreeMap::new();
        let mut pairs_set: Vec<(u8, u8)> = Vec::new();
        let mut lcp: &[u8] = dedup.keys().next().unwrap();

        for (&b, &id) in &dedup {
            min_len = min_len.min(b.len());
            let mut k = 0usize;
            let lim = lcp.len().min(b.len());
            while k < lim && lcp[k] == b[k] {
                k += 1;
            }
            lcp = &lcp[..k];

            let b0 = b[0];
            first_mask[(b0 >> 6) as usize] |= 1u64 << (b0 & 63);
            if b.len() == 1 {
                let base = (b0 as usize) * 4;
                pair_ok[base] = u64::MAX;
                pair_ok[base + 1] = u64::MAX;
                pair_ok[base + 2] = u64::MAX;
                pair_ok[base + 3] = u64::MAX;
            } else {
                let b1 = b[1];
                let idx = ((b0 as usize) << 8) | (b1 as usize);
                pair_ok[idx >> 6] |= 1u64 << (idx & 63);
                pairs_set.push((b0, b1));
            }

            if b.len() < 4 {
                short_by_b0.entry(b0).or_default().push((&b[1..], id));
            } else {
                let p4 = load_u32_le_slice(b);
                long_by_p4.entry(p4).or_default().push((b, id));
            }
        }

        let mut firsts: Vec<u8> = Vec::new();
        for b in 0..=255u8 {
            if (first_mask[(b >> 6) as usize] >> (b & 63)) & 1 != 0 {
                firsts.push(b);
            }
        }
        pairs_set.sort_unstable();
        pairs_set.dedup();

        let mut singles: Vec<SingleTail> = Vec::new();
        let mut radix_nodes: Vec<RadixNode> = Vec::new();
        let mut labels: Vec<u8> = Vec::new();
        let mut edge_bytes: Vec<u8> = Vec::new();
        let mut edge_children: Vec<u32> = Vec::new();

        let has_len_lt4 = !short_by_b0.is_empty();
        let mut h4_bloom = if has_len_lt4 {
            [u64::MAX; 16]
        } else {
            [0u64; 16]
        };
        if !has_len_lt4 {
            for &p4 in long_by_p4.keys() {
                let bit = (p4.wrapping_mul(H4_HASH_MUL) >> 22) as usize;
                h4_bloom[bit >> 6] |= 1u64 << (bit & 63);
            }
        }
        let mut short_root = if has_len_lt4 {
            vec![NO_TERM; 256]
        } else {
            Vec::new()
        };
        for (b0, group) in &short_by_b0 {
            let root_node = build_radix_subtree(
                group,
                &mut radix_nodes,
                &mut labels,
                &mut edge_bytes,
                &mut edge_children,
            );
            short_root[*b0 as usize] = root_node;
        }

        let (h4, h4_mask, h4_shift) = if long_by_p4.is_empty() {
            (Vec::new(), 0usize, 0u32)
        } else {
            let cap = long_by_p4
                .len()
                .saturating_mul(4)
                .next_power_of_two()
                .max(64);
            let mask = cap - 1;
            let shift = 32 - cap.trailing_zeros();
            let mut table = vec![
                H4Slot {
                    prefix4: 0,
                    payload: H4_EMPTY,
                };
                cap
            ];
            for (p4, group) in &long_by_p4 {
                let payload = if group.len() == 1 {
                    let (b, id) = group[0];
                    let off = labels.len() as u32;
                    labels.extend_from_slice(&b[4..]);
                    let s_idx = singles.len() as u32;
                    assert!((s_idx as usize) < (u32::MAX as usize >> 1));
                    singles.push(SingleTail {
                        label_off: off,
                        tail_len: (b.len() - 4) as u32,
                        id,
                    });
                    s_idx << 1
                } else {
                    let tails: Vec<(&[u8], u32)> =
                        group.iter().map(|&(b, id)| (&b[4..], id)).collect();
                    let node_idx = build_radix_subtree(
                        &tails,
                        &mut radix_nodes,
                        &mut labels,
                        &mut edge_bytes,
                        &mut edge_children,
                    );
                    assert!((node_idx as usize) < (u32::MAX as usize >> 1));
                    (node_idx << 1) | 1
                };
                let mut slot = (p4.wrapping_mul(H4_HASH_MUL) >> shift) as usize;
                while table[slot].payload != H4_EMPTY {
                    slot = (slot + 1) & mask;
                }
                table[slot] = H4Slot {
                    prefix4: *p4,
                    payload,
                };
            }
            (table, mask, shift)
        };

        let scanner = if min_len >= 2 && lcp.len() >= 3 {
            Scanner::Lcp {
                lcp: lcp.to_vec().into_boxed_slice(),
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                finder: Box::new(memchr::memmem::Finder::new(lcp).into_owned()),
            }
        } else if min_len >= 2 && firsts.len() == 1 && pairs_set.len() == 1 {
            Scanner::Pair1x1(pairs_set[0].0, pairs_set[0].1)
        } else if min_len >= 2 && firsts.len() == 1 && pairs_set.len() == 2 {
            Scanner::Pair1x2(firsts[0], pairs_set[0].1, pairs_set[1].1)
        } else if min_len >= 2 && firsts.len() == 1 && pairs_set.len() == 3 {
            Scanner::Pair1x3(firsts[0], [pairs_set[0].1, pairs_set[1].1, pairs_set[2].1])
        } else {
            match firsts.len() {
                1 => Scanner::First1(firsts[0]),
                2 => {
                    let (mut b0, mut b1) = (firsts[0], firsts[1]);
                    let mut b1_unique_sec = None;
                    if min_len >= 2 {
                        if let Some(s1) = unique_second_byte(&pairs_set, b1) {
                            b1_unique_sec = Some(s1);
                        } else if let Some(s0) = unique_second_byte(&pairs_set, b0) {
                            std::mem::swap(&mut b0, &mut b1);
                            b1_unique_sec = Some(s0);
                        }
                    }
                    Scanner::First2(First2Spec {
                        b0,
                        b1,
                        b1_unique_sec,
                    })
                }
                3 => {
                    let mut bs = [firsts[0], firsts[1], firsts[2]];
                    let mut b2_unique_sec = None;
                    if min_len >= 2 {
                        for idx in (0..3).rev() {
                            if let Some(sec) = unique_second_byte(&pairs_set, bs[idx]) {
                                bs.swap(idx, 2);
                                b2_unique_sec = Some(sec);
                                break;
                            }
                        }
                    }
                    Scanner::First3(First3Spec { bs, b2_unique_sec })
                }
                _ => {
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    {
                        if min_len >= 2
                            && let Some(teddy) = build_teddy2(&pairs_set)
                        {
                            Scanner::Teddy2(teddy)
                        } else {
                            build_shufti(&firsts)
                        }
                    }
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    {
                        Scanner::Scalar1b
                    }
                }
            }
        };

        AddedSet {
            scanner,
            simd,
            min_len,
            has_len_lt4,
            first_mask,
            pair_ok,
            h4_bloom,
            h4,
            h4_mask,
            h4_shift,
            singles,
            radix_nodes,
            labels,
            edge_bytes,
            edge_children,
            short_root,
            len: tokens.len(),
        }
    }

    #[inline(always)]
    fn first_is_ok(&self, b0: u8) -> bool {
        (self.first_mask[(b0 >> 6) as usize] >> (b0 & 63)) & 1 != 0
    }

    #[inline(always)]
    fn pair_is_ok(&self, b0: u8, b1: u8) -> bool {
        let idx = ((b0 as usize) << 8) | (b1 as usize);
        (self.pair_ok[idx >> 6] >> (idx & 63)) & 1 != 0
    }

    #[inline(always)]
    fn h4_bloom_ok(&self, s: &[u8], pos: usize) -> bool {
        if pos + 4 <= s.len() {
            let p4 = load_u32_le_slice(&s[pos..]);
            let bit = (p4.wrapping_mul(H4_HASH_MUL) >> 22) as usize;
            (self.h4_bloom[bit >> 6] >> (bit & 63)) & 1 != 0
        } else {
            self.has_len_lt4
        }
    }

    #[inline(always)]
    fn radix_walk(&self, mut node_idx: u32, s: &[u8], mut k: usize) -> Option<(usize, u32)> {
        let mut best = None;
        loop {
            let n = self.radix_nodes[node_idx as usize];
            let llen = n.label_len as usize;
            if llen != 0 {
                let end = k + llen;
                if end > s.len() {
                    break;
                }
                let off = n.label_off as usize;
                if !bytes_eq_short(&s[k..end], &self.labels[off..off + llen]) {
                    break;
                }
                k = end;
            }
            if n.term != NO_TERM {
                best = Some((k, n.term));
            }
            let ec = n.edge_count as usize;
            if ec == 0 || k >= s.len() {
                break;
            }
            let c = s[k];
            let eo = n.edge_off as usize;
            let eb = &self.edge_bytes[eo..eo + ec];
            let found = if ec <= 16 {
                eb.iter().position(|&b| b == c)
            } else {
                eb.binary_search(&c).ok()
            };
            match found {
                Some(idx) => {
                    node_idx = self.edge_children[eo + idx];
                    k += 1;
                }
                None => break,
            }
        }
        best
    }

    /// Longest token starting at `p`: `(end, id)`.
    #[inline]
    fn longest_at(&self, s: &[u8], p: usize) -> Option<(usize, u32)> {
        let rem = &s[p..];
        let avail = rem.len();
        if avail >= 4 && !self.h4.is_empty() {
            let p4 = load_u32_le_slice(rem);
            let mut slot = (p4.wrapping_mul(H4_HASH_MUL) >> self.h4_shift) as usize;
            loop {
                let entry = self.h4[slot];
                if entry.payload == H4_EMPTY {
                    break;
                }
                if entry.prefix4 == p4 {
                    if (entry.payload & 1) == 0 {
                        let st = self.singles[(entry.payload >> 1) as usize];
                        let tlen = st.tail_len as usize;
                        if 4 + tlen <= avail {
                            let off = st.label_off as usize;
                            if bytes_eq_short(&rem[4..4 + tlen], &self.labels[off..off + tlen]) {
                                return Some((p + 4 + tlen, st.id));
                            }
                        }
                    } else if let Some(hit) = self.radix_walk(entry.payload >> 1, s, p + 4) {
                        return Some(hit);
                    }
                    break;
                }
                slot = (slot + 1) & self.h4_mask;
            }
            if !self.has_len_lt4 {
                return None;
            }
        } else if !self.has_len_lt4 {
            return None;
        }
        let root = self.short_root[rem[0] as usize];
        if root == NO_TERM {
            None
        } else {
            self.radix_walk(root, s, p + 1)
        }
    }

    // ------------------------------------------------------------------ leaf mask filters
    // Pure leaf helpers (no calls to `longest_at`): return the leftmost bit position passing the
    // 2-byte prefilter, or `None` if all bits in `mask` were false positives.

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    fn pick_2b_exact(&self, s: &[u8], base: usize, mut mask: u64) -> Option<usize> {
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let pos = base + tz;
            if self.h4_bloom_ok(s, pos) {
                return Some(pos);
            }
        }
        None
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    fn pick_2b_checked(&self, s: &[u8], base: usize, mut mask: u64) -> Option<usize> {
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let pos = base + tz;
            if self.pair_is_ok(s[pos], s[pos + 1]) && self.h4_bloom_ok(s, pos) {
                return Some(pos);
            }
        }
        None
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    fn pick_1b(&self, s: &[u8], base: usize, mut mask: u64) -> Option<usize> {
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let pos = base + tz;
            if (pos + 1 >= s.len() || self.pair_is_ok(s[pos], s[pos + 1]))
                && self.h4_bloom_ok(s, pos)
            {
                return Some(pos);
            }
        }
        None
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    fn pick_pair1x(
        &self,
        s: &[u8],
        base: usize,
        mut mask: u64,
        mode: u8,
        secs: [u8; 3],
    ) -> Option<usize> {
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let pos = base + tz;
            let ok = match mode {
                1 => s[pos + 1] == secs[0],
                2 => {
                    let b1 = s[pos + 1];
                    b1 == secs[0] || b1 == secs[1]
                }
                3 => {
                    let b1 = s[pos + 1];
                    b1 == secs[0] || b1 == secs[1] || b1 == secs[2]
                }
                _ => pos + 1 >= s.len() || self.pair_is_ok(s[pos], s[pos + 1]),
            };
            if ok && self.h4_bloom_ok(s, pos) {
                return Some(pos);
            }
        }
        None
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    fn next_scalar_2b(&self, s: &[u8], from: usize, end: usize) -> Option<usize> {
        let mut p = from;
        while p < end {
            if self.pair_is_ok(s[p], s[p + 1]) && self.h4_bloom_ok(s, p) {
                return Some(p);
            }
            p += 1;
        }
        None
    }

    #[inline(always)]
    fn next_scalar_1b(&self, s: &[u8], from: usize, end: usize) -> Option<usize> {
        let mut p = from;
        while p < end {
            if self.first_is_ok(s[p])
                && (p + 1 >= s.len() || self.pair_is_ok(s[p], s[p + 1]))
                && self.h4_bloom_ok(s, p)
            {
                return Some(p);
            }
            p += 1;
        }
        None
    }

    /// Exact borrow-free 8-byte SWAR zero-byte test: bit `7 + 8*k` is 1 iff byte `k` of `x` is 0.
    #[inline(always)]
    fn swar_has_zero(x: u64) -> u64 {
        const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
        !(((x & LO7) + LO7) | x | LO7)
    }

    /// Borrow-free 3-op non-zero-byte test for De Morgan AND-folding: bit `7 + 8*k` is 0 iff byte
    /// `k` of `x` is 0, else 1. Folding `a = nz_hi(x0) & nz_hi(x1)` avoids per-word `| LO7` and
    /// `!`, and `(!a) & HI` recovers the exact zero-byte mask on hits with zero recomputation.
    #[inline(always)]
    fn swar_nz_hi(x: u64) -> u64 {
        const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
        ((x & LO7) + LO7) | x
    }

    #[inline(always)]
    fn pick_swar_pair1x(
        &self,
        s: &[u8],
        base: usize,
        mut mask: u64,
        mode: u8,
        secs: [u8; 3],
    ) -> Option<usize> {
        while mask != 0 {
            let tz = (mask.trailing_zeros() >> 3) as usize;
            mask &= mask - 1;
            let pos = base + tz;
            let ok = match mode {
                1 => s[pos + 1] == secs[0],
                2 => {
                    let b1 = s[pos + 1];
                    b1 == secs[0] || b1 == secs[1]
                }
                3 => {
                    let b1 = s[pos + 1];
                    b1 == secs[0] || b1 == secs[1] || b1 == secs[2]
                }
                _ => pos + 1 >= s.len() || self.pair_is_ok(s[pos], s[pos + 1]),
            };
            if ok && self.h4_bloom_ok(s, pos) {
                return Some(pos);
            }
        }
        None
    }

    #[inline(always)]
    fn pick_swar_first2(
        &self,
        s: &[u8],
        base: usize,
        mut mask: u64,
        spec: First2Spec,
    ) -> Option<usize> {
        while mask != 0 {
            let tz = (mask.trailing_zeros() >> 3) as usize;
            mask &= mask - 1;
            let pos = base + tz;
            if let Some(s1) = spec.b1_unique_sec
                && s[pos] == spec.b1
                && s[pos + 1] != s1
            {
                continue;
            }
            if (pos + 1 >= s.len() || self.pair_is_ok(s[pos], s[pos + 1]))
                && self.h4_bloom_ok(s, pos)
            {
                return Some(pos);
            }
        }
        None
    }

    #[inline(always)]
    fn pick_swar_first3(
        &self,
        s: &[u8],
        base: usize,
        mut mask: u64,
        spec: First3Spec,
    ) -> Option<usize> {
        while mask != 0 {
            let tz = (mask.trailing_zeros() >> 3) as usize;
            mask &= mask - 1;
            let pos = base + tz;
            if let Some(s2) = spec.b2_unique_sec
                && s[pos] == spec.bs[2]
                && s[pos + 1] != s2
            {
                continue;
            }
            if (pos + 1 >= s.len() || self.pair_is_ok(s[pos], s[pos + 1]))
                && self.h4_bloom_ok(s, pos)
            {
                return Some(pos);
            }
        }
        None
    }

    /// Pure-scalar 64-bit SWAR scanner for `Lcp` (zero SIMD intrinsics).
    #[inline]
    fn next_lcp_scalar(&self, s: &[u8], from: usize, end: usize, lcp: &[u8]) -> Option<usize> {
        let len = lcp.len();
        let last = len - 1;
        let b0 = lcp[0];
        let blast = lcp[last];
        let splat0 = u64::from_ne_bytes([b0; 8]);
        let ptr = s.as_ptr();
        let mut i = from;

        let check_mask = |base: usize, mut m: u64| -> Option<usize> {
            while m != 0 {
                let tz = (m.trailing_zeros() >> 3) as usize;
                m &= m - 1;
                let pos = base + tz;
                if s[pos + last] == blast && bytes_eq_short(&s[pos..pos + len], lcp) {
                    return Some(pos);
                }
            }
            None
        };

        const HI: u64 = 0x8080_8080_8080_8080;
        while i + 32 <= end {
            // SAFETY: `i + 32 <= end <= s.len()`.
            let mut all_nz = HI;
            unsafe {
                all_nz &= Self::swar_nz_hi(
                    u64::from_le((ptr.add(i) as *const u64).read_unaligned()) ^ splat0,
                );
                all_nz &= Self::swar_nz_hi(
                    u64::from_le((ptr.add(i + 8) as *const u64).read_unaligned()) ^ splat0,
                );
                all_nz &= Self::swar_nz_hi(
                    u64::from_le((ptr.add(i + 16) as *const u64).read_unaligned()) ^ splat0,
                );
                all_nz &= Self::swar_nz_hi(
                    u64::from_le((ptr.add(i + 24) as *const u64).read_unaligned()) ^ splat0,
                );
            }
            if all_nz != HI {
                for off in [0usize, 8, 16, 24] {
                    // SAFETY: `i + off + 8 <= i + 32 <= end <= s.len()`.
                    let w =
                        unsafe { u64::from_le((ptr.add(i + off) as *const u64).read_unaligned()) };
                    let m = (!Self::swar_nz_hi(w ^ splat0)) & HI;
                    if m != 0
                        && let Some(p) = check_mask(i + off, m)
                    {
                        return Some(p);
                    }
                }
            }
            i += 32;
        }
        while i + 8 <= end {
            // SAFETY: `i + 8 <= end <= s.len()`.
            let w = unsafe { u64::from_le((ptr.add(i) as *const u64).read_unaligned()) };
            let m = Self::swar_has_zero(w ^ splat0);
            if m != 0
                && let Some(p) = check_mask(i, m)
            {
                return Some(p);
            }
            i += 8;
        }
        while i < end {
            if s[i] == b0 && s[i + last] == blast && bytes_eq_short(&s[i..i + len], lcp) {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Pure-scalar 64-bit SWAR scanner for `Pair1x1/2/3` and `First1` (zero SIMD intrinsics).
    #[inline]
    fn next_first1_scalar(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        b0: u8,
        mode: u8,
        secs: [u8; 3],
    ) -> Option<usize> {
        const HI: u64 = 0x8080_8080_8080_8080;
        let splat0 = u64::from_ne_bytes([b0; 8]);
        let ptr = s.as_ptr();
        let mut i = from;
        while i + 32 <= end {
            // SAFETY: `i + 32 <= end <= s.len()`.
            let mut all_nz = HI;
            unsafe {
                all_nz &= Self::swar_nz_hi(
                    u64::from_le((ptr.add(i) as *const u64).read_unaligned()) ^ splat0,
                );
                all_nz &= Self::swar_nz_hi(
                    u64::from_le((ptr.add(i + 8) as *const u64).read_unaligned()) ^ splat0,
                );
                all_nz &= Self::swar_nz_hi(
                    u64::from_le((ptr.add(i + 16) as *const u64).read_unaligned()) ^ splat0,
                );
                all_nz &= Self::swar_nz_hi(
                    u64::from_le((ptr.add(i + 24) as *const u64).read_unaligned()) ^ splat0,
                );
            }
            if all_nz != HI {
                for off in [0usize, 8, 16, 24] {
                    // SAFETY: `i + off + 8 <= i + 32 <= end <= s.len()`.
                    let w =
                        unsafe { u64::from_le((ptr.add(i + off) as *const u64).read_unaligned()) };
                    let m = (!Self::swar_nz_hi(w ^ splat0)) & HI;
                    if m != 0
                        && let Some(p) = self.pick_swar_pair1x(s, i + off, m, mode, secs)
                    {
                        return Some(p);
                    }
                }
            }
            i += 32;
        }
        while i + 8 <= end {
            // SAFETY: `i + 8 <= end <= s.len()`.
            let w = unsafe { u64::from_le((ptr.add(i) as *const u64).read_unaligned()) };
            let m = Self::swar_has_zero(w ^ splat0);
            if m != 0
                && let Some(p) = self.pick_swar_pair1x(s, i, m, mode, secs)
            {
                return Some(p);
            }
            i += 8;
        }
        self.next_scalar_1b(s, i, end)
    }

    /// Pure-scalar 64-bit SWAR scanner for `First2` (zero SIMD intrinsics).
    #[inline]
    fn next_first2_scalar(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First2Spec,
    ) -> Option<usize> {
        const HI: u64 = 0x8080_8080_8080_8080;
        let splat0 = u64::from_ne_bytes([spec.b0; 8]);
        let splat1 = u64::from_ne_bytes([spec.b1; 8]);
        let ptr = s.as_ptr();
        let mut i = from;
        if let Some(s1) = spec.b1_unique_sec {
            let splat_s1 = u64::from_ne_bytes([s1; 8]);
            // SAFETY: `b1_unique_sec.is_some()` implies `min_len >= 2`, so `end <= s.len() - 1`
            // and `i + 32 < s.len()` whenever `i + 32 <= end`.
            while i + 32 <= end {
                let mut all_nz = HI;
                unsafe {
                    for off in [0usize, 8, 16, 24] {
                        let w = u64::from_le((ptr.add(i + off) as *const u64).read_unaligned());
                        all_nz &= Self::swar_nz_hi(w ^ splat0) & Self::swar_nz_hi(w ^ splat1);
                    }
                }
                if all_nz != HI {
                    for off in [0usize, 8, 16, 24] {
                        // SAFETY: `i + off + 9 <= i + 33 <= end + 1 <= s.len()`.
                        let (w, w_next) = unsafe {
                            (
                                u64::from_le((ptr.add(i + off) as *const u64).read_unaligned()),
                                u64::from_le((ptr.add(i + off + 1) as *const u64).read_unaligned()),
                            )
                        };
                        let e = !Self::swar_nz_hi(w ^ splat0);
                        let f = !Self::swar_nz_hi(w ^ splat1);
                        let m = (e | (f & !Self::swar_nz_hi(w_next ^ splat_s1))) & HI;
                        if m != 0
                            && let Some(p) = self.pick_swar_first2(s, i + off, m, spec)
                        {
                            return Some(p);
                        }
                    }
                }
                i += 32;
            }
        } else {
            while i + 32 <= end {
                let mut all_nz = HI;
                // SAFETY: `i + 32 <= end <= s.len()`.
                unsafe {
                    for off in [0usize, 8, 16, 24] {
                        let w = u64::from_le((ptr.add(i + off) as *const u64).read_unaligned());
                        all_nz &= Self::swar_nz_hi(w ^ splat0) & Self::swar_nz_hi(w ^ splat1);
                    }
                }
                if all_nz != HI {
                    for off in [0usize, 8, 16, 24] {
                        // SAFETY: `i + off + 8 <= i + 32 <= end <= s.len()`.
                        let w = unsafe {
                            u64::from_le((ptr.add(i + off) as *const u64).read_unaligned())
                        };
                        let m =
                            (!(Self::swar_nz_hi(w ^ splat0) & Self::swar_nz_hi(w ^ splat1))) & HI;
                        if m != 0
                            && let Some(p) = self.pick_swar_first2(s, i + off, m, spec)
                        {
                            return Some(p);
                        }
                    }
                }
                i += 32;
            }
        }
        while i + 8 <= end {
            // SAFETY: `i + 8 <= end <= s.len()`.
            let w = unsafe { u64::from_le((ptr.add(i) as *const u64).read_unaligned()) };
            let m = Self::swar_has_zero(w ^ splat0) | Self::swar_has_zero(w ^ splat1);
            if m != 0
                && let Some(p) = self.pick_swar_first2(s, i, m, spec)
            {
                return Some(p);
            }
            i += 8;
        }
        self.next_scalar_1b(s, i, end)
    }

    /// Pure-scalar 64-bit SWAR scanner for `First3` (zero SIMD intrinsics).
    #[inline]
    fn next_first3_scalar(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First3Spec,
    ) -> Option<usize> {
        const HI: u64 = 0x8080_8080_8080_8080;
        let splat0 = u64::from_ne_bytes([spec.bs[0]; 8]);
        let splat1 = u64::from_ne_bytes([spec.bs[1]; 8]);
        let splat2 = u64::from_ne_bytes([spec.bs[2]; 8]);
        let ptr = s.as_ptr();
        let mut i = from;
        if let Some(s2) = spec.b2_unique_sec {
            let splat_s2 = u64::from_ne_bytes([s2; 8]);
            // SAFETY: `b2_unique_sec.is_some()` implies `min_len >= 2`, so `end <= s.len() - 1`
            // and `i + 32 < s.len()` whenever `i + 32 <= end`.
            while i + 32 <= end {
                let mut all_nz = HI;
                unsafe {
                    for off in [0usize, 8, 16, 24] {
                        let w = u64::from_le((ptr.add(i + off) as *const u64).read_unaligned());
                        all_nz &= Self::swar_nz_hi(w ^ splat0)
                            & Self::swar_nz_hi(w ^ splat1)
                            & Self::swar_nz_hi(w ^ splat2);
                    }
                }
                if all_nz != HI {
                    for off in [0usize, 8, 16, 24] {
                        // SAFETY: `i + off + 9 <= i + 33 <= end + 1 <= s.len()`.
                        let (w, w_next) = unsafe {
                            (
                                u64::from_le((ptr.add(i + off) as *const u64).read_unaligned()),
                                u64::from_le((ptr.add(i + off + 1) as *const u64).read_unaligned()),
                            )
                        };
                        let e = !(Self::swar_nz_hi(w ^ splat0) & Self::swar_nz_hi(w ^ splat1));
                        let f = !Self::swar_nz_hi(w ^ splat2);
                        let m = (e | (f & !Self::swar_nz_hi(w_next ^ splat_s2))) & HI;
                        if m != 0
                            && let Some(p) = self.pick_swar_first3(s, i + off, m, spec)
                        {
                            return Some(p);
                        }
                    }
                }
                i += 32;
            }
        } else {
            while i + 32 <= end {
                let mut all_nz = HI;
                // SAFETY: `i + 32 <= end <= s.len()`.
                unsafe {
                    for off in [0usize, 8, 16, 24] {
                        let w = u64::from_le((ptr.add(i + off) as *const u64).read_unaligned());
                        all_nz &= Self::swar_nz_hi(w ^ splat0)
                            & Self::swar_nz_hi(w ^ splat1)
                            & Self::swar_nz_hi(w ^ splat2);
                    }
                }
                if all_nz != HI {
                    for off in [0usize, 8, 16, 24] {
                        // SAFETY: `i + off + 8 <= i + 32 <= end <= s.len()`.
                        let w = unsafe {
                            u64::from_le((ptr.add(i + off) as *const u64).read_unaligned())
                        };
                        let m = (!(Self::swar_nz_hi(w ^ splat0)
                            & Self::swar_nz_hi(w ^ splat1)
                            & Self::swar_nz_hi(w ^ splat2)))
                            & HI;
                        if m != 0
                            && let Some(p) = self.pick_swar_first3(s, i + off, m, spec)
                        {
                            return Some(p);
                        }
                    }
                }
                i += 32;
            }
        }
        while i + 8 <= end {
            // SAFETY: `i + 8 <= end <= s.len()`.
            let w = unsafe { u64::from_le((ptr.add(i) as *const u64).read_unaligned()) };
            let m = Self::swar_has_zero(w ^ splat0)
                | Self::swar_has_zero(w ^ splat1)
                | Self::swar_has_zero(w ^ splat2);
            if m != 0
                && let Some(p) = self.pick_swar_first3(s, i, m, spec)
            {
                return Some(p);
            }
            i += 8;
        }
        self.next_scalar_1b(s, i, end)
    }

    // ------------------------------------------------------------------ x86_64 128-bit SSE2/SSSE3 leaf scanners

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    unsafe fn next_lcp_sse128(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        lcp: &[u8],
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let len = lcp.len();
        let last = len - 1;
        let ptr = s.as_ptr();
        let v_first = _mm_set1_epi8(lcp[0] as i8);
        let v_last = _mm_set1_epi8(lcp[last] as i8);
        let mut i = from;

        let check_mask = |base: usize, mut m: u64| -> Option<usize> {
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                m &= m - 1;
                let pos = base + tz;
                if bytes_eq_short(&s[pos..pos + len], lcp) {
                    return Some(pos);
                }
            }
            None
        };

        // SAFETY: `end <= s.len() - min_len + 1` and `len <= min_len`, so `base + last + 16 <= s.len()`
        // whenever `base + 16 <= end`.
        unsafe {
            let eval = |base: usize| -> __m128i {
                let a = _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(base) as *const __m128i), v_first);
                let b = _mm_cmpeq_epi8(
                    _mm_loadu_si128(ptr.add(base + last) as *const __m128i),
                    v_last,
                );
                _mm_and_si128(a, b)
            };
            while i + 64 <= end {
                let r0 = eval(i);
                let r1 = eval(i + 16);
                let r2 = eval(i + 32);
                let r3 = eval(i + 48);
                let any = _mm_or_si128(_mm_or_si128(r0, r1), _mm_or_si128(r2, r3));
                if _mm_movemask_epi8(any) != 0 {
                    let m = (_mm_movemask_epi8(r0) as u32 as u64)
                        | ((_mm_movemask_epi8(r1) as u32 as u64) << 16)
                        | ((_mm_movemask_epi8(r2) as u32 as u64) << 32)
                        | ((_mm_movemask_epi8(r3) as u32 as u64) << 48);
                    if let Some(p) = check_mask(i, m) {
                        return Some(p);
                    }
                }
                i += 64;
            }
            while i + 16 <= end {
                let r = eval(i);
                let m = _mm_movemask_epi8(r) as u32 as u64;
                if m != 0
                    && let Some(p) = check_mask(i, m)
                {
                    return Some(p);
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let m = ((_mm_movemask_epi8(eval(tail)) as u32) & (!0u32 << skip)) as u64;
                if m != 0 {
                    return check_mask(tail, m);
                }
                return None;
            }
        }
        self.next_lcp_scalar(s, i, end, lcp)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    unsafe fn next_first1_sse128(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        b0: u8,
        mode: u8,
        secs: [u8; 3],
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let v_b0 = _mm_set1_epi8(b0 as i8);
        let mut i = from;

        // SAFETY: `end <= s.len()`, so whenever `base + 16 <= end`, `base..base+16` lies in `s`.
        unsafe {
            if i + 16 <= end {
                let r = _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i) as *const __m128i), v_b0);
                let m = _mm_movemask_epi8(r) as u32 as u64;
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, i, m, mode, secs)
                {
                    return Some(p);
                }
                if from > 0 {
                    i += 16;
                } else {
                    i += 16 - (ptr.add(i).addr() & 15);
                }
            }
            while i + 64 <= end {
                let r0 = _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i) as *const __m128i), v_b0);
                let r1 = _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i + 16) as *const __m128i), v_b0);
                let r2 = _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i + 32) as *const __m128i), v_b0);
                let r3 = _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i + 48) as *const __m128i), v_b0);
                let any = _mm_or_si128(_mm_or_si128(r0, r1), _mm_or_si128(r2, r3));
                if _mm_movemask_epi8(any) != 0 {
                    let m = (_mm_movemask_epi8(r0) as u32 as u64)
                        | ((_mm_movemask_epi8(r1) as u32 as u64) << 16)
                        | ((_mm_movemask_epi8(r2) as u32 as u64) << 32)
                        | ((_mm_movemask_epi8(r3) as u32 as u64) << 48);
                    if let Some(p) = self.pick_pair1x(s, i, m, mode, secs) {
                        return Some(p);
                    }
                }
                i += 64;
            }
            while i + 16 <= end {
                let r = _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i) as *const __m128i), v_b0);
                let m = _mm_movemask_epi8(r) as u32 as u64;
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, i, m, mode, secs)
                {
                    return Some(p);
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let r = _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(tail) as *const __m128i), v_b0);
                let m = (_mm_movemask_epi8(r) as u32 & (!0u32 << skip)) as u64;
                if m != 0 {
                    return self.pick_pair1x(s, tail, m, mode, secs);
                }
                return None;
            }
        }
        self.next_scalar_1b(s, i, end)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    unsafe fn next_first2_sse128(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First2Spec,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let v_b0 = _mm_set1_epi8(spec.b0 as i8);
        let v_b1 = _mm_set1_epi8(spec.b1 as i8);
        let mut i = from;

        // SAFETY: `end <= s.len()`, and when `b1_unique_sec.is_some()`, `min_len >= 2` guarantees
        // `end <= s.len() - 1`, so `base + 1..base + 17` lies in `s` whenever `base + 16 <= end`.
        unsafe {
            let eval_one = |base: usize| -> u32 {
                let v = _mm_loadu_si128(ptr.add(base) as *const __m128i);
                let r = _mm_or_si128(_mm_cmpeq_epi8(v, v_b0), _mm_cmpeq_epi8(v, v_b1));
                _mm_movemask_epi8(r) as u32
            };

            if i + 16 <= end {
                let m = eval_one(i) as u64;
                if m != 0
                    && let Some(p) = self.pick_1b(s, i, m)
                {
                    return Some(p);
                }
                if from > 0 {
                    i += 16;
                } else {
                    i += 16 - (ptr.add(i).addr() & 15);
                }
            }

            if let Some(s1) = spec.b1_unique_sec {
                let v_s1 = _mm_set1_epi8(s1 as i8);
                let filter_loaded = |v0: __m128i, base: usize| -> u64 {
                    let v1 = _mm_loadu_si128(ptr.add(base + 1) as *const __m128i);
                    let e0 = _mm_cmpeq_epi8(v0, v_b0);
                    let e1 = _mm_and_si128(_mm_cmpeq_epi8(v0, v_b1), _mm_cmpeq_epi8(v1, v_s1));
                    _mm_movemask_epi8(_mm_or_si128(e0, e1)) as u32 as u64
                };
                while i + 64 <= end {
                    let a0 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let a1 = _mm_loadu_si128(ptr.add(i + 16) as *const __m128i);
                    let a2 = _mm_loadu_si128(ptr.add(i + 32) as *const __m128i);
                    let a3 = _mm_loadu_si128(ptr.add(i + 48) as *const __m128i);
                    let r0 = _mm_or_si128(_mm_cmpeq_epi8(a0, v_b0), _mm_cmpeq_epi8(a0, v_b1));
                    let r1 = _mm_or_si128(_mm_cmpeq_epi8(a1, v_b0), _mm_cmpeq_epi8(a1, v_b1));
                    let r2 = _mm_or_si128(_mm_cmpeq_epi8(a2, v_b0), _mm_cmpeq_epi8(a2, v_b1));
                    let r3 = _mm_or_si128(_mm_cmpeq_epi8(a3, v_b0), _mm_cmpeq_epi8(a3, v_b1));
                    let any = _mm_or_si128(_mm_or_si128(r0, r1), _mm_or_si128(r2, r3));
                    if _mm_movemask_epi8(any) != 0 {
                        let m = filter_loaded(a0, i)
                            | (filter_loaded(a1, i + 16) << 16)
                            | (filter_loaded(a2, i + 32) << 32)
                            | (filter_loaded(a3, i + 48) << 48);
                        if m != 0
                            && let Some(p) = self.pick_2b_checked(s, i, m)
                        {
                            return Some(p);
                        }
                    }
                    i += 64;
                }
            } else {
                while i + 64 <= end {
                    let a0 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let a1 = _mm_loadu_si128(ptr.add(i + 16) as *const __m128i);
                    let a2 = _mm_loadu_si128(ptr.add(i + 32) as *const __m128i);
                    let a3 = _mm_loadu_si128(ptr.add(i + 48) as *const __m128i);
                    let r0 = _mm_or_si128(_mm_cmpeq_epi8(a0, v_b0), _mm_cmpeq_epi8(a0, v_b1));
                    let r1 = _mm_or_si128(_mm_cmpeq_epi8(a1, v_b0), _mm_cmpeq_epi8(a1, v_b1));
                    let r2 = _mm_or_si128(_mm_cmpeq_epi8(a2, v_b0), _mm_cmpeq_epi8(a2, v_b1));
                    let r3 = _mm_or_si128(_mm_cmpeq_epi8(a3, v_b0), _mm_cmpeq_epi8(a3, v_b1));
                    let any = _mm_or_si128(_mm_or_si128(r0, r1), _mm_or_si128(r2, r3));
                    if _mm_movemask_epi8(any) != 0 {
                        let m = (_mm_movemask_epi8(r0) as u32 as u64)
                            | ((_mm_movemask_epi8(r1) as u32 as u64) << 16)
                            | ((_mm_movemask_epi8(r2) as u32 as u64) << 32)
                            | ((_mm_movemask_epi8(r3) as u32 as u64) << 48);
                        if let Some(p) = self.pick_1b(s, i, m) {
                            return Some(p);
                        }
                    }
                    i += 64;
                }
            }

            while i + 16 <= end {
                let m = eval_one(i) as u64;
                if m != 0
                    && let Some(p) = self.pick_1b(s, i, m)
                {
                    return Some(p);
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let m = (eval_one(tail) & (!0u32 << skip)) as u64;
                if m != 0 {
                    return self.pick_1b(s, tail, m);
                }
                return None;
            }
        }
        self.next_scalar_1b(s, i, end)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    unsafe fn next_first3_sse128(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First3Spec,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let v_b0 = _mm_set1_epi8(spec.bs[0] as i8);
        let v_b1 = _mm_set1_epi8(spec.bs[1] as i8);
        let v_b2 = _mm_set1_epi8(spec.bs[2] as i8);
        let mut i = from;

        // SAFETY: `end <= s.len()`, and when `b2_unique_sec.is_some()`, `min_len >= 2` guarantees
        // `end <= s.len() - 1`, so `base + 1..base + 17` lies in `s` whenever `base + 16 <= end`.
        unsafe {
            let eval_one = |base: usize| -> u32 {
                let v = _mm_loadu_si128(ptr.add(base) as *const __m128i);
                let r = _mm_or_si128(
                    _mm_or_si128(_mm_cmpeq_epi8(v, v_b0), _mm_cmpeq_epi8(v, v_b1)),
                    _mm_cmpeq_epi8(v, v_b2),
                );
                _mm_movemask_epi8(r) as u32
            };

            if i + 16 <= end {
                let m = eval_one(i) as u64;
                if m != 0
                    && let Some(p) = self.pick_1b(s, i, m)
                {
                    return Some(p);
                }
                if from > 0 {
                    i += 16;
                } else {
                    i += 16 - (ptr.add(i).addr() & 15);
                }
            }

            if let Some(s2) = spec.b2_unique_sec {
                let v_s2 = _mm_set1_epi8(s2 as i8);
                let filter_loaded = |v0: __m128i, base: usize| -> u64 {
                    let v1 = _mm_loadu_si128(ptr.add(base + 1) as *const __m128i);
                    let e01 = _mm_or_si128(_mm_cmpeq_epi8(v0, v_b0), _mm_cmpeq_epi8(v0, v_b1));
                    let e2 = _mm_and_si128(_mm_cmpeq_epi8(v0, v_b2), _mm_cmpeq_epi8(v1, v_s2));
                    _mm_movemask_epi8(_mm_or_si128(e01, e2)) as u32 as u64
                };
                while i + 64 <= end {
                    let a0 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let a1 = _mm_loadu_si128(ptr.add(i + 16) as *const __m128i);
                    let a2 = _mm_loadu_si128(ptr.add(i + 32) as *const __m128i);
                    let a3 = _mm_loadu_si128(ptr.add(i + 48) as *const __m128i);
                    let r0 = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(a0, v_b0), _mm_cmpeq_epi8(a0, v_b1)),
                        _mm_cmpeq_epi8(a0, v_b2),
                    );
                    let r1 = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(a1, v_b0), _mm_cmpeq_epi8(a1, v_b1)),
                        _mm_cmpeq_epi8(a1, v_b2),
                    );
                    let r2 = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(a2, v_b0), _mm_cmpeq_epi8(a2, v_b1)),
                        _mm_cmpeq_epi8(a2, v_b2),
                    );
                    let r3 = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(a3, v_b0), _mm_cmpeq_epi8(a3, v_b1)),
                        _mm_cmpeq_epi8(a3, v_b2),
                    );
                    let any = _mm_or_si128(_mm_or_si128(r0, r1), _mm_or_si128(r2, r3));
                    if _mm_movemask_epi8(any) != 0 {
                        let m = filter_loaded(a0, i)
                            | (filter_loaded(a1, i + 16) << 16)
                            | (filter_loaded(a2, i + 32) << 32)
                            | (filter_loaded(a3, i + 48) << 48);
                        if m != 0
                            && let Some(p) = self.pick_2b_checked(s, i, m)
                        {
                            return Some(p);
                        }
                    }
                    i += 64;
                }
            } else {
                while i + 64 <= end {
                    let a0 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let a1 = _mm_loadu_si128(ptr.add(i + 16) as *const __m128i);
                    let a2 = _mm_loadu_si128(ptr.add(i + 32) as *const __m128i);
                    let a3 = _mm_loadu_si128(ptr.add(i + 48) as *const __m128i);
                    let r0 = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(a0, v_b0), _mm_cmpeq_epi8(a0, v_b1)),
                        _mm_cmpeq_epi8(a0, v_b2),
                    );
                    let r1 = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(a1, v_b0), _mm_cmpeq_epi8(a1, v_b1)),
                        _mm_cmpeq_epi8(a1, v_b2),
                    );
                    let r2 = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(a2, v_b0), _mm_cmpeq_epi8(a2, v_b1)),
                        _mm_cmpeq_epi8(a2, v_b2),
                    );
                    let r3 = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(a3, v_b0), _mm_cmpeq_epi8(a3, v_b1)),
                        _mm_cmpeq_epi8(a3, v_b2),
                    );
                    let any = _mm_or_si128(_mm_or_si128(r0, r1), _mm_or_si128(r2, r3));
                    if _mm_movemask_epi8(any) != 0 {
                        let m = (_mm_movemask_epi8(r0) as u32 as u64)
                            | ((_mm_movemask_epi8(r1) as u32 as u64) << 16)
                            | ((_mm_movemask_epi8(r2) as u32 as u64) << 32)
                            | ((_mm_movemask_epi8(r3) as u32 as u64) << 48);
                        if let Some(p) = self.pick_1b(s, i, m) {
                            return Some(p);
                        }
                    }
                    i += 64;
                }
            }

            while i + 16 <= end {
                let m = eval_one(i) as u64;
                if m != 0
                    && let Some(p) = self.pick_1b(s, i, m)
                {
                    return Some(p);
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let m = (eval_one(tail) & (!0u32 << skip)) as u64;
                if m != 0 {
                    return self.pick_1b(s, tail, m);
                }
                return None;
            }
        }
        self.next_scalar_1b(s, i, end)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3")]
    unsafe fn next_teddy2_sse128(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        t: &Teddy2Tables,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let mask_0f = _mm_set1_epi8(0x0F);
        let zero = _mm_setzero_si128();

        // SAFETY: table arrays are 16 bytes each; `end <= s.len() - 1`, so whenever
        // `base + 16 <= end`, both `base..base+16` and `base+1..base+17` lie inside `s`.
        unsafe {
            let lo0 = _mm_loadu_si128(t.lo0.as_ptr() as *const __m128i);
            let hi0 = _mm_loadu_si128(t.hi0.as_ptr() as *const __m128i);
            let lo1 = _mm_loadu_si128(t.lo1.as_ptr() as *const __m128i);
            let hi1 = _mm_loadu_si128(t.hi1.as_ptr() as *const __m128i);

            let eval = |base: usize| -> __m128i {
                let v0 = _mm_loadu_si128(ptr.add(base) as *const __m128i);
                let v1 = _mm_loadu_si128(ptr.add(base + 1) as *const __m128i);
                let l0 = _mm_and_si128(v0, mask_0f);
                let h0 = _mm_and_si128(_mm_srli_epi16(v0, 4), mask_0f);
                let c0 = _mm_and_si128(_mm_shuffle_epi8(lo0, l0), _mm_shuffle_epi8(hi0, h0));
                let l1 = _mm_and_si128(v1, mask_0f);
                let h1 = _mm_and_si128(_mm_srli_epi16(v1, 4), mask_0f);
                let c1 = _mm_and_si128(_mm_shuffle_epi8(lo1, l1), _mm_shuffle_epi8(hi1, h1));
                _mm_and_si128(c0, c1)
            };

            let nz_mask16 = |r: __m128i| -> u64 {
                ((!(_mm_movemask_epi8(_mm_cmpeq_epi8(r, zero)) as u32)) & 0xFFFF) as u64
            };

            let pick = |base: usize, m: u64| -> Option<usize> {
                if t.exact {
                    self.pick_2b_exact(s, base, m)
                } else {
                    self.pick_2b_checked(s, base, m)
                }
            };

            let mut i = from;
            while i + 64 <= end {
                let r0 = eval(i);
                let r1 = eval(i + 16);
                let r2 = eval(i + 32);
                let r3 = eval(i + 48);
                let any = _mm_or_si128(_mm_or_si128(r0, r1), _mm_or_si128(r2, r3));
                if _mm_movemask_epi8(_mm_cmpeq_epi8(any, zero)) != 0xFFFF {
                    let m = nz_mask16(r0)
                        | (nz_mask16(r1) << 16)
                        | (nz_mask16(r2) << 32)
                        | (nz_mask16(r3) << 48);
                    if let Some(p) = pick(i, m) {
                        return Some(p);
                    }
                }
                i += 64;
            }
            while i + 16 <= end {
                let m = nz_mask16(eval(i));
                if m != 0
                    && let Some(p) = pick(i, m)
                {
                    return Some(p);
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let m = nz_mask16(eval(tail)) & (!0u64 << skip);
                if m != 0 {
                    return pick(tail, m);
                }
                return None;
            }
            self.next_scalar_2b(s, i, end)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3")]
    unsafe fn next_shufti1_sse128(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        t: &Shufti1Tables,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let mask_0f = _mm_set1_epi8(0x0F);
        let zero = _mm_setzero_si128();

        // SAFETY: table arrays are 16 bytes each; `end <= s.len()`, so whenever `base + 16 <= end`,
        // `base..base+16` lies inside `s`.
        unsafe {
            let lo_t = _mm_loadu_si128(t.lo.as_ptr() as *const __m128i);
            let hi_t = _mm_loadu_si128(t.hi.as_ptr() as *const __m128i);

            let eval = |base: usize| -> __m128i {
                let v = _mm_loadu_si128(ptr.add(base) as *const __m128i);
                let l = _mm_and_si128(v, mask_0f);
                let h = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
                _mm_and_si128(_mm_shuffle_epi8(lo_t, l), _mm_shuffle_epi8(hi_t, h))
            };

            let nz_mask16 = |r: __m128i| -> u64 {
                ((!(_mm_movemask_epi8(_mm_cmpeq_epi8(r, zero)) as u32)) & 0xFFFF) as u64
            };

            let mut i = from;
            while i + 64 <= end {
                let r0 = eval(i);
                let r1 = eval(i + 16);
                let r2 = eval(i + 32);
                let r3 = eval(i + 48);
                let any = _mm_or_si128(_mm_or_si128(r0, r1), _mm_or_si128(r2, r3));
                if _mm_movemask_epi8(_mm_cmpeq_epi8(any, zero)) != 0xFFFF {
                    let m = nz_mask16(r0)
                        | (nz_mask16(r1) << 16)
                        | (nz_mask16(r2) << 32)
                        | (nz_mask16(r3) << 48);
                    if let Some(p) = self.pick_1b(s, i, m) {
                        return Some(p);
                    }
                }
                i += 64;
            }
            while i + 16 <= end {
                let m = nz_mask16(eval(i));
                if m != 0
                    && let Some(p) = self.pick_1b(s, i, m)
                {
                    return Some(p);
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let m = nz_mask16(eval(tail)) & (!0u64 << skip);
                if m != 0 {
                    return self.pick_1b(s, tail, m);
                }
                return None;
            }
            self.next_scalar_1b(s, i, end)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3")]
    unsafe fn next_shufti2_sse128(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        t: &Shufti2Tables,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let mask_0f = _mm_set1_epi8(0x0F);
        let zero = _mm_setzero_si128();

        // SAFETY: table arrays are 16 bytes each; `end <= s.len()`, so whenever `base + 16 <= end`,
        // `base..base+16` lies inside `s`.
        unsafe {
            let lo_a = _mm_loadu_si128(t.lo_a.as_ptr() as *const __m128i);
            let hi_a = _mm_loadu_si128(t.hi_a.as_ptr() as *const __m128i);
            let lo_b = _mm_loadu_si128(t.lo_b.as_ptr() as *const __m128i);
            let hi_b = _mm_loadu_si128(t.hi_b.as_ptr() as *const __m128i);

            let eval = |base: usize| -> __m128i {
                let v = _mm_loadu_si128(ptr.add(base) as *const __m128i);
                let l = _mm_and_si128(v, mask_0f);
                let h = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
                let ra = _mm_and_si128(_mm_shuffle_epi8(lo_a, l), _mm_shuffle_epi8(hi_a, h));
                let rb = _mm_and_si128(_mm_shuffle_epi8(lo_b, l), _mm_shuffle_epi8(hi_b, h));
                _mm_or_si128(ra, rb)
            };

            let nz_mask16 = |r: __m128i| -> u64 {
                ((!(_mm_movemask_epi8(_mm_cmpeq_epi8(r, zero)) as u32)) & 0xFFFF) as u64
            };

            let mut i = from;
            while i + 64 <= end {
                let r0 = eval(i);
                let r1 = eval(i + 16);
                let r2 = eval(i + 32);
                let r3 = eval(i + 48);
                let any = _mm_or_si128(_mm_or_si128(r0, r1), _mm_or_si128(r2, r3));
                if _mm_movemask_epi8(_mm_cmpeq_epi8(any, zero)) != 0xFFFF {
                    let m = nz_mask16(r0)
                        | (nz_mask16(r1) << 16)
                        | (nz_mask16(r2) << 32)
                        | (nz_mask16(r3) << 48);
                    if let Some(p) = self.pick_1b(s, i, m) {
                        return Some(p);
                    }
                }
                i += 64;
            }
            while i + 16 <= end {
                let m = nz_mask16(eval(i));
                if m != 0
                    && let Some(p) = self.pick_1b(s, i, m)
                {
                    return Some(p);
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let m = nz_mask16(eval(tail)) & (!0u64 << skip);
                if m != 0 {
                    return self.pick_1b(s, tail, m);
                }
                return None;
            }
            self.next_scalar_1b(s, i, end)
        }
    }

    // ------------------------------------------------------------------ x86_64 AVX2 leaf scanners

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn next_first1_avx2(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        b0: u8,
        mode: u8,
        secs: [u8; 3],
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let v_b0 = _mm256_set1_epi8(b0 as i8);
        let mut i = from;

        // SAFETY: `end <= s.len()`, so whenever `base + 32 <= end`, `base..base+32` lies strictly
        // inside `s[0..s.len()]`. When `mode` is 1..=3, `min_len >= 2` guarantees `pos + 1 < s.len()`.
        unsafe {
            if i + 32 <= end {
                let r = _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i) as *const __m256i), v_b0);
                let m = _mm256_movemask_epi8(r) as u32 as u64;
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, i, m, mode, secs)
                {
                    return Some(p);
                }
                if from > 0 {
                    i += 32;
                } else {
                    i += 32 - (ptr.add(i).addr() & 31);
                }
            }
            while i + 128 <= end {
                let r0 = _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i) as *const __m256i), v_b0);
                let r1 =
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 32) as *const __m256i), v_b0);
                let r2 =
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 64) as *const __m256i), v_b0);
                let r3 =
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 96) as *const __m256i), v_b0);
                let any = _mm256_or_si256(_mm256_or_si256(r0, r1), _mm256_or_si256(r2, r3));
                if _mm256_testz_si256(any, any) == 0 {
                    let m01 = (_mm256_movemask_epi8(r0) as u32 as u64)
                        | ((_mm256_movemask_epi8(r1) as u32 as u64) << 32);
                    if m01 != 0
                        && let Some(p) = self.pick_pair1x(s, i, m01, mode, secs)
                    {
                        return Some(p);
                    }
                    let m23 = (_mm256_movemask_epi8(r2) as u32 as u64)
                        | ((_mm256_movemask_epi8(r3) as u32 as u64) << 32);
                    if m23 != 0
                        && let Some(p) = self.pick_pair1x(s, i + 64, m23, mode, secs)
                    {
                        return Some(p);
                    }
                }
                i += 128;
            }
            while i + 32 <= end {
                let r = _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i) as *const __m256i), v_b0);
                let m = _mm256_movemask_epi8(r) as u32 as u64;
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, i, m, mode, secs)
                {
                    return Some(p);
                }
                i += 32;
            }
            if i < end && end >= 32 {
                let tail = end - 32;
                let skip = i - tail;
                let r =
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(tail) as *const __m256i), v_b0);
                let m = (_mm256_movemask_epi8(r) as u32 & (!0u32 << skip)) as u64;
                if m != 0 {
                    return self.pick_pair1x(s, tail, m, mode, secs);
                }
                return None;
            }
        }
        self.next_scalar_1b(s, i, end)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn next_first2_avx2(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First2Spec,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let v_b0 = _mm256_set1_epi8(spec.b0 as i8);
        let v_b1 = _mm256_set1_epi8(spec.b1 as i8);
        let mut i = from;

        // SAFETY: `end <= s.len()`, so whenever `base + 32 <= end`, `base..base+32` lies strictly
        // inside `s[0..s.len()]`. When `spec.b1_unique_sec.is_some()`, `min_len >= 2` guarantees
        // `end <= s.len() - 1`, so `base + 1 .. base + 33` also lies strictly inside `s`.
        unsafe {
            let eval_one = |base: usize| -> u32 {
                let v = _mm256_loadu_si256(ptr.add(base) as *const __m256i);
                let r = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_b0), _mm256_cmpeq_epi8(v, v_b1));
                _mm256_movemask_epi8(r) as u32
            };

            if i + 32 <= end {
                let m = eval_one(i) as u64;
                if m != 0
                    && let Some(p) = self.pick_1b(s, i, m)
                {
                    return Some(p);
                }
                if from > 0 {
                    i += 32;
                } else {
                    i += 32 - (ptr.add(i).addr() & 31);
                }
            }

            if let Some(s1) = spec.b1_unique_sec {
                let v_s1 = _mm256_set1_epi8(s1 as i8);
                let filter_loaded = |v0: __m256i, base: usize| -> u32 {
                    let v1 = _mm256_loadu_si256(ptr.add(base + 1) as *const __m256i);
                    let e0 = _mm256_cmpeq_epi8(v0, v_b0);
                    let e1 =
                        _mm256_and_si256(_mm256_cmpeq_epi8(v0, v_b1), _mm256_cmpeq_epi8(v1, v_s1));
                    _mm256_movemask_epi8(_mm256_or_si256(e0, e1)) as u32
                };
                while i + 128 <= end {
                    let a0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                    let a1 = _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i);
                    let a2 = _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i);
                    let a3 = _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i);
                    let r0 =
                        _mm256_or_si256(_mm256_cmpeq_epi8(a0, v_b0), _mm256_cmpeq_epi8(a0, v_b1));
                    let r1 =
                        _mm256_or_si256(_mm256_cmpeq_epi8(a1, v_b0), _mm256_cmpeq_epi8(a1, v_b1));
                    let r2 =
                        _mm256_or_si256(_mm256_cmpeq_epi8(a2, v_b0), _mm256_cmpeq_epi8(a2, v_b1));
                    let r3 =
                        _mm256_or_si256(_mm256_cmpeq_epi8(a3, v_b0), _mm256_cmpeq_epi8(a3, v_b1));
                    let any = _mm256_or_si256(_mm256_or_si256(r0, r1), _mm256_or_si256(r2, r3));
                    if _mm256_testz_si256(any, any) == 0 {
                        let m01 = (filter_loaded(a0, i) as u64)
                            | ((filter_loaded(a1, i + 32) as u64) << 32);
                        if m01 != 0
                            && let Some(p) = self.pick_2b_checked(s, i, m01)
                        {
                            return Some(p);
                        }
                        let m23 = (filter_loaded(a2, i + 64) as u64)
                            | ((filter_loaded(a3, i + 96) as u64) << 32);
                        if m23 != 0
                            && let Some(p) = self.pick_2b_checked(s, i + 64, m23)
                        {
                            return Some(p);
                        }
                    }
                    i += 128;
                }
            } else {
                while i + 128 <= end {
                    let a0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                    let a1 = _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i);
                    let a2 = _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i);
                    let a3 = _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i);
                    let r0 =
                        _mm256_or_si256(_mm256_cmpeq_epi8(a0, v_b0), _mm256_cmpeq_epi8(a0, v_b1));
                    let r1 =
                        _mm256_or_si256(_mm256_cmpeq_epi8(a1, v_b0), _mm256_cmpeq_epi8(a1, v_b1));
                    let r2 =
                        _mm256_or_si256(_mm256_cmpeq_epi8(a2, v_b0), _mm256_cmpeq_epi8(a2, v_b1));
                    let r3 =
                        _mm256_or_si256(_mm256_cmpeq_epi8(a3, v_b0), _mm256_cmpeq_epi8(a3, v_b1));
                    let any = _mm256_or_si256(_mm256_or_si256(r0, r1), _mm256_or_si256(r2, r3));
                    if _mm256_testz_si256(any, any) == 0 {
                        let m01 = (_mm256_movemask_epi8(r0) as u32 as u64)
                            | ((_mm256_movemask_epi8(r1) as u32 as u64) << 32);
                        if m01 != 0
                            && let Some(p) = self.pick_1b(s, i, m01)
                        {
                            return Some(p);
                        }
                        let m23 = (_mm256_movemask_epi8(r2) as u32 as u64)
                            | ((_mm256_movemask_epi8(r3) as u32 as u64) << 32);
                        if m23 != 0
                            && let Some(p) = self.pick_1b(s, i + 64, m23)
                        {
                            return Some(p);
                        }
                    }
                    i += 128;
                }
            }

            while i + 32 <= end {
                let m = eval_one(i) as u64;
                if m != 0
                    && let Some(p) = self.pick_1b(s, i, m)
                {
                    return Some(p);
                }
                i += 32;
            }
            if i < end && end >= 32 {
                let tail = end - 32;
                let skip = i - tail;
                let m = (eval_one(tail) & (!0u32 << skip)) as u64;
                if m != 0 {
                    return self.pick_1b(s, tail, m);
                }
                return None;
            }
        }
        self.next_scalar_1b(s, i, end)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn next_first3_avx2(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First3Spec,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let v_b0 = _mm256_set1_epi8(spec.bs[0] as i8);
        let v_b1 = _mm256_set1_epi8(spec.bs[1] as i8);
        let v_b2 = _mm256_set1_epi8(spec.bs[2] as i8);
        let mut i = from;

        // SAFETY: `end <= s.len()`, so whenever `base + 32 <= end`, `base..base+32` lies strictly
        // inside `s[0..s.len()]`. When `spec.b2_unique_sec.is_some()`, `min_len >= 2` guarantees
        // `end <= s.len() - 1`, so `base + 1 .. base + 33` also lies strictly inside `s`.
        unsafe {
            let eval_one = |base: usize| -> u32 {
                let v = _mm256_loadu_si256(ptr.add(base) as *const __m256i);
                let r = _mm256_or_si256(
                    _mm256_or_si256(_mm256_cmpeq_epi8(v, v_b0), _mm256_cmpeq_epi8(v, v_b1)),
                    _mm256_cmpeq_epi8(v, v_b2),
                );
                _mm256_movemask_epi8(r) as u32
            };

            if i + 32 <= end {
                let m = eval_one(i) as u64;
                if m != 0
                    && let Some(p) = self.pick_1b(s, i, m)
                {
                    return Some(p);
                }
                if from > 0 {
                    i += 32;
                } else {
                    i += 32 - (ptr.add(i).addr() & 31);
                }
            }

            if let Some(s2) = spec.b2_unique_sec {
                let v_s2 = _mm256_set1_epi8(s2 as i8);
                let filter_loaded = |v0: __m256i, base: usize| -> u32 {
                    let v1 = _mm256_loadu_si256(ptr.add(base + 1) as *const __m256i);
                    let e01 =
                        _mm256_or_si256(_mm256_cmpeq_epi8(v0, v_b0), _mm256_cmpeq_epi8(v0, v_b1));
                    let e2 =
                        _mm256_and_si256(_mm256_cmpeq_epi8(v0, v_b2), _mm256_cmpeq_epi8(v1, v_s2));
                    _mm256_movemask_epi8(_mm256_or_si256(e01, e2)) as u32
                };
                while i + 128 <= end {
                    let a0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                    let a1 = _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i);
                    let a2 = _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i);
                    let a3 = _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i);
                    let r0 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_cmpeq_epi8(a0, v_b0), _mm256_cmpeq_epi8(a0, v_b1)),
                        _mm256_cmpeq_epi8(a0, v_b2),
                    );
                    let r1 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_cmpeq_epi8(a1, v_b0), _mm256_cmpeq_epi8(a1, v_b1)),
                        _mm256_cmpeq_epi8(a1, v_b2),
                    );
                    let r2 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_cmpeq_epi8(a2, v_b0), _mm256_cmpeq_epi8(a2, v_b1)),
                        _mm256_cmpeq_epi8(a2, v_b2),
                    );
                    let r3 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_cmpeq_epi8(a3, v_b0), _mm256_cmpeq_epi8(a3, v_b1)),
                        _mm256_cmpeq_epi8(a3, v_b2),
                    );
                    let any = _mm256_or_si256(_mm256_or_si256(r0, r1), _mm256_or_si256(r2, r3));
                    if _mm256_testz_si256(any, any) == 0 {
                        let m01 = (filter_loaded(a0, i) as u64)
                            | ((filter_loaded(a1, i + 32) as u64) << 32);
                        if m01 != 0
                            && let Some(p) = self.pick_2b_checked(s, i, m01)
                        {
                            return Some(p);
                        }
                        let m23 = (filter_loaded(a2, i + 64) as u64)
                            | ((filter_loaded(a3, i + 96) as u64) << 32);
                        if m23 != 0
                            && let Some(p) = self.pick_2b_checked(s, i + 64, m23)
                        {
                            return Some(p);
                        }
                    }
                    i += 128;
                }
            } else {
                while i + 128 <= end {
                    let a0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                    let a1 = _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i);
                    let a2 = _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i);
                    let a3 = _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i);
                    let r0 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_cmpeq_epi8(a0, v_b0), _mm256_cmpeq_epi8(a0, v_b1)),
                        _mm256_cmpeq_epi8(a0, v_b2),
                    );
                    let r1 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_cmpeq_epi8(a1, v_b0), _mm256_cmpeq_epi8(a1, v_b1)),
                        _mm256_cmpeq_epi8(a1, v_b2),
                    );
                    let r2 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_cmpeq_epi8(a2, v_b0), _mm256_cmpeq_epi8(a2, v_b1)),
                        _mm256_cmpeq_epi8(a2, v_b2),
                    );
                    let r3 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_cmpeq_epi8(a3, v_b0), _mm256_cmpeq_epi8(a3, v_b1)),
                        _mm256_cmpeq_epi8(a3, v_b2),
                    );
                    let any = _mm256_or_si256(_mm256_or_si256(r0, r1), _mm256_or_si256(r2, r3));
                    if _mm256_testz_si256(any, any) == 0 {
                        let m01 = (_mm256_movemask_epi8(r0) as u32 as u64)
                            | ((_mm256_movemask_epi8(r1) as u32 as u64) << 32);
                        if m01 != 0
                            && let Some(p) = self.pick_1b(s, i, m01)
                        {
                            return Some(p);
                        }
                        let m23 = (_mm256_movemask_epi8(r2) as u32 as u64)
                            | ((_mm256_movemask_epi8(r3) as u32 as u64) << 32);
                        if m23 != 0
                            && let Some(p) = self.pick_1b(s, i + 64, m23)
                        {
                            return Some(p);
                        }
                    }
                    i += 128;
                }
            }

            while i + 32 <= end {
                let m = eval_one(i) as u64;
                if m != 0
                    && let Some(p) = self.pick_1b(s, i, m)
                {
                    return Some(p);
                }
                i += 32;
            }
            if i < end && end >= 32 {
                let tail = end - 32;
                let skip = i - tail;
                let m = (eval_one(tail) & (!0u32 << skip)) as u64;
                if m != 0 {
                    return self.pick_1b(s, tail, m);
                }
                return None;
            }
        }
        self.next_scalar_1b(s, i, end)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn next_teddy2_avx2(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        t: &Teddy2Tables,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let mask_0f = _mm256_set1_epi8(0x0F);
        let zero = _mm256_setzero_si256();

        // SAFETY: table arrays are 16 bytes each; `end <= s.len() - 1`, so whenever
        // `base + 32 <= end`, both `base..base+32` and `base+1..base+33` lie inside `s`.
        unsafe {
            let lo0 =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.lo0.as_ptr() as *const __m128i));
            let hi0 =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.hi0.as_ptr() as *const __m128i));
            let lo1 =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.lo1.as_ptr() as *const __m128i));
            let hi1 =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.hi1.as_ptr() as *const __m128i));

            let eval = |base: usize| -> __m256i {
                let v0 = _mm256_loadu_si256(ptr.add(base) as *const __m256i);
                let v1 = _mm256_loadu_si256(ptr.add(base + 1) as *const __m256i);
                let l0 = _mm256_and_si256(v0, mask_0f);
                let h0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask_0f);
                let c0 =
                    _mm256_and_si256(_mm256_shuffle_epi8(lo0, l0), _mm256_shuffle_epi8(hi0, h0));
                let l1 = _mm256_and_si256(v1, mask_0f);
                let h1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask_0f);
                let c1 =
                    _mm256_and_si256(_mm256_shuffle_epi8(lo1, l1), _mm256_shuffle_epi8(hi1, h1));
                _mm256_and_si256(c0, c1)
            };

            let pick = |base: usize, m: u64| -> Option<usize> {
                if t.exact {
                    self.pick_2b_exact(s, base, m)
                } else {
                    self.pick_2b_checked(s, base, m)
                }
            };

            let mut i = from;
            if i + 32 <= end {
                let r = eval(i);
                if _mm256_testz_si256(r, r) == 0 {
                    let m = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r, zero)) as u32)) as u64;
                    if let Some(p) = pick(i, m) {
                        return Some(p);
                    }
                }
                if from > 0 {
                    i += 32;
                } else {
                    i += 32 - (ptr.add(i).addr() & 31);
                }
            }
            while i + 64 <= end {
                let r0 = eval(i);
                let r1 = eval(i + 32);
                let any = _mm256_or_si256(r0, r1);
                if _mm256_testz_si256(any, any) == 0 {
                    let m0 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r0, zero)) as u32);
                    let m1 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r1, zero)) as u32);
                    let m = (m0 as u64) | ((m1 as u64) << 32);
                    if let Some(p) = pick(i, m) {
                        return Some(p);
                    }
                }
                i += 64;
            }
            if i + 32 <= end {
                let r = eval(i);
                if _mm256_testz_si256(r, r) == 0 {
                    let m = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r, zero)) as u32)) as u64;
                    if let Some(p) = pick(i, m) {
                        return Some(p);
                    }
                }
                i += 32;
            }
            if i < end && end >= 32 {
                let tail = end - 32;
                let skip = i - tail;
                let r = eval(tail);
                if _mm256_testz_si256(r, r) == 0 {
                    let m = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r, zero)) as u32)
                        & (!0u32 << skip)) as u64;
                    if m != 0 {
                        return pick(tail, m);
                    }
                }
                return None;
            }
            self.next_scalar_2b(s, i, end)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn next_shufti1_avx2(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        t: &Shufti1Tables,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let mask_0f = _mm256_set1_epi8(0x0F);
        let zero = _mm256_setzero_si256();

        // SAFETY: table arrays are 16 bytes each; `end <= s.len()`, so whenever `base + 32 <= end`,
        // `base..base+32` lies strictly inside `s[0..s.len()]`.
        unsafe {
            let lo_t =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.lo.as_ptr() as *const __m128i));
            let hi_t =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.hi.as_ptr() as *const __m128i));

            let eval = |base: usize| -> __m256i {
                let v = _mm256_loadu_si256(ptr.add(base) as *const __m256i);
                let l = _mm256_and_si256(v, mask_0f);
                let h = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
                _mm256_and_si256(_mm256_shuffle_epi8(lo_t, l), _mm256_shuffle_epi8(hi_t, h))
            };

            let mut i = from;
            if i + 32 <= end {
                let r = eval(i);
                if _mm256_testz_si256(r, r) == 0 {
                    let m = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r, zero)) as u32)) as u64;
                    if let Some(p) = self.pick_1b(s, i, m) {
                        return Some(p);
                    }
                }
                if from > 0 {
                    i += 32;
                } else {
                    i += 32 - (ptr.add(i).addr() & 31);
                }
            }
            while i + 128 <= end {
                let r0 = eval(i);
                let r1 = eval(i + 32);
                let r2 = eval(i + 64);
                let r3 = eval(i + 96);
                let any = _mm256_or_si256(_mm256_or_si256(r0, r1), _mm256_or_si256(r2, r3));
                if _mm256_testz_si256(any, any) == 0 {
                    let m01 = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r0, zero)) as u32) as u64)
                        | ((!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r1, zero)) as u32) as u64)
                            << 32);
                    if m01 != 0
                        && let Some(p) = self.pick_1b(s, i, m01)
                    {
                        return Some(p);
                    }
                    let m23 = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r2, zero)) as u32) as u64)
                        | ((!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r3, zero)) as u32) as u64)
                            << 32);
                    if m23 != 0
                        && let Some(p) = self.pick_1b(s, i + 64, m23)
                    {
                        return Some(p);
                    }
                }
                i += 128;
            }
            while i + 32 <= end {
                let r = eval(i);
                if _mm256_testz_si256(r, r) == 0 {
                    let m = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r, zero)) as u32)) as u64;
                    if let Some(p) = self.pick_1b(s, i, m) {
                        return Some(p);
                    }
                }
                i += 32;
            }
            if i < end && end >= 32 {
                let tail = end - 32;
                let skip = i - tail;
                let r = eval(tail);
                if _mm256_testz_si256(r, r) == 0 {
                    let m = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r, zero)) as u32)
                        & (!0u32 << skip)) as u64;
                    if m != 0 {
                        return self.pick_1b(s, tail, m);
                    }
                }
                return None;
            }
            self.next_scalar_1b(s, i, end)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn next_shufti2_avx2(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        t: &Shufti2Tables,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let mask_0f = _mm256_set1_epi8(0x0F);
        let zero = _mm256_setzero_si256();

        // SAFETY: table arrays are 16 bytes each; `end <= s.len()`, so whenever `base + 32 <= end`,
        // `base..base+32` lies strictly inside `s[0..s.len()]`.
        unsafe {
            let lo_a =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.lo_a.as_ptr() as *const __m128i));
            let hi_a =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.hi_a.as_ptr() as *const __m128i));
            let lo_b =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.lo_b.as_ptr() as *const __m128i));
            let hi_b =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.hi_b.as_ptr() as *const __m128i));

            let eval = |base: usize| -> __m256i {
                let v = _mm256_loadu_si256(ptr.add(base) as *const __m256i);
                let l = _mm256_and_si256(v, mask_0f);
                let h = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
                let ra =
                    _mm256_and_si256(_mm256_shuffle_epi8(lo_a, l), _mm256_shuffle_epi8(hi_a, h));
                let rb =
                    _mm256_and_si256(_mm256_shuffle_epi8(lo_b, l), _mm256_shuffle_epi8(hi_b, h));
                _mm256_or_si256(ra, rb)
            };

            let mut i = from;
            if i + 32 <= end {
                let r = eval(i);
                if _mm256_testz_si256(r, r) == 0 {
                    let m = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r, zero)) as u32)) as u64;
                    if let Some(p) = self.pick_1b(s, i, m) {
                        return Some(p);
                    }
                }
                if from > 0 {
                    i += 32;
                } else {
                    i += 32 - (ptr.add(i).addr() & 31);
                }
            }
            while i + 128 <= end {
                let r0 = eval(i);
                let r1 = eval(i + 32);
                let r2 = eval(i + 64);
                let r3 = eval(i + 96);
                let any = _mm256_or_si256(_mm256_or_si256(r0, r1), _mm256_or_si256(r2, r3));
                if _mm256_testz_si256(any, any) == 0 {
                    let m01 = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r0, zero)) as u32) as u64)
                        | ((!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r1, zero)) as u32) as u64)
                            << 32);
                    if m01 != 0
                        && let Some(p) = self.pick_1b(s, i, m01)
                    {
                        return Some(p);
                    }
                    let m23 = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r2, zero)) as u32) as u64)
                        | ((!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r3, zero)) as u32) as u64)
                            << 32);
                    if m23 != 0
                        && let Some(p) = self.pick_1b(s, i + 64, m23)
                    {
                        return Some(p);
                    }
                }
                i += 128;
            }
            while i + 32 <= end {
                let r = eval(i);
                if _mm256_testz_si256(r, r) == 0 {
                    let m = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r, zero)) as u32)) as u64;
                    if let Some(p) = self.pick_1b(s, i, m) {
                        return Some(p);
                    }
                }
                i += 32;
            }
            if i < end && end >= 32 {
                let tail = end - 32;
                let skip = i - tail;
                let r = eval(tail);
                if _mm256_testz_si256(r, r) == 0 {
                    let m = (!(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r, zero)) as u32)
                        & (!0u32 << skip)) as u64;
                    if m != 0 {
                        return self.pick_1b(s, tail, m);
                    }
                }
                return None;
            }
            self.next_scalar_1b(s, i, end)
        }
    }

    // ------------------------------------------------------------------ x86_64 AVX-512 leaf scanners

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512bw,avx512f,avx2")]
    unsafe fn next_first1_avx512(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        b0: u8,
        mode: u8,
        secs: [u8; 3],
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let v_b0 = _mm512_set1_epi8(b0 as i8);
        let mut i = from;

        // SAFETY: `end <= s.len()`, so whenever `base + 64 <= end`, `base..base+64` lies inside `s`.
        unsafe {
            if i + 64 <= end {
                let m =
                    _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i) as *const __m512i), v_b0);
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, i, m, mode, secs)
                {
                    return Some(p);
                }
                if from > 0 {
                    i += 64;
                } else {
                    // Align the 128-byte main loop to 64-byte cache lines (eliminates split-line ZMM loads).
                    i += 64 - (ptr.add(i).addr() & 63);
                }
            }
            while i + 128 <= end {
                let m0 =
                    _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i) as *const __m512i), v_b0);
                let m1 = _mm512_cmpeq_epi8_mask(
                    _mm512_loadu_si512(ptr.add(i + 64) as *const __m512i),
                    v_b0,
                );
                if (m0 | m1) != 0 {
                    if m0 != 0
                        && let Some(p) = self.pick_pair1x(s, i, m0, mode, secs)
                    {
                        return Some(p);
                    }
                    if m1 != 0
                        && let Some(p) = self.pick_pair1x(s, i + 64, m1, mode, secs)
                    {
                        return Some(p);
                    }
                }
                i += 128;
            }
            if i + 64 <= end {
                let m =
                    _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i) as *const __m512i), v_b0);
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, i, m, mode, secs)
                {
                    return Some(p);
                }
                i += 64;
            }
            if i < end && end >= 64 {
                let tail = end - 64;
                let skip = i - tail;
                let m = _mm512_cmpeq_epi8_mask(
                    _mm512_loadu_si512(ptr.add(tail) as *const __m512i),
                    v_b0,
                ) & (!0u64 << skip);
                if m != 0 {
                    return self.pick_pair1x(s, tail, m, mode, secs);
                }
                return None;
            }
            self.next_first1_avx2(s, i, end, b0, mode, secs)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512bw,avx512f,avx2")]
    unsafe fn next_first2_avx512(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First2Spec,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let v_b0 = _mm512_set1_epi8(spec.b0 as i8);
        let v_b1 = _mm512_set1_epi8(spec.b1 as i8);
        let mut i = from;

        // SAFETY: `end <= s.len()`; when `b1_unique_sec.is_some()`, `min_len >= 2` guarantees
        // `end <= s.len() - 1`, so `base + 1..base + 65` lies inside `s` whenever `base + 64 <= end`.
        unsafe {
            if let Some(s1) = spec.b1_unique_sec {
                let v_s1 = _mm512_set1_epi8(s1 as i8);
                let check_lane = |base: usize, m0: u64, m1: u64| -> Option<usize> {
                    // Branchless masked compare avoids unpredictable `m1 != 0` branches on CJK `0xEF`.
                    let f1 = _mm512_mask_cmpeq_epi8_mask(
                        m1,
                        _mm512_loadu_si512(ptr.add(base + 1) as *const __m512i),
                        v_s1,
                    );
                    let m = m0 | f1;
                    if m != 0 {
                        self.pick_2b_checked(s, base, m)
                    } else {
                        None
                    }
                };
                if i + 64 <= end {
                    let a = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                    let e0 = _mm512_cmpeq_epi8_mask(a, v_b0);
                    let f0 = _mm512_cmpeq_epi8_mask(a, v_b1);
                    if (e0 | f0) != 0
                        && let Some(p) = check_lane(i, e0, f0)
                    {
                        return Some(p);
                    }
                    if from > 0 {
                        i += 64;
                    } else {
                        i += 64 - (ptr.add(i).addr() & 63);
                    }
                }
                while i + 128 <= end {
                    let a0 = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                    let a1 = _mm512_loadu_si512(ptr.add(i + 64) as *const __m512i);
                    let e0 = _mm512_cmpeq_epi8_mask(a0, v_b0);
                    let f0 = _mm512_cmpeq_epi8_mask(a0, v_b1);
                    let e1 = _mm512_cmpeq_epi8_mask(a1, v_b0);
                    let f1 = _mm512_cmpeq_epi8_mask(a1, v_b1);
                    if (e0 | f0 | e1 | f1) != 0 {
                        if (e0 | f0) != 0
                            && let Some(p) = check_lane(i, e0, f0)
                        {
                            return Some(p);
                        }
                        if (e1 | f1) != 0
                            && let Some(p) = check_lane(i + 64, e1, f1)
                        {
                            return Some(p);
                        }
                    }
                    i += 128;
                }
                if i + 64 <= end {
                    let a = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                    let e0 = _mm512_cmpeq_epi8_mask(a, v_b0);
                    let f0 = _mm512_cmpeq_epi8_mask(a, v_b1);
                    if (e0 | f0) != 0
                        && let Some(p) = check_lane(i, e0, f0)
                    {
                        return Some(p);
                    }
                    i += 64;
                }
                if i < end && end >= 64 {
                    let tail = end - 64;
                    let valid = !0u64 << (i - tail);
                    let a = _mm512_loadu_si512(ptr.add(tail) as *const __m512i);
                    let e0 = _mm512_cmpeq_epi8_mask(a, v_b0) & valid;
                    let f0 = _mm512_cmpeq_epi8_mask(a, v_b1) & valid;
                    if (e0 | f0) != 0 {
                        return check_lane(tail, e0, f0);
                    }
                    return None;
                }
            } else {
                if i + 64 <= end {
                    let a = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                    let m = _mm512_cmpeq_epi8_mask(a, v_b0) | _mm512_cmpeq_epi8_mask(a, v_b1);
                    if m != 0
                        && let Some(p) = self.pick_1b(s, i, m)
                    {
                        return Some(p);
                    }
                    if from > 0 {
                        i += 64;
                    } else {
                        i += 64 - (ptr.add(i).addr() & 63);
                    }
                }
                while i + 128 <= end {
                    let a0 = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                    let a1 = _mm512_loadu_si512(ptr.add(i + 64) as *const __m512i);
                    let m0 = _mm512_cmpeq_epi8_mask(a0, v_b0) | _mm512_cmpeq_epi8_mask(a0, v_b1);
                    let m1 = _mm512_cmpeq_epi8_mask(a1, v_b0) | _mm512_cmpeq_epi8_mask(a1, v_b1);
                    if (m0 | m1) != 0 {
                        if m0 != 0
                            && let Some(p) = self.pick_1b(s, i, m0)
                        {
                            return Some(p);
                        }
                        if m1 != 0
                            && let Some(p) = self.pick_1b(s, i + 64, m1)
                        {
                            return Some(p);
                        }
                    }
                    i += 128;
                }
                if i + 64 <= end {
                    let a = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                    let m = _mm512_cmpeq_epi8_mask(a, v_b0) | _mm512_cmpeq_epi8_mask(a, v_b1);
                    if m != 0
                        && let Some(p) = self.pick_1b(s, i, m)
                    {
                        return Some(p);
                    }
                    i += 64;
                }
                if i < end && end >= 64 {
                    let tail = end - 64;
                    let a = _mm512_loadu_si512(ptr.add(tail) as *const __m512i);
                    let m = (_mm512_cmpeq_epi8_mask(a, v_b0) | _mm512_cmpeq_epi8_mask(a, v_b1))
                        & (!0u64 << (i - tail));
                    if m != 0 {
                        return self.pick_1b(s, tail, m);
                    }
                    return None;
                }
            }
            self.next_first2_avx2(s, i, end, spec)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512bw,avx512f,avx2")]
    unsafe fn next_first3_avx512(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First3Spec,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let v_b0 = _mm512_set1_epi8(spec.bs[0] as i8);
        let v_b1 = _mm512_set1_epi8(spec.bs[1] as i8);
        let v_b2 = _mm512_set1_epi8(spec.bs[2] as i8);
        let mut i = from;

        // SAFETY: `end <= s.len()`; when `b2_unique_sec.is_some()`, `min_len >= 2` guarantees
        // `end <= s.len() - 1`, so `base + 1..base + 65` lies inside `s` whenever `base + 64 <= end`.
        unsafe {
            if let Some(s2) = spec.b2_unique_sec {
                let v_s2 = _mm512_set1_epi8(s2 as i8);
                let check_lane = |base: usize, m01: u64, m2: u64| -> Option<usize> {
                    let f2 = _mm512_mask_cmpeq_epi8_mask(
                        m2,
                        _mm512_loadu_si512(ptr.add(base + 1) as *const __m512i),
                        v_s2,
                    );
                    let m = m01 | f2;
                    if m != 0 {
                        self.pick_2b_checked(s, base, m)
                    } else {
                        None
                    }
                };
                if i + 64 <= end {
                    let a = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                    let e0 = _mm512_cmpeq_epi8_mask(a, v_b0) | _mm512_cmpeq_epi8_mask(a, v_b1);
                    let f0 = _mm512_cmpeq_epi8_mask(a, v_b2);
                    if (e0 | f0) != 0
                        && let Some(p) = check_lane(i, e0, f0)
                    {
                        return Some(p);
                    }
                    if from > 0 {
                        i += 64;
                    } else {
                        i += 64 - (ptr.add(i).addr() & 63);
                    }
                }
                while i + 128 <= end {
                    let a0 = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                    let a1 = _mm512_loadu_si512(ptr.add(i + 64) as *const __m512i);
                    let e0 = _mm512_cmpeq_epi8_mask(a0, v_b0) | _mm512_cmpeq_epi8_mask(a0, v_b1);
                    let f0 = _mm512_cmpeq_epi8_mask(a0, v_b2);
                    let e1 = _mm512_cmpeq_epi8_mask(a1, v_b0) | _mm512_cmpeq_epi8_mask(a1, v_b1);
                    let f1 = _mm512_cmpeq_epi8_mask(a1, v_b2);
                    if (e0 | f0 | e1 | f1) != 0 {
                        if (e0 | f0) != 0
                            && let Some(p) = check_lane(i, e0, f0)
                        {
                            return Some(p);
                        }
                        if (e1 | f1) != 0
                            && let Some(p) = check_lane(i + 64, e1, f1)
                        {
                            return Some(p);
                        }
                    }
                    i += 128;
                }
                if i + 64 <= end {
                    let a = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                    let e0 = _mm512_cmpeq_epi8_mask(a, v_b0) | _mm512_cmpeq_epi8_mask(a, v_b1);
                    let f0 = _mm512_cmpeq_epi8_mask(a, v_b2);
                    if (e0 | f0) != 0
                        && let Some(p) = check_lane(i, e0, f0)
                    {
                        return Some(p);
                    }
                    i += 64;
                }
                if i < end && end >= 64 {
                    let tail = end - 64;
                    let valid = !0u64 << (i - tail);
                    let a = _mm512_loadu_si512(ptr.add(tail) as *const __m512i);
                    let e0 =
                        (_mm512_cmpeq_epi8_mask(a, v_b0) | _mm512_cmpeq_epi8_mask(a, v_b1)) & valid;
                    let f0 = _mm512_cmpeq_epi8_mask(a, v_b2) & valid;
                    if (e0 | f0) != 0 {
                        return check_lane(tail, e0, f0);
                    }
                    return None;
                }
            } else {
                if i + 64 <= end {
                    let a = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                    let m = _mm512_cmpeq_epi8_mask(a, v_b0)
                        | _mm512_cmpeq_epi8_mask(a, v_b1)
                        | _mm512_cmpeq_epi8_mask(a, v_b2);
                    if m != 0
                        && let Some(p) = self.pick_1b(s, i, m)
                    {
                        return Some(p);
                    }
                    if from > 0 {
                        i += 64;
                    } else {
                        i += 64 - (ptr.add(i).addr() & 63);
                    }
                }
                while i + 128 <= end {
                    let a0 = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                    let a1 = _mm512_loadu_si512(ptr.add(i + 64) as *const __m512i);
                    let m0 = _mm512_cmpeq_epi8_mask(a0, v_b0)
                        | _mm512_cmpeq_epi8_mask(a0, v_b1)
                        | _mm512_cmpeq_epi8_mask(a0, v_b2);
                    let m1 = _mm512_cmpeq_epi8_mask(a1, v_b0)
                        | _mm512_cmpeq_epi8_mask(a1, v_b1)
                        | _mm512_cmpeq_epi8_mask(a1, v_b2);
                    if (m0 | m1) != 0 {
                        if m0 != 0
                            && let Some(p) = self.pick_1b(s, i, m0)
                        {
                            return Some(p);
                        }
                        if m1 != 0
                            && let Some(p) = self.pick_1b(s, i + 64, m1)
                        {
                            return Some(p);
                        }
                    }
                    i += 128;
                }
                if i + 64 <= end {
                    let a = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                    let m = _mm512_cmpeq_epi8_mask(a, v_b0)
                        | _mm512_cmpeq_epi8_mask(a, v_b1)
                        | _mm512_cmpeq_epi8_mask(a, v_b2);
                    if m != 0
                        && let Some(p) = self.pick_1b(s, i, m)
                    {
                        return Some(p);
                    }
                    i += 64;
                }
                if i < end && end >= 64 {
                    let tail = end - 64;
                    let a = _mm512_loadu_si512(ptr.add(tail) as *const __m512i);
                    let m = (_mm512_cmpeq_epi8_mask(a, v_b0)
                        | _mm512_cmpeq_epi8_mask(a, v_b1)
                        | _mm512_cmpeq_epi8_mask(a, v_b2))
                        & (!0u64 << (i - tail));
                    if m != 0 {
                        return self.pick_1b(s, tail, m);
                    }
                    return None;
                }
            }
            self.next_first3_avx2(s, i, end, spec)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512bw,avx512f")]
    unsafe fn next_teddy2_avx512(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        t: &Teddy2Tables,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let ptr = s.as_ptr();
        let mask_0f = _mm512_set1_epi8(0x0F);

        // SAFETY: table arrays are 16 bytes each; `end <= s.len() - 1`, so whenever
        // `base + 64 <= end`, both `base..base+64` and `base+1..base+65` lie inside `s`.
        unsafe {
            let lo0 = _mm512_broadcast_i32x4(_mm_loadu_si128(t.lo0.as_ptr() as *const __m128i));
            let hi0 = _mm512_broadcast_i32x4(_mm_loadu_si128(t.hi0.as_ptr() as *const __m128i));
            let lo1 = _mm512_broadcast_i32x4(_mm_loadu_si128(t.lo1.as_ptr() as *const __m128i));
            let hi1 = _mm512_broadcast_i32x4(_mm_loadu_si128(t.hi1.as_ptr() as *const __m128i));

            let eval = |base: usize| -> u64 {
                let v0 = _mm512_loadu_si512(ptr.add(base) as *const __m512i);
                let v1 = _mm512_loadu_si512(ptr.add(base + 1) as *const __m512i);
                let l0 = _mm512_and_si512(v0, mask_0f);
                let h0 = _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask_0f);
                let c0 =
                    _mm512_and_si512(_mm512_shuffle_epi8(lo0, l0), _mm512_shuffle_epi8(hi0, h0));
                let l1 = _mm512_and_si512(v1, mask_0f);
                let h1 = _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask_0f);
                let c1 =
                    _mm512_and_si512(_mm512_shuffle_epi8(lo1, l1), _mm512_shuffle_epi8(hi1, h1));
                _mm512_test_epi8_mask(c0, c1)
            };

            let pick = |base: usize, m: u64| -> Option<usize> {
                if t.exact {
                    self.pick_2b_exact(s, base, m)
                } else {
                    self.pick_2b_checked(s, base, m)
                }
            };

            let mut i = from;
            while i + 64 <= end {
                let m = eval(i);
                if m != 0
                    && let Some(p) = pick(i, m)
                {
                    return Some(p);
                }
                i += 64;
            }
            if i < end && end >= 64 {
                let tail = end - 64;
                let skip = i - tail;
                let m = eval(tail) & (!0u64 << skip);
                if m != 0 {
                    return pick(tail, m);
                }
                return None;
            }
            self.next_scalar_2b(s, i, end)
        }
    }

    // ------------------------------------------------------------------ AArch64 NEON leaf scanners

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn neon_mask64(
        r0: std::arch::aarch64::uint8x16_t,
        r1: std::arch::aarch64::uint8x16_t,
        r2: std::arch::aarch64::uint8x16_t,
        r3: std::arch::aarch64::uint8x16_t,
        bits: std::arch::aarch64::uint8x16_t,
    ) -> u64 {
        use std::arch::aarch64::*;
        let t0 = vandq_u8(vtstq_u8(r0, r0), bits);
        let t1 = vandq_u8(vtstq_u8(r1, r1), bits);
        let t2 = vandq_u8(vtstq_u8(r2, r2), bits);
        let t3 = vandq_u8(vtstq_u8(r3, r3), bits);
        let s = vpaddq_u8(vpaddq_u8(t0, t1), vpaddq_u8(t2, t3));
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(s, s))).to_le()
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn neon_mask16(
        r: std::arch::aarch64::uint8x16_t,
        bits: std::arch::aarch64::uint8x16_t,
    ) -> u16 {
        use std::arch::aarch64::*;
        let t = vandq_u8(vtstq_u8(r, r), bits);
        let p1 = vpaddq_u8(t, t);
        let p2 = vpaddq_u8(p1, p1);
        let p3 = vpaddq_u8(p2, p2);
        vgetq_lane_u16::<0>(vreinterpretq_u16_u8(p3)).to_le()
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn next_first1_neon(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        b0: u8,
        mode: u8,
        secs: [u8; 3],
    ) -> Option<usize> {
        use std::arch::aarch64::*;
        const LANE_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let ptr = s.as_ptr();

        // SAFETY: `end <= s.len()`, so whenever `base + 16 <= end`, `base..base+16` lies strictly
        // inside `s[0..s.len()]`.
        unsafe {
            let bits = vld1q_u8(LANE_BITS.as_ptr());
            let v_b0 = vdupq_n_u8(b0);
            let mut i = from;
            if from > 0 && i + 16 <= end {
                let r = vceqq_u8(vld1q_u8(ptr.add(i)), v_b0);
                if vmaxvq_u8(r) != 0 {
                    let m = Self::neon_mask16(r, bits) as u64;
                    if let Some(p) = self.pick_pair1x(s, i, m, mode, secs) {
                        return Some(p);
                    }
                }
                i += 16;
            }
            while i + 64 <= end {
                let r0 = vceqq_u8(vld1q_u8(ptr.add(i)), v_b0);
                let r1 = vceqq_u8(vld1q_u8(ptr.add(i + 16)), v_b0);
                let r2 = vceqq_u8(vld1q_u8(ptr.add(i + 32)), v_b0);
                let r3 = vceqq_u8(vld1q_u8(ptr.add(i + 48)), v_b0);
                let any = vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3));
                if vmaxvq_u8(any) != 0 {
                    let m = Self::neon_mask64(r0, r1, r2, r3, bits);
                    if let Some(p) = self.pick_pair1x(s, i, m, mode, secs) {
                        return Some(p);
                    }
                }
                i += 64;
            }
            while i + 16 <= end {
                let r = vceqq_u8(vld1q_u8(ptr.add(i)), v_b0);
                if vmaxvq_u8(r) != 0 {
                    let m = Self::neon_mask16(r, bits) as u64;
                    if let Some(p) = self.pick_pair1x(s, i, m, mode, secs) {
                        return Some(p);
                    }
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let r = vceqq_u8(vld1q_u8(ptr.add(tail)), v_b0);
                if vmaxvq_u8(r) != 0 {
                    let m = (Self::neon_mask16(r, bits) & (!0u16 << skip)) as u64;
                    if m != 0 {
                        return self.pick_pair1x(s, tail, m, mode, secs);
                    }
                }
                return None;
            }
            self.next_scalar_1b(s, i, end)
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn next_first23_neon(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        bs: [u8; 3],
        n_first: u8,
        unique_sec: Option<u8>,
    ) -> Option<usize> {
        use std::arch::aarch64::*;
        const LANE_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let ptr = s.as_ptr();

        // SAFETY: `end <= s.len()`; when `unique_sec.is_some()`, `min_len >= 2` guarantees
        // `end <= s.len() - 1`, so `base + 1..base + 17` lies inside `s` whenever `base + 16 <= end`.
        unsafe {
            let bits = vld1q_u8(LANE_BITS.as_ptr());
            let v_b0 = vdupq_n_u8(bs[0]);
            let v_b1 = vdupq_n_u8(bs[1]);
            let v_b2 = vdupq_n_u8(bs[2]);

            let eval = |base: usize| -> uint8x16_t {
                let v = vld1q_u8(ptr.add(base));
                let mut r = vorrq_u8(vceqq_u8(v, v_b0), vceqq_u8(v, v_b1));
                if n_first >= 3 {
                    r = vorrq_u8(r, vceqq_u8(v, v_b2));
                }
                r
            };

            let mut i = from;
            if from > 0 && i + 16 <= end {
                let r = eval(i);
                if vmaxvq_u8(r) != 0 {
                    let m = Self::neon_mask16(r, bits) as u64;
                    if let Some(p) = self.pick_1b(s, i, m) {
                        return Some(p);
                    }
                }
                i += 16;
            }
            if let Some(sec) = unique_sec {
                let v_sec = vdupq_n_u8(sec);
                let filter_loaded = |v0: uint8x16_t, base: usize| -> uint8x16_t {
                    let v1 = vld1q_u8(ptr.add(base + 1));
                    if n_first >= 3 {
                        let e01 = vorrq_u8(vceqq_u8(v0, v_b0), vceqq_u8(v0, v_b1));
                        let e2 = vandq_u8(vceqq_u8(v0, v_b2), vceqq_u8(v1, v_sec));
                        vorrq_u8(e01, e2)
                    } else {
                        let e0 = vceqq_u8(v0, v_b0);
                        let e1 = vandq_u8(vceqq_u8(v0, v_b1), vceqq_u8(v1, v_sec));
                        vorrq_u8(e0, e1)
                    }
                };
                while i + 64 <= end {
                    let a0 = vld1q_u8(ptr.add(i));
                    let a1 = vld1q_u8(ptr.add(i + 16));
                    let a2 = vld1q_u8(ptr.add(i + 32));
                    let a3 = vld1q_u8(ptr.add(i + 48));
                    let mut r0 = vorrq_u8(vceqq_u8(a0, v_b0), vceqq_u8(a0, v_b1));
                    let mut r1 = vorrq_u8(vceqq_u8(a1, v_b0), vceqq_u8(a1, v_b1));
                    let mut r2 = vorrq_u8(vceqq_u8(a2, v_b0), vceqq_u8(a2, v_b1));
                    let mut r3 = vorrq_u8(vceqq_u8(a3, v_b0), vceqq_u8(a3, v_b1));
                    if n_first >= 3 {
                        r0 = vorrq_u8(r0, vceqq_u8(a0, v_b2));
                        r1 = vorrq_u8(r1, vceqq_u8(a1, v_b2));
                        r2 = vorrq_u8(r2, vceqq_u8(a2, v_b2));
                        r3 = vorrq_u8(r3, vceqq_u8(a3, v_b2));
                    }
                    let any = vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3));
                    if vmaxvq_u8(any) != 0 {
                        let f0 = filter_loaded(a0, i);
                        let f1 = filter_loaded(a1, i + 16);
                        let f2 = filter_loaded(a2, i + 32);
                        let f3 = filter_loaded(a3, i + 48);
                        let f_any = vorrq_u8(vorrq_u8(f0, f1), vorrq_u8(f2, f3));
                        if vmaxvq_u8(f_any) != 0 {
                            let m = Self::neon_mask64(f0, f1, f2, f3, bits);
                            if let Some(p) = self.pick_2b_checked(s, i, m) {
                                return Some(p);
                            }
                        }
                    }
                    i += 64;
                }
            } else {
                while i + 64 <= end {
                    let r0 = eval(i);
                    let r1 = eval(i + 16);
                    let r2 = eval(i + 32);
                    let r3 = eval(i + 48);
                    let any = vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3));
                    if vmaxvq_u8(any) != 0 {
                        let m = Self::neon_mask64(r0, r1, r2, r3, bits);
                        if let Some(p) = self.pick_1b(s, i, m) {
                            return Some(p);
                        }
                    }
                    i += 64;
                }
            }
            while i + 16 <= end {
                let r = eval(i);
                if vmaxvq_u8(r) != 0 {
                    let m = Self::neon_mask16(r, bits) as u64;
                    if let Some(p) = self.pick_1b(s, i, m) {
                        return Some(p);
                    }
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let r = eval(tail);
                if vmaxvq_u8(r) != 0 {
                    let m = (Self::neon_mask16(r, bits) & (!0u16 << skip)) as u64;
                    if m != 0 {
                        return self.pick_1b(s, tail, m);
                    }
                }
                return None;
            }
            self.next_scalar_1b(s, i, end)
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn next_teddy2_neon(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        t: &Teddy2Tables,
    ) -> Option<usize> {
        use std::arch::aarch64::*;
        const LANE_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let ptr = s.as_ptr();

        // SAFETY: table arrays are 16 bytes each; `end <= s.len() - 1`, so whenever
        // `base + 16 <= end`, both `base..base+16` and `base+1..base+17` lie inside `s`.
        unsafe {
            let bits = vld1q_u8(LANE_BITS.as_ptr());
            let mask_0f = vdupq_n_u8(0x0F);
            let lo0 = vld1q_u8(t.lo0.as_ptr());
            let hi0 = vld1q_u8(t.hi0.as_ptr());
            let lo1 = vld1q_u8(t.lo1.as_ptr());
            let hi1 = vld1q_u8(t.hi1.as_ptr());

            let eval = |base: usize| -> uint8x16_t {
                let v0 = vld1q_u8(ptr.add(base));
                let v1 = vld1q_u8(ptr.add(base + 1));
                let c0 = vandq_u8(
                    vqtbl1q_u8(lo0, vandq_u8(v0, mask_0f)),
                    vqtbl1q_u8(hi0, vshrq_n_u8::<4>(v0)),
                );
                let c1 = vandq_u8(
                    vqtbl1q_u8(lo1, vandq_u8(v1, mask_0f)),
                    vqtbl1q_u8(hi1, vshrq_n_u8::<4>(v1)),
                );
                vandq_u8(c0, c1)
            };

            let pick = |base: usize, m: u64| -> Option<usize> {
                if t.exact {
                    self.pick_2b_exact(s, base, m)
                } else {
                    self.pick_2b_checked(s, base, m)
                }
            };

            let mut i = from;
            while i + 64 <= end {
                let r0 = eval(i);
                let r1 = eval(i + 16);
                let r2 = eval(i + 32);
                let r3 = eval(i + 48);
                let any = vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3));
                if vmaxvq_u8(any) != 0 {
                    let m = Self::neon_mask64(r0, r1, r2, r3, bits);
                    if let Some(p) = pick(i, m) {
                        return Some(p);
                    }
                }
                i += 64;
            }
            while i + 16 <= end {
                let r = eval(i);
                if vmaxvq_u8(r) != 0 {
                    let m = Self::neon_mask16(r, bits) as u64;
                    if let Some(p) = pick(i, m) {
                        return Some(p);
                    }
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let r = eval(tail);
                if vmaxvq_u8(r) != 0 {
                    let m = (Self::neon_mask16(r, bits) & (!0u16 << skip)) as u64;
                    if m != 0 {
                        return pick(tail, m);
                    }
                }
                return None;
            }
            self.next_scalar_2b(s, i, end)
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn next_shufti1_neon(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        t: &Shufti1Tables,
    ) -> Option<usize> {
        use std::arch::aarch64::*;
        const LANE_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let ptr = s.as_ptr();

        // SAFETY: table arrays are 16 bytes each; `end <= s.len()`, so whenever `base + 16 <= end`,
        // `base..base+16` lies strictly inside `s[0..s.len()]`.
        unsafe {
            let bits = vld1q_u8(LANE_BITS.as_ptr());
            let mask_0f = vdupq_n_u8(0x0F);
            let lo_t = vld1q_u8(t.lo.as_ptr());
            let hi_t = vld1q_u8(t.hi.as_ptr());

            let eval = |base: usize| -> uint8x16_t {
                let v = vld1q_u8(ptr.add(base));
                vandq_u8(
                    vqtbl1q_u8(lo_t, vandq_u8(v, mask_0f)),
                    vqtbl1q_u8(hi_t, vshrq_n_u8::<4>(v)),
                )
            };

            let mut i = from;
            while i + 64 <= end {
                let r0 = eval(i);
                let r1 = eval(i + 16);
                let r2 = eval(i + 32);
                let r3 = eval(i + 48);
                let any = vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3));
                if vmaxvq_u8(any) != 0 {
                    let m = Self::neon_mask64(r0, r1, r2, r3, bits);
                    if let Some(p) = self.pick_1b(s, i, m) {
                        return Some(p);
                    }
                }
                i += 64;
            }
            while i + 16 <= end {
                let r = eval(i);
                if vmaxvq_u8(r) != 0 {
                    let m = Self::neon_mask16(r, bits) as u64;
                    if let Some(p) = self.pick_1b(s, i, m) {
                        return Some(p);
                    }
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let r = eval(tail);
                if vmaxvq_u8(r) != 0 {
                    let m = (Self::neon_mask16(r, bits) & (!0u16 << skip)) as u64;
                    if m != 0 {
                        return self.pick_1b(s, tail, m);
                    }
                }
                return None;
            }
            self.next_scalar_1b(s, i, end)
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn next_shufti2_neon(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        t: &Shufti2Tables,
    ) -> Option<usize> {
        use std::arch::aarch64::*;
        const LANE_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let ptr = s.as_ptr();

        // SAFETY: table arrays are 16 bytes each; `end <= s.len()`, so whenever `base + 16 <= end`,
        // `base..base+16` lies strictly inside `s[0..s.len()]`.
        unsafe {
            let bits = vld1q_u8(LANE_BITS.as_ptr());
            let mask_0f = vdupq_n_u8(0x0F);
            let lo_a = vld1q_u8(t.lo_a.as_ptr());
            let hi_a = vld1q_u8(t.hi_a.as_ptr());
            let lo_b = vld1q_u8(t.lo_b.as_ptr());
            let hi_b = vld1q_u8(t.hi_b.as_ptr());

            let eval = |base: usize| -> uint8x16_t {
                let v = vld1q_u8(ptr.add(base));
                let l = vandq_u8(v, mask_0f);
                let h = vshrq_n_u8::<4>(v);
                let ra = vandq_u8(vqtbl1q_u8(lo_a, l), vqtbl1q_u8(hi_a, h));
                let rb = vandq_u8(vqtbl1q_u8(lo_b, l), vqtbl1q_u8(hi_b, h));
                vorrq_u8(ra, rb)
            };

            let mut i = from;
            while i + 64 <= end {
                let r0 = eval(i);
                let r1 = eval(i + 16);
                let r2 = eval(i + 32);
                let r3 = eval(i + 48);
                let any = vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3));
                if vmaxvq_u8(any) != 0 {
                    let m = Self::neon_mask64(r0, r1, r2, r3, bits);
                    if let Some(p) = self.pick_1b(s, i, m) {
                        return Some(p);
                    }
                }
                i += 64;
            }
            while i + 16 <= end {
                let r = eval(i);
                if vmaxvq_u8(r) != 0 {
                    let m = Self::neon_mask16(r, bits) as u64;
                    if let Some(p) = self.pick_1b(s, i, m) {
                        return Some(p);
                    }
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let r = eval(tail);
                if vmaxvq_u8(r) != 0 {
                    let m = (Self::neon_mask16(r, bits) & (!0u16 << skip)) as u64;
                    if m != 0 {
                        return self.pick_1b(s, tail, m);
                    }
                }
                return None;
            }
            self.next_scalar_1b(s, i, end)
        }
    }

    /// Next candidate start position `p` in `from..end` that passes the 2-byte prefilter.
    #[inline(always)]
    fn next_candidate(&self, s: &[u8], from: usize, end: usize) -> Option<usize> {
        match &self.scanner {
            Scanner::Empty => None,
            Scanner::Lcp {
                lcp,
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                finder,
            } => match self.simd {
                SimdLevel::Scalar => self.next_lcp_scalar(s, from, end, lcp),
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Sse128 => {
                    // SAFETY: SSE2 is baseline on x86_64.
                    unsafe { self.next_lcp_sse128(s, from, end, lcp) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 | SimdLevel::Avx512 => {
                    let p = from + finder.find(&s[from..])?;
                    (p < end).then_some(p)
                }
                #[cfg(target_arch = "aarch64")]
                SimdLevel::Neon => {
                    let p = from + finder.find(&s[from..])?;
                    (p < end).then_some(p)
                }
            },
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            Scanner::Pair1x1(b0, s0) => match self.simd {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512 => {
                    // SAFETY: `Avx512` is only set after verifying avx512bw + avx512f + avx2.
                    unsafe { self.next_first1_avx512(s, from, end, *b0, 1, [*s0, 0, 0]) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 => {
                    // SAFETY: `Avx2` is only set after verifying avx2 support.
                    unsafe { self.next_first1_avx2(s, from, end, *b0, 1, [*s0, 0, 0]) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Sse128 => {
                    // SAFETY: SSE2 is baseline on x86_64.
                    unsafe { self.next_first1_sse128(s, from, end, *b0, 1, [*s0, 0, 0]) }
                }
                #[cfg(target_arch = "aarch64")]
                SimdLevel::Neon => {
                    // SAFETY: `SimdLevel::Neon` is only set after verifying neon.
                    unsafe { self.next_first1_neon(s, from, end, *b0, 1, [*s0, 0, 0]) }
                }
                SimdLevel::Scalar => self.next_first1_scalar(s, from, end, *b0, 1, [*s0, 0, 0]),
            },
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            Scanner::Pair1x2(b0, s0, s1) => match self.simd {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512 => {
                    // SAFETY: `Avx512` is only set after verifying avx512bw + avx512f + avx2.
                    unsafe { self.next_first1_avx512(s, from, end, *b0, 2, [*s0, *s1, 0]) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 => {
                    // SAFETY: `Avx2` is only set after verifying avx2 support.
                    unsafe { self.next_first1_avx2(s, from, end, *b0, 2, [*s0, *s1, 0]) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Sse128 => {
                    // SAFETY: SSE2 is baseline on x86_64.
                    unsafe { self.next_first1_sse128(s, from, end, *b0, 2, [*s0, *s1, 0]) }
                }
                #[cfg(target_arch = "aarch64")]
                SimdLevel::Neon => {
                    // SAFETY: `SimdLevel::Neon` is only set after verifying neon.
                    unsafe { self.next_first1_neon(s, from, end, *b0, 2, [*s0, *s1, 0]) }
                }
                SimdLevel::Scalar => self.next_first1_scalar(s, from, end, *b0, 2, [*s0, *s1, 0]),
            },
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            Scanner::Pair1x3(b0, secs) => match self.simd {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512 => {
                    // SAFETY: `Avx512` is only set after verifying avx512bw + avx512f + avx2.
                    unsafe { self.next_first1_avx512(s, from, end, *b0, 3, *secs) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 => {
                    // SAFETY: `Avx2` is only set after verifying avx2 support.
                    unsafe { self.next_first1_avx2(s, from, end, *b0, 3, *secs) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Sse128 => {
                    // SAFETY: SSE2 is baseline on x86_64.
                    unsafe { self.next_first1_sse128(s, from, end, *b0, 3, *secs) }
                }
                #[cfg(target_arch = "aarch64")]
                SimdLevel::Neon => {
                    // SAFETY: `SimdLevel::Neon` is only set after verifying neon.
                    unsafe { self.next_first1_neon(s, from, end, *b0, 3, *secs) }
                }
                SimdLevel::Scalar => self.next_first1_scalar(s, from, end, *b0, 3, *secs),
            },
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            Scanner::First1(b0) => match self.simd {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512 => {
                    // SAFETY: `Avx512` is only set after verifying avx512bw + avx512f + avx2.
                    unsafe { self.next_first1_avx512(s, from, end, *b0, 0, [0; 3]) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 => {
                    // SAFETY: `Avx2` is only set after verifying avx2 support.
                    unsafe { self.next_first1_avx2(s, from, end, *b0, 0, [0; 3]) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Sse128 => {
                    // SAFETY: SSE2 is baseline on x86_64.
                    unsafe { self.next_first1_sse128(s, from, end, *b0, 0, [0; 3]) }
                }
                #[cfg(target_arch = "aarch64")]
                SimdLevel::Neon => {
                    // SAFETY: `SimdLevel::Neon` is only set after verifying neon.
                    unsafe { self.next_first1_neon(s, from, end, *b0, 0, [0; 3]) }
                }
                SimdLevel::Scalar => self.next_first1_scalar(s, from, end, *b0, 0, [0; 3]),
            },
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            Scanner::First2(spec) => match self.simd {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512 => {
                    // SAFETY: `Avx512` is only set after verifying avx512bw + avx512f + avx2.
                    unsafe { self.next_first2_avx512(s, from, end, *spec) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 => {
                    // SAFETY: `Avx2` is only set after verifying avx2 support.
                    unsafe { self.next_first2_avx2(s, from, end, *spec) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Sse128 => {
                    // SAFETY: SSE2 is baseline on x86_64.
                    unsafe { self.next_first2_sse128(s, from, end, *spec) }
                }
                #[cfg(target_arch = "aarch64")]
                SimdLevel::Neon => {
                    // SAFETY: `SimdLevel::Neon` is only set after verifying neon.
                    unsafe {
                        self.next_first23_neon(
                            s,
                            from,
                            end,
                            [spec.b0, spec.b1, 0],
                            2,
                            spec.b1_unique_sec,
                        )
                    }
                }
                SimdLevel::Scalar => self.next_first2_scalar(s, from, end, *spec),
            },
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            Scanner::First3(spec) => match self.simd {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512 => {
                    // SAFETY: `Avx512` is only set after verifying avx512bw + avx512f + avx2.
                    unsafe { self.next_first3_avx512(s, from, end, *spec) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 => {
                    // SAFETY: `Avx2` is only set after verifying avx2 support.
                    unsafe { self.next_first3_avx2(s, from, end, *spec) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Sse128 => {
                    // SAFETY: SSE2 is baseline on x86_64.
                    unsafe { self.next_first3_sse128(s, from, end, *spec) }
                }
                #[cfg(target_arch = "aarch64")]
                SimdLevel::Neon => {
                    // SAFETY: `SimdLevel::Neon` is only set after verifying neon.
                    unsafe { self.next_first23_neon(s, from, end, spec.bs, 3, spec.b2_unique_sec) }
                }
                SimdLevel::Scalar => self.next_first3_scalar(s, from, end, *spec),
            },
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            Scanner::Pair1x1(b0, s0) => self.next_first1_scalar(s, from, end, *b0, 1, [*s0, 0, 0]),
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            Scanner::Pair1x2(b0, s0, s1) => {
                self.next_first1_scalar(s, from, end, *b0, 2, [*s0, *s1, 0])
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            Scanner::Pair1x3(b0, secs) => self.next_first1_scalar(s, from, end, *b0, 3, *secs),
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            Scanner::First1(b0) => self.next_first1_scalar(s, from, end, *b0, 0, [0; 3]),
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            Scanner::First2(spec) => self.next_first2_scalar(s, from, end, *spec),
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            Scanner::First3(spec) => self.next_first3_scalar(s, from, end, *spec),
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            Scanner::Teddy2(t) => match self.simd {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512 => {
                    // SAFETY: `SimdLevel::Avx512` is only set after verifying avx512bw + avx512f.
                    unsafe { self.next_teddy2_avx512(s, from, end, t) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 => {
                    // SAFETY: `SimdLevel::Avx2` is only set after verifying avx2.
                    unsafe { self.next_teddy2_avx2(s, from, end, t) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Sse128 => {
                    // SAFETY: `SimdLevel::Sse128` is only set after verifying ssse3.
                    unsafe { self.next_teddy2_sse128(s, from, end, t) }
                }
                #[cfg(target_arch = "aarch64")]
                SimdLevel::Neon => {
                    // SAFETY: `SimdLevel::Neon` is only set after verifying neon.
                    unsafe { self.next_teddy2_neon(s, from, end, t) }
                }
                SimdLevel::Scalar => self.next_scalar_2b(s, from, end),
            },
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            Scanner::Shufti1(t) => match self.simd {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 | SimdLevel::Avx512 => {
                    // SAFETY: `Avx2` and `Avx512` are only set after verifying avx2 support.
                    unsafe { self.next_shufti1_avx2(s, from, end, t) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Sse128 => {
                    // SAFETY: `SimdLevel::Sse128` is only set after verifying ssse3.
                    unsafe { self.next_shufti1_sse128(s, from, end, t) }
                }
                #[cfg(target_arch = "aarch64")]
                SimdLevel::Neon => {
                    // SAFETY: `SimdLevel::Neon` is only set after verifying neon.
                    unsafe { self.next_shufti1_neon(s, from, end, t) }
                }
                SimdLevel::Scalar => self.next_scalar_1b(s, from, end),
            },
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            Scanner::Shufti2(t) => match self.simd {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 | SimdLevel::Avx512 => {
                    // SAFETY: `Avx2` and `Avx512` are only set after verifying avx2 support.
                    unsafe { self.next_shufti2_avx2(s, from, end, t) }
                }
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Sse128 => {
                    // SAFETY: `SimdLevel::Sse128` is only set after verifying ssse3.
                    unsafe { self.next_shufti2_sse128(s, from, end, t) }
                }
                #[cfg(target_arch = "aarch64")]
                SimdLevel::Neon => {
                    // SAFETY: `SimdLevel::Neon` is only set after verifying neon.
                    unsafe { self.next_shufti2_neon(s, from, end, t) }
                }
                SimdLevel::Scalar => self.next_scalar_1b(s, from, end),
            },
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            Scanner::Scalar1b => self.next_scalar_1b(s, from, end),
        }
    }

    /// Leftmost-longest match at or after `from`: `(start, end, id)`.
    #[inline]
    pub fn find(&self, s: &[u8], mut from: usize) -> Option<(usize, usize, u32)> {
        if self.min_len == 0 || from >= s.len() || s.len() - from < self.min_len {
            return None;
        }
        // Exclusive upper bound on valid match start positions (`p + min_len <= s.len()`).
        let end = s.len() - self.min_len + 1;

        // Fast path for back-to-back or single-separator special tokens (`<|im_end|>\n<|im_start|>`,
        // `[gMASK] <sop>`): check the first 2 positions inline before SIMD entry.
        if from > 0 {
            for _ in 0..2 {
                if self.first_is_ok(s[from])
                    && (from + 1 >= s.len() || self.pair_is_ok(s[from], s[from + 1]))
                    && let Some((e, id)) = self.longest_at(s, from)
                {
                    return Some((from, e, id));
                }
                from += 1;
                if from >= end {
                    return None;
                }
            }
        }

        while from < end {
            let p = self.next_candidate(s, from, end)?;
            if let Some((e, id)) = self.longest_at(s, p) {
                return Some((p, e, id));
            }
            from = p + 1;
        }
        None
    }

    // ------------------------------------------------------------------ fused AddedSet + NFC (>= 0xCC)

    /// Scalar tail scanning `from..end` for both 1-byte candidates and the first byte `>= 0xCC`
    /// strictly before any returned candidate (or in `from..end` when `None`).
    #[inline(always)]
    fn next_scalar_1b_with_cc(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        first_cc: &mut Option<usize>,
    ) -> Option<usize> {
        let mut p = from;
        while p < end {
            let b = s[p];
            if self.first_is_ok(b)
                && (p + 1 >= s.len() || self.pair_is_ok(b, s[p + 1]))
                && self.h4_bloom_ok(s, p)
            {
                return Some(p);
            }
            if first_cc.is_none() && b >= 0xCC {
                *first_cc = Some(p);
            }
            p += 1;
        }
        None
    }

    /// Fused pure-scalar 64-bit SWAR scanner for `Pair1x1/2/3` and `First1` + `>= 0xCC` quick-check.
    #[inline]
    fn next_first1_with_cc_scalar(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First1Spec,
        first_cc: &mut Option<usize>,
    ) -> Option<usize> {
        let First1Spec { b0, mode, secs } = spec;
        const HI: u64 = 0x8080_8080_8080_8080;
        let splat0 = u64::from_ne_bytes([b0; 8]);
        let ptr = s.as_ptr();
        let mut i = from;
        while i + 32 <= end {
            // SAFETY: `i + 32 <= end <= s.len()`.
            let mut all_nz = HI;
            let mut any_hi = 0u64;
            unsafe {
                for off in [0usize, 8, 16, 24] {
                    let w = u64::from_le((ptr.add(i + off) as *const u64).read_unaligned());
                    any_hi |= w;
                    all_nz &= Self::swar_nz_hi(w ^ splat0);
                }
            }
            let any_m = !all_nz;
            if ((any_m | any_hi) & HI) != 0 {
                if (any_m & HI) != 0 {
                    for off in [0usize, 8, 16, 24] {
                        // SAFETY: `i + off + 8 <= i + 32 <= end <= s.len()`.
                        let w = unsafe {
                            u64::from_le((ptr.add(i + off) as *const u64).read_unaligned())
                        };
                        let m = (!Self::swar_nz_hi(w ^ splat0)) & HI;
                        if m != 0
                            && let Some(p) = self.pick_swar_pair1x(s, i + off, m, mode, secs)
                        {
                            if (any_hi & HI) != 0 {
                                *first_cc = crate::normalize::next_ge_cc(
                                    &s[..p],
                                    i,
                                    crate::SimdCap::Scalar,
                                );
                            }
                            return Some(p);
                        }
                    }
                }
                if (any_hi & HI) != 0
                    && let Some(cc) =
                        crate::normalize::next_ge_cc(&s[..i + 32], i, crate::SimdCap::Scalar)
                {
                    *first_cc = Some(cc);
                    return self.next_first1_scalar(s, i + 32, end, b0, mode, secs);
                }
            }
            i += 32;
        }
        while i + 8 <= end {
            // SAFETY: `i + 8 <= end <= s.len()`.
            let w = unsafe { u64::from_le((ptr.add(i) as *const u64).read_unaligned()) };
            let m = Self::swar_has_zero(w ^ splat0);
            if m != 0
                && let Some(p) = self.pick_swar_pair1x(s, i, m, mode, secs)
            {
                if (w & HI) != 0 {
                    *first_cc = crate::normalize::next_ge_cc(&s[..p], i, crate::SimdCap::Scalar);
                }
                return Some(p);
            }
            if (w & HI) != 0
                && let Some(cc) =
                    crate::normalize::next_ge_cc(&s[..i + 8], i, crate::SimdCap::Scalar)
            {
                *first_cc = Some(cc);
                return self.next_first1_scalar(s, i + 8, end, b0, mode, secs);
            }
            i += 8;
        }
        self.next_scalar_1b_with_cc(s, i, end, first_cc)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    unsafe fn next_first1_with_cc_sse128(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First1Spec,
        first_cc: &mut Option<usize>,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let First1Spec { b0, mode, secs } = spec;
        let ptr = s.as_ptr();
        let v_b0 = _mm_set1_epi8(b0 as i8);
        let mut i = from;

        // SAFETY: `end <= s.len()`, so whenever `base + 16 <= end`, `base..base+16` lies in `s`.
        unsafe {
            if i + 16 <= end {
                let a = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                let r = _mm_cmpeq_epi8(a, v_b0);
                let m = _mm_movemask_epi8(r) as u32 as u64;
                let hi = _mm_movemask_epi8(a) as u32;
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, i, m, mode, secs)
                {
                    if hi != 0 {
                        *first_cc =
                            crate::normalize::next_ge_cc(&s[..p], i, crate::SimdCap::Bits128);
                    }
                    return Some(p);
                }
                if hi != 0
                    && let Some(cc) =
                        crate::normalize::next_ge_cc(&s[..i + 16], i, crate::SimdCap::Bits128)
                {
                    *first_cc = Some(cc);
                    return self.next_first1_sse128(s, i + 16, end, b0, mode, secs);
                }
                if from > 0 {
                    i += 16;
                } else {
                    i += 16 - (ptr.add(i).addr() & 15);
                }
            }
            while i + 64 <= end {
                let a0 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                let a1 = _mm_loadu_si128(ptr.add(i + 16) as *const __m128i);
                let a2 = _mm_loadu_si128(ptr.add(i + 32) as *const __m128i);
                let a3 = _mm_loadu_si128(ptr.add(i + 48) as *const __m128i);
                let r0 = _mm_cmpeq_epi8(a0, v_b0);
                let r1 = _mm_cmpeq_epi8(a1, v_b0);
                let r2 = _mm_cmpeq_epi8(a2, v_b0);
                let r3 = _mm_cmpeq_epi8(a3, v_b0);
                let any = _mm_or_si128(_mm_or_si128(r0, r1), _mm_or_si128(r2, r3));
                let hi_v = _mm_or_si128(_mm_or_si128(a0, a1), _mm_or_si128(a2, a3));
                if _mm_movemask_epi8(_mm_or_si128(any, hi_v)) != 0 {
                    if _mm_movemask_epi8(any) != 0 {
                        let m = (_mm_movemask_epi8(r0) as u32 as u64)
                            | ((_mm_movemask_epi8(r1) as u32 as u64) << 16)
                            | ((_mm_movemask_epi8(r2) as u32 as u64) << 32)
                            | ((_mm_movemask_epi8(r3) as u32 as u64) << 48);
                        if let Some(p) = self.pick_pair1x(s, i, m, mode, secs) {
                            if _mm_movemask_epi8(hi_v) != 0 {
                                *first_cc = crate::normalize::next_ge_cc(
                                    &s[..p],
                                    i,
                                    crate::SimdCap::Bits128,
                                );
                            }
                            return Some(p);
                        }
                    }
                    if _mm_movemask_epi8(hi_v) != 0
                        && let Some(cc) =
                            crate::normalize::next_ge_cc(&s[..i + 64], i, crate::SimdCap::Bits128)
                    {
                        *first_cc = Some(cc);
                        return self.next_first1_sse128(s, i + 64, end, b0, mode, secs);
                    }
                }
                i += 64;
            }
            while i + 16 <= end {
                let a = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                let r = _mm_cmpeq_epi8(a, v_b0);
                let m = _mm_movemask_epi8(r) as u32 as u64;
                let hi = _mm_movemask_epi8(a) as u32;
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, i, m, mode, secs)
                {
                    if hi != 0 {
                        *first_cc =
                            crate::normalize::next_ge_cc(&s[..p], i, crate::SimdCap::Bits128);
                    }
                    return Some(p);
                }
                if hi != 0
                    && let Some(cc) =
                        crate::normalize::next_ge_cc(&s[..i + 16], i, crate::SimdCap::Bits128)
                {
                    *first_cc = Some(cc);
                    return self.next_first1_sse128(s, i + 16, end, b0, mode, secs);
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let a = _mm_loadu_si128(ptr.add(tail) as *const __m128i);
                let r = _mm_cmpeq_epi8(a, v_b0);
                let valid = !0u32 << skip;
                let m = (_mm_movemask_epi8(r) as u32 & valid) as u64;
                let hi = _mm_movemask_epi8(a) as u32 & valid;
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, tail, m, mode, secs)
                {
                    if hi != 0 {
                        *first_cc =
                            crate::normalize::next_ge_cc(&s[..p], i, crate::SimdCap::Bits128);
                    }
                    return Some(p);
                }
                if hi != 0 {
                    *first_cc = crate::normalize::next_ge_cc(&s[..end], i, crate::SimdCap::Bits128);
                }
                return None;
            }
        }
        self.next_scalar_1b_with_cc(s, i, end, first_cc)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn next_first1_with_cc_avx2(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First1Spec,
        first_cc: &mut Option<usize>,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let First1Spec { b0, mode, secs } = spec;
        let ptr = s.as_ptr();
        let v_b0 = _mm256_set1_epi8(b0 as i8);
        let mut i = from;

        // SAFETY: `end <= s.len()`, so whenever `base + 32 <= end`, `base..base+32` lies in `s`.
        unsafe {
            if i + 32 <= end {
                let a = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                let r = _mm256_cmpeq_epi8(a, v_b0);
                let m = _mm256_movemask_epi8(r) as u32 as u64;
                let hi = _mm256_movemask_epi8(a) as u32;
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, i, m, mode, secs)
                {
                    if hi != 0 {
                        *first_cc =
                            crate::normalize::next_ge_cc(&s[..p], i, crate::SimdCap::Native);
                    }
                    return Some(p);
                }
                if hi != 0
                    && let Some(cc) =
                        crate::normalize::next_ge_cc(&s[..i + 32], i, crate::SimdCap::Native)
                {
                    *first_cc = Some(cc);
                    return self.next_first1_avx2(s, i + 32, end, b0, mode, secs);
                }
                if from > 0 {
                    i += 32;
                } else {
                    i += 32 - (ptr.add(i).addr() & 31);
                }
            }
            while i + 128 <= end {
                let a0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                let a1 = _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i);
                let a2 = _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i);
                let a3 = _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i);
                let r0 = _mm256_cmpeq_epi8(a0, v_b0);
                let r1 = _mm256_cmpeq_epi8(a1, v_b0);
                let r2 = _mm256_cmpeq_epi8(a2, v_b0);
                let r3 = _mm256_cmpeq_epi8(a3, v_b0);
                let any = _mm256_or_si256(_mm256_or_si256(r0, r1), _mm256_or_si256(r2, r3));
                let hi_v = _mm256_or_si256(_mm256_or_si256(a0, a1), _mm256_or_si256(a2, a3));
                if _mm256_movemask_epi8(_mm256_or_si256(any, hi_v)) != 0 {
                    if _mm256_testz_si256(any, any) == 0 {
                        let m01 = (_mm256_movemask_epi8(r0) as u32 as u64)
                            | ((_mm256_movemask_epi8(r1) as u32 as u64) << 32);
                        if m01 != 0
                            && let Some(p) = self.pick_pair1x(s, i, m01, mode, secs)
                        {
                            if _mm256_movemask_epi8(hi_v) != 0 {
                                *first_cc = crate::normalize::next_ge_cc(
                                    &s[..p],
                                    i,
                                    crate::SimdCap::Native,
                                );
                            }
                            return Some(p);
                        }
                        let m23 = (_mm256_movemask_epi8(r2) as u32 as u64)
                            | ((_mm256_movemask_epi8(r3) as u32 as u64) << 32);
                        if m23 != 0
                            && let Some(p) = self.pick_pair1x(s, i + 64, m23, mode, secs)
                        {
                            if _mm256_movemask_epi8(hi_v) != 0 {
                                *first_cc = crate::normalize::next_ge_cc(
                                    &s[..p],
                                    i,
                                    crate::SimdCap::Native,
                                );
                            }
                            return Some(p);
                        }
                    }
                    if _mm256_movemask_epi8(hi_v) != 0
                        && let Some(cc) =
                            crate::normalize::next_ge_cc(&s[..i + 128], i, crate::SimdCap::Native)
                    {
                        *first_cc = Some(cc);
                        return self.next_first1_avx2(s, i + 128, end, b0, mode, secs);
                    }
                }
                i += 128;
            }
            while i + 32 <= end {
                let a = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                let r = _mm256_cmpeq_epi8(a, v_b0);
                let m = _mm256_movemask_epi8(r) as u32 as u64;
                let hi = _mm256_movemask_epi8(a) as u32;
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, i, m, mode, secs)
                {
                    if hi != 0 {
                        *first_cc =
                            crate::normalize::next_ge_cc(&s[..p], i, crate::SimdCap::Native);
                    }
                    return Some(p);
                }
                if hi != 0
                    && let Some(cc) =
                        crate::normalize::next_ge_cc(&s[..i + 32], i, crate::SimdCap::Native)
                {
                    *first_cc = Some(cc);
                    return self.next_first1_avx2(s, i + 32, end, b0, mode, secs);
                }
                i += 32;
            }
            if i < end && end >= 32 {
                let tail = end - 32;
                let skip = i - tail;
                let a = _mm256_loadu_si256(ptr.add(tail) as *const __m256i);
                let r = _mm256_cmpeq_epi8(a, v_b0);
                let valid = !0u32 << skip;
                let m = (_mm256_movemask_epi8(r) as u32 & valid) as u64;
                let hi = _mm256_movemask_epi8(a) as u32 & valid;
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, tail, m, mode, secs)
                {
                    if hi != 0 {
                        *first_cc =
                            crate::normalize::next_ge_cc(&s[..p], i, crate::SimdCap::Native);
                    }
                    return Some(p);
                }
                if hi != 0 {
                    *first_cc = crate::normalize::next_ge_cc(&s[..end], i, crate::SimdCap::Native);
                }
                return None;
            }
        }
        self.next_scalar_1b_with_cc(s, i, end, first_cc)
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn next_first1_with_cc_neon(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First1Spec,
        first_cc: &mut Option<usize>,
    ) -> Option<usize> {
        use std::arch::aarch64::*;
        let First1Spec { b0, mode, secs } = spec;
        const LANE_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let ptr = s.as_ptr();

        // SAFETY: `end <= s.len()`, so whenever `base + 16 <= end`, `base..base+16` lies in `s`.
        unsafe {
            let bits = vld1q_u8(LANE_BITS.as_ptr());
            let v_b0 = vdupq_n_u8(b0);
            let mut i = from;
            if from > 0 && i + 16 <= end {
                let a = vld1q_u8(ptr.add(i));
                let r = vceqq_u8(a, v_b0);
                let has_hi = vmaxvq_u8(a) >= 0x80;
                if vmaxvq_u8(r) != 0 {
                    let m = Self::neon_mask16(r, bits) as u64;
                    if let Some(p) = self.pick_pair1x(s, i, m, mode, secs) {
                        if has_hi {
                            *first_cc =
                                crate::normalize::next_ge_cc(&s[..p], i, crate::SimdCap::Native);
                        }
                        return Some(p);
                    }
                }
                if has_hi
                    && let Some(cc) =
                        crate::normalize::next_ge_cc(&s[..i + 16], i, crate::SimdCap::Native)
                {
                    *first_cc = Some(cc);
                    return self.next_first1_neon(s, i + 16, end, b0, mode, secs);
                }
                i += 16;
            }
            while i + 64 <= end {
                let a0 = vld1q_u8(ptr.add(i));
                let a1 = vld1q_u8(ptr.add(i + 16));
                let a2 = vld1q_u8(ptr.add(i + 32));
                let a3 = vld1q_u8(ptr.add(i + 48));
                let r0 = vceqq_u8(a0, v_b0);
                let r1 = vceqq_u8(a1, v_b0);
                let r2 = vceqq_u8(a2, v_b0);
                let r3 = vceqq_u8(a3, v_b0);
                let any = vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3));
                let hi_v = vorrq_u8(vorrq_u8(a0, a1), vorrq_u8(a2, a3));
                if vmaxvq_u8(vorrq_u8(any, hi_v)) >= 0x80 {
                    let has_hi = vmaxvq_u8(hi_v) >= 0x80;
                    if vmaxvq_u8(any) != 0 {
                        let m = Self::neon_mask64(r0, r1, r2, r3, bits);
                        if let Some(p) = self.pick_pair1x(s, i, m, mode, secs) {
                            if has_hi {
                                *first_cc = crate::normalize::next_ge_cc(
                                    &s[..p],
                                    i,
                                    crate::SimdCap::Native,
                                );
                            }
                            return Some(p);
                        }
                    }
                    if has_hi
                        && let Some(cc) =
                            crate::normalize::next_ge_cc(&s[..i + 64], i, crate::SimdCap::Native)
                    {
                        *first_cc = Some(cc);
                        return self.next_first1_neon(s, i + 64, end, b0, mode, secs);
                    }
                }
                i += 64;
            }
            while i + 16 <= end {
                let a = vld1q_u8(ptr.add(i));
                let r = vceqq_u8(a, v_b0);
                let has_hi = vmaxvq_u8(a) >= 0x80;
                if vmaxvq_u8(r) != 0 {
                    let m = Self::neon_mask16(r, bits) as u64;
                    if let Some(p) = self.pick_pair1x(s, i, m, mode, secs) {
                        if has_hi {
                            *first_cc =
                                crate::normalize::next_ge_cc(&s[..p], i, crate::SimdCap::Native);
                        }
                        return Some(p);
                    }
                }
                if has_hi
                    && let Some(cc) =
                        crate::normalize::next_ge_cc(&s[..i + 16], i, crate::SimdCap::Native)
                {
                    *first_cc = Some(cc);
                    return self.next_first1_neon(s, i + 16, end, b0, mode, secs);
                }
                i += 16;
            }
            if i < end && end >= 16 {
                let tail = end - 16;
                let skip = i - tail;
                let a = vld1q_u8(ptr.add(tail));
                let r = vceqq_u8(a, v_b0);
                let has_hi = vmaxvq_u8(a) >= 0x80;
                if vmaxvq_u8(r) != 0 {
                    let m = (Self::neon_mask16(r, bits) & (!0u16 << skip)) as u64;
                    if m != 0
                        && let Some(p) = self.pick_pair1x(s, tail, m, mode, secs)
                    {
                        if has_hi {
                            *first_cc =
                                crate::normalize::next_ge_cc(&s[..p], i, crate::SimdCap::Native);
                        }
                        return Some(p);
                    }
                }
                if has_hi {
                    *first_cc = crate::normalize::next_ge_cc(&s[..end], i, crate::SimdCap::Native);
                }
                return None;
            }
            self.next_scalar_1b_with_cc(s, i, end, first_cc)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512bw,avx512f,avx2")]
    unsafe fn next_first1_with_cc_avx512(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First1Spec,
        first_cc: &mut Option<usize>,
    ) -> Option<usize> {
        use std::arch::x86_64::*;
        let First1Spec { b0, mode, secs } = spec;
        let ptr = s.as_ptr();
        let v_b0 = _mm512_set1_epi8(b0 as i8);
        let v_cc = _mm512_set1_epi8(0xCCu8 as i8);
        let mut i = from;

        // SAFETY: `end <= s.len()`, so whenever `base + 64 <= end`, `base..base+64` lies inside `s`.
        unsafe {
            if i + 64 <= end {
                let a = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                let m = _mm512_cmpeq_epi8_mask(a, v_b0);
                let cc = _mm512_cmpge_epu8_mask(a, v_cc);
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, i, m, mode, secs)
                {
                    let before = cc & ((1u64 << (p - i)) - 1);
                    if before != 0 {
                        *first_cc = Some(i + before.trailing_zeros() as usize);
                    }
                    return Some(p);
                }
                if cc != 0 {
                    *first_cc = Some(i + cc.trailing_zeros() as usize);
                    return self.next_first1_avx512(s, i + 64, end, b0, mode, secs);
                }
                if from > 0 {
                    i += 64;
                } else {
                    i += 64 - (ptr.add(i).addr() & 63);
                }
            }
            while i + 128 <= end {
                let a0 = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                let a1 = _mm512_loadu_si512(ptr.add(i + 64) as *const __m512i);
                let m0 = _mm512_cmpeq_epi8_mask(a0, v_b0);
                let m1 = _mm512_cmpeq_epi8_mask(a1, v_b0);
                let cc0 = _mm512_cmpge_epu8_mask(a0, v_cc);
                let cc1 = _mm512_cmpge_epu8_mask(a1, v_cc);
                if (m0 | m1 | cc0 | cc1) != 0 {
                    if m0 != 0
                        && let Some(p) = self.pick_pair1x(s, i, m0, mode, secs)
                    {
                        let before = cc0 & ((1u64 << (p - i)) - 1);
                        if before != 0 {
                            *first_cc = Some(i + before.trailing_zeros() as usize);
                        }
                        return Some(p);
                    }
                    if cc0 != 0 {
                        *first_cc = Some(i + cc0.trailing_zeros() as usize);
                        return self.next_first1_avx512(s, i + 64, end, b0, mode, secs);
                    }
                    if m1 != 0
                        && let Some(p) = self.pick_pair1x(s, i + 64, m1, mode, secs)
                    {
                        let before = cc1 & ((1u64 << (p - (i + 64))) - 1);
                        if before != 0 {
                            *first_cc = Some(i + 64 + before.trailing_zeros() as usize);
                        }
                        return Some(p);
                    }
                    if cc1 != 0 {
                        *first_cc = Some(i + 64 + cc1.trailing_zeros() as usize);
                        return self.next_first1_avx512(s, i + 128, end, b0, mode, secs);
                    }
                }
                i += 128;
            }
            if i + 64 <= end {
                let a = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
                let m = _mm512_cmpeq_epi8_mask(a, v_b0);
                let cc = _mm512_cmpge_epu8_mask(a, v_cc);
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, i, m, mode, secs)
                {
                    let before = cc & ((1u64 << (p - i)) - 1);
                    if before != 0 {
                        *first_cc = Some(i + before.trailing_zeros() as usize);
                    }
                    return Some(p);
                }
                if cc != 0 {
                    *first_cc = Some(i + cc.trailing_zeros() as usize);
                    return self.next_first1_avx512(s, i + 64, end, b0, mode, secs);
                }
                i += 64;
            }
            if i < end && end >= 64 {
                let tail = end - 64;
                let valid = !0u64 << (i - tail);
                let a = _mm512_loadu_si512(ptr.add(tail) as *const __m512i);
                let m = _mm512_cmpeq_epi8_mask(a, v_b0) & valid;
                let cc = _mm512_cmpge_epu8_mask(a, v_cc) & valid;
                if m != 0
                    && let Some(p) = self.pick_pair1x(s, tail, m, mode, secs)
                {
                    let before = cc & ((1u64 << (p - tail)) - 1);
                    if before != 0 {
                        *first_cc = Some(tail + before.trailing_zeros() as usize);
                    }
                    return Some(p);
                }
                if cc != 0 {
                    *first_cc = Some(tail + cc.trailing_zeros() as usize);
                }
                return None;
            }
            self.next_first1_with_cc_avx2(s, i, end, spec, first_cc)
        }
    }

    #[inline(always)]
    fn dispatch_first1_with_cc(
        &self,
        s: &[u8],
        from: usize,
        end: usize,
        spec: First1Spec,
        first_cc: &mut Option<usize>,
    ) -> Option<usize> {
        match self.simd {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => {
                // SAFETY: `Avx512` is only set after verifying avx512bw + avx512f + avx2.
                unsafe { self.next_first1_with_cc_avx512(s, from, end, spec, first_cc) }
            }
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => {
                // SAFETY: `Avx2` is only set after verifying avx2 support.
                unsafe { self.next_first1_with_cc_avx2(s, from, end, spec, first_cc) }
            }
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Sse128 => {
                // SAFETY: SSE2 is baseline on x86_64.
                unsafe { self.next_first1_with_cc_sse128(s, from, end, spec, first_cc) }
            }
            #[cfg(target_arch = "aarch64")]
            SimdLevel::Neon => {
                // SAFETY: `SimdLevel::Neon` is only set after verifying neon.
                unsafe { self.next_first1_with_cc_neon(s, from, end, spec, first_cc) }
            }
            SimdLevel::Scalar => self.next_first1_with_cc_scalar(s, from, end, spec, first_cc),
        }
    }

    /// Scan `s[from..]` in a single pass for both the leftmost-longest added token match and the
    /// earliest byte `>= 0xCC` (NFC quick-check trigger) strictly before that match.
    #[inline]
    pub(crate) fn find_with_ge_cc(&self, s: &[u8], mut from: usize) -> FindWithCc {
        let cap = self.simd.to_cap();
        if self.min_len == 0 || from >= s.len() || s.len() - from < self.min_len {
            let first_cc = if from < s.len() {
                crate::normalize::next_ge_cc(s, from, cap)
            } else {
                None
            };
            return FindWithCc {
                hit: None,
                first_cc,
            };
        }

        let spec = match &self.scanner {
            Scanner::Pair1x1(b0, s0) => First1Spec {
                b0: *b0,
                mode: 1,
                secs: [*s0, 0, 0],
            },
            Scanner::Pair1x2(b0, s0, s1) => First1Spec {
                b0: *b0,
                mode: 2,
                secs: [*s0, *s1, 0],
            },
            Scanner::Pair1x3(b0, secs) => First1Spec {
                b0: *b0,
                mode: 3,
                secs: *secs,
            },
            Scanner::First1(b0) => First1Spec {
                b0: *b0,
                mode: 0,
                secs: [0; 3],
            },
            _ => {
                let hit = self.find(s, from);
                let limit = hit.map_or(s.len(), |h| h.0);
                let first_cc = crate::normalize::next_ge_cc(&s[..limit], from, cap);
                return FindWithCc { hit, first_cc };
            }
        };

        let end = s.len() - self.min_len + 1;
        let mut first_cc: Option<usize> = None;

        if from > 0 {
            for _ in 0..2 {
                let b = s[from];
                if self.first_is_ok(b)
                    && (from + 1 >= s.len() || self.pair_is_ok(b, s[from + 1]))
                    && let Some((e, id)) = self.longest_at(s, from)
                {
                    return FindWithCc {
                        hit: Some((from, e, id)),
                        first_cc,
                    };
                }
                if first_cc.is_none() && b >= 0xCC {
                    first_cc = Some(from);
                }
                from += 1;
                if from >= end {
                    if first_cc.is_none() {
                        first_cc = crate::normalize::next_ge_cc(s, from, cap);
                    }
                    return FindWithCc {
                        hit: None,
                        first_cc,
                    };
                }
            }
        }

        while from < end {
            let cand = if first_cc.is_none() {
                self.dispatch_first1_with_cc(s, from, end, spec, &mut first_cc)
            } else {
                self.next_candidate(s, from, end)
            };
            let Some(p) = cand else {
                if first_cc.is_none() {
                    first_cc = crate::normalize::next_ge_cc(s, end, cap);
                }
                return FindWithCc {
                    hit: None,
                    first_cc,
                };
            };
            if let Some((e, id)) = self.longest_at(s, p) {
                return FindWithCc {
                    hit: Some((p, e, id)),
                    first_cc,
                };
            }
            if first_cc.is_none() && s[p] >= 0xCC {
                first_cc = Some(p);
            }
            from = p + 1;
        }
        if first_cc.is_none() {
            first_cc = crate::normalize::next_ge_cc(s, from, cap);
        }
        FindWithCc {
            hit: None,
            first_cc,
        }
    }

    /// True iff `self`'s prefilter accepts every valid candidate position of `other` (once
    /// `other.h4_bloom` is merged via [`Self::merge_h4_bloom`]).
    pub(crate) fn subsumes_prefilter(&self, other: &AddedSet) -> bool {
        if self.min_len == 0
            || other.min_len == 0
            || self.min_len > other.min_len
            || (other.has_len_lt4 && !self.has_len_lt4)
            || matches!(self.scanner, Scanner::Empty | Scanner::Lcp { .. })
        {
            return false;
        }
        for k in 0..4 {
            if (other.first_mask[k] & !self.first_mask[k]) != 0 {
                return false;
            }
        }
        for k in 0..1024 {
            if (other.pair_ok[k] & !self.pair_ok[k]) != 0 {
                return false;
            }
        }
        true
    }

    /// Merge `other`'s 4-byte Bloom filter into `self` so `self.next_candidate` admits `other`'s
    /// 4-byte prefixes as well.
    pub(crate) fn merge_h4_bloom(&mut self, other: &AddedSet) {
        for k in 0..16 {
            self.h4_bloom[k] |= other.h4_bloom[k];
        }
    }

    /// Single-pass scan for the earliest match of `primary` or `self` at or after `from`.
    /// Requires `self.subsumes_prefilter(primary)` and `self.merge_h4_bloom(primary)`.
    #[inline]
    pub(crate) fn find_first_any(&self, s: &[u8], mut from: usize, primary: &AddedSet) -> FirstAny {
        if self.min_len == 0 || from >= s.len() || s.len() - from < self.min_len {
            return FirstAny::None;
        }
        let end = s.len() - self.min_len + 1;
        while from < end {
            let Some(p) = self.next_candidate(s, from, end) else {
                return FirstAny::None;
            };
            if let Some((e, id)) = primary.longest_at(s, p) {
                return FirstAny::Primary(p, e, id);
            }
            if let Some((e, id)) = self.longest_at(s, p) {
                return FirstAny::Secondary(p, e, id);
            }
            from = p + 1;
        }
        FirstAny::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact copy of the original pointer-trie `AddedSet` as a differential oracle.
    struct RefAddedSet {
        root: Box<[u32; 256]>,
        nodes: Vec<(u32, u32, u32)>,
        edges: Vec<(u8, u32)>,
        firsts: Vec<u8>,
    }

    impl RefAddedSet {
        fn new(tokens: &[(Vec<u8>, u32)]) -> Self {
            #[derive(Default)]
            struct N {
                ch: BTreeMap<u8, usize>,
                term: Option<u32>,
            }
            let mut t: Vec<N> = vec![N::default()];
            for (b, id) in tokens {
                assert!(!b.is_empty());
                let mut cur = 0;
                for &c in b {
                    cur = match t[cur].ch.get(&c) {
                        Some(&x) => x,
                        None => {
                            t.push(N::default());
                            let x = t.len() - 1;
                            t[cur].ch.insert(c, x);
                            x
                        }
                    };
                }
                t[cur].term = Some(*id);
            }
            let mut nodes = Vec::with_capacity(t.len());
            let mut edges = Vec::new();
            for n in &t {
                let first = edges.len() as u32;
                for (&c, &x) in &n.ch {
                    edges.push((c, x as u32));
                }
                nodes.push((first, n.ch.len() as u32, n.term.unwrap_or(u32::MAX)));
            }
            let mut root = Box::new([0u32; 256]);
            let mut firsts = vec![];
            for (&c, &x) in &t[0].ch {
                root[c as usize] = x as u32;
                firsts.push(c);
            }
            RefAddedSet {
                root,
                nodes,
                edges,
                firsts,
            }
        }

        fn next_candidate(&self, s: &[u8], from: usize) -> Option<usize> {
            let h = &s[from..];
            let off = match self.firsts.len() {
                0 => None,
                1 => memchr::memchr(self.firsts[0], h),
                2 => memchr::memchr2(self.firsts[0], self.firsts[1], h),
                3 => memchr::memchr3(self.firsts[0], self.firsts[1], self.firsts[2], h),
                _ => h.iter().position(|&b| self.root[b as usize] != 0),
            };
            off.map(|o| from + o)
        }

        fn longest_at(&self, s: &[u8], p: usize) -> Option<(usize, u32)> {
            let mut node = self.root[s[p] as usize];
            if node == 0 {
                return None;
            }
            let mut k = p + 1;
            let mut best = None;
            loop {
                let (fe, ne, term) = self.nodes[node as usize];
                if term != u32::MAX {
                    best = Some((k, term));
                }
                if k >= s.len() || ne == 0 {
                    break;
                }
                let c = s[k];
                let es = &self.edges[fe as usize..(fe + ne) as usize];
                match es.iter().find(|e| e.0 == c) {
                    Some(e) => {
                        node = e.1;
                        k += 1;
                    }
                    None => break,
                }
            }
            best
        }

        fn find(&self, s: &[u8], mut from: usize) -> Option<(usize, usize, u32)> {
            while from < s.len() {
                let p = self.next_candidate(s, from)?;
                if let Some((e, id)) = self.longest_at(s, p) {
                    return Some((p, e, id));
                }
                from = p + 1;
            }
            None
        }
    }

    fn all_supported_simds() -> Vec<SimdLevel> {
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            vec![SimdLevel::Scalar]
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let mut v = vec![SimdLevel::Scalar];
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("ssse3") {
                    v.push(SimdLevel::Sse128);
                }
                if std::is_x86_feature_detected!("avx2") {
                    v.push(SimdLevel::Avx2);
                }
                if std::is_x86_feature_detected!("avx512bw")
                    && std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx2")
                {
                    v.push(SimdLevel::Avx512);
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("neon") {
                    v.push(SimdLevel::Neon);
                }
            }
            v
        }
    }

    fn find_all_ref(set: &RefAddedSet, s: &[u8]) -> Vec<(usize, usize, u32)> {
        let mut out = Vec::new();
        let mut from = 0;
        while let Some((p, e, id)) = set.find(s, from) {
            out.push((p, e, id));
            from = e;
        }
        out
    }

    fn find_all_new(set: &AddedSet, s: &[u8]) -> Vec<(usize, usize, u32)> {
        let mut out = Vec::new();
        let mut from = 0;
        while let Some((p, e, id)) = set.find(s, from) {
            out.push((p, e, id));
            from = e;
        }
        out
    }

    fn assert_matches_ref(tokens: &[(Vec<u8>, u32)], haystack: &[u8]) {
        let oracle = RefAddedSet::new(tokens);
        let expected = find_all_ref(&oracle, haystack);
        for simd in all_supported_simds() {
            let candidate = AddedSet::new_with_simd(tokens, simd);
            assert_eq!(candidate.len, tokens.len());
            let actual = find_all_new(&candidate, haystack);
            assert_eq!(
                actual,
                expected,
                "mismatch for simd={simd:?}, tokens_len={}, haystack_len={}",
                tokens.len(),
                haystack.len()
            );
            let step = (haystack.len() / 29).max(1);
            let mut off = 0;
            while off <= haystack.len() {
                assert_eq!(
                    candidate.find(haystack, off),
                    oracle.find(haystack, off),
                    "single-step mismatch at off={off} simd={simd:?}"
                );
                off += step;
            }
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() as usize) % n
        }
    }

    #[test]
    fn added_set_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<AddedSet>();
    }

    #[test]
    fn empty_and_basic_edge_cases() {
        assert_matches_ref(&[], b"");
        assert_matches_ref(&[], b"hello <|endoftext|> world");

        let t_one = vec![
            (b"a".to_vec(), 1),
            (b"ab".to_vec(), 2),
            (b"abc".to_vec(), 3),
            (b"abcd".to_vec(), 4),
            (b"abcde".to_vec(), 5),
            (b"abd".to_vec(), 6),
        ];
        for h in [
            b"".as_slice(),
            b"a",
            b"ab",
            b"abc",
            b"abcd",
            b"abcde",
            b"abcdef",
            b"abXabcYabcdZabcdeWabdQzza",
        ] {
            assert_matches_ref(&t_one, h);
        }

        let t_dup = vec![
            (b"abcd".to_vec(), 10),
            (b"abcd".to_vec(), 20),
            (b"\0\0\0\0".to_vec(), 30),
            (b"\0\0\0\0\x01".to_vec(), 31),
            (b"\0".to_vec(), 32),
        ];
        assert_matches_ref(&t_dup, b"\0\0\0\0\0\0\0\x01abcd\0");
    }

    #[test]
    fn every_scanner_variant_and_simd_tail_boundaries() {
        let sets: Vec<Vec<(Vec<u8>, u32)>> = vec![
            vec![
                (b"<|special_alpha|>".to_vec(), 1),
                (b"<|special_beta|>".to_vec(), 2),
                (b"<|special_gamma|>".to_vec(), 3),
            ],
            vec![
                (b"<|endoftext|>".to_vec(), 1),
                (b"<|begin_of_data|>".to_vec(), 2),
                (b"<|reserved_example_token_0|>".to_vec(), 3),
            ],
            vec![
                (
                    b"<\xef\xbd\x9cbegin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>".to_vec(),
                    1,
                ),
                (b"<|place_holder_no_0|>".to_vec(), 2),
                (b"<|place_holder_no_123|>".to_vec(), 3),
            ],
            vec![
                (b"<|im_start|>".to_vec(), 1),
                (b"<think>".to_vec(), 2),
                (b"</think>".to_vec(), 3),
                (b"<tool_call>".to_vec(), 4),
            ],
            vec![
                (b"<|endoftext|>".to_vec(), 1),
                (b"[MASK]".to_vec(), 2),
                (b"[gMASK]".to_vec(), 3),
                (b"[sMASK]".to_vec(), 4),
                (b"<sop>".to_vec(), 5),
                (b"<eop>".to_vec(), 6),
                (b"<think>".to_vec(), 7),
                (b"</think>".to_vec(), 8),
                (b"<arg_key>".to_vec(), 9),
                (b"/nothink".to_vec(), 10),
            ],
            vec![
                (b"\xef\xbd\x9cDSML\xef\xbd\x9c".to_vec(), 1),
                (b"<\xef\xbd\x9cUser\xef\xbd\x9c>".to_vec(), 2),
                (b"<|EOT|>".to_vec(), 3),
                (b"<think>".to_vec(), 4),
                (b"</think>".to_vec(), 5),
                (b"<dsml:".to_vec(), 6),
            ],
            vec![
                (b"<|endoftext|>".to_vec(), 1),
                (b"<o_tok>".to_vec(), 2),
                (b"[BOS]".to_vec(), 3),
                (b"[EOS]".to_vec(), 4),
            ],
            (0..10u8)
                .map(|k| (vec![0x41 + k, b'|', b't', b'o', b'k', b'0' + k], k as u32))
                .collect(),
            (0..12u8)
                .map(|k| (vec![0x21 + k * 3, 0x30 + k * 4, b'X', b'Y', b'Z'], k as u32))
                .collect(),
            vec![(b"<".to_vec(), 1), (b"<|a|>".to_vec(), 2)],
            vec![(b"<".to_vec(), 1), (b"[x]".to_vec(), 2)],
            vec![
                (b"<".to_vec(), 1),
                (b"[x]".to_vec(), 2),
                (b"/n".to_vec(), 3),
            ],
        ];

        let mut rng = Rng(0xDEAD_BEEF_CAFE_1234);
        for tokens in &sets {
            for len in 0..=180 {
                let mut h = vec![b' '; len];
                if len > 0 {
                    for x in &mut h {
                        *x = (rng.next() & 0xFF) as u8;
                    }
                    let (tok, _) = &tokens[rng.below(tokens.len())];
                    if tok.len() <= len {
                        let pos = len - tok.len();
                        h[pos..pos + tok.len()].copy_from_slice(tok);
                    }
                }
                assert_matches_ref(tokens, &h);
            }
        }
    }

    #[test]
    fn shufti_exactness_across_all_256_bytes() {
        let all_bytes: Vec<u8> = (0..=255u8).collect();
        for count in [1usize, 2, 3, 4, 8, 9, 16, 64, 200, 256] {
            let mut rng = Rng(0x1234_5678_9ABC_DEF0 ^ (count as u64));
            let mut chosen = Vec::new();
            let mut used = [false; 256];
            while chosen.len() < count {
                let b = (rng.next() & 0xFF) as u8;
                if !used[b as usize] {
                    used[b as usize] = true;
                    chosen.push(b);
                }
            }
            let toks_1b: Vec<(Vec<u8>, u32)> = chosen
                .iter()
                .enumerate()
                .map(|(i, &b)| (vec![b], i as u32))
                .collect();
            assert_matches_ref(&toks_1b, &all_bytes);

            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if count > 3 {
                let set = AddedSet::new(&toks_1b);
                match &set.scanner {
                    Scanner::Shufti1(t) => {
                        for b in 0..=255u8 {
                            let hit = (t.lo[(b & 0x0F) as usize] & t.hi[(b >> 4) as usize]) != 0;
                            assert_eq!(hit, used[b as usize], "Shufti1 FP/FN on byte {b:#04x}");
                        }
                    }
                    Scanner::Shufti2(t) => {
                        for b in 0..=255u8 {
                            let l = (b & 0x0F) as usize;
                            let h = (b >> 4) as usize;
                            let hit = ((t.lo_a[l] & t.hi_a[h]) | (t.lo_b[l] & t.hi_b[h])) != 0;
                            assert_eq!(hit, used[b as usize], "Shufti2 FP/FN on byte {b:#04x}");
                        }
                    }
                    _ => panic!("expected Shufti1 or Shufti2 for count={count} with 1-byte tokens"),
                }
            }

            let mut toks_mix = Vec::new();
            for (i, &b) in chosen.iter().enumerate() {
                let l = 1 + (i % 6);
                let mut v = vec![b];
                for j in 1..l {
                    v.push(b.wrapping_add((j * 17) as u8) ^ 0x5A);
                }
                toks_mix.push((v, i as u32));
            }
            let mut hay = Vec::with_capacity(512);
            for _ in 0..2 {
                hay.extend_from_slice(&all_bytes);
            }
            for (tok, _) in toks_mix.iter().take(16) {
                hay.extend_from_slice(tok);
                hay.push(b' ');
            }
            assert_matches_ref(&toks_mix, &hay);
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn teddy2_exactness_audit() {
        let toks: Vec<(Vec<u8>, u32)> = [
            b"<|endoftext|>".as_slice(),
            b"[gMASK]",
            b"/nothink",
            b"#system#",
            b"@user@",
            b"$tool$",
        ]
        .iter()
        .enumerate()
        .map(|(i, b)| (b.to_vec(), i as u32))
        .collect();
        let set = AddedSet::new(&toks);
        let Scanner::Teddy2(t) = &set.scanner else {
            panic!("expected Teddy2 for 6-first-byte multi-byte token set");
        };
        assert!(t.exact, "expected exact 0%-FP Teddy2");
        for b0 in 0..=255u8 {
            for b1 in 0..=255u8 {
                let teddy_hit = ((t.lo0[(b0 & 0x0F) as usize] & t.hi0[(b0 >> 4) as usize])
                    & (t.lo1[(b1 & 0x0F) as usize] & t.hi1[(b1 >> 4) as usize]))
                    != 0;
                assert_eq!(
                    teddy_hit,
                    set.pair_is_ok(b0, b1),
                    "Teddy2 exact mismatch on ({b0:#04x}, {b1:#04x})"
                );
            }
        }
    }

    #[test]
    fn adversarial_near_misses_and_deterministic_fuzz() {
        let tokens: Vec<(Vec<u8>, u32)> = [
            b"<|endoftext|>".as_slice(),
            b"<|end_of_text|>",
            b"<|end_of_image|>",
            b"<|end_of_video|>",
            b"<|im_start|>",
            b"<|im_end|>",
            b"[gMASK]",
            b"[sMASK]",
            b"[MASK]",
            b"<sop>",
            b"/nothink",
            b"\xef\xbd\x9cDSML\xef\xbd\x9c",
            b"<\xef\xbd\x9cend\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>",
        ]
        .iter()
        .enumerate()
        .map(|(i, b)| (b.to_vec(), i as u32))
        .collect();

        let mut storm = Vec::new();
        for _ in 0..64 {
            storm.extend_from_slice(
                b" // [0] [a] <div <|endof\xe2\x80\x8btext|> <|endoftex \xef\xbc\x8c\xe3\x80\x82\xef\xbc\x81\xef\xbc\x9f <|ENDOFTEXT|> [gMAS /not <|endoftext|> [gMASK] \xef\xbd\x9cDSML\xef\xbd\x9c ",
            );
        }
        assert_matches_ref(&tokens, &storm);

        let mut rng = Rng(0x2026_1219_CAFE_BABE);
        for case in 0..40 {
            let n_toks = 1 + rng.below(60);
            let mut toks: Vec<(Vec<u8>, u32)> = Vec::with_capacity(n_toks);
            let alpha_len = match case % 4 {
                0 => 4,
                1 => 16,
                2 => 64,
                _ => 256,
            };
            let base_byte = if case % 2 == 0 { b'<' } else { 0u8 };
            for i in 0..n_toks {
                let len = 1 + rng.below(14);
                let mut t = Vec::with_capacity(len);
                for j in 0..len {
                    let b = if j == 0 && case % 5 == 0 {
                        b'<'
                    } else {
                        base_byte.wrapping_add(rng.below(alpha_len) as u8)
                    };
                    t.push(b);
                }
                toks.push((t, i as u32));
            }
            if case % 4 == 3 {
                for ch in 0..28u8 {
                    toks.push((
                        vec![b'<', b'|', b'p', b'_', b'a' + ch, b'|', b'>'],
                        900 + ch as u32,
                    ));
                }
            }

            let hay_len = rng.below(512);
            let mut hay = Vec::with_capacity(hay_len + 64);
            while hay.len() < hay_len {
                match rng.below(5) {
                    0 => {
                        let (tok, _) = &toks[rng.below(toks.len())];
                        hay.extend_from_slice(tok);
                    }
                    1 => {
                        let (tok, _) = &toks[rng.below(toks.len())];
                        let cut = 1 + rng.below(tok.len());
                        hay.extend_from_slice(&tok[..cut]);
                    }
                    _ => {
                        hay.push(base_byte.wrapping_add(rng.below(alpha_len) as u8));
                    }
                }
            }
            assert_matches_ref(&toks, &hay);
        }
    }

    #[test]
    fn public_len_mutation_does_not_break_find_and_unaligned_subslices_match() {
        // Mutating public `len` cannot break `find`'s `min_len` invariant.
        let mut empty = AddedSet::new(&[]);
        empty.len = 1;
        assert_eq!(empty.find(b"ab", 0), None);
        assert_eq!(empty.find(b"ab", 1), None);

        let toks = vec![
            (b"<|endoftext|>".to_vec(), 1),
            (b"<|im_start|>".to_vec(), 2),
            (b"[gMASK]".to_vec(), 3),
            (b"/nothink".to_vec(), 4),
        ];
        let mut non_empty = AddedSet::new(&toks);
        non_empty.len = 0;
        assert_eq!(non_empty.find(b"xx<|im_start|>yy", 0), Some((2, 14, 2)));

        // Unaligned sub-slices at every offset 0..32 (exercising `from == 0` alignment advance).
        let mut buf = vec![b'a'; 320];
        buf[45..52].copy_from_slice(b"[gMASK]");
        buf[120..133].copy_from_slice(b"<|endoftext|>");
        buf[260..268].copy_from_slice(b"/nothink");
        for offset in 0..32 {
            assert_matches_ref(&toks, &buf[offset..]);
        }
    }

    #[test]
    fn deep_nested_prefix_chain_does_not_overflow_stack() {
        // 6,000 nested terminal prefixes (`aaaa`, `aaaaa`, ..., `a` * 6,003) built on a tight
        // 256 KiB thread stack: would overflow recursion, succeeds cleanly with iterative stack.
        let handle = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                let depth = 6_000usize;
                let tokens: Vec<(Vec<u8>, u32)> =
                    (0..depth).map(|i| (vec![b'a'; 4 + i], i as u32)).collect();
                let set = AddedSet::new(&tokens);
                assert_eq!(set.len, depth);

                let full = vec![b'a'; 4 + depth - 1];
                assert_eq!(
                    set.find(&full, 0),
                    Some((0, full.len(), (depth - 1) as u32))
                );

                let mid = vec![b'a'; 3_004];
                let mut hay = b"xyz".to_vec();
                hay.extend_from_slice(&mid);
                hay.extend_from_slice(b"zzz");
                assert_eq!(set.find(&hay, 0), Some((3, 3 + mid.len(), 3_000)));

                let short = b"xxaaaayy";
                assert_eq!(set.find(short, 0), Some((2, 6, 0)));
            })
            .expect("spawn bounded-stack thread");
        handle
            .join()
            .expect("deep prefix radix construction succeeded");
    }

    #[test]
    fn find_with_ge_cc_matches_separate_find_and_next_ge_cc_all_simds() {
        let token_sets: Vec<Vec<(Vec<u8>, u32)>> = vec![
            vec![],
            // Pair1x1
            vec![
                (b"<|endoftext|>".to_vec(), 1),
                (b"<|im_start|>".to_vec(), 2),
            ],
            // Pair1x3 (qwen38-like)
            vec![
                (b"<|im_start|>".to_vec(), 1),
                (b"<think>".to_vec(), 2),
                (b"</think>".to_vec(), 3),
                (b"<|endoftext|>".to_vec(), 4),
            ],
            // First1 with non-ASCII inside token
            vec![
                (b"<\xef\xbd\x9cbegin\xef\xbd\x9c>".to_vec(), 1),
                (b"<|end|>".to_vec(), 2),
            ],
            // First1 starting with byte >= 0xCC
            vec![(b"\xef\xbd\x9cDSML\xef\xbd\x9c".to_vec(), 1)],
            // First2 (fallback path)
            vec![(b"<|end|>".to_vec(), 1), (b"[MASK]".to_vec(), 2)],
        ];
        let cases: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"short".to_vec(),
            b"abc e\xcc\x81".to_vec(),
            b"abc<|im_start|>e\xcc\x81".to_vec(),
            b"abc e\xcc\x81<|im_start|>def".to_vec(),
            b"abc<|im_start|><|im_start|>e\xcc\x81".to_vec(),
            b"abc<|im_start|>\xcc\x81<|im_start|>".to_vec(),
            b"abc<\xef\xbd\x9cbegin\xef\xbd\x9c>tail".to_vec(),
            b"abc</not_a_token> e\xcc\x81".to_vec(),
            b"caf\xc3\xa9 na\xc3\xafve \xcb\xbf plain latin1 < 0xCC then e\xcc\x81<think>ok"
                .to_vec(),
            // Long >160 B ASCII with >= 0xCC in the final min_len-1 tail bytes
            [&b"a".repeat(160)[..], b"e\xcc\x81"].concat(),
            // Long >160 B ASCII with Latin-1 (<0xCC) early and added token + >=0xCC near end
            [
                &b"a".repeat(70)[..],
                b"\xc3\xa9",
                &b"b".repeat(70)[..],
                b"<foo>bar",
                &b"c".repeat(20)[..],
                b"e\xcc\x81<think>z",
            ]
            .concat(),
            // False positive >= 0xCC lead byte followed by real match
            b"xx\xef\xbd\x9cNOPE\xef\xbd\x9cDSML\xef\xbd\x9cyy".to_vec(),
        ];

        for toks in &token_sets {
            for simd in all_supported_simds() {
                let set = AddedSet::new_with_simd(toks, simd);
                let cap = simd.to_cap();
                for hay in &cases {
                    for from in [0usize, 1, 2, 3, hay.len().saturating_sub(8), hay.len()] {
                        if from > hay.len() {
                            continue;
                        }
                        let got = set.find_with_ge_cc(hay, from);
                        let want_hit = set.find(hay, from);
                        let limit = want_hit.map_or(hay.len(), |h| h.0);
                        let want_cc = if from < limit {
                            crate::normalize::next_ge_cc(&hay[..limit], from, cap)
                        } else {
                            None
                        };
                        assert_eq!(
                            got,
                            FindWithCc {
                                hit: want_hit,
                                first_cc: want_cc,
                            },
                            "simd={simd:?} from={from} hay={hay:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn subsumes_prefilter_and_find_first_any_match_two_pass_all_simds() {
        // DeepSeek-shaped two-pass sets: added_b's pairs subsume added_a's pairs.
        let set_a_toks = vec![
            (b"<|place_holder_0|>".to_vec(), 1),
            (b"<\xef\xbd\x9cbegin\xef\xbd\x9c>".to_vec(), 2),
        ];
        let set_b_toks = vec![
            (b"<think>".to_vec(), 10),
            (b"</think>".to_vec(), 11),
            (b"<|EOT|>".to_vec(), 12),
            (b"<\xef\xbd\x9cUser\xef\xbd\x9c>".to_vec(), 13),
            (b"\xef\xbd\x9cDSML\xef\xbd\x9c".to_vec(), 14),
            (b"<dsml:".to_vec(), 15),
        ];
        // LCP scanner must NOT claim subsumption even if first/pair sets match.
        let lcp_b_toks = vec![
            (b"<|special_one|>".to_vec(), 20),
            (b"<|special_two|>".to_vec(), 21),
        ];
        let small_a_toks = vec![(b"<|other|>".to_vec(), 30)];
        let lcp_b = AddedSet::new(&lcp_b_toks);
        let small_a = AddedSet::new(&small_a_toks);
        assert!(!lcp_b.subsumes_prefilter(&small_a));

        let haystacks: Vec<Vec<u8>> = vec![
            b"plain prose with no special tokens whatsoever exceeding 128 bytes of pure ASCII text to exercise every SIMD and SWAR lane cleanly!".to_vec(),
            b"prefix <think> middle <|place_holder_0|> end".to_vec(),
            b"prefix <|place_holder_0|> middle <think> end".to_vec(),
            b"false <div \xef\xbc\x8c <x <\xef\xbd\x9cbegin\xef\xbd\x9c> \xef\xbd\x9cDSML\xef\xbd\x9c".to_vec(),
            b"<\xef\xbd\x9cUser\xef\xbd\x9c>".to_vec(),
        ];

        for simd in all_supported_simds() {
            let a = AddedSet::new_with_simd(&set_a_toks, simd);
            let mut b = AddedSet::new_with_simd(&set_b_toks, simd);
            assert!(b.subsumes_prefilter(&a));
            b.merge_h4_bloom(&a);
            for hay in &haystacks {
                let got = b.find_first_any(hay, 0, &a);
                let fa = a.find(hay, 0);
                let fb = b.find(hay, 0);
                let want = match (fa, fb) {
                    (None, None) => FirstAny::None,
                    (Some((pa, ea, ia)), None) => FirstAny::Primary(pa, ea, ia),
                    (None, Some((pb, eb, ib))) => FirstAny::Secondary(pb, eb, ib),
                    (Some((pa, ea, ia)), Some((pb, eb, ib))) => {
                        if pa <= pb {
                            FirstAny::Primary(pa, ea, ia)
                        } else {
                            FirstAny::Secondary(pb, eb, ib)
                        }
                    }
                };
                assert_eq!(got, want, "simd={simd:?} hay={hay:?}");
            }
        }
    }
}
