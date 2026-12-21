//! Vocabulary lookup and byte-level BPE over token ids.
//!
//! - Whole-piece lookup first. For `ignore_merges` (GLM, Qwen4, Kimi/tiktoken) that is the reference's
//!   own rule. For DeepSeek and Qwen3.5–3.8 (`ignore_merges` false) HF always runs BPE, so the
//!   shortcut is only kept for vocabulary entries whose own BPE yields themselves;
//!   `Bpe::restrict_to_self_reaching` checks every entry at load.
//! - Merging repeatedly takes the lowest (rank, leftmost position) adjacent pair:
//!   HF: rank = index in `merges` (a later duplicate overrides, as HF's HashMap build does);
//!   tiktoken: rank = rank of the concatenated bytes = the merged token's id, for *any* two adjacent
//!   parts whose concatenation is a token. Both are a pair table `(left id, right id) → (rank, merged id)`.
//! - Short pieces (≤ `SCAN_MAX` bytes): flat min-rank scan over symbols packed in stack arrays, with
//!   inline shifts (no `memmove`) and SIMD `(rank << 8) | pos` minimum reduction (AVX2/AVX-512 on
//!   x86_64 for longer scan pieces, NEON on aarch64).
//!   Longer pieces (long CJK runs, whitespace-free text): a compact 4-ary `u32` min-heap of
//!   `(rank, position)`, O(n log n).
use rustc_hash::FxHashMap;
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub const NO_MERGE: u64 = u64::MAX;
/// Pieces up to this many symbols use the zero-shift 32-bit bitmask scan; longer ones the heap.
pub const SCAN_MAX: usize = 32;
const SCAN_CAP: usize = 96;
const HEAP_STACK: usize = 256;
const COMPACT_HEAP_STACK: usize = 255;

/// Sentinel shifted rank for the compact `u32` engine (`NO_RANK_U32 | pos == NO_RANK_U32`).
const NO_RANK_U32: u32 = u32::MAX;
/// Maximum token id representable in the compact packed 8-byte merge table (20 bits each for left/right).
const MAX_COMPACT_ID: u32 = (1 << 20) - 1;
/// Maximum merge rank representable in the compact engine (23 bits; bit 63 of every live slot is 0,
/// so `COMPACT_EMPTY = u64::MAX` can never collide with a live entry, and `(rank << 8) | 0xFF < u32::MAX`).
const MAX_COMPACT_RANK: u32 = (1 << 23) - 1;
const COMPACT_RANK_MASK: u64 = MAX_COMPACT_RANK as u64;
const COMPACT_EMPTY: u64 = u64::MAX;

/// Open-addressing u64 → u64 map (linear probing, Fibonacci hashing), key `u64::MAX` = empty.
pub struct FlatU64 {
    slots: Vec<(u64, u64)>,
    mask: usize,
    shift: u32,
}

impl FlatU64 {
    pub fn new(entries: &[(u64, u64)]) -> FlatU64 {
        let cap = (entries.len() * 3 / 2 + 16).next_power_of_two();
        let bits = cap.trailing_zeros();
        let mut m = FlatU64 {
            slots: vec![(u64::MAX, 0); cap],
            mask: cap - 1,
            shift: 64 - bits,
        };
        for &(k, v) in entries {
            m.insert(k, v);
        }
        m
    }
    #[inline(always)]
    fn h(&self, k: u64) -> usize {
        (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }
    fn insert(&mut self, k: u64, v: u64) {
        assert!(k != u64::MAX);
        let mut i = self.h(k);
        loop {
            if self.slots[i].0 == u64::MAX || self.slots[i].0 == k {
                self.slots[i] = (k, v);
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
    #[inline(always)]
    pub fn get(&self, k: u64) -> u64 {
        let mut i = self.h(k);
        loop {
            // SAFETY: `i <= self.mask == self.slots.len() - 1` (power-of-two capacity >= 16).
            let s = unsafe { self.slots.get_unchecked(i) };
            if s.0 == k {
                return s.1;
            }
            if s.0 == u64::MAX {
                return NO_MERGE;
            }
            i = (i + 1) & self.mask;
        }
    }
    pub fn len_slots(&self) -> usize {
        self.slots.len()
    }
}

#[cfg(feature = "flat")]
type MergeMap = FlatU64;
#[cfg(not(feature = "flat"))]
type MergeMap = FxMerges;

pub struct FxShort(FxHashMap<u128, u32>);
impl FxShort {
    pub fn new(e: &[(u128, u32)]) -> FxShort {
        FxShort(e.iter().copied().collect())
    }
    #[inline(always)]
    pub fn get(&self, k: u128) -> Option<u32> {
        self.0.get(&k).copied()
    }
}

/// Default merge table: hashbrown + FxHash. Its one-byte control tags can reject an absent pair without
/// reading the 16-byte entries; the open-addressing `FlatU64` (feature `flat`) probes the entry array
/// directly.
pub struct FxMerges(FxHashMap<u64, u64>);
impl FxMerges {
    pub fn new(e: &[(u64, u64)]) -> FxMerges {
        FxMerges(e.iter().copied().collect())
    }
    #[inline(always)]
    pub fn get(&self, k: u64) -> u64 {
        self.0.get(&k).copied().unwrap_or(NO_MERGE)
    }
}

/// Open-addressing short-key (≤15 bytes + length in the top byte) → id map; key 0 = empty.
pub struct FlatShort {
    slots: Vec<(u128, u32)>,
    mask: usize,
    shift: u32,
}

#[allow(dead_code)]
impl FlatShort {
    fn new(entries: &[(u128, u32)]) -> FlatShort {
        let cap = (entries.len() * 3 / 2 + 16).next_power_of_two();
        let bits = cap.trailing_zeros();
        let mut m = FlatShort {
            slots: vec![(0, 0); cap],
            mask: cap - 1,
            shift: 64 - bits,
        };
        for &(k, v) in entries {
            let mut i = m.h(k);
            loop {
                if m.slots[i].0 == 0 || m.slots[i].0 == k {
                    m.slots[i] = (k, v);
                    break;
                }
                i = (i + 1) & m.mask;
            }
        }
        m
    }
    #[inline(always)]
    fn h(&self, k: u128) -> usize {
        let x = (k as u64) ^ ((k >> 64) as u64).rotate_left(29);
        (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }
    #[inline(always)]
    pub fn get(&self, k: u128) -> Option<u32> {
        let mut i = self.h(k);
        loop {
            // SAFETY: `i <= self.mask == self.slots.len() - 1` (power-of-two capacity >= 16).
            let s = unsafe { self.slots.get_unchecked(i) };
            if s.0 == k {
                return Some(s.1);
            }
            if s.0 == 0 {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }
}

/// Key for the short vocabulary: up to 15 bytes little-endian, length in the top byte.
#[inline]
pub fn short_key(b: &[u8]) -> u128 {
    debug_assert!(!b.is_empty() && b.len() <= 15);
    let mut k = 0u128;
    for (j, &x) in b.iter().enumerate() {
        k |= (x as u128) << (8 * j);
    }
    k | ((b.len() as u128) << 120)
}

#[repr(C, align(64))]
struct Key15Masks([(u64, u64); 16]);

const KEY15_MASKS: Key15Masks = Key15Masks([
    (0, 0),
    (0xFF, 0),
    (0xFFFF, 0),
    (0xFF_FFFF, 0),
    (0xFFFF_FFFF, 0),
    (0xFF_FFFF_FFFF, 0),
    (0xFFFF_FFFF_FFFF, 0),
    (0xFF_FFFF_FFFF_FFFF, 0),
    (u64::MAX, 0),
    (u64::MAX, 0xFF),
    (u64::MAX, 0xFFFF),
    (u64::MAX, 0xFF_FFFF),
    (u64::MAX, 0xFFFF_FFFF),
    (u64::MAX, 0xFF_FFFF_FFFF),
    (u64::MAX, 0xFFFF_FFFF_FFFF),
    (u64::MAX, 0xFF_FFFF_FFFF_FFFF),
]);

/// Pack `b[0..len]` (`2 <= len <= 15`) into `(lo, hi)`: `lo` holds bytes `0..8` LE, `hi` holds
/// bytes `8..len` LE zero-padded to bit 56 with exact `len` in bits `56..60`. `hi >= (2 << 56)`.
#[inline(always)]
fn key15_any_slice(b: &[u8]) -> (u64, u64) {
    let len = b.len();
    debug_assert!((2..=15).contains(&len));
    if len >= 8 {
        // SAFETY: `8 <= len <= 15`, so `0..8` and `len - 8..len` lie within `b`.
        unsafe {
            let lo = u64::from_le((b.as_ptr() as *const u64).read_unaligned());
            let hi_bytes = if len > 8 {
                let tail = u64::from_le((b.as_ptr().add(len - 8) as *const u64).read_unaligned());
                tail >> ((16 - len) << 3)
            } else {
                0
            };
            (lo, hi_bytes | ((len as u64) << 56))
        }
    } else if len >= 4 {
        // SAFETY: `4 <= len <= 7`, so `0..4` and `len - 4..len` lie within `b`.
        unsafe {
            let a = u32::from_le((b.as_ptr() as *const u32).read_unaligned()) as u64;
            let c = u32::from_le((b.as_ptr().add(len - 4) as *const u32).read_unaligned()) as u64;
            (a | (c << ((len - 4) << 3)), (len as u64) << 56)
        }
    } else {
        // SAFETY: `2 <= len <= 3`, so `0..2` and `len - 2..len` lie within `b`.
        unsafe {
            let a = u16::from_le((b.as_ptr() as *const u16).read_unaligned()) as u64;
            let c = u16::from_le((b.as_ptr().add(len - 2) as *const u16).read_unaligned()) as u64;
            (a | (c << ((len - 2) << 3)), (len as u64) << 56)
        }
    }
}

/// Branchless packed key for `p[0..len]` (`2 <= len <= 15`) when 16 readable bytes lie at `p`.
///
/// # Safety
/// - `p` is valid for reads of 16 bytes.
/// - `2 <= len <= 15`.
#[inline(always)]
pub(crate) unsafe fn key15_any_at_16(p: *const u8, len: usize) -> (u64, u64) {
    debug_assert!((2..=15).contains(&len));
    // SAFETY: caller guarantees 16 readable bytes at `p` and `2 <= len <= 15 < KEY15_MASKS.0.len()`.
    unsafe {
        let (lo_mask, hi_mask) = *KEY15_MASKS.0.get_unchecked(len);
        let lo = u64::from_le((p as *const u64).read_unaligned()) & lo_mask;
        let hi = (u64::from_le((p.add(8) as *const u64).read_unaligned()) & hi_mask)
            | ((len as u64) << 56);
        (lo, hi)
    }
}

/// Branchless packed key for `s[i..i + len]` (`2 <= len <= 15`) using one 16-byte load when allowed.
#[inline(always)]
fn key15_any_at(s: &[u8], i: usize, len: usize) -> (u64, u64) {
    debug_assert!((2..=15).contains(&len) && s.len().saturating_sub(i) >= len);
    if s.len().saturating_sub(i) >= 16 {
        // SAFETY: `s.len().saturating_sub(i) >= 16` proves `i + 16 <= s.len()` without overflow,
        // guaranteeing 16 readable bytes at `s.as_ptr().add(i)`; callers ensure `2 <= len <= 15`.
        unsafe { key15_any_at_16(s.as_ptr().add(i), len) }
    } else {
        key15_any_slice(&s[i..i + len])
    }
}

const HASH_K0: u64 = 0x9E37_79B9_7F4A_7C15;
const HASH_K1: u64 = 0xBF58_476D_1CE4_E5B9;
const HASH_K2: u64 = 0x94D0_49BB_1331_11EB;

/// Portable 128-bit multiply-fold mixer (~2 cycles on x86_64 `mul`+`xor` and aarch64
/// `mul`+`umulh`+`eor`, strong avalanche across all 64 bits, zero ISA intrinsics).
#[inline(always)]
fn fold_mul(a: u64, b: u64) -> u64 {
    let wide = (a as u128).wrapping_mul(b as u128);
    (wide as u64) ^ ((wide >> 64) as u64)
}

#[inline(always)]
fn hash_key15_with_mul(lo: u64, hi: u64, mul: u64) -> u64 {
    // Rotating `hi` left by 37 places `len` (bits 56..60) at bits 29..33 (avoiding bit 21 =
    // `0x20` ASCII `' '` in byte 2 of `lo`, so `[b0, b1]` and `[b0, b1, b' ']` never collide)
    // and folds upper bytes down before multiplying by `mul`.
    let x = lo ^ hi.rotate_left(37);
    (x ^ (x >> 29)).wrapping_mul(mul)
}

/// Portable 64-bit fold-rotate-multiply hash for a packed `2..=15 B` key `(lo, hi)`:
/// folds upper bytes down before multiplying by `HASH_K0` so every byte `0..15` and `len`
/// avalanches across all 18 top index bits, using one hoisted register constant and zero
/// 128-bit `%rax`/`%rdx` clobbers.
#[inline(always)]
pub fn hash_key15(lo: u64, hi: u64) -> u64 {
    hash_key15_with_mul(lo, hi, HASH_K0)
}

/// Fast portable O(1) hash for `>= 16 B` pieces using 128-bit multiply-fold.
/// Samples head (`0..16`), middle, and tail (`len - 8..len`) mixed with exact length.
#[inline(always)]
fn hash_long_piece(piece: &[u8]) -> u64 {
    let n = piece.len();
    debug_assert!(n >= 16);
    // SAFETY: `n >= 16`, so `0..8`, `8..16`, `((n - 8) >> 1)..+8`, and `n - 8..n` all lie in `piece`.
    unsafe {
        let p = piece.as_ptr();
        let w0 = u64::from_le((p as *const u64).read_unaligned());
        let w1 = u64::from_le((p.add(8) as *const u64).read_unaligned());
        let wm = u64::from_le((p.add((n - 8) >> 1) as *const u64).read_unaligned());
        let wt = u64::from_le((p.add(n - 8) as *const u64).read_unaligned());
        let h0 = fold_mul(w0 ^ HASH_K0, w1 ^ (n as u64).wrapping_mul(HASH_K1));
        fold_mul(h0 ^ wm, wt ^ HASH_K2)
    }
}

/// 128-byte aligned atomic counter so concurrent writer increments never false-share with
/// read-only table pointers/metadata on 64 B (x86_64) or 128 B (ARM64) cache-line strides.
#[repr(align(128))]
struct PaddedAtomicU32(AtomicU32);

const FAST_KEY_HI_MASK: u64 = 0x0FFF_FFFF_FFFF_FFFF;
/// Bit 63 of a static slot's `w1` hopscotch mask indicates at least one entry hashed to this
/// home line spilled `>= 64` lines away (triggers linear-walk fallback from `d = 64`).
const FAST_HOP_OVERFLOW: u64 = 1u64 << 63;
/// Maximum hopscotch displacement bits that runtime derived insertion may add to a static home
/// line's `w1` mask (beyond any static hop bits). Bounding this prevents high-entropy multi-threaded
/// streams from turning misses on full home lines into multi-line scans.
const FAST_DERIVED_MAX_LINES: usize = 16;
const FAST_DERIVED_MAX_HOP_BITS: u32 = 2;
/// Hard-capped shared lock-free overflow arena for `5..=15`-token short derived entries:
/// `65,536 * 4 B = 256 KiB` exact hard cap, lazily allocated on first `>= 5`-token short miss.
const FAST_OVERFLOW_WORDS: usize = 65_536;

/// One 32-byte lock-free write-once entry in `FastTable` (`2..=15 B`).
///
/// Monotonic atomic state machine on `hi`:
/// - `0`: EMPTY
/// - `1`: BUSY/WRITING (exclusively claimed via CAS `0 -> 1`)
/// - `>= 2` with `hi >> 60 == 0`: STATIC vocab token (`hi == key_hi`, `w0 == id as u64`,
///   and for `slot[0]` of a line, `w1` stores the 64-bit hopscotch displacement bitmask of
///   relative distances `d in 1..=63` (`1 << (d - 1)`) where entries hashed to this home line
///   spilled, plus bit 63 = overflow `>= 64`; `0` means no entry spilled past this line so misses
///   stop in **1 single cache line** even at high derived occupancy!)
/// - `>= 2` with `n = hi >> 60` in `1..=15`: DERIVED multi-token entry (`hi == key_hi | (n << 60)`):
///   - `n <= 4`: inline tokens packed into `w0 = tok0 | (tok1 << 32)`, `w1 = tok2 | (tok3 << 32)`
///   - `n >= 5`: `w0 = overflow_offset as u64`, tokens stored in `FastOverflowArena` (`[off..off + n]`)
///
/// Every valid `2..=15 B` `key_hi` places `len` (`2..=15`) in bits `56..60`, so `key_hi >= (2 << 56) > 1`
/// for ALL possible byte values `0x00..=0xFF` (including all-`0x00` and all-`0xFF` keys).
/// Slots transition monotonically `0 -> 1 -> PUBLISHED` and never mutate again (except under `&mut self`),
/// so warm multi-thread reads execute pure `Acquire`/`Relaxed` loads in Shared cache state with zero
/// data races and 100% deterministic output under any thread interleaving.
#[repr(C)]
struct FastSlot {
    hi: AtomicU64,
    lo: AtomicU64,
    w0: AtomicU64,
    w1: AtomicU64,
}

#[repr(C, align(64))]
struct FastLine([FastSlot; 2]);

const _: () = assert!(std::mem::size_of::<FastSlot>() == 32);
const _: () = assert!(std::mem::size_of::<FastLine>() == 64);

#[inline(always)]
fn push_derived_tokens(out: &mut Vec<u32>, n_toks: usize, tok01: u64, tok23: u64) {
    debug_assert!((1..=4).contains(&n_toks));
    out.reserve(n_toks);
    let old = out.len();
    let dst = out.as_mut_ptr();
    // SAFETY: `out.reserve(n_toks)` guarantees `old + n_toks <= out.capacity()`, and `1 <= n_toks <= 4`.
    unsafe {
        dst.add(old).write(tok01 as u32);
        if n_toks >= 2 {
            dst.add(old + 1).write((tok01 >> 32) as u32);
            if n_toks >= 3 {
                dst.add(old + 2).write(tok23 as u32);
                if n_toks == 4 {
                    dst.add(old + 3).write((tok23 >> 32) as u32);
                }
            }
        }
        out.set_len(old + n_toks);
    }
}

#[inline(always)]
fn push_slot_inline(slot: &FastSlot, s_hi: u64, out: &mut Vec<u32>) -> bool {
    let n = (s_hi >> 60) as usize;
    if n == 0 {
        out.push(slot.w0.load(Ordering::Relaxed) as u32);
        true
    } else if n <= 4 {
        let w0 = slot.w0.load(Ordering::Relaxed);
        let w1 = slot.w1.load(Ordering::Relaxed);
        push_derived_tokens(out, n, w0, w1);
        true
    } else {
        false
    }
}

/// Sentinel values in the 64 KiB (`128 × 128 × u32`) 2-byte ASCII direct LUT:
/// - `< ASCII2_SPLIT`: exact 1-token output ID `[v]`
/// - `== ASCII2_SPLIT`: exact 2-token split `[byte_id[b0], byte_id[b1]]`
/// - `== ASCII2_FALLBACK`: rare fallback to `FastTable`/BPE (only possible in synthetic `WideEngine`
///   vocabularies containing a 2-byte ASCII token with ID `>= u32::MAX - 1`).
pub(crate) const ASCII2_SPLIT: u32 = u32::MAX - 1;
pub(crate) const ASCII2_FALLBACK: u32 = u32::MAX;

/// Write an inline derived (`1 <= n <= 4`, `n` tokens) hit into `dst` using aligned 4-byte `u32`
/// stores (avoiding 64-byte cache-line split stores and skipping `slot.w1` when `n <= 2`),
/// returning the advanced `dst` pointer or `None` if `n >= 5` (overflow arena).
///
/// # Safety
/// - `dst` is valid for writes of at least 4 `u32`s (`16` bytes).
#[inline(always)]
unsafe fn write_derived_inline_ptr(slot: &FastSlot, n: usize, dst: *mut u32) -> Option<*mut u32> {
    if n <= 4 {
        let w0 = slot.w0.load(Ordering::Relaxed);
        // SAFETY: caller guarantees `dst` has room for at least 4 `u32`s and `1 <= n <= 4`.
        unsafe {
            dst.write(w0 as u32);
            if n >= 2 {
                dst.add(1).write((w0 >> 32) as u32);
                if n >= 3 {
                    let w1 = slot.w1.load(Ordering::Relaxed);
                    dst.add(2).write(w1 as u32);
                    if n == 4 {
                        dst.add(3).write((w1 >> 32) as u32);
                    }
                }
            }
            Some(dst.add(n))
        }
    } else {
        None
    }
}

/// Lightweight `Copy` view over `FastTable`'s cache lines (`lines`, `shift`, and hoisted `mul`
/// constant) so leaf batch piece loops keep every hot operand in registers with zero immediate
/// re-materialization or stack spills.
#[derive(Clone, Copy)]
pub struct HomeProbe<'a> {
    lines: &'a [FastLine],
    mul: u64,
    shift: u32,
}

impl<'a> HomeProbe<'a> {
    #[inline(always)]
    pub fn line_index(self, h: u64) -> usize {
        (h >> self.shift) as usize
    }

    #[inline(always)]
    pub(crate) fn line_index_key(self, key_lo: u64, key_hi: u64) -> usize {
        (hash_key15_with_mul(key_lo, key_hi, self.mul) >> self.shift) as usize
    }

    /// Prefetch the home cache line at `idx`.
    ///
    /// # Safety
    /// Caller must ensure `idx < self.lines.len()` (e.g., produced by `self.line_index(h)`).
    #[inline(always)]
    pub(crate) unsafe fn prefetch_idx(self, idx: usize) {
        debug_assert!(idx < self.lines.len());
        // SAFETY: caller guarantees `idx < self.lines.len()`.
        let ptr = unsafe { self.lines.as_ptr().add(idx) };
        prefetch_read(ptr);
    }

    #[inline(always)]
    pub fn prefetch(self, h: u64) {
        // SAFETY: `self.line_index(h) == (h >> self.shift) < self.lines.len()`.
        unsafe { self.prefetch_idx(self.line_index(h)) };
    }

    /// Probe pre-indexed home cache line `idx` (`self.line_index(h)`) and write `1..=4` tokens
    /// directly through `dst`, returning the updated `dst` pointer (`Some(dst.add(n))`) or `None`
    /// on home miss / `>= 5`-token overflow arena entry.
    ///
    /// Checks static vocab equality (`h == key_hi`) first so the ~85–90% static-hit common case
    /// executes zero shifts, zero mask constants, zero `w1` load, and one aligned 4-byte store.
    ///
    /// # Safety
    /// - `idx < self.lines.len()` (produced by `self.line_index(h)`).
    /// - `dst` is valid for writes of at least 4 `u32`s (`16` bytes).
    /// - `(key_lo, key_hi)` encodes a valid `2..=15`-byte key (`key_hi >= (2 << 56)` and
    ///   `(key_hi >> 60) == 0`).
    #[inline(always)]
    pub(crate) unsafe fn probe_home_idx_ptr(
        self,
        key_lo: u64,
        key_hi: u64,
        idx: usize,
        dst: *mut u32,
    ) -> Option<*mut u32> {
        debug_assert!(idx < self.lines.len() && key_hi >= (2u64 << 56) && (key_hi >> 60) == 0);
        // SAFETY: caller guarantees `idx < self.lines.len()`.
        let line = unsafe { &self.lines.get_unchecked(idx).0 };
        let h0 = line[0].hi.load(Ordering::Acquire);
        if h0 == key_hi && line[0].lo.load(Ordering::Relaxed) == key_lo {
            // SAFETY: caller guarantees `dst` has room for at least 4 `u32`s.
            unsafe {
                dst.write(line[0].w0.load(Ordering::Relaxed) as u32);
                return Some(dst.add(1));
            }
        }
        let h1 = line[1].hi.load(Ordering::Acquire);
        if h1 == key_hi && line[1].lo.load(Ordering::Relaxed) == key_lo {
            // SAFETY: caller guarantees `dst` has room for at least 4 `u32`s.
            unsafe {
                dst.write(line[1].w0.load(Ordering::Relaxed) as u32);
                return Some(dst.add(1));
            }
        }
        // Check derived slots only when `hi >> 60 != 0` so LLVM never hoists `FAST_KEY_HI_MASK`
        // into a callee-saved register across the 85–90% static-hit fast path.
        if (h0 >> 60) != 0
            && (h0 & FAST_KEY_HI_MASK) == key_hi
            && line[0].lo.load(Ordering::Relaxed) == key_lo
        {
            // SAFETY: caller guarantees `dst` has room for at least 4 `u32`s.
            return unsafe { write_derived_inline_ptr(&line[0], (h0 >> 60) as usize, dst) };
        }
        if (h1 >> 60) != 0
            && (h1 & FAST_KEY_HI_MASK) == key_hi
            && line[1].lo.load(Ordering::Relaxed) == key_lo
        {
            // SAFETY: caller guarantees `dst` has room for at least 4 `u32`s.
            return unsafe { write_derived_inline_ptr(&line[1], (h1 >> 60) as usize, dst) };
        }
        None
    }

    /// Probe only the home cache line for a static vocab hit (`n == 0`) or an inline `1..=4`-token
    /// derived hit, pushing output IDs to `out`. Returns `true` if handled, `false` to fall back
    /// to `Bpe::encode_piece_at`.
    ///
    /// `(key_lo, key_hi)` must encode a `2..=15`-byte piece with `len` in bits `56..60` of `key_hi`
    /// (`key_hi >= (2 << 56)` and `(key_hi >> 60) == 0`); invalid sentinel keys return `false`.
    #[inline(always)]
    pub fn probe_home_inline(self, key_lo: u64, key_hi: u64, h: u64, out: &mut Vec<u32>) -> bool {
        if key_hi < (2u64 << 56) || (key_hi >> 60) != 0 {
            return false;
        }
        let idx = self.line_index(h);
        // SAFETY: `self.lines.len()` is a power of 2 >= 64 and `self.shift == 64 - log2(len)`.
        let line = unsafe { &self.lines.get_unchecked(idx).0 };
        let h0 = line[0].hi.load(Ordering::Acquire);
        if (h0 & FAST_KEY_HI_MASK) == key_hi && line[0].lo.load(Ordering::Relaxed) == key_lo {
            return push_slot_inline(&line[0], h0, out);
        }
        let h1 = line[1].hi.load(Ordering::Acquire);
        if (h1 & FAST_KEY_HI_MASK) == key_hi && line[1].lo.load(Ordering::Relaxed) == key_lo {
            return push_slot_inline(&line[1], h1, out);
        }
        false
    }
}

#[repr(C)]
struct FastOverflowArena {
    words: Box<[AtomicU32]>,
    len: PaddedAtomicU32,
}

impl FastOverflowArena {
    fn with_capacity(n_words: usize) -> Option<Box<Self>> {
        if n_words == 0 {
            return None;
        }
        let layout = std::alloc::Layout::array::<AtomicU32>(n_words).ok()?;
        // SAFETY: `n_words > 0` and `AtomicU32` has valid all-zero representation (`0`).
        let words = unsafe {
            let raw = std::alloc::alloc_zeroed(layout) as *mut AtomicU32;
            if raw.is_null() {
                return None;
            }
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(raw, n_words))
        };
        Some(Box::new(Self {
            words,
            len: PaddedAtomicU32(AtomicU32::new(0)),
        }))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FastProbe {
    Hit,
    MissHasSpace,
    MissFull,
}

/// Result of out-of-line short (`2..=15 B`) fallback probing directly into `dst` without
/// re-loading `s[a..b]` or re-hashing `(key_lo, key_hi)`.
pub(crate) enum ShortFallbackOutcome {
    /// Static or inline (`1..=4`-token) derived hit written directly to `dst`; returns new `dst`.
    Written(*mut u32),
    /// `5..=15`-token overflow arena hit at `(off, n)`.
    Overflow { off: usize, n: usize },
    /// True miss (`has_space == true` if derived insertion may proceed).
    Miss { has_space: bool },
}

const FAST_SHARDS: usize = 16;

/// Unified 64-byte cache-line shared table holding BOTH `2..=15 B` static vocabulary entries
/// and lock-free write-once derived multi-token entries (`1..=15` tokens).
///
/// Footprint: `lines = ((n * 3 / 2 + 16).div_ceil(2)).next_power_of_two().max(64)` × `64 B`
/// (8 MiB for 128K–164K vocabs, 16 MiB for 248K vocabs) + lazy `256 KiB` hard-capped overflow arena
/// for `5..=15`-token entries. Static entries are inserted in ascending token ID order so frequent
/// low-ID tokens claim home-line slots first (~99.9%+ home-line hit rate for the top 10K tokens).
/// Derived counts are sharded across `FAST_SHARDS` (16) independent 128-byte-aligned counters so
/// many threads never contend on a global counter while strictly bounding total occupancy `<= 87.5%`.
#[repr(C)]
struct FastTable {
    lines: Box<[FastLine]>,
    shift: u32,
    shard_shift: u32,
    shard_max_derived: u32,
    max_derived: u32,
    overflow_cap: usize,
    overflow: OnceLock<Option<Box<FastOverflowArena>>>,
    derived_counts: Box<[PaddedAtomicU32; FAST_SHARDS]>,
}

/// Abstraction over vocabulary representations (`&[(Vec<u8>, u32)]` for the public API and
/// contiguous byte arenas for `from_json` / `from_tiktoken`) so construction logic runs once
/// with zero per-token heap allocations on the arena path.
pub(crate) trait VocabSource {
    fn len(&self) -> usize;
    fn get(&self, idx: usize) -> (&[u8], u32);
    fn is_sorted_by_id(&self) -> bool {
        let mut prev = 0u32;
        for i in 0..self.len() {
            let id = self.get(i).1;
            if i > 0 && id < prev {
                return false;
            }
            prev = id;
        }
        true
    }
}

impl VocabSource for [(Vec<u8>, u32)] {
    #[inline(always)]
    fn len(&self) -> usize {
        self.len()
    }
    #[inline(always)]
    fn get(&self, idx: usize) -> (&[u8], u32) {
        (&self[idx].0, self[idx].1)
    }
}

impl VocabSource for crate::ByteArena {
    #[inline(always)]
    fn len(&self) -> usize {
        self.entries.len()
    }
    #[inline(always)]
    fn get(&self, idx: usize) -> (&[u8], u32) {
        let (start, len, id) = self.entries[idx];
        (
            &self.bytes[start as usize..start as usize + len as usize],
            id,
        )
    }
}

impl VocabSource for crate::kimi::TiktokenArena {
    #[inline(always)]
    fn len(&self) -> usize {
        self.len()
    }
    #[inline(always)]
    fn get(&self, idx: usize) -> (&[u8], u32) {
        (self.get(idx), idx as u32)
    }
    #[inline(always)]
    fn is_sorted_by_id(&self) -> bool {
        true
    }
}

impl FastTable {
    fn from_vocab_src<V: VocabSource + ?Sized>(vocab: &V, n_short: usize) -> Self {
        let min_slots = n_short.saturating_mul(3) / 2 + 16;
        let n_lines = min_slots.div_ceil(2).next_power_of_two().max(64);
        let mut n_static = 0usize;
        if vocab.is_sorted_by_id() {
            let mut table = Self::alloc_empty(n_lines, FAST_OVERFLOW_WORDS);
            for i in 0..vocab.len() {
                let (b, id) = vocab.get(i);
                if (2..=15).contains(&b.len()) {
                    let (lo, hi) = key15_any_slice(b);
                    if table.insert_static_mut(lo, hi, id) {
                        n_static += 1;
                    }
                }
            }
            table.finalize_caps(n_static);
            table
        } else {
            let mut dedup: FxHashMap<(u64, u64), u32> =
                FxHashMap::with_capacity_and_hasher(n_short, Default::default());
            for i in 0..vocab.len() {
                let (b, id) = vocab.get(i);
                if (2..=15).contains(&b.len()) {
                    dedup.insert(key15_any_slice(b), id);
                }
            }
            let mut sorted: Vec<(u64, u64, u32)> = dedup
                .into_iter()
                .map(|((lo, hi), id)| (lo, hi, id))
                .collect();
            sorted.sort_unstable_by_key(|e| e.2);
            let mut table = Self::alloc_empty(n_lines, FAST_OVERFLOW_WORDS);
            for &(lo, hi, id) in &sorted {
                if table.insert_static_mut(lo, hi, id) {
                    n_static += 1;
                }
            }
            drop(sorted);
            table.finalize_caps(n_static);
            table
        }
    }

    fn from_vocab_src_filtered<V: VocabSource + ?Sized>(
        vocab: &V,
        n_short: usize,
        drop_short: &FxHashMap<(u64, u64), Vec<u32>>,
    ) -> Self {
        if drop_short.is_empty() {
            return Self::from_vocab_src(vocab, n_short);
        }
        let mut n_keep = 0usize;
        for i in 0..vocab.len() {
            let (b, _) = vocab.get(i);
            if (2..=15).contains(&b.len()) && !drop_short.contains_key(&key15_any_slice(b)) {
                n_keep += 1;
            }
        }
        let min_slots = n_keep.saturating_mul(3) / 2 + 16;
        let n_lines = min_slots.div_ceil(2).next_power_of_two().max(64);
        let mut n_static = 0usize;
        let mut table = if vocab.is_sorted_by_id() {
            let mut table = Self::alloc_empty(n_lines, FAST_OVERFLOW_WORDS);
            for i in 0..vocab.len() {
                let (b, id) = vocab.get(i);
                if (2..=15).contains(&b.len()) {
                    let (lo, hi) = key15_any_slice(b);
                    if !drop_short.contains_key(&(lo, hi)) && table.insert_static_mut(lo, hi, id) {
                        n_static += 1;
                    }
                }
            }
            table
        } else {
            let mut dedup: FxHashMap<(u64, u64), u32> =
                FxHashMap::with_capacity_and_hasher(n_keep, Default::default());
            for i in 0..vocab.len() {
                let (b, id) = vocab.get(i);
                if (2..=15).contains(&b.len()) {
                    let k = key15_any_slice(b);
                    if !drop_short.contains_key(&k) {
                        dedup.insert(k, id);
                    }
                }
            }
            let mut sorted: Vec<(u64, u64, u32)> = dedup
                .into_iter()
                .map(|((lo, hi), id)| (lo, hi, id))
                .collect();
            sorted.sort_unstable_by_key(|e| e.2);
            let mut table = Self::alloc_empty(n_lines, FAST_OVERFLOW_WORDS);
            for &(lo, hi, id) in &sorted {
                if table.insert_static_mut(lo, hi, id) {
                    n_static += 1;
                }
            }
            drop(sorted);
            table
        };
        table.finalize_caps(n_static);
        for (&(lo, hi), ids) in drop_short {
            if (1..=15).contains(&ids.len()) {
                table.insert_derived_mut(lo, hi, ids);
            }
        }
        table
    }

    fn alloc_empty(n_lines: usize, overflow_cap: usize) -> Self {
        debug_assert!(n_lines.is_power_of_two() && n_lines >= 64);
        let log2_lines = n_lines.trailing_zeros();
        let shift = 64 - log2_lines;
        let shard_shift = log2_lines - FAST_SHARDS.trailing_zeros();
        let layout =
            std::alloc::Layout::array::<FastLine>(n_lines).expect("FastTable layout overflow");
        // SAFETY: `n_lines >= 64` so `layout.size() > 0`. `FastLine` is `#[repr(C, align(64))]`
        // holding `[FastSlot; 2]` (`[AtomicU64; 4]` each, no padding), for which all-zero bits is
        // valid (`AtomicU64::new(0)` = EMPTY). Ownership transfers to `Box<[FastLine]>` with
        // matching Global allocator layout.
        let lines = unsafe {
            let raw = std::alloc::alloc_zeroed(layout) as *mut FastLine;
            if raw.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(raw, n_lines))
        };
        let derived_counts = Box::new(std::array::from_fn(|_| PaddedAtomicU32(AtomicU32::new(0))));
        Self {
            lines,
            shift,
            shard_shift,
            shard_max_derived: 0,
            max_derived: 0,
            overflow_cap,
            overflow: OnceLock::new(),
            derived_counts,
        }
    }

    fn finalize_caps(&mut self, n_static: usize) {
        let total_slots = self.lines.len() * 2;
        // Hopscotch bitmasks isolate static lookups from foreign derived entries, so capping total
        // occupancy at 87.5% (7/8) leaves >= 12.5% empty slots for overflow-walk termination while
        // giving even 62%-static vocabs (Kimi) ~67K derived slots (8 MiB table).
        let max_total = (total_slots * 7) / 8;
        let max_derived = max_total.saturating_sub(n_static) as u32;
        self.shard_max_derived = max_derived / (FAST_SHARDS as u32);
        self.max_derived = self.shard_max_derived * (FAST_SHARDS as u32);
    }

    #[cfg(test)]
    fn with_config(entries: &[(u64, u64, u32)], n_lines: usize, overflow_cap: usize) -> Self {
        let mut table = Self::alloc_empty(n_lines, overflow_cap);
        let mut n_static = 0usize;
        if entries.is_sorted_by_key(|e| e.2) {
            for &(lo, hi, id) in entries {
                if table.insert_static_mut(lo, hi, id) {
                    n_static += 1;
                }
            }
        } else {
            // Preserve last-wins semantics for any duplicate keys while inserting in ascending
            // token ID order so frequent low-ID tokens claim home-line slots first.
            let mut dedup: FxHashMap<(u64, u64), u32> =
                FxHashMap::with_capacity_and_hasher(entries.len(), Default::default());
            for &(lo, hi, id) in entries {
                dedup.insert((lo, hi), id);
            }
            let mut sorted: Vec<(u64, u64, u32)> = dedup
                .into_iter()
                .map(|((lo, hi), id)| (lo, hi, id))
                .collect();
            sorted.sort_unstable_by_key(|e| e.2);
            for &(lo, hi, id) in &sorted {
                if table.insert_static_mut(lo, hi, id) {
                    n_static += 1;
                }
            }
        }
        table.finalize_caps(n_static);
        table
    }

    /// Insert one static vocab entry during construction (`&mut self`), filling `slot[0]` before
    /// `slot[1]` and probing linearly across lines while recording exact hopscotch displacement
    /// bits in `lines[home].0[0].w1`. Returns `true` if a new slot was claimed.
    fn insert_static_mut(&mut self, key_lo: u64, key_hi: u64, id: u32) -> bool {
        debug_assert!(key_hi >= (2u64 << 56) && (key_hi >> 60) == 0);
        let mask = self.lines.len() - 1;
        let home = (hash_key15(key_lo, key_hi) >> self.shift) as usize;
        let mut idx = home;
        let mut dist = 0usize;
        loop {
            let line = &mut self.lines[idx].0;
            for slot in line.iter_mut() {
                let s_hi = *slot.hi.get_mut();
                if s_hi == 0 {
                    *slot.lo.get_mut() = key_lo;
                    *slot.w0.get_mut() = id as u64;
                    *slot.w1.get_mut() = 0;
                    *slot.hi.get_mut() = key_hi;
                    if dist > 0 {
                        let bit = if dist <= 63 {
                            1u64 << (dist - 1)
                        } else {
                            FAST_HOP_OVERFLOW
                        };
                        // `dist > 0` implies `lines[home].0[0]` is already a static entry, so
                        // its `w1` is unused for token storage and holds the hopscotch mask.
                        debug_assert!(
                            *self.lines[home].0[0].hi.get_mut() >= (2u64 << 56)
                                && (*self.lines[home].0[0].hi.get_mut() >> 60) == 0
                        );
                        *self.lines[home].0[0].w1.get_mut() |= bit;
                    }
                    return true;
                }
                if s_hi == key_hi && *slot.lo.get_mut() == key_lo {
                    *slot.w0.get_mut() = id as u64;
                    return false;
                }
            }
            idx = (idx + 1) & mask;
            dist += 1;
        }
    }

    /// Pre-seed one derived entry during `&mut self` load-time restriction (`restrict_to_self_reaching`),
    /// placing it in `home` or (when `lines[home].0[0]` is static) at the first empty line while
    /// setting its hopscotch bit in `lines[home].0[0].w1`.
    fn insert_derived_mut(&mut self, key_lo: u64, key_hi: u64, ids: &[u32]) -> bool {
        let n = ids.len();
        debug_assert!((1..=15).contains(&n) && key_hi >= (2u64 << 56) && (key_hi >> 60) == 0);
        let mask = self.lines.len() - 1;
        let home = (hash_key15(key_lo, key_hi) >> self.shift) as usize;
        let shard = home >> self.shard_shift;
        if *self.derived_counts[shard].0.get_mut() >= self.shard_max_derived {
            return false;
        }
        // If `home` is full and `slot[0]` is not static, its `w1` holds derived tokens rather than
        // a hopscotch mask, so do not spill past `home` (runtime BPE still produces exact output).
        let home_h0 = *self.lines[home].0[0].hi.get_mut();
        let home_h1 = *self.lines[home].0[1].hi.get_mut();
        let home_full = home_h0 != 0 && home_h1 != 0;
        let can_spill = home_h0 >= (2u64 << 56) && (home_h0 >> 60) == 0;
        if home_full && !can_spill {
            return false;
        }
        let (w0, w1) = if n <= 4 {
            let t01 = (ids[0] as u64) | if n >= 2 { (ids[1] as u64) << 32 } else { 0 };
            let t23 = if n >= 3 { ids[2] as u64 } else { 0 }
                | if n == 4 { (ids[3] as u64) << 32 } else { 0 };
            (t01, t23)
        } else {
            let Some(off) = self.alloc_overflow(ids) else {
                return false;
            };
            (off as u64, 0)
        };
        let published = key_hi | ((n as u64) << 60);
        let mut idx = home;
        let mut dist = 0usize;
        loop {
            let line = &mut self.lines[idx].0;
            for slot in line.iter_mut() {
                let s_hi = *slot.hi.get_mut();
                if s_hi == 0 {
                    *slot.lo.get_mut() = key_lo;
                    *slot.w0.get_mut() = w0;
                    *slot.w1.get_mut() = w1;
                    *slot.hi.get_mut() = published;
                    if dist > 0 {
                        let bit = if dist <= 63 {
                            1u64 << (dist - 1)
                        } else {
                            FAST_HOP_OVERFLOW
                        };
                        *self.lines[home].0[0].w1.get_mut() |= bit;
                    }
                    *self.derived_counts[shard].0.get_mut() += 1;
                    return true;
                }
                if (s_hi & FAST_KEY_HI_MASK) == key_hi && *slot.lo.get_mut() == key_lo {
                    return true;
                }
            }
            if !can_spill {
                return false;
            }
            idx = (idx + 1) & mask;
            dist += 1;
        }
    }

    /// Remove all derived entries (`hi >> 60 != 0`) and recompute static hopscotch displacement
    /// bitmasks so no stale runtime-added derived hop bits remain.
    fn clear_derived_if_dirty(&mut self) {
        if self.derived_counts.iter_mut().all(|c| *c.0.get_mut() == 0) {
            return;
        }
        let n_lines = self.lines.len();
        let mask = n_lines - 1;
        for line in self.lines.iter_mut() {
            for slot in &mut line.0 {
                if (*slot.hi.get_mut() >> 60) != 0 {
                    *slot.hi.get_mut() = 0;
                    *slot.lo.get_mut() = 0;
                    *slot.w0.get_mut() = 0;
                    *slot.w1.get_mut() = 0;
                }
            }
            if *line.0[0].hi.get_mut() != 0 {
                *line.0[0].w1.get_mut() = 0;
            }
        }
        for idx in 0..n_lines {
            for slot_idx in 0..2 {
                let hi = *self.lines[idx].0[slot_idx].hi.get_mut();
                if hi == 0 {
                    continue;
                }
                let lo = *self.lines[idx].0[slot_idx].lo.get_mut();
                let home = (hash_key15(lo, hi) >> self.shift) as usize;
                let dist = idx.wrapping_sub(home) & mask;
                if dist > 0 {
                    let bit = if dist <= 63 {
                        1u64 << (dist - 1)
                    } else {
                        FAST_HOP_OVERFLOW
                    };
                    *self.lines[home].0[0].w1.get_mut() |= bit;
                }
            }
        }
        for c in self.derived_counts.iter_mut() {
            *c.0.get_mut() = 0;
        }
        self.overflow = OnceLock::new();
    }

    #[inline(always)]
    fn lookup_static_mut_ref(&mut self, key_lo: u64, key_hi: u64) -> Option<u32> {
        debug_assert!(key_hi >= (2u64 << 56) && (key_hi >> 60) == 0);
        let home = (hash_key15(key_lo, key_hi) >> self.shift) as usize;
        // SAFETY: `self.lines.len()` is a power of 2 >= 64 and `self.shift == 64 - log2(len)`.
        let line0 = unsafe { &mut self.lines.get_unchecked_mut(home).0 };
        let h0 = *line0[0].hi.get_mut();
        if h0 == key_hi && *line0[0].lo.get_mut() == key_lo {
            return Some(*line0[0].w0.get_mut() as u32);
        }
        if h0 == 0 {
            return None;
        }
        let h1 = *line0[1].hi.get_mut();
        if h1 == key_hi && *line0[1].lo.get_mut() == key_lo {
            return Some(*line0[1].w0.get_mut() as u32);
        }
        if h1 == 0 {
            return None;
        }
        let hop = *line0[0].w1.get_mut();
        if hop == 0 {
            return None;
        }
        self.lookup_static_hop_mut_ref(key_lo, key_hi, home, hop)
    }

    #[inline(never)]
    fn lookup_static_hop_mut_ref(
        &mut self,
        key_lo: u64,
        key_hi: u64,
        home: usize,
        hop: u64,
    ) -> Option<u32> {
        let mask = self.lines.len() - 1;
        let mut bits = hop & !FAST_HOP_OVERFLOW;
        while bits != 0 {
            let d = bits.trailing_zeros() as usize + 1;
            bits &= bits - 1;
            // SAFETY: `(home + d) & mask < self.lines.len()`.
            let line = unsafe { &mut self.lines.get_unchecked_mut((home + d) & mask).0 };
            if *line[0].hi.get_mut() == key_hi && *line[0].lo.get_mut() == key_lo {
                return Some(*line[0].w0.get_mut() as u32);
            }
            if *line[1].hi.get_mut() == key_hi && *line[1].lo.get_mut() == key_lo {
                return Some(*line[1].w0.get_mut() as u32);
            }
        }
        if (hop & FAST_HOP_OVERFLOW) != 0 {
            let mut idx = (home + 64) & mask;
            loop {
                // SAFETY: `idx <= mask == self.lines.len() - 1`.
                let line = unsafe { &mut self.lines.get_unchecked_mut(idx).0 };
                let h0 = *line[0].hi.get_mut();
                if h0 == key_hi && *line[0].lo.get_mut() == key_lo {
                    return Some(*line[0].w0.get_mut() as u32);
                }
                if h0 == 0 {
                    return None;
                }
                let h1 = *line[1].hi.get_mut();
                if h1 == key_hi && *line[1].lo.get_mut() == key_lo {
                    return Some(*line[1].w0.get_mut() as u32);
                }
                if h1 == 0 {
                    return None;
                }
                idx = (idx + 1) & mask;
            }
        }
        None
    }

    #[inline(always)]
    fn home_probe(&self) -> HomeProbe<'_> {
        HomeProbe {
            lines: &self.lines,
            mul: HASH_K0,
            shift: self.shift,
        }
    }

    /// Whole-piece static vocabulary lookup (`2..=15 B`), ignoring derived multi-token entries.
    #[inline(always)]
    fn lookup_static(&self, key_lo: u64, key_hi: u64) -> Option<u32> {
        debug_assert!(key_hi >= (2u64 << 56) && (key_hi >> 60) == 0);
        let home = (hash_key15(key_lo, key_hi) >> self.shift) as usize;
        // SAFETY: `self.lines.len()` is a power of 2 >= 64 and `self.shift == 64 - log2(len)`.
        let line0 = unsafe { &self.lines.get_unchecked(home).0 };
        let h0 = line0[0].hi.load(Ordering::Acquire);
        if h0 == key_hi && line0[0].lo.load(Ordering::Relaxed) == key_lo {
            return Some(line0[0].w0.load(Ordering::Relaxed) as u32);
        }
        if h0 <= 1 || (h0 >> 60) != 0 {
            // Either empty, busy-writing a derived entry, or already a derived entry (so no static
            // entry ever occupied slot 0 or spilled past `home`).
            return None;
        }
        let h1 = line0[1].hi.load(Ordering::Acquire);
        if h1 == key_hi && line0[1].lo.load(Ordering::Relaxed) == key_lo {
            return Some(line0[1].w0.load(Ordering::Relaxed) as u32);
        }
        if h1 == 0 {
            return None;
        }
        // Both slots occupied and slot 0 is static: `line0[0].w1` holds the exact hopscotch mask.
        let hop = line0[0].w1.load(Ordering::Acquire);
        if hop == 0 {
            return None;
        }
        self.lookup_static_hop(key_lo, key_hi, home, hop)
    }

    #[inline(never)]
    fn lookup_static_hop(&self, key_lo: u64, key_hi: u64, home: usize, hop: u64) -> Option<u32> {
        let mask = self.lines.len() - 1;
        let mut bits = hop & !FAST_HOP_OVERFLOW;
        while bits != 0 {
            let d = bits.trailing_zeros() as usize + 1;
            bits &= bits - 1;
            // SAFETY: `(home + d) & mask < self.lines.len()`.
            let line = unsafe { &self.lines.get_unchecked((home + d) & mask).0 };
            let h0 = line[0].hi.load(Ordering::Acquire);
            if h0 == key_hi && line[0].lo.load(Ordering::Relaxed) == key_lo {
                return Some(line[0].w0.load(Ordering::Relaxed) as u32);
            }
            let h1 = line[1].hi.load(Ordering::Acquire);
            if h1 == key_hi && line[1].lo.load(Ordering::Relaxed) == key_lo {
                return Some(line[1].w0.load(Ordering::Relaxed) as u32);
            }
        }
        if (hop & FAST_HOP_OVERFLOW) != 0 {
            let mut idx = (home + 64) & mask;
            loop {
                // SAFETY: `idx <= mask == self.lines.len() - 1`.
                let line = unsafe { &self.lines.get_unchecked(idx).0 };
                let h0 = line[0].hi.load(Ordering::Acquire);
                if h0 == key_hi && line[0].lo.load(Ordering::Relaxed) == key_lo {
                    return Some(line[0].w0.load(Ordering::Relaxed) as u32);
                }
                if h0 == 0 {
                    return None;
                }
                let h1 = line[1].hi.load(Ordering::Acquire);
                if h1 == key_hi && line[1].lo.load(Ordering::Relaxed) == key_lo {
                    return Some(line[1].w0.load(Ordering::Relaxed) as u32);
                }
                if h1 == 0 {
                    return None;
                }
                idx = (idx + 1) & mask;
            }
        }
        None
    }

    #[inline(always)]
    fn push_derived_slot(&self, slot: &FastSlot, s_hi: u64, out: &mut Vec<u32>) {
        let n = (s_hi >> 60) as usize;
        let w0 = slot.w0.load(Ordering::Relaxed);
        if n <= 4 {
            let w1 = slot.w1.load(Ordering::Relaxed);
            push_derived_tokens(out, n, w0, w1);
        } else {
            self.push_overflow(w0 as usize, n, out);
        }
    }

    #[inline(always)]
    fn push_slot(&self, slot: &FastSlot, s_hi: u64, out: &mut Vec<u32>) {
        if (s_hi >> 60) == 0 {
            out.push(slot.w0.load(Ordering::Relaxed) as u32);
        } else {
            self.push_derived_slot(slot, s_hi, out);
        }
    }

    #[cold]
    #[inline(never)]
    fn push_overflow(&self, off: usize, n: usize, out: &mut Vec<u32>) {
        debug_assert!((5..=15).contains(&n));
        if let Some(Some(arena)) = self.overflow.get()
            && off + n <= arena.words.len()
        {
            out.reserve(n);
            let old = out.len();
            let dst = out.as_mut_ptr();
            for j in 0..n {
                // SAFETY: `off + j < off + n <= arena.words.len()` and `out.reserve(n)` succeeded.
                let tok = unsafe { arena.words.get_unchecked(off + j) }.load(Ordering::Relaxed);
                unsafe { dst.add(old + j).write(tok) };
            }
            // SAFETY: `n` tokens were written to `dst[old..old + n]`.
            unsafe { out.set_len(old + n) };
        }
    }

    /// Unified single-cache-line probe for BOTH static vocab tokens and derived multi-token entries.
    /// Uses the 64-bit hopscotch displacement mask in `lines[home].0[0].w1` so 84–93% of misses
    /// terminate in **1 single cache line** regardless of table occupancy!
    #[cfg(test)]
    #[inline(always)]
    fn probe_and_push(&self, key_lo: u64, key_hi: u64, h: u64, out: &mut Vec<u32>) -> FastProbe {
        self.probe_and_push_at(key_lo, key_hi, (h >> self.shift) as usize, out)
    }

    #[inline(always)]
    fn probe_and_push_at(
        &self,
        key_lo: u64,
        key_hi: u64,
        home: usize,
        out: &mut Vec<u32>,
    ) -> FastProbe {
        debug_assert!(home < self.lines.len() && key_hi >= (2u64 << 56) && (key_hi >> 60) == 0);
        // SAFETY: caller guarantees `home < self.lines.len()`.
        let line0 = unsafe { &self.lines.get_unchecked(home).0 };

        let h0 = line0[0].hi.load(Ordering::Acquire);
        let (hit_slot, hit_hi) = if (h0 & FAST_KEY_HI_MASK) == key_hi
            && line0[0].lo.load(Ordering::Relaxed) == key_lo
        {
            (&line0[0], h0)
        } else if h0 == 0 {
            return FastProbe::MissHasSpace;
        } else {
            let h1 = line0[1].hi.load(Ordering::Acquire);
            if (h1 & FAST_KEY_HI_MASK) == key_hi && line0[1].lo.load(Ordering::Relaxed) == key_lo {
                (&line0[1], h1)
            } else if h1 == 0 {
                return FastProbe::MissHasSpace;
            } else if h0 == 1 || (h0 >> 60) != 0 {
                return FastProbe::MissFull;
            } else {
                let hop = line0[0].w1.load(Ordering::Acquire);
                if hop == 0 {
                    return FastProbe::MissHasSpace;
                }
                return self.probe_hop_lines(key_lo, key_hi, home, hop, out);
            }
        };

        if hit_hi == key_hi {
            out.push(hit_slot.w0.load(Ordering::Relaxed) as u32);
        } else {
            self.push_derived_slot(hit_slot, hit_hi, out);
        }
        FastProbe::Hit
    }

    #[inline(never)]
    fn probe_hop_lines(
        &self,
        key_lo: u64,
        key_hi: u64,
        home: usize,
        hop: u64,
        out: &mut Vec<u32>,
    ) -> FastProbe {
        let mask = self.lines.len() - 1;
        let hop_mask = hop & !FAST_HOP_OVERFLOW;
        let mut bits = hop_mask;
        let mut hop_has_empty = false;
        while bits != 0 {
            let d = bits.trailing_zeros() as usize + 1;
            bits &= bits - 1;
            // SAFETY: `(home + d) & mask < self.lines.len()`.
            let line = unsafe { &self.lines.get_unchecked((home + d) & mask).0 };
            let h0 = line[0].hi.load(Ordering::Acquire);
            if (h0 & FAST_KEY_HI_MASK) == key_hi && line[0].lo.load(Ordering::Relaxed) == key_lo {
                self.push_slot(&line[0], h0, out);
                return FastProbe::Hit;
            }
            let h1 = line[1].hi.load(Ordering::Acquire);
            if (h1 & FAST_KEY_HI_MASK) == key_hi && line[1].lo.load(Ordering::Relaxed) == key_lo {
                self.push_slot(&line[1], h1, out);
                return FastProbe::Hit;
            }
            if h0 == 0 || h1 == 0 {
                hop_has_empty = true;
            }
        }
        if (hop & FAST_HOP_OVERFLOW) != 0 {
            let mut idx = (home + 64) & mask;
            loop {
                // SAFETY: `idx <= mask == self.lines.len() - 1`.
                let line = unsafe { &self.lines.get_unchecked(idx).0 };
                let h0 = line[0].hi.load(Ordering::Acquire);
                if (h0 & FAST_KEY_HI_MASK) == key_hi && line[0].lo.load(Ordering::Relaxed) == key_lo
                {
                    self.push_slot(&line[0], h0, out);
                    return FastProbe::Hit;
                }
                if h0 == 0 {
                    break;
                }
                let h1 = line[1].hi.load(Ordering::Acquire);
                if (h1 & FAST_KEY_HI_MASK) == key_hi && line[1].lo.load(Ordering::Relaxed) == key_lo
                {
                    self.push_slot(&line[1], h1, out);
                    return FastProbe::Hit;
                }
                if h1 == 0 {
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        if hop_has_empty || hop_mask.count_ones() < FAST_DERIVED_MAX_HOP_BITS {
            FastProbe::MissHasSpace
        } else {
            FastProbe::MissFull
        }
    }

    /// Out-of-line short (`2..=15 B`) fallback after `HomeProbe::probe_home_idx_ptr` returned `None`.
    /// Probes `home` (for concurrent races or `>= 5`-token overflow entries) and the hopscotch
    /// chain directly into `dst`, resolving all static and `1..=4`-token derived hop-chain hits
    /// with zero `s[a..b]` reload, zero re-hash, and zero `Vec::set_len`/`reserve`.
    ///
    /// # Safety
    /// - `home < self.lines.len()`, `key_hi >= (2 << 56)`, `(key_hi >> 60) == 0`.
    /// - `dst` is valid for writes of at least 4 `u32`s (`16` bytes).
    #[inline(always)]
    unsafe fn write_slot_ptr(slot: &FastSlot, s_hi: u64, dst: *mut u32) -> ShortFallbackOutcome {
        let n = (s_hi >> 60) as usize;
        if n == 0 {
            // SAFETY: caller guarantees `dst` has room for at least 4 `u32`s.
            unsafe {
                dst.write(slot.w0.load(Ordering::Relaxed) as u32);
                ShortFallbackOutcome::Written(dst.add(1))
            }
        } else if let Some(next_dst) = unsafe { write_derived_inline_ptr(slot, n, dst) } {
            ShortFallbackOutcome::Written(next_dst)
        } else {
            ShortFallbackOutcome::Overflow {
                off: slot.w0.load(Ordering::Relaxed) as usize,
                n,
            }
        }
    }

    #[inline]
    unsafe fn probe_fallback_ptr(
        &self,
        key_lo: u64,
        key_hi: u64,
        home: usize,
        dst: *mut u32,
    ) -> ShortFallbackOutcome {
        debug_assert!(home < self.lines.len() && key_hi >= (2u64 << 56) && (key_hi >> 60) == 0);
        // SAFETY: caller guarantees `home < self.lines.len()`.
        let line0 = unsafe { &self.lines.get_unchecked(home).0 };

        let h0 = line0[0].hi.load(Ordering::Acquire);
        if (h0 & FAST_KEY_HI_MASK) == key_hi && line0[0].lo.load(Ordering::Relaxed) == key_lo {
            // SAFETY: caller guarantees `dst` has room for at least 4 `u32`s.
            return unsafe { Self::write_slot_ptr(&line0[0], h0, dst) };
        }
        if h0 == 0 {
            return ShortFallbackOutcome::Miss { has_space: true };
        }
        let h1 = line0[1].hi.load(Ordering::Acquire);
        if (h1 & FAST_KEY_HI_MASK) == key_hi && line0[1].lo.load(Ordering::Relaxed) == key_lo {
            // SAFETY: caller guarantees `dst` has room for at least 4 `u32`s.
            return unsafe { Self::write_slot_ptr(&line0[1], h1, dst) };
        }
        if h1 == 0 {
            return ShortFallbackOutcome::Miss { has_space: true };
        }
        if h0 == 1 || (h0 >> 60) != 0 {
            return ShortFallbackOutcome::Miss { has_space: false };
        }
        let hop = line0[0].w1.load(Ordering::Acquire);
        if hop == 0 {
            return ShortFallbackOutcome::Miss { has_space: true };
        }

        let mask = self.lines.len() - 1;
        let hop_mask = hop & !FAST_HOP_OVERFLOW;
        let mut bits = hop_mask;
        let mut hop_has_empty = false;
        while bits != 0 {
            let d = bits.trailing_zeros() as usize + 1;
            bits &= bits - 1;
            // SAFETY: `(home + d) & mask < self.lines.len()`.
            let line = unsafe { &self.lines.get_unchecked((home + d) & mask).0 };
            let s0 = line[0].hi.load(Ordering::Acquire);
            if (s0 & FAST_KEY_HI_MASK) == key_hi && line[0].lo.load(Ordering::Relaxed) == key_lo {
                // SAFETY: caller guarantees `dst` has room for at least 4 `u32`s.
                return unsafe { Self::write_slot_ptr(&line[0], s0, dst) };
            }
            let s1 = line[1].hi.load(Ordering::Acquire);
            if (s1 & FAST_KEY_HI_MASK) == key_hi && line[1].lo.load(Ordering::Relaxed) == key_lo {
                // SAFETY: caller guarantees `dst` has room for at least 4 `u32`s.
                return unsafe { Self::write_slot_ptr(&line[1], s1, dst) };
            }
            if s0 == 0 || s1 == 0 {
                hop_has_empty = true;
            }
        }
        if (hop & FAST_HOP_OVERFLOW) != 0 {
            let mut idx = (home + 64) & mask;
            loop {
                // SAFETY: `idx <= mask == self.lines.len() - 1`.
                let line = unsafe { &self.lines.get_unchecked(idx).0 };
                let s0 = line[0].hi.load(Ordering::Acquire);
                if (s0 & FAST_KEY_HI_MASK) == key_hi && line[0].lo.load(Ordering::Relaxed) == key_lo
                {
                    // SAFETY: caller guarantees `dst` has room for at least 4 `u32`s.
                    return unsafe { Self::write_slot_ptr(&line[0], s0, dst) };
                }
                if s0 == 0 {
                    break;
                }
                let s1 = line[1].hi.load(Ordering::Acquire);
                if (s1 & FAST_KEY_HI_MASK) == key_hi && line[1].lo.load(Ordering::Relaxed) == key_lo
                {
                    // SAFETY: caller guarantees `dst` has room for at least 4 `u32`s.
                    return unsafe { Self::write_slot_ptr(&line[1], s1, dst) };
                }
                if s1 == 0 {
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        ShortFallbackOutcome::Miss {
            has_space: hop_has_empty || hop_mask.count_ones() < FAST_DERIVED_MAX_HOP_BITS,
        }
    }

    fn alloc_overflow(&self, ids: &[u32]) -> Option<usize> {
        let arena = self
            .overflow
            .get_or_init(|| FastOverflowArena::with_capacity(self.overflow_cap))
            .as_deref()?;
        let n = ids.len() as u32;
        let cap = arena.words.len() as u32;
        let mut cur = arena.len.0.load(Ordering::Relaxed);
        let off = loop {
            if cur.saturating_add(n) > cap {
                return None;
            }
            match arena.len.0.compare_exchange_weak(
                cur,
                cur + n,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break cur as usize,
                Err(actual) => cur = actual,
            }
        };
        for (j, &tok) in ids.iter().enumerate() {
            // SAFETY: `off + j < off + n <= arena.words.len()`.
            unsafe { arena.words.get_unchecked(off + j) }.store(tok, Ordering::Relaxed);
        }
        Some(off)
    }

    /// Lock-free write-once insertion of a derived `2..=15 B -> 1..=15` token entry into an empty
    /// slot in `home` (or `home + d` for `1 <= d < FAST_DERIVED_MAX_LINES` when `lines[home].0[0]`
    /// is static, setting hop bit `d - 1`), bounded by `max_derived`.
    #[cfg(test)]
    #[inline]
    fn insert_derived(&self, key_lo: u64, key_hi: u64, h: u64, ids: &[u32]) -> bool {
        self.insert_derived_at(key_lo, key_hi, (h >> self.shift) as usize, ids)
    }

    #[inline]
    fn insert_derived_at(&self, key_lo: u64, key_hi: u64, home: usize, ids: &[u32]) -> bool {
        let n = ids.len();
        debug_assert!(
            home < self.lines.len()
                && (1..=15).contains(&n)
                && key_hi >= (2u64 << 56)
                && (key_hi >> 60) == 0
        );

        let mask = self.lines.len() - 1;
        let shard_idx = home >> self.shard_shift;
        // SAFETY: `home < self.lines.len()` and `self.shard_shift == log2(lines) - log2(16)`.
        let shard_cnt = &unsafe { self.derived_counts.get_unchecked(shard_idx) }.0;

        // Fast read-only reject when this shard's derived cap is reached (0 RMWs, Shared L1/L2).
        if shard_cnt.load(Ordering::Relaxed) >= self.shard_max_derived {
            return false;
        }

        // SAFETY: `home <= mask == self.lines.len() - 1`.
        let line0 = unsafe { &self.lines.get_unchecked(home).0 };
        let h0 = line0[0].hi.load(Ordering::Acquire);
        if (h0 & FAST_KEY_HI_MASK) == key_hi && line0[0].lo.load(Ordering::Relaxed) == key_lo {
            return true;
        }
        let h1 = line0[1].hi.load(Ordering::Acquire);
        if (h1 & FAST_KEY_HI_MASK) == key_hi && line0[1].lo.load(Ordering::Relaxed) == key_lo {
            return true;
        }
        let can_spill = h0 >= (2u64 << 56) && (h0 >> 60) == 0;
        let existing_hop = if can_spill {
            line0[0].w1.load(Ordering::Acquire) & !FAST_HOP_OVERFLOW
        } else {
            0
        };
        let allow_new_hop = existing_hop.count_ones() < FAST_DERIVED_MAX_HOP_BITS;

        // Pick a target displacement `target_d` BEFORE touching `shard_cnt` or overflow:
        // - `d == 0`: always allowed when `home` has an empty slot.
        // - `d > 0`: prefer an already-set hop bit (0 new miss probes!), else allow up to
        //   `FAST_DERIVED_MAX_HOP_BITS` bits within `1..FAST_DERIVED_MAX_LINES`.
        let mut target_d: Option<usize> = None;
        if h0 == 0 || h1 == 0 {
            target_d = Some(0);
        } else if can_spill {
            let mut bits = existing_hop;
            while bits != 0 {
                let d = bits.trailing_zeros() as usize + 1;
                bits &= bits - 1;
                // SAFETY: `(home + d) & mask < self.lines.len()`.
                let line = unsafe { &self.lines.get_unchecked((home + d) & mask).0 };
                let s0 = line[0].hi.load(Ordering::Acquire);
                if (s0 & FAST_KEY_HI_MASK) == key_hi && line[0].lo.load(Ordering::Relaxed) == key_lo
                {
                    return true;
                }
                let s1 = line[1].hi.load(Ordering::Acquire);
                if (s1 & FAST_KEY_HI_MASK) == key_hi && line[1].lo.load(Ordering::Relaxed) == key_lo
                {
                    return true;
                }
                if target_d.is_none() && (s0 == 0 || s1 == 0) {
                    target_d = Some(d);
                }
            }
            if target_d.is_none() && allow_new_hop {
                for d in 1..FAST_DERIVED_MAX_LINES {
                    if (existing_hop & (1u64 << (d - 1))) != 0 {
                        continue;
                    }
                    // SAFETY: `(home + d) & mask < self.lines.len()`.
                    let line = unsafe { &self.lines.get_unchecked((home + d) & mask).0 };
                    let s0 = line[0].hi.load(Ordering::Acquire);
                    if (s0 & FAST_KEY_HI_MASK) == key_hi
                        && line[0].lo.load(Ordering::Relaxed) == key_lo
                    {
                        return true;
                    }
                    if s0 == 0 {
                        target_d = Some(d);
                        break;
                    }
                    let s1 = line[1].hi.load(Ordering::Acquire);
                    if (s1 & FAST_KEY_HI_MASK) == key_hi
                        && line[1].lo.load(Ordering::Relaxed) == key_lo
                    {
                        return true;
                    }
                    if s1 == 0 {
                        target_d = Some(d);
                        break;
                    }
                }
            }
        }
        let Some(first_d) = target_d else {
            return false;
        };

        // Reserve 1 slot against this shard's cap (16x sharded -> near-zero cross-thread contention).
        let mut cur = shard_cnt.load(Ordering::Relaxed);
        loop {
            if cur >= self.shard_max_derived {
                return false;
            }
            match shard_cnt.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }

        // Populate overflow arena BEFORE claiming `0 -> 1` so publication is infallible and can
        // never leave a zombie BUSY (`hi == 1`) slot.
        let (w0, w1) = if n <= 4 {
            let t01 = (ids[0] as u64) | if n >= 2 { (ids[1] as u64) << 32 } else { 0 };
            let t23 = if n >= 3 { ids[2] as u64 } else { 0 }
                | if n == 4 { (ids[3] as u64) << 32 } else { 0 };
            (t01, t23)
        } else {
            let Some(off) = self.alloc_overflow(ids) else {
                shard_cnt.fetch_sub(1, Ordering::Relaxed);
                return false;
            };
            (off as u64, 0)
        };

        let published = key_hi | ((n as u64) << 60);
        // Try `first_d` unconditionally first (even when `first_d >= FAST_DERIVED_MAX_LINES` from
        // an existing static hop bit in `16..=63`), then fall back to remaining eligible hop lines
        // within `1..FAST_DERIVED_MAX_LINES` if `first_d` raced full.
        let try_line = |d: usize| -> bool {
            // SAFETY: `(home + d) & mask < self.lines.len()`.
            let line = unsafe { &self.lines.get_unchecked((home + d) & mask).0 };
            for slot in line {
                let s_hi = slot.hi.load(Ordering::Acquire);
                if (s_hi & FAST_KEY_HI_MASK) == key_hi && slot.lo.load(Ordering::Relaxed) == key_lo
                {
                    shard_cnt.fetch_sub(1, Ordering::Relaxed);
                    return true;
                }
                if s_hi == 0
                    && slot
                        .hi
                        .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
                        .is_ok()
                {
                    slot.lo.store(key_lo, Ordering::Relaxed);
                    slot.w0.store(w0, Ordering::Relaxed);
                    slot.w1.store(w1, Ordering::Relaxed);
                    slot.hi.store(published, Ordering::Release);
                    if d > 0 {
                        // Publish hop bit `d - 1` on static `line0[0].w1` after the slot is
                        // published so readers observing the bit synchronize-with the entry.
                        let bit = 1u64 << (d - 1);
                        if (line0[0].w1.load(Ordering::Relaxed) & bit) == 0 {
                            line0[0].w1.fetch_or(bit, Ordering::Release);
                        }
                    }
                    return true;
                }
            }
            false
        };

        if try_line(first_d) {
            return true;
        }
        if can_spill {
            for d in 1..FAST_DERIVED_MAX_LINES {
                if d == first_d {
                    continue;
                }
                if !allow_new_hop && (existing_hop & (1u64 << (d - 1))) == 0 {
                    continue;
                }
                if try_line(d) {
                    return true;
                }
            }
        }

        shard_cnt.fetch_sub(1, Ordering::Relaxed);
        false
    }

    #[cfg(test)]
    fn derived_count(&self) -> u32 {
        self.derived_counts
            .iter()
            .map(|c| c.0.load(Ordering::Relaxed))
            .sum()
    }

    #[cfg(test)]
    fn hard_cap_bytes(&self) -> usize {
        self.lines.len() * std::mem::size_of::<FastLine>()
            + self.overflow_cap * std::mem::size_of::<AtomicU32>()
    }
}

/// Shared lock-free long-piece (`>= 16 B`) derived-token cache, lazy-allocated via `OnceLock` on
/// the first `>= 16 B` BPE miss (0 bytes & 0 ms on cold load and short-only prompts).
///
/// Hard memory cap (per `Bpe` instance, shared across all threads with zero TLS duplication):
/// - `bloom`: `2,048` × `8 B` L1-resident blocked Bloom filter = **16 KiB** (rejects unseen misses
///   in 1 L1d load without touching the 512 KiB buckets array)
/// - `buckets`: `8,192` × `64 B` cache-line-aligned 8-way buckets = **512 KiB** (`65,536` slots)
/// - `arena`: `393,216` × `8 B` `AtomicU64` qwords = **3.0 MiB** (`3,145,728` B; compares 8 key
///   bytes and copies 2 token IDs per atomic load)
/// - Total hard cap: **3,686,400 B** (~3.52 MiB)
///
/// Record layout in `arena` at qword offset `off`:
/// - `arena[off]`: `(len as u64) | ((n_toks as u64) << 16)`
/// - `arena[off + 1 .. off + 1 + key_qwords]`: little-endian packed 8-byte key words (zero-padded tail)
/// - `arena[off + 1 + key_qwords .. off + 1 + key_qwords + tok_qwords]`: pairs of `u32` output token IDs
///
/// Slot word in `LongBucket`: `((tag32 as u64) << 32) | ((off as u64) + 1)` (`0` = EMPTY).
/// Writers reserve `[off..off + need]` via CAS on `arena_len`, populate the record with `Relaxed`
/// `AtomicU64` stores, and publish the slot via `compare_exchange(0, slot_word, Release, Acquire)`.
/// Readers check the L1 Bloom filter, then load slot with `Acquire`, verify `tag32`, exact `len`,
/// and every 8-byte key word, then copy output token IDs 2-at-a-time via `Relaxed` `AtomicU64` loads.
/// Write-once slots guarantee zero data races and 100% deterministic output under any interleaving.
const LONG_DERIVED_BLOOM_WORDS: usize = 2_048; // 2,048 * 8 B = 16 KiB (L1-resident)
const LONG_DERIVED_BUCKETS: usize = 8_192; // 8,192 * 64 B = 512 KiB (65,536 slots)
const LONG_DERIVED_ARENA_QWORDS: usize = 393_216; // 393,216 * 8 B = 3.0 MiB (8 x 49,152-qword shards)
const LONG_DERIVED_SHARDS: usize = 8;
const LONG_DERIVED_MAX_BYTES: usize = 16_384; // fits in 16-bit header len & n_toks
const LONG_DERIVED_HUGE_THRESHOLD: usize = 255; // >255 B pieces capped to separate 25% huge budget

#[repr(C, align(64))]
struct LongBucket([AtomicU64; 8]);

const _: () = assert!(std::mem::size_of::<LongBucket>() == 64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LongProbe {
    Hit,
    MissHasSpace,
    MissFull,
}

#[repr(C)]
struct LongDerived {
    bloom: Box<[AtomicU64; LONG_DERIVED_BLOOM_WORDS]>,
    buckets: Box<[LongBucket]>,
    bucket_shift: u32,
    shard_shift: u32,
    shard_cap: usize,
    arena: Box<[AtomicU64]>,
    arena_lens: [PaddedAtomicU32; LONG_DERIVED_SHARDS],
    huge_words: [PaddedAtomicU32; LONG_DERIVED_SHARDS],
}

impl LongDerived {
    #[inline(always)]
    fn bloom_pos(h: u64) -> (usize, u64) {
        let bw = ((h >> 32) as usize) & (LONG_DERIVED_BLOOM_WORDS - 1);
        let bm = (1u64 << ((h >> 43) & 63)) | (1u64 << ((h >> 49) & 63));
        (bw, bm)
    }

    fn new() -> Option<Box<Self>> {
        Self::with_capacity(LONG_DERIVED_BUCKETS, LONG_DERIVED_ARENA_QWORDS)
    }

    fn with_capacity(n_buckets: usize, n_qwords: usize) -> Option<Box<Self>> {
        debug_assert!(
            n_buckets.is_power_of_two()
                && n_buckets >= 16
                && n_qwords >= LONG_DERIVED_SHARDS
                && n_qwords.is_multiple_of(LONG_DERIVED_SHARDS)
        );
        let bl_layout = std::alloc::Layout::new::<[AtomicU64; LONG_DERIVED_BLOOM_WORDS]>();
        // SAFETY: `[AtomicU64; 2048]` has non-zero size and all-zero bits is valid (`0`).
        let bloom = unsafe {
            let raw =
                std::alloc::alloc_zeroed(bl_layout) as *mut [AtomicU64; LONG_DERIVED_BLOOM_WORDS];
            if raw.is_null() {
                return None;
            }
            Box::from_raw(raw)
        };
        let b_layout = std::alloc::Layout::array::<LongBucket>(n_buckets).ok()?;
        // SAFETY: `n_buckets >= 16 > 0`; `LongBucket` is `[AtomicU64; 8]` (no padding) for which
        // all-zero bits is valid (`AtomicU64::new(0)` = EMPTY).
        let buckets = unsafe {
            let raw = std::alloc::alloc_zeroed(b_layout) as *mut LongBucket;
            if raw.is_null() {
                return None;
            }
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(raw, n_buckets))
        };
        let a_layout = std::alloc::Layout::array::<AtomicU64>(n_qwords).ok()?;
        // SAFETY: `n_qwords > 0`; `AtomicU64` has valid all-zero bit representation (`0`).
        let arena = unsafe {
            let raw = std::alloc::alloc_zeroed(a_layout) as *mut AtomicU64;
            if raw.is_null() {
                return None;
            }
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(raw, n_qwords))
        };
        // Pre-fault `buckets` (512 KiB, randomly indexed across threads) plus the first 32 KiB
        // per `arena` shard (8 × 32 KiB = 256 KiB, sequentially bump-allocated) inside
        // `OnceLock::get_or_init` so concurrent threads avoid kernel `mmap_lock` minor page-fault
        // stalls while leaving 2.75 MiB of unused trailing arena pages unfaulted.
        for i in (0..n_buckets).step_by(64) {
            buckets[i].0[0].store(0, Ordering::Relaxed);
        }
        let shard_cap = n_qwords / LONG_DERIVED_SHARDS;
        let prefault_qwords = shard_cap.min(4_096);
        for shard in 0..LONG_DERIVED_SHARDS {
            let base = shard * shard_cap;
            for off in (0..prefault_qwords).step_by(512) {
                arena[base + off].store(0, Ordering::Relaxed);
            }
        }
        let log2_b = n_buckets.trailing_zeros();
        Some(Box::new(Self {
            bloom,
            buckets,
            bucket_shift: 64 - log2_b,
            shard_shift: log2_b - LONG_DERIVED_SHARDS.trailing_zeros(),
            shard_cap,
            arena,
            arena_lens: std::array::from_fn(|_| PaddedAtomicU32(AtomicU32::new(0))),
            huge_words: std::array::from_fn(|_| PaddedAtomicU32(AtomicU32::new(0))),
        }))
    }

    #[inline(always)]
    fn key_matches(&self, start: usize, piece: &[u8]) -> bool {
        let mut chunks = piece.chunks_exact(8);
        let mut idx = start;
        for c in &mut chunks {
            let want = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            // SAFETY: caller verified `start + piece.len().div_ceil(8) <= self.arena.len()`.
            let got = unsafe { self.arena.get_unchecked(idx) }.load(Ordering::Relaxed);
            if got != want {
                return false;
            }
            idx += 1;
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            let want = u64::from_le_bytes(tail);
            // SAFETY: caller verified `start + piece.len().div_ceil(8) <= self.arena.len()`.
            let got = unsafe { self.arena.get_unchecked(idx) }.load(Ordering::Relaxed);
            if got != want {
                return false;
            }
        }
        true
    }

    #[inline(always)]
    fn push_tokens(&self, start: usize, n_toks: usize, out: &mut Vec<u32>) {
        if n_toks == 0 {
            return;
        }
        out.reserve(n_toks);
        let old = out.len();
        let dst = out.as_mut_ptr();
        let pairs = n_toks >> 1;
        for j in 0..pairs {
            // SAFETY: caller verified `start + n_toks.div_ceil(2) <= self.arena.len()` and
            // `out.reserve(n_toks)` guarantees `old + 2 * j + 2 <= out.capacity()`.
            let w = unsafe { self.arena.get_unchecked(start + j) }.load(Ordering::Relaxed);
            unsafe {
                dst.add(old + (j << 1)).write(w as u32);
                dst.add(old + (j << 1) + 1).write((w >> 32) as u32);
            }
        }
        if (n_toks & 1) != 0 {
            // SAFETY: `start + pairs < start + n_toks.div_ceil(2) <= self.arena.len()`.
            let w = unsafe { self.arena.get_unchecked(start + pairs) }.load(Ordering::Relaxed);
            unsafe {
                dst.add(old + n_toks - 1).write(w as u32);
            }
        }
        // SAFETY: `n_toks` elements were initialized at `dst[old..old + n_toks]`.
        unsafe { out.set_len(old + n_toks) };
    }

    #[inline]
    fn get_and_push(&self, h: u64, piece: &[u8], out: &mut Vec<u32>) -> LongProbe {
        let (bw, bm) = Self::bloom_pos(h);
        // SAFETY: `bw < LONG_DERIVED_BLOOM_WORDS == self.bloom.len()`.
        if (unsafe { self.bloom.get_unchecked(bw) }.load(Ordering::Relaxed) & bm) != bm {
            return LongProbe::MissHasSpace;
        }
        let idx = (h >> self.bucket_shift) as usize;
        let tag = (h as u32) as u64;
        // SAFETY: `self.buckets.len()` is a power of 2 and `self.bucket_shift == 64 - log2(len)`.
        let bucket = unsafe { &self.buckets.get_unchecked(idx).0 };
        let len = piece.len();
        let key_qwords = len.div_ceil(8);
        let mut has_empty = false;
        for slot in bucket {
            let w = slot.load(Ordering::Acquire);
            if w == 0 {
                has_empty = true;
                break;
            }
            if (w >> 32) != tag {
                continue;
            }
            let off = ((w as u32) - 1) as usize;
            if off + 1 + key_qwords > self.arena.len() {
                continue;
            }
            // SAFETY: `off < off + 1 + key_qwords <= self.arena.len()`.
            let hdr = unsafe { self.arena.get_unchecked(off) }.load(Ordering::Relaxed);
            let stored_len = (hdr & 0xFFFF) as usize;
            let n_toks = ((hdr >> 16) & 0xFFFF) as usize;
            let tok_qwords = n_toks.div_ceil(2);
            if stored_len != len || off + 1 + key_qwords + tok_qwords > self.arena.len() {
                continue;
            }
            if !self.key_matches(off + 1, piece) {
                continue;
            }
            self.push_tokens(off + 1 + key_qwords, n_toks, out);
            return LongProbe::Hit;
        }
        if has_empty {
            LongProbe::MissHasSpace
        } else {
            LongProbe::MissFull
        }
    }

    #[inline]
    fn insert(&self, h: u64, piece: &[u8], ids: &[u32]) -> bool {
        let len = piece.len();
        let n_toks = ids.len();
        if len > LONG_DERIVED_MAX_BYTES || n_toks == 0 || n_toks > LONG_DERIVED_MAX_BYTES {
            return false;
        }
        let key_qwords = len.div_ceil(8);
        let tok_qwords = n_toks.div_ceil(2);
        let need = 1 + key_qwords + tok_qwords;
        let cap = self.arena.len();
        let idx = (h >> self.bucket_shift) as usize;
        let shard = idx >> self.shard_shift;
        let shard_cap_u32 = self.shard_cap as u32;
        let need_u32 = need as u32;
        let is_huge = len > LONG_DERIVED_HUGE_THRESHOLD;
        let huge_cap_u32 = (self.shard_cap / 4) as u32;
        // SAFETY: `idx < self.buckets.len()` and `self.shard_shift == log2(buckets) - log2(8)`.
        let shard_len = &unsafe { self.arena_lens.get_unchecked(shard) }.0;
        let shard_huge = &unsafe { self.huge_words.get_unchecked(shard) }.0;

        // Fast read-only reject when this shard's arena (or huge) budget is exhausted (0 RMWs).
        if shard_len.load(Ordering::Relaxed).saturating_add(need_u32) > shard_cap_u32 {
            return false;
        }
        if is_huge && shard_huge.load(Ordering::Relaxed).saturating_add(need_u32) > huge_cap_u32 {
            return false;
        }

        let tag = (h as u32) as u64;
        // SAFETY: `self.buckets.len()` is a power of 2 and `self.bucket_shift == 64 - log2(len)`.
        let bucket = unsafe { &self.buckets.get_unchecked(idx).0 };

        let mut first_empty = None;
        for (si, slot) in bucket.iter().enumerate() {
            let w = slot.load(Ordering::Acquire);
            if w == 0 {
                first_empty = Some(si);
                break;
            }
            if (w >> 32) == tag {
                let off = ((w as u32) - 1) as usize;
                if off + 1 + key_qwords <= cap {
                    // SAFETY: `off < off + 1 + key_qwords <= cap == self.arena.len()`.
                    let hdr = unsafe { self.arena.get_unchecked(off) }.load(Ordering::Relaxed);
                    if (hdr & 0xFFFF) as usize == len && self.key_matches(off + 1, piece) {
                        return true;
                    }
                }
            }
        }
        let Some(start_slot) = first_empty else {
            return false;
        };

        if is_huge {
            let mut hcur = shard_huge.load(Ordering::Relaxed);
            loop {
                if hcur.saturating_add(need_u32) > huge_cap_u32 {
                    return false;
                }
                match shard_huge.compare_exchange_weak(
                    hcur,
                    hcur + need_u32,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(actual) => hcur = actual,
                }
            }
        }

        let mut cur = shard_len.load(Ordering::Relaxed);
        let local_off = loop {
            if cur.saturating_add(need_u32) > shard_cap_u32 {
                if is_huge {
                    shard_huge.fetch_sub(need_u32, Ordering::Relaxed);
                }
                return false;
            }
            match shard_len.compare_exchange_weak(
                cur,
                cur + need_u32,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break cur as usize,
                Err(actual) => cur = actual,
            }
        };
        let off = shard * self.shard_cap + local_off;

        // Populate `[hdr, key_qwords..., tok_qwords...]` with `Relaxed` atomic stores before publishing.
        // SAFETY: `off + need <= cap == self.arena.len()`.
        unsafe {
            self.arena
                .get_unchecked(off)
                .store((len as u64) | ((n_toks as u64) << 16), Ordering::Relaxed);
        }
        let mut chunks = piece.chunks_exact(8);
        let mut wi = off + 1;
        for c in &mut chunks {
            let word = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            // SAFETY: `wi < off + 1 + key_qwords <= self.arena.len()`.
            unsafe { self.arena.get_unchecked(wi) }.store(word, Ordering::Relaxed);
            wi += 1;
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            // SAFETY: `wi < off + 1 + key_qwords <= self.arena.len()`.
            unsafe { self.arena.get_unchecked(wi) }
                .store(u64::from_le_bytes(tail), Ordering::Relaxed);
        }
        let tok_start = off + 1 + key_qwords;
        let pairs = n_toks >> 1;
        for j in 0..pairs {
            let packed = (ids[j << 1] as u64) | ((ids[(j << 1) + 1] as u64) << 32);
            // SAFETY: `tok_start + j < off + need <= self.arena.len()`.
            unsafe { self.arena.get_unchecked(tok_start + j) }.store(packed, Ordering::Relaxed);
        }
        if (n_toks & 1) != 0 {
            // SAFETY: `tok_start + pairs < off + need <= self.arena.len()`.
            unsafe { self.arena.get_unchecked(tok_start + pairs) }
                .store(ids[n_toks - 1] as u64, Ordering::Relaxed);
        }

        let slot_word = (tag << 32) | ((off as u64) + 1);
        for slot in &bucket[start_slot..] {
            let w = slot.load(Ordering::Acquire);
            if w == 0 {
                match slot.compare_exchange(0, slot_word, Ordering::Release, Ordering::Acquire) {
                    Ok(_) => {
                        let (bw, bm) = Self::bloom_pos(h);
                        // SAFETY: `bw < LONG_DERIVED_BLOOM_WORDS == self.bloom.len()`.
                        let bword = unsafe { self.bloom.get_unchecked(bw) };
                        if (bword.load(Ordering::Relaxed) & bm) != bm {
                            bword.fetch_or(bm, Ordering::Release);
                        }
                        return true;
                    }
                    Err(actual) => {
                        if (actual >> 32) == tag {
                            let aoff = ((actual as u32) - 1) as usize;
                            if aoff + 1 + key_qwords <= cap {
                                // SAFETY: `Acquire` failure ordering synchronizes-with the winning
                                // thread's `Release` store, and `aoff + 1 + key_qwords <= cap`.
                                let hdr = unsafe { self.arena.get_unchecked(aoff) }
                                    .load(Ordering::Relaxed);
                                if (hdr & 0xFFFF) as usize == len
                                    && self.key_matches(aoff + 1, piece)
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            } else if (w >> 32) == tag {
                let aoff = ((w as u32) - 1) as usize;
                if aoff + 1 + key_qwords <= cap {
                    // SAFETY: `Acquire` load of `w` synchronizes-with the publisher's `Release`
                    // CAS, and `aoff + 1 + key_qwords <= cap`.
                    let hdr = unsafe { self.arena.get_unchecked(aoff) }.load(Ordering::Relaxed);
                    if (hdr & 0xFFFF) as usize == len && self.key_matches(aoff + 1, piece) {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[cfg(test)]
    fn total_arena_used(&self) -> usize {
        self.arena_lens
            .iter()
            .map(|c| c.0.load(Ordering::Relaxed) as usize)
            .sum()
    }

    #[cfg(test)]
    fn hard_cap_bytes(&self) -> usize {
        self.bloom.len() * std::mem::size_of::<AtomicU64>()
            + self.buckets.len() * std::mem::size_of::<LongBucket>()
            + self.arena.len() * std::mem::size_of::<AtomicU64>()
    }
}

#[inline(always)]
fn compact_hash(key: u64) -> u64 {
    let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^ (h >> 32)
}

/// Packed 8-byte open-addressing merge table preceded by an L2-resident blocked 64-bit Bloom filter:
/// `(left:20 << 43) | (right:20 << 23) | rank:23`.
/// Empty slot = `u64::MAX` (bit 63 = 1; every live slot has bit 63 = 0).
struct CompactMerges {
    bloom: Box<[u64]>,
    bloom_shift: u32,
    slots: Box<[u64]>,
    mask: usize,
    shift: u32,
}

impl CompactMerges {
    fn alloc_empty(n_entries: usize) -> CompactMerges {
        if n_entries == 0 {
            return CompactMerges {
                bloom: vec![0u64; 2].into_boxed_slice(),
                bloom_shift: 63,
                slots: vec![COMPACT_EMPTY; 2].into_boxed_slice(),
                mask: 1,
                shift: 63,
            };
        }
        // Adaptive L2-resident blocked Bloom filter (capped at 256 KiB so `hot_idx` 512 KiB +
        // `bloom` 256 KiB + `ascii_premerge` 128 KiB stay resident inside a 1 MiB per-core L2;
        // k=4 bits per aligned 64-bit word → 0.2–2% FP in 1 L2 load).
        let n_words = ((n_entries * 12) / 64)
            .next_power_of_two()
            .clamp(16, 32_768);
        let bloom_shift = 64 - n_words.trailing_zeros();
        let bloom = vec![0u64; n_words].into_boxed_slice();

        // Keep load <= 44.4% (≤ 8 MiB at 8 B/slot for 250–320K cold merges, ≤ 4 MiB for
        // 120–230K cold merges like Qwen4/Qwen3.8, ≤ 2 MiB for ~110K cold merges like DeepSeek —
        // ~1.35 average linear probes inside the same 64-byte cache line behind the 256 KiB Bloom).
        let cap = (n_entries * 9 / 4 + 16).next_power_of_two();
        let bits = cap.trailing_zeros();
        let slots = vec![COMPACT_EMPTY; cap].into_boxed_slice();
        CompactMerges {
            bloom,
            bloom_shift,
            slots,
            mask: cap - 1,
            shift: 64 - bits,
        }
    }

    #[inline(always)]
    fn insert_pair(&mut self, a: u32, b: u32, r: u32) -> bool {
        debug_assert!(a <= MAX_COMPACT_ID && b <= MAX_COMPACT_ID && r <= MAX_COMPACT_RANK);
        let key = ((a as u64) << 20) | (b as u64);
        let key_hi = key << 23;
        let entry = key_hi | (r as u64);
        let h = compact_hash(key);
        let bw = (h >> self.bloom_shift) as usize;
        self.bloom[bw] |= (1u64 << (h & 63))
            | (1u64 << ((h >> 6) & 63))
            | (1u64 << ((h >> 12) & 63))
            | (1u64 << ((h >> 18) & 63));
        let mut i = (h >> self.shift) as usize;
        loop {
            let s = self.slots[i];
            if s == COMPACT_EMPTY {
                self.slots[i] = entry;
                return false;
            }
            if (s ^ key_hi) <= COMPACT_RANK_MASK {
                self.slots[i] = entry;
                return true;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn bloom_may_contain(&self, h: u64) -> bool {
        // SAFETY: `self.bloom.len()` is a power of 2 >= 2 and `self.bloom_shift == 64 - log2(len)`.
        let w = unsafe { *self.bloom.get_unchecked((h >> self.bloom_shift) as usize) };
        let bm = (1u64 << (h & 63))
            | (1u64 << ((h >> 6) & 63))
            | (1u64 << ((h >> 12) & 63))
            | (1u64 << ((h >> 18) & 63));
        (w & bm) == bm
    }

    #[inline(always)]
    fn probe_from(&self, key_hi: u64, mut i: usize) -> u32 {
        loop {
            // SAFETY: `self.slots.len()` is a power of 2 >= 2 and `self.mask == len - 1`,
            // so `i < self.slots.len()` on every iteration.
            let s = unsafe { *self.slots.get_unchecked(i) };
            if (s ^ key_hi) <= COMPACT_RANK_MASK {
                return ((s as u32) & (COMPACT_RANK_MASK as u32)) << 8;
            }
            if s == COMPACT_EMPTY {
                return NO_RANK_U32;
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Returns `rank << 8` if `(a, b)` merges, else `NO_RANK_U32`.
    /// Precondition: `a <= MAX_COMPACT_ID && b <= MAX_COMPACT_ID`.
    #[inline(always)]
    fn get_shifted(&self, a: u32, b: u32) -> u32 {
        let key = ((a as u64) << 20) | (b as u64);
        let h = compact_hash(key);
        if !self.bloom_may_contain(h) {
            return NO_RANK_U32;
        }
        self.probe_from(key << 23, (h >> self.shift) as usize)
    }
}

const HOT_GRID_DIM: usize = 512;
/// Sentinel index `0` into `hot_ranks` (`hot_ranks[0] == NO_RANK_U32`), enabling branchless hot lookups.
const HOT_GRID_EMPTY: u16 = 0;
/// Candidate token-id range mapped into the dense `512×512` L2 hot grid (`2,048 × 2 B = 4 KiB`, L1d-resident).
const HOT_REMAP_LIM: usize = 2048;
const HOT_REMAP_NONE: u16 = HOT_GRID_DIM as u16;

/// Packed 2-bit transitive BPE wall flags per token id (4 tokens per byte, ~32–62 KiB L2-resident):
/// - `WALL_TR_NO_RIGHT`: token can never transitively merge across its right boundary (neither
///   directly nor after any chain of merges on its left `(_, t) -> m`). Also implies no direct right merge.
/// - `WALL_TR_NO_LEFT`: token can never transitively merge across its left boundary (neither
///   directly nor after any chain of merges on its right `(t, _) -> m`). Also implies no direct left merge.
const WALL_TR_NO_RIGHT: u8 = 1;
const WALL_TR_NO_LEFT: u8 = 2;

/// L2-resident 64 KiB blocked Bloom filter (`8,192 × u64` = `524,288` bits, 3 bits inside one
/// `u64` word -> 1 single cache-line load) over exact `(last_bound_char(a), first_bound_char(b))`
/// pairs across all effective BPE merges `(a, b) -> m`, for CJK (`U+4E00..=U+9FFF`) and 2-byte
/// UTF-8 (`U+0080..=U+07FF`) boundary cutting in `bpe_compact_premerge`.
const CJK_BLOOM_WORDS: usize = 8_192;
const CJK_BLOOM_SHIFT: u32 = 64 - CJK_BLOOM_WORDS.trailing_zeros();

#[inline(always)]
fn cjk_bloom_pos(c_left: u16, c_right: u16) -> (usize, u64) {
    let key = ((c_left as u64) << 16) | (c_right as u64);
    let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let h = h ^ (h >> 32);
    let w = (h >> CJK_BLOOM_SHIFT) as usize;
    let m = (1u64 << (h & 63)) | (1u64 << ((h >> 6) & 63)) | (1u64 << ((h >> 12) & 63));
    (w, m)
}

/// Boundary Unicode codepoint (`U+4E00..=U+9FFF` CJK, CJK/typographic punctuation in
/// `CJK_PUNCT_LEN`, or `U+0080..=U+07FF` 2-byte UTF-8) at the start of `b`, or `0` if none.
#[inline(always)]
fn first_bound_char(b: &[u8]) -> u16 {
    let n = b.len();
    if n >= 3 {
        let b0 = b[0];
        if b0.wrapping_sub(0xE4) < 6 {
            let (b1, b2) = (b[1], b[2]);
            if ((b1 ^ 0x80) | (b2 ^ 0x80)) < 0x40 {
                let cp = (((b0 & 0x0F) as usize) << 12)
                    | (((b1 ^ 0x80) as usize) << 6)
                    | ((b2 ^ 0x80) as usize);
                if cp.wrapping_sub(CJK_BASE) < CJK_LEN {
                    return cp as u16;
                }
            }
        } else if let Some((_, cp)) = cjk_punct_index(b0, b[1], b[2]) {
            return cp;
        }
    }
    if n >= 2 {
        let b0 = b[0];
        if b0.wrapping_sub(UTF8_2B_BASE as u8) < UTF8_2B_LEADS as u8 {
            let b1 = b[1];
            if (b1 ^ 0x80) < 0x40 {
                return (((b0 & 0x1F) as u16) << 6) | ((b1 ^ 0x80) as u16);
            }
        }
    }
    0
}

/// Boundary Unicode codepoint (`U+4E00..=U+9FFF` CJK, CJK/typographic punctuation in
/// `CJK_PUNCT_LEN`, or `U+0080..=U+07FF` 2-byte UTF-8) at the end of `b`, or `0` if none.
#[inline(always)]
fn last_bound_char(b: &[u8]) -> u16 {
    let n = b.len();
    if n >= 3 {
        let b0 = b[n - 3];
        if b0.wrapping_sub(0xE4) < 6 {
            let (b1, b2) = (b[n - 2], b[n - 1]);
            if ((b1 ^ 0x80) | (b2 ^ 0x80)) < 0x40 {
                let cp = (((b0 & 0x0F) as usize) << 12)
                    | (((b1 ^ 0x80) as usize) << 6)
                    | ((b2 ^ 0x80) as usize);
                if cp.wrapping_sub(CJK_BASE) < CJK_LEN {
                    return cp as u16;
                }
            }
        } else if let Some((_, cp)) = cjk_punct_index(b0, b[n - 2], b[n - 1]) {
            return cp;
        }
    }
    if n >= 2 {
        let b0 = b[n - 2];
        if b0.wrapping_sub(UTF8_2B_BASE as u8) < UTF8_2B_LEADS as u8 {
            let b1 = b[n - 1];
            if (b1 ^ 0x80) < 0x40 {
                return (((b0 & 0x1F) as u16) << 6) | ((b1 ^ 0x80) as u16);
            }
        }
    }
    0
}

/// Neighbor-byte-guarded exact pre-merge table constants (`u64` entry layout):
/// - bits `0..20`: pre-merged token id (`<= MAX_COMPACT_ID`)
/// - bits `20..22`: kind (`PM_NONE`, `PM_1TOK`, `PM_2AB`)
/// - bits `22..43`: 21-bit right-neighbor risk mask
/// - bits `43..64`: 21-bit left-neighbor risk mask
const PM_TOK_MASK: u64 = 0xF_FFFF;
const PM_KIND_MASK: u64 = 3u64 << 20;
const PM_NONE: u64 = 0;
const PM_1TOK: u64 = 1u64 << 20;
const PM_2AB: u64 = 2u64 << 20;
const PM_RSHIFT: u32 = 22;
const PM_LSHIFT: u32 = 43;
const PM_CLASSES: usize = 21;

const CJK_BASE: usize = 0x4E00;
const CJK_LEN: usize = 20_992; // U+4E00..=U+9FFF
/// Compact 160-entry (`1.25 KiB`) pre-merge table for high-frequency 3-byte CJK/typographic
/// punctuation (`U+3000..=U+303F` 。、 「」《》, `U+FF00..=U+FF3F` ，（）：；？！, `U+2010..=U+202F` “”—…).
const CJK_PUNCT_LEN: usize = 64 + 64 + 32;
const UTF8_2B_BASE: usize = 0xC2;
const UTF8_2B_LEADS: usize = 30; // 0xC2..=0xDF
const ASCII_PREMERGE_LEN: usize = 128 * 128; // 16,384 × 8 B = 128 KiB (L2-resident, ~8 KiB L1d hot)

#[inline(always)]
fn cjk_punct_cp(idx: usize) -> usize {
    debug_assert!(idx < CJK_PUNCT_LEN);
    if idx < 64 {
        0x3000 + idx
    } else if idx < 128 {
        0xFF00 + (idx - 64)
    } else {
        0x2010 + (idx - 128)
    }
}

#[inline(always)]
fn cjk_punct_index(b0: u8, b1: u8, b2: u8) -> Option<(usize, u16)> {
    if b0 == 0xEF && b1 == 0xBC && (b2 ^ 0x80) < 0x40 {
        let c = (b2 ^ 0x80) as usize;
        Some((64 + c, (0xFF00 + c) as u16))
    } else if b0 == 0xE3 && b1 == 0x80 && (b2 ^ 0x80) < 0x40 {
        let c = (b2 ^ 0x80) as usize;
        Some((c, (0x3000 + c) as u16))
    } else if b0 == 0xE2 && b1 == 0x80 && b2.wrapping_sub(0x90) < 0x20 {
        let c = (b2 - 0x90) as usize;
        Some((128 + c, (0x2010 + c) as u16))
    } else {
        None
    }
}

/// 21-class neighbor byte partition for exact ASCII byte-pair pre-merging:
/// 16 highest-frequency English/code letters (case-folded) + rare letters + space + digits + `_` + other.
const fn ascii_neighbor_class(b: usize) -> usize {
    let c = (b | 0x20) as u8;
    match c {
        b'e' => 0,
        b't' => 1,
        b'a' => 2,
        b'o' => 3,
        b'i' => 4,
        b'n' => 5,
        b's' => 6,
        b'h' => 7,
        b'r' => 8,
        b'd' => 9,
        b'l' => 10,
        b'c' => 11,
        b'u' => 12,
        b'm' => 13,
        b'p' => 14,
        b'g' => 15,
        b'b' | b'f' | b'j' | b'k' | b'q' | b'v' | b'w' | b'x' | b'y' | b'z' => 16,
        _ if b == 0x20 => 17,
        _ if b >= b'0' as usize && b <= b'9' as usize => 18,
        _ if b == b'_' as usize => 19,
        _ => 20,
    }
}

const ASCII_CLASS: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = ascii_neighbor_class(i) as u8;
        i += 1;
    }
    t
};

const fn cjk_left_class(b: usize) -> usize {
    if b >= 0x80 && b <= 0xBF {
        (b - 0x80) >> 2 // 0..16
    } else if b == 0x20 {
        16
    } else if (b >= b'A' as usize && b <= b'Z' as usize)
        || (b >= b'a' as usize && b <= b'z' as usize)
    {
        17
    } else if b < 0x80 {
        18
    } else if b < 0xF0 {
        19
    } else {
        20
    }
}

const fn cjk_right_class(b: usize) -> usize {
    if b >= 0xE0 && b <= 0xEF {
        b - 0xE0 // 0..16 (exact 1-to-1 for every 3-byte UTF-8 lead byte)
    } else if b >= 0xC0 && b <= 0xDF {
        16
    } else if b >= 0xF0 {
        17
    } else if b >= 0x80 && b <= 0xBF {
        18
    } else if b == 0x20 {
        19
    } else {
        20
    }
}

const CJK_LEFT_CLASS: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = cjk_left_class(i) as u8;
        i += 1;
    }
    t
};
const CJK_RIGHT_CLASS: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = cjk_right_class(i) as u8;
        i += 1;
    }
    t
};

const fn build_bit_table(classes: &[u8; 256], shift: u32) -> [u64; 256] {
    let mut t = [0u64; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = 1u64 << (shift + classes[i] as u32);
        i += 1;
    }
    t
}

const ASCII_LBIT: [u64; 256] = build_bit_table(&ASCII_CLASS, PM_LSHIFT);
const ASCII_RBIT: [u64; 256] = build_bit_table(&ASCII_CLASS, PM_RSHIFT);
const CJK_LBIT: [u64; 256] = build_bit_table(&CJK_LEFT_CLASS, PM_LSHIFT);
const CJK_RBIT: [u64; 256] = build_bit_table(&CJK_RIGHT_CLASS, PM_RSHIFT);

#[inline]
fn mask_from_min(mins: &[u32; PM_CLASSES], thresh: u32, shift: u32) -> u64 {
    let mut m = 0u64;
    for (c, &mr) in mins.iter().enumerate() {
        if mr <= thresh {
            m |= 1u64 << (shift + c as u32);
        }
    }
    m
}

#[inline]
fn mask_from_min_lt(mins: &[u32; PM_CLASSES], thresh: u32, shift: u32) -> u64 {
    let mut m = 0u64;
    for (c, &mr) in mins.iter().enumerate() {
        if mr < thresh {
            m |= 1u64 << (shift + c as u32);
        }
    }
    m
}

struct PremergeTables {
    walls: Box<[u8]>,
    cjk_pair_bloom: Box<[u64]>,
    ascii_premerge: Box<[u64]>,
    cjk_premerge: Box<[u64]>,
    cjk_punct_premerge: Box<[u64]>,
    cjk_2ab_fallback: Box<[u64]>,
    utf8_premerge2: Box<[u64]>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PieceKind {
    /// Every byte is `< 0x80` (eligible for the dedicated ASCII pre-merge + bitmask fast path).
    AllAscii,
    /// Contains non-ASCII bytes and at least one pre-merge candidate (`0xE4..=0xE9`, `0xC2..=0xDF`,
    /// or two adjacent ASCII bytes).
    HasPremerge,
    /// Contains non-ASCII bytes and no pre-merge candidates (e.g. 4-byte emoji runs or random high bytes).
    RawBytesOnly,
}

/// Fast SWAR classifier for `p.len() >= 5`. Pure ASCII pieces (`5..=15 B`) return `AllAscii` in
/// 2 overlapping unaligned loads (~1–2 cycles).
#[inline(always)]
fn classify_piece(p: &[u8]) -> PieceKind {
    let n = p.len();
    debug_assert!(n >= 4);
    let ptr = p.as_ptr();
    if n <= 16 {
        // SAFETY: `5 <= n <= 16`.
        let ascii = unsafe {
            if n >= 8 {
                let w0 = (ptr as *const u64).read_unaligned();
                let w1 = (ptr.add(n - 8) as *const u64).read_unaligned();
                ((w0 | w1) & 0x8080_8080_8080_8080) == 0
            } else {
                let w0 = (ptr as *const u32).read_unaligned();
                let w1 = (ptr.add(n - 4) as *const u32).read_unaligned();
                ((w0 | w1) & 0x8080_8080) == 0
            }
        };
        if ascii {
            return PieceKind::AllAscii;
        }
    } else {
        let mut i = 0usize;
        let mut or_bits = 0u64;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n == p.len()`.
            or_bits |= unsafe { (ptr.add(i) as *const u64).read_unaligned() };
            i += 8;
        }
        if i < n {
            // SAFETY: `n > 16 >= 8`, so `n - 8..n` lies within `p`.
            or_bits |= unsafe { (ptr.add(n - 8) as *const u64).read_unaligned() };
        }
        if (or_bits & 0x8080_8080_8080_8080) == 0 {
            return PieceKind::AllAscii;
        }
    }
    let mut prev_ascii = false;
    let mut i = 0usize;
    while i < n {
        // SAFETY: `i < n == p.len()`.
        let b = unsafe { *ptr.add(i) };
        if b < 0x80 {
            if prev_ascii {
                return PieceKind::HasPremerge;
            }
            prev_ascii = true;
        } else {
            if b.wrapping_sub(0xE2) < 8
                || b == 0xEF
                || b.wrapping_sub(UTF8_2B_BASE as u8) < UTF8_2B_LEADS as u8
            {
                return PieceKind::HasPremerge;
            }
            prev_ascii = false;
        }
        i += 1;
    }
    PieceKind::RawBytesOnly
}

#[inline(always)]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: `_mm_prefetch` is a non-faulting hint available on all x86_64 CPUs (SSE).
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: `prfm pldl1keep` is a non-faulting architectural prefetch hint on all AArch64 CPUs.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, readonly, preserves_flags),
        );
    }
    #[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
    let _ = ptr;
}

/// Compact `u32`-rank merge engine used by all real models (`vocab <= 2^20`, `rank < 2^23`,
/// single-valued `rank -> merged_id`).
struct CompactEngine {
    /// L1d-resident (`4 KiB`) remap of token ids `0..2048` into dense `0..512` hot-grid indices
    /// (top-512 highest rank-weighted merge-participation tokens, excluding never-merging bytes),
    /// or `HOT_REMAP_NONE` (`512`) for cold tokens.
    hot_remap: Box<[u16; HOT_REMAP_LIM]>,
    /// Dense `512×512` `u16` index into `hot_ranks` for remapped hot pairs (512 KiB).
    /// Index `0` maps to `hot_ranks[0] == NO_RANK_U32` for branchless lookup of 100% of hot pairs.
    hot_idx: Box<[u16]>,
    hot_ranks: Box<[u32]>,
    merges: CompactMerges,
    /// `rank << 8` for each pair of single-byte tokens `(a << 8 | b)`, or `NO_RANK_U32`. 256 KiB.
    byte_pair: Box<[u32]>,
    /// `rank -> merged_id`, empty when `rank_offset` is `Some`.
    rank_to_merged: Box<[u32]>,
    /// When every merge satisfies `merged_id == rank.wrapping_add(off)` (e.g. DeepSeek, tiktoken),
    /// avoids loading from `rank_to_merged` on every merge.
    rank_offset: Option<u32>,
    /// Packed 2-bit transitive wall flags per token id (`(t >> 2)`, shift `((t & 3) << 1)`):
    /// `WALL_TR_NO_RIGHT` and `WALL_TR_NO_LEFT`.
    walls: Box<[u8]>,
    /// L2-resident 64 KiB blocked Bloom filter (`8,192 × u64`) of CJK & 2-byte UTF-8 boundary pairs
    /// appearing across any effective BPE merge `(a, b) -> m`, or empty if disabled.
    cjk_pair_bloom: Box<[u64]>,
    /// Neighbor-byte-guarded exact ASCII byte-pair pre-merge (`128 × 128 × 8 B = 128 KiB`).
    ascii_premerge: Box<[u64]>,
    /// Neighbor-byte-guarded exact 3-byte CJK pre-merge (`U+4E00..=U+9FFF`, 164 KiB).
    cjk_premerge: Box<[u64]>,
    /// Neighbor-byte-guarded exact 3-byte CJK/typographic punctuation pre-merge (`160 × 8 B = 1.25 KiB`).
    cjk_punct_premerge: Box<[u64]>,
    /// 3 KiB L1-resident `[b0, b1] -> t01` fallback for `0xE4..=0xE9 × 0x80..=0xBF` when `PM_1TOK`
    /// is blocked by right neighbor `p[i + 3]`.
    cjk_2ab_fallback: Box<[u64]>,
    /// Neighbor-byte-guarded exact 2-byte UTF-8 pre-merge (`0xC2..=0xDF × 0x80..=0xBF`, 15 KiB).
    utf8_premerge2: Box<[u64]>,
}

impl CompactEngine {
    fn try_new_src<V: VocabSource + ?Sized>(
        vocab: &V,
        byte_id: &[u32; 256],
        pairs: &[(u32, u32, u32, u32)],
    ) -> Option<CompactEngine> {
        let mut max_id = 0u32;
        for &id in byte_id {
            if id > MAX_COMPACT_ID {
                return None;
            }
            if id > max_id {
                max_id = id;
            }
        }
        let mut max_rank = 0u32;
        let mut first_off: Option<u32> = None;
        let mut is_const_off = true;
        let mut is_strict_mono = true;
        let mut prev_r_m: Option<(u32, u32)> = None;
        let mut scores = [0u64; HOT_REMAP_LIM];
        for &(a, b, r, m) in pairs {
            if a > MAX_COMPACT_ID
                || b > MAX_COMPACT_ID
                || m > MAX_COMPACT_ID
                || r > MAX_COMPACT_RANK
            {
                return None;
            }
            if r > max_rank {
                max_rank = r;
            }
            max_id = max_id.max(a).max(b).max(m);
            let off = m.wrapping_sub(r);
            match first_off {
                None => first_off = Some(off),
                Some(prev) if prev != off => is_const_off = false,
                _ => {}
            }
            if is_strict_mono {
                if let Some((pr, pm)) = prev_r_m
                    && (r <= pr || m <= pm)
                {
                    is_strict_mono = false;
                }
                prev_r_m = Some((r, m));
            }
            if (a as usize) < HOT_REMAP_LIM || (b as usize) < HOT_REMAP_LIM {
                // Division-free 2-cycle inverse-rank weight (~1 / (r + 512) with 1 mantissa bit).
                let x = r + 512;
                let e = 31 - x.leading_zeros();
                let mant = (x >> (e - 1)) & 1;
                let w = ((3 - mant) as u64) << (27 - e);
                if (a as usize) < HOT_REMAP_LIM {
                    scores[a as usize] = scores[a as usize].saturating_add(w);
                }
                if (b as usize) < HOT_REMAP_LIM {
                    scores[b as usize] = scores[b as usize].saturating_add(w);
                }
            }
        }
        let n_ids = max_id as usize + 1;
        if pairs.is_empty() {
            let merges = CompactMerges::alloc_empty(0);
            return Some(CompactEngine {
                hot_remap: Box::new([HOT_REMAP_NONE; HOT_REMAP_LIM]),
                hot_idx: vec![HOT_GRID_EMPTY; HOT_GRID_DIM * HOT_GRID_DIM].into_boxed_slice(),
                hot_ranks: vec![NO_RANK_U32].into_boxed_slice(),
                merges,
                byte_pair: vec![NO_RANK_U32; 1 << 16].into_boxed_slice(),
                rank_to_merged: Box::new([]),
                rank_offset: Some(0),
                walls: vec![0xFFu8; n_ids.div_ceil(4)].into_boxed_slice(),
                cjk_pair_bloom: Box::new([]),
                ascii_premerge: Box::new([]),
                cjk_premerge: Box::new([]),
                cjk_punct_premerge: Box::new([]),
                cjk_2ab_fallback: Box::new([]),
                utf8_premerge2: Box::new([]),
            });
        }

        // When `merged_id` is strictly monotonically increasing with `rank` (e.g. Qwen4/Qwen3.8)
        // and not a constant offset, using `merged_id` directly as the internal priority is a strict
        // order isomorphism that eliminates the entire ~1 MiB `rank_to_merged` table and all its loads.
        let use_id_as_rank = !is_const_off
            && is_strict_mono
            && max_id <= MAX_COMPACT_RANK
            && (max_rank as usize) <= pairs.len().max(1024).saturating_mul(4);

        // Pack the top 512 active tokens in `0..HOT_REMAP_LIM` into the dense `512×512` L2 hot grid.
        let remap_cand = n_ids.min(HOT_REMAP_LIM);
        let mut order: Vec<u16> = (0..remap_cand as u16)
            .filter(|&t| scores[t as usize] > 0)
            .collect();
        order
            .sort_unstable_by(|&x, &y| scores[y as usize].cmp(&scores[x as usize]).then(x.cmp(&y)));
        let mut hot_remap = Box::new([HOT_REMAP_NONE; HOT_REMAP_LIM]);
        for (slot, &tid) in order.iter().take(HOT_GRID_DIM).enumerate() {
            hot_remap[tid as usize] = slot as u16;
        }
        drop(order);

        // Partition pairs without copying cold pairs into a second Vec: pass A populates
        // `byte_pair` and the dense L2 hot grid while counting `n_cold`; pass B inserts cold pairs
        // directly into the exact-sized `CompactMerges` table (eliminating the 2–5 MiB `cold_pairs`
        // peak overlap with `CompactMerges::slots`).
        // `hot_ranks[0] == NO_RANK_U32` is the empty sentinel (`HOT_GRID_EMPTY == 0`) for branchless lookup.
        let max_byte_id = byte_id.iter().copied().max().unwrap_or(0);
        let mut byte_of_id = vec![u16::MAX; max_byte_id as usize + 1];
        let mut byte_id_aliased = false;
        for (b, &tid) in byte_id.iter().enumerate() {
            if byte_of_id[tid as usize] != u16::MAX {
                byte_id_aliased = true;
            }
            byte_of_id[tid as usize] = b as u16;
        }
        let mut byte_pair = vec![NO_RANK_U32; 1 << 16].into_boxed_slice();
        let mut hot_idx = vec![HOT_GRID_EMPTY; HOT_GRID_DIM * HOT_GRID_DIM].into_boxed_slice();
        let mut hot_ranks = Vec::<u32>::with_capacity(24_576);
        hot_ranks.push(NO_RANK_U32);
        let mut hot_overwrite = false;
        let mut n_cold = 0usize;
        for &(a, b, r, m) in pairs {
            let er = if use_id_as_rank { m } else { r };
            if !byte_id_aliased && a <= max_byte_id && b <= max_byte_id {
                let ba = byte_of_id[a as usize];
                let bb = byte_of_id[b as usize];
                if (ba | bb) < 256 {
                    byte_pair[((ba as usize) << 8) | (bb as usize)] = er << 8;
                }
            }
            if (a | b) < HOT_REMAP_LIM as u32 {
                let ha = hot_remap[a as usize];
                let hb = hot_remap[b as usize];
                if (ha | hb) < HOT_GRID_DIM as u16 {
                    let slot = &mut hot_idx[((ha as usize) << 9) | (hb as usize)];
                    if *slot == HOT_GRID_EMPTY {
                        if hot_ranks.len() >= u16::MAX as usize {
                            return None;
                        }
                        *slot = hot_ranks.len() as u16;
                        hot_ranks.push(er << 8);
                    } else {
                        hot_ranks[*slot as usize] = er << 8;
                        hot_overwrite = true;
                    }
                    continue;
                }
            }
            n_cold += 1;
        }
        drop(byte_of_id);
        let mut merges = CompactMerges::alloc_empty(n_cold);
        let mut cold_overwrite = false;
        if n_cold > 0 {
            for &(a, b, r, m) in pairs {
                if (a | b) < HOT_REMAP_LIM as u32
                    && (hot_remap[a as usize] | hot_remap[b as usize]) < HOT_GRID_DIM as u16
                {
                    continue;
                }
                let er = if use_id_as_rank { m } else { r };
                if merges.insert_pair(a, b, er) {
                    cold_overwrite = true;
                }
            }
        }
        // When two distinct single-byte tokens share the same token ID (`byte_id[b1] == byte_id[b2]`),
        // `byte_of_id` is not injective, so populate `byte_pair` directly from `(hot_idx, merges)` for
        // all 65,536 byte pairs (zero cost on the injective common path).
        if byte_id_aliased {
            for (k, slot) in byte_pair.iter_mut().enumerate() {
                let a = byte_id[k >> 8];
                let b = byte_id[k & 0xFF];
                let r_sh = if (a | b) < HOT_REMAP_LIM as u32 {
                    let ha = hot_remap[a as usize];
                    let hb = hot_remap[b as usize];
                    if (ha | hb) < HOT_GRID_DIM as u16 {
                        hot_ranks[hot_idx[((ha as usize) << 9) | (hb as usize)] as usize]
                    } else {
                        merges.get_shifted(a, b)
                    }
                } else {
                    merges.get_shifted(a, b)
                };
                *slot = r_sh;
            }
        }
        let any_overwrite = hot_overwrite || cold_overwrite;
        let mut dedup_pairs: Vec<(u32, u32, u32, u32)> = Vec::new();
        let (rank_offset, rank_to_merged): (Option<u32>, Box<[u32]>) = if use_id_as_rank {
            if any_overwrite {
                let mut dedup: FxHashMap<(u32, u32), (u32, u32)> =
                    FxHashMap::with_capacity_and_hasher(pairs.len(), Default::default());
                for &(a, b, _, m) in pairs {
                    dedup.insert((a, b), (m, m));
                }
                dedup_pairs.reserve(dedup.len());
                for (&(a, b), &(r, m)) in &dedup {
                    dedup_pairs.push((a, b, r, m));
                }
            }
            (Some(0), Box::new([]))
        } else if !any_overwrite {
            build_rank_map(
                pairs.iter().map(|&(_, _, r, m)| (r, m)),
                pairs.len(),
                max_rank,
            )?
        } else {
            let mut dedup: FxHashMap<(u32, u32), (u32, u32)> =
                FxHashMap::with_capacity_and_hasher(pairs.len(), Default::default());
            let mut eff_max_rank = 0u32;
            for &(a, b, r, m) in pairs {
                dedup.insert((a, b), (r, m));
            }
            dedup_pairs.reserve(dedup.len());
            for (&(a, b), &(r, m)) in &dedup {
                if r > eff_max_rank {
                    eff_max_rank = r;
                }
                dedup_pairs.push((a, b, r, m));
            }
            build_rank_map(dedup.values().copied(), dedup.len(), eff_max_rank)?
        };
        let eff_pairs: &[(u32, u32, u32, u32)] = if any_overwrite { &dedup_pairs } else { pairs };

        let hot_ranks = hot_ranks.into_boxed_slice();
        let mut engine = CompactEngine {
            hot_remap,
            hot_idx,
            hot_ranks,
            merges,
            byte_pair,
            rank_to_merged,
            rank_offset,
            walls: Box::new([]),
            cjk_pair_bloom: Box::new([]),
            ascii_premerge: Box::new([]),
            cjk_premerge: Box::new([]),
            cjk_punct_premerge: Box::new([]),
            cjk_2ab_fallback: Box::new([]),
            utf8_premerge2: Box::new([]),
        };
        let pm = engine.build_premerge_tables(vocab, byte_id, eff_pairs, n_ids, use_id_as_rank);
        drop(dedup_pairs);
        engine.walls = pm.walls;
        engine.cjk_pair_bloom = pm.cjk_pair_bloom;
        engine.ascii_premerge = pm.ascii_premerge;
        engine.cjk_premerge = pm.cjk_premerge;
        engine.cjk_punct_premerge = pm.cjk_punct_premerge;
        engine.cjk_2ab_fallback = pm.cjk_2ab_fallback;
        engine.utf8_premerge2 = pm.utf8_premerge2;
        Some(engine)
    }

    fn build_premerge_tables<V: VocabSource + ?Sized>(
        &self,
        vocab: &V,
        byte_id: &[u32; 256],
        eff_pairs: &[(u32, u32, u32, u32)],
        n_ids: usize,
        use_id_as_rank: bool,
    ) -> PremergeTables {
        const UNK: u16 = u16::MAX;
        const INF: u32 = u32::MAX;

        let mut walls = vec![0xFFu8; n_ids.div_ceil(4)].into_boxed_slice();
        for &(a, b, _, _) in eff_pairs {
            walls[(a >> 2) as usize] &= !(WALL_TR_NO_RIGHT << ((a & 3) << 1));
            walls[(b >> 2) as usize] &= !(WALL_TR_NO_LEFT << ((b & 3) << 1));
        }
        // Reverse-order fixed-point transitive wall propagation (merges are ordered roughly
        // bottom-up, so scanning in reverse converges in 1–2 passes, < 0.5 ms, 0 B temp alloc):
        // if `m` can transitively merge right, then `b` in `(a, b) -> m` can transitively merge right;
        // if `m` can transitively merge left, then `a` in `(a, b) -> m` can transitively merge left.
        loop {
            let mut changed = false;
            for &(a, b, _, m) in eff_pairs.iter().rev() {
                let mf = (walls[(m >> 2) as usize] >> ((m & 3) << 1)) & 3;
                if mf == 3 {
                    continue;
                }
                if (mf & WALL_TR_NO_RIGHT) == 0 {
                    let bit = WALL_TR_NO_RIGHT << ((b & 3) << 1);
                    let slot = &mut walls[(b >> 2) as usize];
                    if (*slot & bit) != 0 {
                        *slot &= !bit;
                        changed = true;
                    }
                }
                if (mf & WALL_TR_NO_LEFT) == 0 {
                    let bit = WALL_TR_NO_LEFT << ((a & 3) << 1);
                    let slot = &mut walls[(a >> 2) as usize];
                    if (*slot & bit) != 0 {
                        *slot &= !bit;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Pre-allocate the 64 KiB blocked pair Bloom before temporaries so temporaries release
        // cleanly from the top of the heap.
        let mut cjk_pair_bloom = vec![0u64; CJK_BLOOM_WORDS].into_boxed_slice();

        // Single pass over `vocab` collecting `(first_byte, last_byte)` endpoints + `(first_bc, last_bc)`
        // boundary Unicode codepoints (CJK U+4E00..=U+9FFF & 2-byte UTF-8 U+0080..=U+07FF) plus
        // exact single-char token IDs for Pass-3 verification.
        const EXACT_NONE: u32 = u32::MAX;
        const EXACT_CONFLICT: u32 = u32::MAX - 1;
        let mut endpoints = vec![(0u8, 0u8); n_ids];
        let mut bound_chars = vec![(0u16, 0u16); n_ids];
        let mut ep_seen = vec![0u8; n_ids.div_ceil(8)];
        let mut cjk_exact_tok = vec![EXACT_NONE; CJK_LEN];
        let mut cjk_punct_exact_tok = [EXACT_NONE; CJK_PUNCT_LEN];
        let mut utf8_2b_exact_tok = [EXACT_NONE; UTF8_2B_LEADS * 64];
        let mut endpoints_valid = true;
        let mut bc_valid = true;
        for i in 0..vocab.len() {
            let (b, id) = vocab.get(i);
            let tid = id as usize;
            if tid >= n_ids {
                continue;
            }
            let b0 = b[0];
            let bl = b[b.len() - 1];
            let pair = (b0, bl);
            let non_ascii_ep = (b0 | bl) >= 0x80;
            let bc = if non_ascii_ep {
                let fbc = if b0 >= 0xC2 { first_bound_char(b) } else { 0 };
                let lbc = if bl >= 0x80 { last_bound_char(b) } else { 0 };
                (fbc, lbc)
            } else {
                (0, 0)
            };
            let mask = 1u8 << (tid & 7);
            if (ep_seen[tid >> 3] & mask) != 0 {
                if endpoints[tid] != pair {
                    endpoints_valid = false;
                    break;
                }
                if bound_chars[tid] != bc {
                    bc_valid = false;
                }
            } else {
                ep_seen[tid >> 3] |= mask;
                endpoints[tid] = pair;
                if non_ascii_ep {
                    bound_chars[tid] = bc;
                }
            }
            let fbc = bc.0;
            if fbc != 0 {
                if b.len() == 3 {
                    let cidx = (fbc as usize).wrapping_sub(CJK_BASE);
                    if cidx < CJK_LEN {
                        let slot = &mut cjk_exact_tok[cidx];
                        *slot = if *slot == EXACT_NONE || *slot == id {
                            id
                        } else {
                            EXACT_CONFLICT
                        };
                    } else if let Some((pidx, _)) = cjk_punct_index(b[0], b[1], b[2]) {
                        let slot = &mut cjk_punct_exact_tok[pidx];
                        *slot = if *slot == EXACT_NONE || *slot == id {
                            id
                        } else {
                            EXACT_CONFLICT
                        };
                    }
                } else if b.len() == 2 && b0.wrapping_sub(UTF8_2B_BASE as u8) < UTF8_2B_LEADS as u8
                {
                    let slot = &mut utf8_2b_exact_tok
                        [(((b0 as usize) - UTF8_2B_BASE) << 6) | ((b[1] ^ 0x80) as usize)];
                    *slot = if *slot == EXACT_NONE || *slot == id {
                        id
                    } else {
                        EXACT_CONFLICT
                    };
                }
            }
        }
        if endpoints_valid {
            for &(a, b, _, m) in eff_pairs {
                let (ai, bi, mi) = (a as usize, b as usize, m as usize);
                if (ep_seen[ai >> 3] & (1u8 << (ai & 7))) == 0
                    || (ep_seen[bi >> 3] & (1u8 << (bi & 7))) == 0
                    || (ep_seen[mi >> 3] & (1u8 << (mi & 7))) == 0
                {
                    endpoints_valid = false;
                    break;
                }
                let (fa, la) = endpoints[ai];
                let (fb, lb) = endpoints[bi];
                let (fm, lm) = endpoints[mi];
                if fm != fa || lm != lb {
                    endpoints_valid = false;
                    break;
                }
                // Skip `bound_chars` random loads on pure-ASCII merges (75–85% of all pairs!).
                if bc_valid && (fa | la | fb | lb) >= 0x80 {
                    let (fba, lba) = bound_chars[ai];
                    let (fbb, lbb) = bound_chars[bi];
                    let (fbm, lbm) = bound_chars[mi];
                    if (fba != 0 && fbm != fba) || (lbb != 0 && lbm != lbb) {
                        bc_valid = false;
                    } else if lba != 0 && fbb != 0 {
                        let (w, bmask) = cjk_bloom_pos(lba, fbb);
                        cjk_pair_bloom[w] |= bmask;
                    }
                }
            }
        }
        drop(ep_seen);
        drop(bound_chars);
        if !endpoints_valid {
            return PremergeTables {
                walls,
                cjk_pair_bloom: Box::new([]),
                ascii_premerge: Box::new([]),
                cjk_premerge: Box::new([]),
                cjk_punct_premerge: Box::new([]),
                cjk_2ab_fallback: Box::new([]),
                utf8_premerge2: Box::new([]),
            };
        }

        // Pre-allocate the compact resident output tables (~311 KiB total) BEFORE Pass 1/2
        // temporaries so temporaries sit at the top of the heap and release cleanly on drop.
        let mut cjk_premerge = vec![PM_NONE; CJK_LEN].into_boxed_slice();
        let mut cjk_punct_premerge = vec![PM_NONE; CJK_PUNCT_LEN].into_boxed_slice();
        let mut cjk_2ab_fallback = vec![PM_NONE; 6 * 64].into_boxed_slice();
        let mut utf8_premerge2 = vec![PM_NONE; UTF8_2B_LEADS * 64].into_boxed_slice();
        let mut ascii_premerge = vec![PM_NONE; ASCII_PREMERGE_LEN].into_boxed_slice();

        let max_byte_id = byte_id.iter().copied().max().unwrap_or(0) as usize;
        let mut id_to_byte = vec![UNK; max_byte_id + 1];
        for (b, &tid) in byte_id.iter().enumerate() {
            id_to_byte[tid as usize] = b as u16;
        }

        // Helper: exact `(rank, merged_id)` lookup for a pair.
        let lookup = |a: u32, b: u32| -> Option<(u32, u32)> {
            let r_sh = self.pair_rank(a, b);
            if r_sh == NO_RANK_U32 {
                None
            } else {
                Some((r_sh >> 8, self.merged_of_shifted(r_sh)))
            }
        };

        // Pass 1: enumerate CJK, 2-byte UTF-8, and ASCII pre-merge candidates and register dense
        // `u16` slots for active intermediates (`mid_bits` L1d filter + tiny `mid_map`, ~40 KiB vs
        // 496 KiB dense array) and thresholded tokens (`thresh_slot`), keeping `t01_cont_of_mid`
        // indexed by `n_mid` and packing both 21-bit risk masks (`lm | rm`) into one `u64`.
        let mut mid_bits = vec![0u8; n_ids.div_ceil(8)];
        let mut mid_map: FxHashMap<u32, u16> =
            FxHashMap::with_capacity_and_hasher(1024, Default::default());
        let mut n_mid = 0usize;
        let mut t01_cont_of_mid: Vec<u16> = Vec::new();
        let mut n_t01_cont = 0usize;
        // `thresh_vals[slot]` stores `max_rank + 1` so Pass 2 checks `r < thresh_vals[slot]`.
        // Total distinct registered tokens is bounded by `CJK_LEN + UTF8_2B_LEADS*64 + ASCII_PREMERGE_LEN = 39,296 < u16::MAX`.
        let mut thresh_slot = vec![u16::MAX; n_ids];
        let mut thresh_vals: Vec<u32> = Vec::new();

        let reg_mid = |tid: u32,
                       mid_bits: &mut [u8],
                       mid_map: &mut FxHashMap<u32, u16>,
                       n_mid: &mut usize,
                       t01_cont_of_mid: &mut Vec<u16>|
         -> Option<u16> {
            let ti = tid as usize;
            let bit = 1u8 << (ti & 7);
            if (mid_bits[ti >> 3] & bit) != 0 {
                return mid_map.get(&tid).copied();
            }
            if *n_mid >= u16::MAX as usize {
                return None;
            }
            let s = *n_mid as u16;
            *n_mid += 1;
            mid_bits[ti >> 3] |= bit;
            mid_map.insert(tid, s);
            t01_cont_of_mid.push(u16::MAX);
            Some(s)
        };
        let reg_t01_cont =
            |ms: u16, t01_cont_of_mid: &mut [u16], n_t01_cont: &mut usize| -> Option<u16> {
                let s = &mut t01_cont_of_mid[ms as usize];
                if *s == u16::MAX {
                    if *n_t01_cont >= u16::MAX as usize {
                        return None;
                    }
                    *s = *n_t01_cont as u16;
                    *n_t01_cont += 1;
                }
                Some(*s)
            };
        let reg_thresh = |tid: u32, r: u32, thresh_slot: &mut [u16], thresh_vals: &mut Vec<u32>| {
            let lim = r + 1;
            let s = &mut thresh_slot[tid as usize];
            if *s == u16::MAX {
                debug_assert!(thresh_vals.len() < u16::MAX as usize);
                *s = thresh_vals.len() as u16;
                thresh_vals.push(lim);
            } else {
                let cur = &mut thresh_vals[*s as usize];
                if lim > *cur {
                    *cur = lim;
                }
            }
        };

        #[derive(Clone, Copy)]
        struct CjkCand {
            // Order A: (b0,b1)->t01 @ r1a, (t01,b2)->t012a @ r2a
            a_t012: u32,
            a_r1: u32,
            a_r2: u32,
            // Order B: (b1,b2)->t12 @ r1b, (b0,t12)->t012b @ r2b
            b_t012: u32,
            b_r1: u32,
            b_r2: u32,
            // 2-byte fallback: [b0,b1]->t01 @ r1a (when neither A nor B exists)
            ab_t01: u32,
            ab_r1: u32,
            a_mid: u16,
            b_mid: u16,
            ab_mid: u16,
        }
        let mut cjk_cands = Vec::with_capacity(CJK_LEN);
        for cp in CJK_BASE..CJK_BASE + CJK_LEN {
            let ub0 = 0xE0 | ((cp >> 12) & 0x0F);
            let ub1 = 0x80 | ((cp >> 6) & 0x3F);
            let ub2 = 0x80 | (cp & 0x3F);
            let (b0, b1, b2) = (byte_id[ub0], byte_id[ub1], byte_id[ub2]);
            let p01 = lookup(b0, b1);
            let p12 = lookup(b1, b2);

            let mut cand = CjkCand {
                a_t012: 0,
                a_r1: INF,
                a_r2: INF,
                b_t012: 0,
                b_r1: INF,
                b_r2: INF,
                ab_t01: 0,
                ab_r1: INF,
                a_mid: u16::MAX,
                b_mid: u16::MAX,
                ab_mid: u16::MAX,
            };
            if let Some((r1, t01)) = p01 {
                let r12 = p12.map_or(INF, |(r, _)| r);
                if let Some((r2, t012)) = lookup(t01, b2)
                    && r1 < r2
                    && r1 < r12
                    && let Some(ms) = reg_mid(
                        t01,
                        &mut mid_bits,
                        &mut mid_map,
                        &mut n_mid,
                        &mut t01_cont_of_mid,
                    )
                {
                    cand.a_mid = ms;
                    cand.a_t012 = t012;
                    cand.a_r1 = r1;
                    cand.a_r2 = r2;
                    reg_thresh(t012, r2, &mut thresh_slot, &mut thresh_vals);
                }
            }
            if let Some((r1, t12)) = p12 {
                let r01 = p01.map_or(INF, |(r, _)| r);
                if let Some((r2, t012)) = lookup(b0, t12)
                    && r1 < r2
                    && r1 < r01
                    && let Some(ms) = reg_mid(
                        t12,
                        &mut mid_bits,
                        &mut mid_map,
                        &mut n_mid,
                        &mut t01_cont_of_mid,
                    )
                {
                    cand.b_mid = ms;
                    cand.b_t012 = t012;
                    cand.b_r1 = r1;
                    cand.b_r2 = r2;
                    reg_thresh(t012, r2, &mut thresh_slot, &mut thresh_vals);
                }
            }
            if cand.a_r2 == INF
                && cand.b_r2 == INF
                && let Some((r1, t01)) = p01
                && let Some(ms) = reg_mid(
                    t01,
                    &mut mid_bits,
                    &mut mid_map,
                    &mut n_mid,
                    &mut t01_cont_of_mid,
                )
                && reg_t01_cont(ms, &mut t01_cont_of_mid, &mut n_t01_cont).is_some()
            {
                cand.ab_mid = ms;
                cand.ab_t01 = t01;
                cand.ab_r1 = r1;
            }
            cjk_cands.push(cand);
        }

        let mut cjk_punct_cands = [CjkCand {
            a_t012: 0,
            a_r1: INF,
            a_r2: INF,
            b_t012: 0,
            b_r1: INF,
            b_r2: INF,
            ab_t01: 0,
            ab_r1: INF,
            a_mid: u16::MAX,
            b_mid: u16::MAX,
            ab_mid: u16::MAX,
        }; CJK_PUNCT_LEN];
        for (pidx, cand) in cjk_punct_cands.iter_mut().enumerate() {
            let cp = cjk_punct_cp(pidx);
            let ub0 = 0xE0 | ((cp >> 12) & 0x0F);
            let ub1 = 0x80 | ((cp >> 6) & 0x3F);
            let ub2 = 0x80 | (cp & 0x3F);
            let (b0, b1, b2) = (byte_id[ub0], byte_id[ub1], byte_id[ub2]);
            let p01 = lookup(b0, b1);
            let p12 = lookup(b1, b2);
            if let Some((r1, t01)) = p01 {
                let r12 = p12.map_or(INF, |(r, _)| r);
                if let Some((r2, t012)) = lookup(t01, b2)
                    && r1 < r2
                    && r1 < r12
                    && let Some(ms) = reg_mid(
                        t01,
                        &mut mid_bits,
                        &mut mid_map,
                        &mut n_mid,
                        &mut t01_cont_of_mid,
                    )
                {
                    cand.a_mid = ms;
                    cand.a_t012 = t012;
                    cand.a_r1 = r1;
                    cand.a_r2 = r2;
                    reg_thresh(t012, r2, &mut thresh_slot, &mut thresh_vals);
                }
            }
            if let Some((r1, t12)) = p12 {
                let r01 = p01.map_or(INF, |(r, _)| r);
                if let Some((r2, t012)) = lookup(b0, t12)
                    && r1 < r2
                    && r1 < r01
                    && let Some(ms) = reg_mid(
                        t12,
                        &mut mid_bits,
                        &mut mid_map,
                        &mut n_mid,
                        &mut t01_cont_of_mid,
                    )
                {
                    cand.b_mid = ms;
                    cand.b_t012 = t012;
                    cand.b_r1 = r1;
                    cand.b_r2 = r2;
                    reg_thresh(t012, r2, &mut thresh_slot, &mut thresh_vals);
                }
            }
        }

        // Register all `0xE4..=0xE9 × 0x80..=0xBF` 2-byte CJK prefixes for `cjk_2ab_fallback`.
        let mut cjk_2ab_cands = [(INF, 0u32, u16::MAX); 6 * 64];
        for lead in 0..6usize {
            let b0 = byte_id[0xE4 + lead];
            for cont in 0..64usize {
                let b1 = byte_id[0x80 + cont];
                if let Some((r1, t01)) = lookup(b0, b1)
                    && let Some(ms) = reg_mid(
                        t01,
                        &mut mid_bits,
                        &mut mid_map,
                        &mut n_mid,
                        &mut t01_cont_of_mid,
                    )
                    && reg_t01_cont(ms, &mut t01_cont_of_mid, &mut n_t01_cont).is_some()
                {
                    cjk_2ab_cands[(lead << 6) | cont] = (r1, t01, ms);
                }
            }
        }

        let mut utf8_2b_cands = [(INF, 0u32); UTF8_2B_LEADS * 64];
        for lead in 0..UTF8_2B_LEADS {
            let b0 = byte_id[UTF8_2B_BASE + lead];
            for cont in 0..64usize {
                let b1 = byte_id[0x80 + cont];
                if let Some((r1, t01)) = lookup(b0, b1) {
                    utf8_2b_cands[(lead << 6) | cont] = (r1, t01);
                    reg_thresh(t01, r1, &mut thresh_slot, &mut thresh_vals);
                }
            }
        }

        // Register all `0x00..0x80 × 0x00..0x80` direct ASCII byte-pair merges (token IDs have
        // `first_byte < 0x80`, strictly disjoint from CJK/UTF-8 candidates with `first_byte >= 0xC2`).
        let mut ascii_cands = vec![(INF, 0u32); ASCII_PREMERGE_LEN];
        for b0 in 0..128usize {
            let row = b0 << 8;
            let arow = b0 << 7;
            for b1 in 0..128usize {
                let r_sh = self.byte_pair[row | b1];
                if r_sh != NO_RANK_U32 {
                    let r1 = r_sh >> 8;
                    let t01 = self.merged_of_shifted(r_sh);
                    ascii_cands[arow | b1] = (r1, t01);
                    reg_thresh(t01, r1, &mut thresh_slot, &mut thresh_vals);
                }
            }
        }

        // Pass 2: single linear sweep over effective pairs computing exact per-class min ranks
        // and thresholded risk masks for CJK, 2-byte UTF-8, and ASCII byte pairs simultaneously.
        let mut byte_cjk_min_r = [[INF; PM_CLASSES]; 256];
        let mut byte_cjk_min_l = [[INF; PM_CLASSES]; 256];
        let mut byte_ascii_min_r = [[INF; PM_CLASSES]; 128];
        let mut byte_ascii_min_l = [[INF; PM_CLASSES]; 128];
        let mut cont_min_l_exact = [[INF; 64]; 64];
        let mut mid_cjk_min_r = vec![[INF; PM_CLASSES]; n_mid];
        let mut mid_cjk_min_l = vec![[INF; PM_CLASSES]; n_mid];
        let mut t01_cont_min_l = vec![[INF; 64]; n_t01_cont];
        let mut thresh_masks = vec![0u64; thresh_vals.len()];

        for &(a, b, raw_r, m) in eff_pairs {
            let r = if use_id_as_rank { m } else { raw_r };
            let (ai, bi) = (a as usize, b as usize);
            let lb = endpoints[ai].1 as usize;
            let rb = endpoints[bi].0 as usize;

            let ba = if ai < id_to_byte.len() {
                id_to_byte[ai]
            } else {
                UNK
            };
            if ba != UNK {
                let bu = ba as usize;
                let cjk_rc = CJK_RIGHT_CLASS[rb] as usize;
                if r < byte_cjk_min_l[bu][cjk_rc] {
                    byte_cjk_min_l[bu][cjk_rc] = r;
                }
                if bu < 128 {
                    let asc_rc = ASCII_CLASS[rb] as usize;
                    if r < byte_ascii_min_l[bu][asc_rc] {
                        byte_ascii_min_l[bu][asc_rc] = r;
                    }
                } else if (0x80..=0xBF).contains(&bu) && (0x80..=0xBF).contains(&rb) {
                    let slot = &mut cont_min_l_exact[bu - 0x80][rb - 0x80];
                    if r < *slot {
                        *slot = r;
                    }
                }
            }
            let bb = if bi < id_to_byte.len() {
                id_to_byte[bi]
            } else {
                UNK
            };
            if bb != UNK {
                let bu = bb as usize;
                let cjk_lc = CJK_LEFT_CLASS[lb] as usize;
                if r < byte_cjk_min_r[bu][cjk_lc] {
                    byte_cjk_min_r[bu][cjk_lc] = r;
                }
                if bu < 128 {
                    let asc_lc = ASCII_CLASS[lb] as usize;
                    if r < byte_ascii_min_r[bu][asc_lc] {
                        byte_ascii_min_r[bu][asc_lc] = r;
                    }
                }
            }

            if (mid_bits[ai >> 3] & (1u8 << (ai & 7))) != 0 {
                let ma = mid_map[&a] as usize;
                let cjk_rc = CJK_RIGHT_CLASS[rb] as usize;
                let s = &mut mid_cjk_min_l[ma][cjk_rc];
                if r < *s {
                    *s = r;
                }
                if (0x80..=0xBF).contains(&rb) {
                    let cs = t01_cont_of_mid[ma];
                    if cs != u16::MAX {
                        let slot = &mut t01_cont_min_l[cs as usize][rb - 0x80];
                        if r < *slot {
                            *slot = r;
                        }
                    }
                }
            }
            if (mid_bits[bi >> 3] & (1u8 << (bi & 7))) != 0 {
                let mb = mid_map[&b] as usize;
                let cjk_lc = CJK_LEFT_CLASS[lb] as usize;
                let s = &mut mid_cjk_min_r[mb][cjk_lc];
                if r < *s {
                    *s = r;
                }
            }

            let ta = thresh_slot[ai];
            if ta != u16::MAX && r < thresh_vals[ta as usize] {
                if endpoints[ai].0 < 0x80 {
                    thresh_masks[ta as usize] |= 1u64 << (PM_RSHIFT + ASCII_CLASS[rb] as u32);
                } else {
                    thresh_masks[ta as usize] |= CJK_RBIT[rb];
                }
            }
            let tb = thresh_slot[bi];
            if tb != u16::MAX && r < thresh_vals[tb as usize] {
                if endpoints[bi].0 < 0x80 {
                    thresh_masks[tb as usize] |= 1u64 << (PM_LSHIFT + ASCII_CLASS[lb] as u32);
                } else {
                    thresh_masks[tb as usize] |= CJK_LBIT[lb];
                }
            }
        }
        drop(endpoints);
        drop(id_to_byte);
        drop(thresh_vals);
        drop(mid_bits);
        drop(mid_map);

        // Pass 3: assemble packed `u64` lookup tables, dropping each temporary right after use.
        for (idx, cand) in cjk_cands.iter().enumerate() {
            let cp = CJK_BASE + idx;
            let ub0 = 0xE0 | ((cp >> 12) & 0x0F);
            let ub1 = 0x80 | ((cp >> 6) & 0x3F);
            let ub2 = 0x80 | (cp & 0x3F);
            let mut best = PM_NONE;
            let mut best_bits = u32::MAX;
            if cand.a_r2 != INF {
                let lr = mask_from_min(&byte_cjk_min_r[ub0], cand.a_r1, PM_LSHIFT)
                    | mask_from_min(&mid_cjk_min_r[cand.a_mid as usize], cand.a_r2, PM_LSHIFT)
                    | mask_from_min(&byte_cjk_min_l[ub2], cand.a_r2, PM_RSHIFT)
                    | thresh_masks[thresh_slot[cand.a_t012 as usize] as usize];
                best = (cand.a_t012 as u64) | PM_1TOK | lr;
                best_bits = lr.count_ones();
            }
            if cand.b_r2 != INF {
                let lr = mask_from_min(&byte_cjk_min_r[ub0], cand.b_r2, PM_LSHIFT)
                    | mask_from_min(&byte_cjk_min_l[ub2], cand.b_r1, PM_RSHIFT)
                    | mask_from_min(&mid_cjk_min_l[cand.b_mid as usize], cand.b_r2, PM_RSHIFT)
                    | thresh_masks[thresh_slot[cand.b_t012 as usize] as usize];
                let bits = lr.count_ones();
                if bits < best_bits {
                    best = (cand.b_t012 as u64) | PM_1TOK | lr;
                }
            }
            if best == PM_NONE && cand.ab_r1 != INF {
                let ms = cand.ab_mid as usize;
                let cslot = t01_cont_of_mid[ms] as usize;
                if cand.ab_r1 < cont_min_l_exact[ub1 - 0x80][ub2 - 0x80]
                    && cand.ab_r1 < t01_cont_min_l[cslot][ub2 - 0x80]
                {
                    let lm = mask_from_min(&byte_cjk_min_r[ub0], cand.ab_r1, PM_LSHIFT)
                        | mask_from_min(&mid_cjk_min_r[ms], cand.ab_r1, PM_LSHIFT);
                    best = (cand.ab_t01 as u64) | PM_2AB | lm;
                }
            }
            cjk_premerge[idx] = best;
        }
        drop(cjk_cands);

        for (pidx, cand) in cjk_punct_cands.iter().enumerate() {
            let cp = cjk_punct_cp(pidx);
            let ub0 = 0xE0 | ((cp >> 12) & 0x0F);
            let ub2 = 0x80 | (cp & 0x3F);
            let mut best = PM_NONE;
            let mut best_bits = u32::MAX;
            if cand.a_r2 != INF {
                let lr = mask_from_min(&byte_cjk_min_r[ub0], cand.a_r1, PM_LSHIFT)
                    | mask_from_min(&mid_cjk_min_r[cand.a_mid as usize], cand.a_r2, PM_LSHIFT)
                    | mask_from_min(&byte_cjk_min_l[ub2], cand.a_r2, PM_RSHIFT)
                    | thresh_masks[thresh_slot[cand.a_t012 as usize] as usize];
                best = (cand.a_t012 as u64) | PM_1TOK | lr;
                best_bits = lr.count_ones();
            }
            if cand.b_r2 != INF {
                let lr = mask_from_min(&byte_cjk_min_r[ub0], cand.b_r2, PM_LSHIFT)
                    | mask_from_min(&byte_cjk_min_l[ub2], cand.b_r1, PM_RSHIFT)
                    | mask_from_min(&mid_cjk_min_l[cand.b_mid as usize], cand.b_r2, PM_RSHIFT)
                    | thresh_masks[thresh_slot[cand.b_t012 as usize] as usize];
                if lr.count_ones() < best_bits {
                    best = (cand.b_t012 as u64) | PM_1TOK | lr;
                }
            }
            cjk_punct_premerge[pidx] = best;
        }

        for lead in 0..6usize {
            let ub0 = 0xE4 + lead;
            for (cont, b1_mins) in cont_min_l_exact.iter().enumerate() {
                let idx = (lead << 6) | cont;
                let (r1, t01, ms) = cjk_2ab_cands[idx];
                if r1 != INF {
                    let ms = ms as usize;
                    let cslot = t01_cont_of_mid[ms] as usize;
                    let b1_min_cont = b1_mins.iter().copied().min().unwrap_or(INF);
                    let t01_min_cont = t01_cont_min_l[cslot].iter().copied().min().unwrap_or(INF);
                    if r1 < b1_min_cont && r1 < t01_min_cont {
                        let lm = mask_from_min(&byte_cjk_min_r[ub0], r1, PM_LSHIFT)
                            | mask_from_min(&mid_cjk_min_r[ms], r1, PM_LSHIFT);
                        cjk_2ab_fallback[idx] = (t01 as u64) | PM_2AB | lm;
                    }
                }
            }
        }
        drop(mid_cjk_min_r);
        drop(mid_cjk_min_l);
        drop(t01_cont_of_mid);
        drop(t01_cont_min_l);

        for lead in 0..UTF8_2B_LEADS {
            let ub0 = UTF8_2B_BASE + lead;
            for cont in 0..64usize {
                let idx = (lead << 6) | cont;
                let (r1, t01) = utf8_2b_cands[idx];
                if r1 != INF {
                    let ub1 = 0x80 + cont;
                    let lr = mask_from_min(&byte_cjk_min_r[ub0], r1, PM_LSHIFT)
                        | mask_from_min(&byte_cjk_min_l[ub1], r1, PM_RSHIFT)
                        | thresh_masks[thresh_slot[t01 as usize] as usize];
                    utf8_premerge2[idx] = (t01 as u64) | PM_1TOK | lr;
                }
            }
        }

        for (b0, r_mins) in byte_ascii_min_r.iter().enumerate() {
            let row = b0 << 7;
            for (b1, l_mins) in byte_ascii_min_l.iter().enumerate() {
                let idx = row | b1;
                let (r1, t01) = ascii_cands[idx];
                if r1 != INF {
                    // Left neighbor uses `<= r1` (blocks `< r1` steals AND leftmost `== r1` ties);
                    // right neighbor byte uses `< r1` (on `== r1`, `(b0, b1)` wins leftmost tie-break!),
                    // while `thresh_masks[t01]` uses `<= r1` to block any rank-inversion early-fire of `t01`.
                    let lr = mask_from_min(r_mins, r1, PM_LSHIFT)
                        | mask_from_min_lt(l_mins, r1, PM_RSHIFT)
                        | thresh_masks[thresh_slot[t01 as usize] as usize];
                    ascii_premerge[idx] = (t01 as u64) | PM_1TOK | lr;
                }
            }
        }
        drop(ascii_cands);
        drop(thresh_slot);
        drop(thresh_masks);

        // Verify every `PM_1TOK` in `cjk_premerge` / `utf8_premerge2` matches the unique exact
        // single-char token from `vocab` (guards against synthetic mismatched vocabularies).
        if bc_valid {
            for (idx, &entry) in cjk_premerge.iter().enumerate() {
                if (entry & PM_KIND_MASK) == PM_1TOK
                    && cjk_exact_tok[idx] != (entry & PM_TOK_MASK) as u32
                {
                    bc_valid = false;
                    break;
                }
            }
        }
        if bc_valid {
            for (idx, &entry) in cjk_punct_premerge.iter().enumerate() {
                if (entry & PM_KIND_MASK) == PM_1TOK
                    && cjk_punct_exact_tok[idx] != (entry & PM_TOK_MASK) as u32
                {
                    bc_valid = false;
                    break;
                }
            }
        }
        if bc_valid {
            for (idx, &entry) in utf8_premerge2.iter().enumerate() {
                if (entry & PM_KIND_MASK) == PM_1TOK
                    && utf8_2b_exact_tok[idx] != (entry & PM_TOK_MASK) as u32
                {
                    bc_valid = false;
                    break;
                }
            }
        }
        drop(cjk_exact_tok);
        if !bc_valid {
            cjk_pair_bloom = Box::new([]);
        }

        PremergeTables {
            walls,
            cjk_pair_bloom,
            ascii_premerge,
            cjk_premerge,
            cjk_punct_premerge,
            cjk_2ab_fallback,
            utf8_premerge2,
        }
    }

    #[inline(always)]
    fn wall_flags(&self, t: u32) -> u8 {
        // SAFETY: every compact token id `t` satisfies `(t >> 2) < self.walls.len()`.
        let byte = unsafe { *self.walls.get_unchecked((t >> 2) as usize) };
        (byte >> ((t & 3) << 1)) & 3
    }

    #[inline(always)]
    fn pair_rank_hot_mapped(&self, ha: usize, hb: usize) -> u32 {
        debug_assert!(ha < HOT_GRID_DIM && hb < HOT_GRID_DIM);
        // SAFETY: `ha < 512 && hb < 512` guarantees `((ha << 9) | hb) < 512 * 512 == self.hot_idx.len()`.
        // Index `0` maps to `hot_ranks[0] == NO_RANK_U32`, and every non-zero index is `< hot_ranks.len()`.
        let idx = unsafe { *self.hot_idx.get_unchecked((ha << 9) | hb) };
        unsafe { *self.hot_ranks.get_unchecked(idx as usize) }
    }

    #[inline(always)]
    fn hot_pair_if(&self, a: u32, b: u32) -> Option<u32> {
        if (a | b) < HOT_REMAP_LIM as u32 {
            // SAFETY: `(a | b) < HOT_REMAP_LIM == self.hot_remap.len()`.
            let ha = unsafe { *self.hot_remap.get_unchecked(a as usize) };
            let hb = unsafe { *self.hot_remap.get_unchecked(b as usize) };
            if (ha | hb) < HOT_GRID_DIM as u16 {
                return Some(self.pair_rank_hot_mapped(ha as usize, hb as usize));
            }
        }
        None
    }

    #[inline(always)]
    fn pair_rank(&self, a: u32, b: u32) -> u32 {
        if let Some(r) = self.hot_pair_if(a, b) {
            r
        } else {
            self.merges.get_shifted(a, b)
        }
    }

    #[inline(always)]
    fn merged_of_shifted(&self, r_shifted: u32) -> u32 {
        let r = r_shifted >> 8;
        if let Some(off) = self.rank_offset {
            r.wrapping_add(off)
        } else {
            // SAFETY: every valid rank in `merges`/`byte_pair` was validated to be `< rank_to_merged.len()`.
            unsafe { *self.rank_to_merged.get_unchecked(r as usize) }
        }
    }

    #[inline(always)]
    fn pair_u64(&self, a: u32, b: u32) -> u64 {
        if (a | b) > MAX_COMPACT_ID {
            return NO_MERGE;
        }
        let r_sh = self.pair_rank(a, b);
        if r_sh == NO_RANK_U32 {
            NO_MERGE
        } else {
            let r = r_sh >> 8;
            ((r as u64) << 32) | (self.merged_of_shifted(r_sh) as u64)
        }
    }
}

fn build_rank_map(
    iter: impl Iterator<Item = (u32, u32)> + Clone,
    n_eff: usize,
    max_rank: u32,
) -> Option<(Option<u32>, Box<[u32]>)> {
    let mut const_off: Option<u32> = None;
    let mut is_const = true;
    for (r, m) in iter.clone() {
        let off = m.wrapping_sub(r);
        match const_off {
            None => const_off = Some(off),
            Some(prev) if prev != off => {
                is_const = false;
                break;
            }
            _ => {}
        }
    }
    if is_const {
        return Some((const_off, Box::new([])));
    }
    let len = (max_rank as usize).checked_add(1)?;
    if len > n_eff.max(1024).saturating_mul(4) {
        return None;
    }
    let mut map = vec![u32::MAX; len];
    for (r, m) in iter {
        let slot = &mut map[r as usize];
        if *slot == u32::MAX {
            *slot = m;
        } else if *slot != m {
            return None;
        }
    }
    Some((None, map.into_boxed_slice()))
}

/// Exact 64-bit fallback engine for arbitrary custom tokenizers outside compact invariants.
struct WideEngine {
    merges: MergeMap,
    byte_pair: Box<[u64]>,
}

impl WideEngine {
    fn new(byte_id: &[u32; 256], pairs: &[(u32, u32, u32, u32)]) -> WideEngine {
        let ent: Vec<(u64, u64)> = pairs
            .iter()
            .map(|&(a, b, r, m)| (((a as u64) << 32) | b as u64, ((r as u64) << 32) | m as u64))
            .collect();
        let merges = MergeMap::new(&ent);
        let byte_pair = (0..1usize << 16)
            .map(|k| {
                let (a, b) = (byte_id[k >> 8] as u64, byte_id[k & 0xFF] as u64);
                merges.get((a << 32) | b)
            })
            .collect();
        WideEngine { merges, byte_pair }
    }

    #[inline(always)]
    fn pair_u64(&self, a: u32, b: u32) -> u64 {
        self.merges.get(((a as u64) << 32) | b as u64)
    }
}

enum MergeEngine {
    Compact(CompactEngine),
    Wide(WideEngine),
}

#[inline(always)]
fn encode_ascii2_single(id: u32) -> u32 {
    if id < ASCII2_SPLIT {
        id
    } else {
        ASCII2_FALLBACK
    }
}

impl MergeEngine {
    /// Exact BPE encoding of the 2-byte ASCII pair `[b0, b1]` (`b0, b1 < 128`):
    /// - `< ASCII2_SPLIT`: 1-token merge `[m]`
    /// - `ASCII2_SPLIT`: 2-token split `[byte_id[b0], byte_id[b1]]`
    /// - `ASCII2_FALLBACK`: rare `WideEngine` 1-token merge with `m >= u32::MAX - 1`.
    #[inline(always)]
    fn ascii2_bpe_entry(&self, b0: usize, b1: usize) -> u32 {
        let k = (b0 << 8) | b1;
        match self {
            MergeEngine::Compact(c) => {
                let r = c.byte_pair[k];
                if r == NO_RANK_U32 {
                    ASCII2_SPLIT
                } else {
                    encode_ascii2_single(c.merged_of_shifted(r))
                }
            }
            MergeEngine::Wide(w) => {
                let v = w.byte_pair[k];
                if v == NO_MERGE {
                    ASCII2_SPLIT
                } else {
                    encode_ascii2_single(v as u32)
                }
            }
        }
    }
}

fn fill_ascii2_bpe(lut: &mut [u32; 16_384], engine: &MergeEngine) {
    for b0 in 0..128usize {
        let base = b0 << 7;
        for b1 in 0..128usize {
            lut[base | b1] = engine.ascii2_bpe_entry(b0, b1);
        }
    }
}

/// 64-byte aligned stack storage for up to 32 pre-packed `(rank << 8) | pos` keys (+ 16-lane SIMD pad).
#[repr(C, align(64))]
struct AlignedKey32([MaybeUninit<u32>; 48]);

/// 64-byte aligned stack storage for `SCAN_CAP` pre-packed `(rank << 8) | pos` keys (+ 16-lane SIMD pad).
#[repr(C, align(64))]
struct AlignedKeyCap([MaybeUninit<u32>; SCAN_CAP + 16]);

/// Strategy trait for finding the minimum pre-packed `(rank << 8) | pos` key across `key[lo..hi]`.
/// Because `pos` is already baked into bits `0..8` of every live key (with dead/empty slots set to
/// `NO_RANK_U32 = u32::MAX`), minimum reduction needs zero index-vector synthesis or bit-ORing.
trait MinKeyU32 {
    const PAD: usize;
    /// Writes `NO_RANK_U32` to `key[m..m + Self::PAD]` without emitting `call memset@PLT`.
    /// # Safety
    /// - `key` is valid for writes up to `m + Self::PAD` elements.
    unsafe fn pad_tail(key: *mut u32, m: usize);
    /// # Safety
    /// - `lo < hi`, `(lo & (Self::PAD - 1)) == 0`, and `key` is 64-byte aligned.
    /// - `key` is initialized on `lo..((hi + Self::PAD - 1) & !(Self::PAD - 1))` with `NO_RANK_U32`
    ///   in any padding lanes `>= hi`.
    unsafe fn min_key(key: *const u32, lo: usize, hi: usize) -> u32;
}

struct ScalarKeyMin;
impl MinKeyU32 for ScalarKeyMin {
    const PAD: usize = 4;
    #[inline(always)]
    unsafe fn pad_tail(key: *mut u32, m: usize) {
        // SAFETY: caller guarantees `m + 4 <= buf_len`.
        unsafe {
            key.add(m).write(NO_RANK_U32);
            key.add(m + 1).write(NO_RANK_U32);
            key.add(m + 2).write(NO_RANK_U32);
            key.add(m + 3).write(NO_RANK_U32);
        }
    }
    #[inline(always)]
    unsafe fn min_key(key: *const u32, lo: usize, hi: usize) -> u32 {
        debug_assert!(lo < hi && (lo & 3) == 0);
        // SAFETY: caller guarantees `key` is initialized on `lo..((hi + 3) & !3)` and `lo < hi`.
        unsafe {
            let mut b0 = *key.add(lo);
            let mut b1 = *key.add(lo + 1);
            let mut b2 = *key.add(lo + 2);
            let mut b3 = *key.add(lo + 3);
            let mut k = lo + 4;
            while k < hi {
                let v0 = *key.add(k);
                let v1 = *key.add(k + 1);
                let v2 = *key.add(k + 2);
                let v3 = *key.add(k + 3);
                if v0 < b0 {
                    b0 = v0;
                }
                if v1 < b1 {
                    b1 = v1;
                }
                if v2 < b2 {
                    b2 = v2;
                }
                if v3 < b3 {
                    b3 = v3;
                }
                k += 4;
            }
            let m01 = if b0 < b1 { b0 } else { b1 };
            let m23 = if b2 < b3 { b2 } else { b3 };
            if m01 < m23 { m01 } else { m23 }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn pad_tail_sse128(key: *mut u32, m: usize) {
    use std::arch::x86_64::*;
    // SAFETY: `sse4.1` is enabled on this function; caller guarantees `m + 4 <= buf_len`.
    unsafe {
        _mm_storeu_si128(key.add(m) as *mut __m128i, _mm_set1_epi32(-1));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn min_key_sse128(key: *const u32, lo: usize, hi: usize) -> u32 {
    use std::arch::x86_64::*;
    // SAFETY: `sse4.1` is enabled; caller guarantees `key` is 64-byte aligned, `(lo & 3) == 0`,
    // `lo < hi`, and initialized through `((hi + 3) & !3)`.
    unsafe {
        let mut vmin = _mm_load_si128(key.add(lo) as *const __m128i);
        let mut k = lo + 4;
        while k < hi {
            vmin = _mm_min_epu32(vmin, _mm_load_si128(key.add(k) as *const __m128i));
            k += 4;
        }
        let m2 = _mm_min_epu32(vmin, _mm_shuffle_epi32::<0x4E>(vmin));
        let m1 = _mm_min_epu32(m2, _mm_shuffle_epi32::<0xB1>(m2));
        _mm_cvtsi128_si32(m1) as u32
    }
}

#[cfg(target_arch = "x86_64")]
struct Sse128KeyMin;
#[cfg(target_arch = "x86_64")]
impl MinKeyU32 for Sse128KeyMin {
    const PAD: usize = 4;
    #[inline(always)]
    unsafe fn pad_tail(key: *mut u32, m: usize) {
        // SAFETY: called only from `sse4.1` target-feature dispatchers; `m + 4 <= buf_len`.
        unsafe { pad_tail_sse128(key, m) }
    }
    #[inline(always)]
    unsafe fn min_key(key: *const u32, lo: usize, hi: usize) -> u32 {
        // SAFETY: called only from `sse4.1` target-feature dispatchers; caller meets alignment & bounds.
        unsafe { min_key_sse128(key, lo, hi) }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pad_tail_avx2(key: *mut u32, m: usize) {
    use std::arch::x86_64::*;
    // SAFETY: `avx2` is enabled on this function; caller guarantees `m + 8 <= buf_len`.
    unsafe {
        _mm256_storeu_si256(key.add(m) as *mut __m256i, _mm256_set1_epi32(-1));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn min_key_avx2(key: *const u32, lo: usize, hi: usize) -> u32 {
    use std::arch::x86_64::*;
    // SAFETY: `avx2` is enabled; caller guarantees `key` is 64-byte aligned, `(lo & 7) == 0`,
    // `lo < hi`, and initialized through `((hi + 7) & !7)`.
    unsafe {
        let mut vmin = _mm256_load_si256(key.add(lo) as *const __m256i);
        let mut k = lo + 8;
        while k < hi {
            vmin = _mm256_min_epu32(vmin, _mm256_load_si256(key.add(k) as *const __m256i));
            k += 8;
        }
        let hi128 = _mm256_extracti128_si256::<1>(vmin);
        let lo128 = _mm256_castsi256_si128(vmin);
        let m4 = _mm_min_epu32(lo128, hi128);
        let m2 = _mm_min_epu32(m4, _mm_shuffle_epi32::<0x4E>(m4));
        let m1 = _mm_min_epu32(m2, _mm_shuffle_epi32::<0xB1>(m2));
        _mm_cvtsi128_si32(m1) as u32
    }
}

#[cfg(target_arch = "x86_64")]
struct Avx2KeyMin;
#[cfg(target_arch = "x86_64")]
impl MinKeyU32 for Avx2KeyMin {
    const PAD: usize = 8;
    #[inline(always)]
    unsafe fn pad_tail(key: *mut u32, m: usize) {
        // SAFETY: called only from `avx2` target-feature dispatchers; `m + 8 <= buf_len`.
        unsafe { pad_tail_avx2(key, m) }
    }
    #[inline(always)]
    unsafe fn min_key(key: *const u32, lo: usize, hi: usize) -> u32 {
        // SAFETY: called only from `avx2` target-feature dispatchers; caller meets alignment & bounds.
        unsafe { min_key_avx2(key, lo, hi) }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[inline]
unsafe fn pad_tail_avx512(key: *mut u32, m: usize) {
    use std::arch::x86_64::*;
    // SAFETY: `avx512f` is enabled on this function; caller guarantees `m + 16 <= buf_len`.
    unsafe {
        _mm512_storeu_si512(key.add(m) as *mut _, _mm512_set1_epi32(-1));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[inline]
unsafe fn min_key_avx512(key: *const u32, lo: usize, hi: usize) -> u32 {
    use std::arch::x86_64::*;
    // SAFETY: `avx512f,avx2` are enabled; caller guarantees `key` is 64-byte aligned,
    // `(lo & 15) == 0`, `lo < hi`, and initialized through `((hi + 15) & !15)`.
    unsafe {
        let mut vmin = _mm512_load_si512(key.add(lo) as *const _);
        let mut k = lo + 16;
        while k < hi {
            vmin = _mm512_min_epu32(vmin, _mm512_load_si512(key.add(k) as *const _));
            k += 16;
        }
        let lo256 = _mm512_castsi512_si256(vmin);
        let hi256 = _mm512_extracti64x4_epi64::<1>(vmin);
        let m8 = _mm256_min_epu32(lo256, hi256);
        let hi128 = _mm256_extracti128_si256::<1>(m8);
        let lo128 = _mm256_castsi256_si128(m8);
        let m4 = _mm_min_epu32(lo128, hi128);
        let m2 = _mm_min_epu32(m4, _mm_shuffle_epi32::<0x4E>(m4));
        let m1 = _mm_min_epu32(m2, _mm_shuffle_epi32::<0xB1>(m2));
        _mm_cvtsi128_si32(m1) as u32
    }
}

#[cfg(target_arch = "x86_64")]
struct Avx512KeyMin;
#[cfg(target_arch = "x86_64")]
impl MinKeyU32 for Avx512KeyMin {
    const PAD: usize = 16;
    #[inline(always)]
    unsafe fn pad_tail(key: *mut u32, m: usize) {
        // SAFETY: called only from `avx512f,avx2` target-feature dispatchers; `m + 16 <= buf_len`.
        unsafe { pad_tail_avx512(key, m) }
    }
    #[inline(always)]
    unsafe fn min_key(key: *const u32, lo: usize, hi: usize) -> u32 {
        // SAFETY: called only from `avx512f,avx2` target-feature dispatchers; caller meets alignment & bounds.
        unsafe { min_key_avx512(key, lo, hi) }
    }
}

#[cfg(target_arch = "aarch64")]
struct NeonKeyMin;
#[cfg(target_arch = "aarch64")]
impl MinKeyU32 for NeonKeyMin {
    const PAD: usize = 4;
    #[inline(always)]
    unsafe fn pad_tail(key: *mut u32, m: usize) {
        use std::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; `m + 4 <= buf_len`.
        unsafe {
            vst1q_u32(key.add(m), vdupq_n_u32(NO_RANK_U32));
        }
    }
    #[inline(always)]
    unsafe fn min_key(key: *const u32, lo: usize, hi: usize) -> u32 {
        use std::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; caller guarantees `(lo & 3) == 0`, `lo < hi`, and
        // `key` is initialized through `((hi + 3) & !3)`.
        unsafe {
            let mut vmin = vld1q_u32(key.add(lo));
            let mut k = lo + 4;
            while k < hi {
                vmin = vminq_u32(vmin, vld1q_u32(key.add(k)));
                k += 4;
            }
            vminvq_u32(vmin)
        }
    }
}

#[inline(always)]
fn push_2(out: &mut Vec<u32>, a: u32, b: u32) {
    out.reserve(2);
    let old = out.len();
    let dst = out.as_mut_ptr();
    // SAFETY: `out.reserve(2)` guarantees `old + 2 <= out.capacity()`.
    unsafe {
        dst.add(old).write(a);
        dst.add(old + 1).write(b);
        out.set_len(old + 2);
    }
}

#[inline(always)]
fn push_3(out: &mut Vec<u32>, a: u32, b: u32, d: u32) {
    out.reserve(3);
    let old = out.len();
    let dst = out.as_mut_ptr();
    // SAFETY: `out.reserve(3)` guarantees `old + 3 <= out.capacity()`.
    unsafe {
        dst.add(old).write(a);
        dst.add(old + 1).write(b);
        dst.add(old + 2).write(d);
        out.set_len(old + 3);
    }
}

/// Inline copy of `ids` into `out`, unrolled for `len <= 4` (90%+ of short BPE outputs)
/// so short pieces avoid indirect `memcpy@PLT` calls.
#[inline(always)]
fn push_slice_inline(out: &mut Vec<u32>, ids: &[u32]) {
    let n = ids.len();
    if n == 0 {
        return;
    }
    out.reserve(n);
    let old_len = out.len();
    let dst = out.as_mut_ptr();
    // SAFETY: `out.reserve(n)` ensures `old_len + n <= out.capacity()`, and `1 <= n == ids.len()`.
    unsafe {
        if n <= 4 {
            dst.add(old_len).write(*ids.get_unchecked(0));
            if n >= 2 {
                dst.add(old_len + 1).write(*ids.get_unchecked(1));
                if n >= 3 {
                    dst.add(old_len + 2).write(*ids.get_unchecked(2));
                    if n == 4 {
                        dst.add(old_len + 3).write(*ids.get_unchecked(3));
                    }
                }
            }
        } else {
            std::ptr::copy_nonoverlapping(ids.as_ptr(), dst.add(old_len), n);
        }
        out.set_len(old_len + n);
    }
}

/// Inline push of single-byte token ids for `p` when no merges exist.
#[inline(always)]
fn push_bytes_inline(out: &mut Vec<u32>, byte_id: &[u32; 256], p: &[u8]) {
    let n = p.len();
    out.reserve(n);
    let old_len = out.len();
    let dst = out.as_mut_ptr();
    let mut k = 0usize;
    while k < n {
        // SAFETY: `out.reserve(n)` ensures capacity; `p[k]` is `u8` so `<= 255 < byte_id.len()`.
        unsafe {
            let b = *p.get_unchecked(k) as usize;
            dst.add(old_len + k).write(*byte_id.get_unchecked(b));
        }
        k += 1;
    }
    // SAFETY: `dst[old_len..old_len + n]` was initialized above.
    unsafe {
        out.set_len(old_len + n);
    }
}

/// 4-ary min-heap sift-down over initialized `hp[..len]`: halves tree height vs a binary heap
/// and keeps all 4 children contiguous in the same cache line.
///
/// # Safety
/// `hp[..len]` must be initialized and `i < len <= hp.len()`.
#[inline(always)]
unsafe fn sift_down_4ary<T: Copy + Ord>(hp: &mut [MaybeUninit<T>], len: usize, mut i: usize, v: T) {
    // SAFETY: caller guarantees `hp[..len]` is initialized and `i < len <= hp.len()`.
    // Every `c`, `c + 1..=c + 3`, and `j` read below is explicitly bounded `< len`.
    unsafe {
        loop {
            let c = (i << 2) + 1;
            if c >= len {
                break;
            }
            let mut best_i = c;
            let mut best_v = hp.get_unchecked(c).assume_init();
            if c + 3 < len {
                let v1 = hp.get_unchecked(c + 1).assume_init();
                let v2 = hp.get_unchecked(c + 2).assume_init();
                let v3 = hp.get_unchecked(c + 3).assume_init();
                let (i01, m01) = if v1 < best_v {
                    (c + 1, v1)
                } else {
                    (c, best_v)
                };
                let (i23, m23) = if v3 < v2 { (c + 3, v3) } else { (c + 2, v2) };
                if m23 < m01 {
                    best_i = i23;
                    best_v = m23;
                } else {
                    best_i = i01;
                    best_v = m01;
                }
            } else {
                let mut j = c + 1;
                while j < len {
                    let vj = hp.get_unchecked(j).assume_init();
                    if vj < best_v {
                        best_v = vj;
                        best_i = j;
                    }
                    j += 1;
                }
            }
            if best_v >= v {
                break;
            }
            hp.get_unchecked_mut(i).write(best_v);
            i = best_i;
        }
        hp.get_unchecked_mut(i).write(v);
    }
}

/// 4-ary min-heap push into `hp[..*hl]`.
///
/// # Safety
/// `hp[..*hl]` must be initialized and `*hl < hp.len()`.
#[inline(always)]
unsafe fn push_4ary<T: Copy + Ord>(hp: &mut [MaybeUninit<T>], hl: &mut usize, v: T) {
    let mut i = *hl;
    debug_assert!(i < hp.len());
    *hl += 1;
    // SAFETY: caller guarantees `hp[..*hl - 1]` is initialized and `i < hp.len()`.
    // For every `i > 0`, `par = (i - 1) >> 2 < i`, so `par` is initialized and in bounds.
    unsafe {
        while i > 0 {
            let par = (i - 1) >> 2;
            let up = hp.get_unchecked(par).assume_init();
            if up <= v {
                break;
            }
            hp.get_unchecked_mut(i).write(up);
            i = par;
        }
        hp.get_unchecked_mut(i).write(v);
    }
}

/// 4-ary min-heap pop from `hp[..*hl]`.
///
/// # Safety
/// `*hl > 0` and `hp[..*hl]` must be initialized.
#[inline(always)]
unsafe fn pop_4ary<T: Copy + Ord>(hp: &mut [MaybeUninit<T>], hl: &mut usize) -> T {
    // SAFETY: caller guarantees `*hl > 0` and `hp[..*hl]` is initialized; when `len > 0`,
    // `hp[..len]` remains initialized and `0 < len`.
    unsafe {
        let top = hp.get_unchecked(0).assume_init();
        *hl -= 1;
        let len = *hl;
        if len > 0 {
            let v = hp.get_unchecked(len).assume_init();
            sift_down_4ary(hp, len, 0, v);
        }
        top
    }
}

/// `Bpe::heap_impl_wide`'s per-symbol arrays, uninitialized: token, next and previous symbol, and the
/// merge with the next symbol.
type HeapLists<'a> = (
    &'a mut [MaybeUninit<u32>],
    &'a mut [MaybeUninit<u32>],
    &'a mut [MaybeUninit<u32>],
    &'a mut [MaybeUninit<u64>],
);

const LONG_BLOOM_WORDS: usize = 256; // 2 KiB L1-resident filter for `>= 16 B` vocab lookup

#[inline(always)]
fn long_bloom_pos(p: &[u8]) -> (usize, u64) {
    debug_assert!(p.len() >= 16);
    // SAFETY: `p.len() >= 16` guarantees `0..8` and `p.len() - 8..p.len()` lie within `p`.
    let (a, b) = unsafe {
        let ptr = p.as_ptr();
        (
            u64::from_le((ptr as *const u64).read_unaligned()),
            u64::from_le((ptr.add(p.len() - 8) as *const u64).read_unaligned()),
        )
    };
    let h = (a ^ b.rotate_left(29) ^ ((p.len() as u64) << 48)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let h = h ^ (h >> 32);
    let w = (h >> (64 - LONG_BLOOM_WORDS.trailing_zeros())) as usize;
    let m = (1u64 << (h & 63)) | (1u64 << ((h >> 6) & 63));
    (w, m)
}

fn build_long_bloom(long: &FxHashMap<Box<[u8]>, u32>) -> Box<[u64; LONG_BLOOM_WORDS]> {
    let mut bloom = Box::new([0u64; LONG_BLOOM_WORDS]);
    for k in long.keys() {
        if k.len() >= 16 {
            let (w, m) = long_bloom_pos(k);
            bloom[w] |= m;
        }
    }
    bloom
}

pub struct Bpe {
    fast: FastTable,
    long_derived: OnceLock<Option<Box<LongDerived>>>,
    long: FxHashMap<Box<[u8]>, u32>,
    long_bloom: Box<[u64; LONG_BLOOM_WORDS]>,
    max_long_len: usize,
    byte_id: [u32; 256],
    /// 64 KiB (`128 × 128 × u32`) direct LUT for all 2-byte ASCII pieces `(b0 << 7) | b1`:
    /// - `< ASCII2_SPLIT`: exact 1-token result `[v]`
    /// - `== ASCII2_SPLIT`: exact 2-token split `[byte_id[b0], byte_id[b1]]`
    /// - `== ASCII2_FALLBACK`: fallback to `FastTable`/BPE (only for IDs `>= u32::MAX - 1`).
    ///
    /// Built at `Bpe::new` (whole-vocab priority for `ignore_merges = true`) and overwritten in
    /// place by `restrict_to_self_reaching` (exact BPE result for `ignore_merges = false`).
    ascii2: Box<[u32; 16_384]>,
    engine: MergeEngine,
    pub n_pairs: usize,
    simd_cap: crate::SimdCap,
    #[cfg(target_arch = "x86_64")]
    bpe_sse41: bool,
    #[cfg(target_arch = "x86_64")]
    bpe_avx2: bool,
    #[cfg(target_arch = "x86_64")]
    bpe_avx512: bool,
    pub scan_max: usize,
}

impl Bpe {
    fn build_engine_and_validate<V: VocabSource + ?Sized>(
        vocab: &V,
        pairs: &[(u32, u32, u32, u32)],
    ) -> Result<([u32; 256], usize, usize, MergeEngine), String> {
        let mut n_short = 0usize;
        let mut n_long = 0usize;
        let mut byte_id = [u32::MAX; 256];
        for i in 0..vocab.len() {
            let (b, id) = vocab.get(i);
            let len = b.len();
            if len == 0 {
                return Err("empty token".into());
            }
            if len == 1 {
                byte_id[b[0] as usize] = id;
            } else if len <= 15 {
                n_short += 1;
            } else {
                n_long += 1;
            }
        }
        if let Some(b) = byte_id.iter().position(|&x| x == u32::MAX) {
            return Err(format!("byte {b} has no token"));
        }
        let engine = match CompactEngine::try_new_src(vocab, &byte_id, pairs) {
            Some(c) => MergeEngine::Compact(c),
            None => MergeEngine::Wide(WideEngine::new(&byte_id, pairs)),
        };
        Ok((byte_id, n_short, n_long, engine))
    }

    fn finish_bpe<V: VocabSource + ?Sized>(
        vocab: &V,
        byte_id: [u32; 256],
        n_short: usize,
        n_long: usize,
        n_pairs: usize,
        engine: MergeEngine,
        ignore_merges: bool,
    ) -> (Bpe, usize) {
        let mut ascii2: Box<[u32; 16_384]> = vec![ASCII2_SPLIT; 16_384]
            .into_boxed_slice()
            .try_into()
            .expect("ascii2 LUT length is 16384");
        fill_ascii2_bpe(&mut ascii2, &engine);
        #[cfg(target_arch = "x86_64")]
        let (bpe_sse41, bpe_avx2, bpe_avx512) = (
            std::arch::is_x86_feature_detected!("sse4.1"),
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx2"),
        );
        let scan_max = std::env::var("RTOK_SCAN_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(SCAN_MAX)
            .clamp(2, SCAN_CAP);

        if ignore_merges {
            let mut long: FxHashMap<Box<[u8]>, u32> =
                FxHashMap::with_capacity_and_hasher(n_long, Default::default());
            let mut max_long_len = 0usize;
            for i in 0..vocab.len() {
                let (b, id) = vocab.get(i);
                let len = b.len();
                if len == 2 && (b[0] | b[1]) < 0x80 {
                    ascii2[((b[0] as usize) << 7) | (b[1] as usize)] = encode_ascii2_single(id);
                } else if len >= 16 {
                    max_long_len = max_long_len.max(len);
                    long.insert(b.to_vec().into_boxed_slice(), id);
                }
            }
            let long_bloom = build_long_bloom(&long);
            let fast = FastTable::from_vocab_src(vocab, n_short);
            return (
                Bpe {
                    fast,
                    long_derived: OnceLock::new(),
                    long,
                    long_bloom,
                    max_long_len,
                    byte_id,
                    ascii2,
                    engine,
                    n_pairs,
                    simd_cap: crate::SimdCap::Native,
                    #[cfg(target_arch = "x86_64")]
                    bpe_sse41,
                    #[cfg(target_arch = "x86_64")]
                    bpe_avx2,
                    #[cfg(target_arch = "x86_64")]
                    bpe_avx512,
                    scan_max,
                },
                0,
            );
        }

        // `ignore_merges == false`: check self-reaching BEFORE allocating `FastTable` so we build
        // `FastTable` and `long` exactly once (avoiding the 2× 16 MiB `FastTable` + `keep` Vec
        // spike on models like Qwen3.8). `bpe_any` only uses `byte_id` and `engine`.
        let mut bpe = Bpe {
            fast: FastTable::alloc_empty(64, FAST_OVERFLOW_WORDS),
            long_derived: OnceLock::new(),
            long: FxHashMap::with_capacity_and_hasher(n_long, Default::default()),
            long_bloom: Box::new([0u64; LONG_BLOOM_WORDS]),
            max_long_len: 0,
            byte_id,
            ascii2,
            engine,
            n_pairs,
            simd_cap: crate::SimdCap::Native,
            #[cfg(target_arch = "x86_64")]
            bpe_sse41,
            #[cfg(target_arch = "x86_64")]
            bpe_avx2,
            #[cfg(target_arch = "x86_64")]
            bpe_avx512,
            scan_max,
        };
        let mut drop_short: FxHashMap<(u64, u64), Vec<u32>> = FxHashMap::default();
        let mut drop_long: Vec<Box<[u8]>> = Vec::new();
        let mut out = Vec::new();
        for i in 0..vocab.len() {
            let (b, id) = vocab.get(i);
            let len = b.len();
            if len < 2 {
                continue;
            }
            out.clear();
            bpe.bpe_any(b, &mut out);
            if out.len() != 1 || out[0] != id {
                if len <= 15 {
                    drop_short.insert(key15_any_slice(b), out.clone());
                } else {
                    drop_long.push(b.to_vec().into_boxed_slice());
                }
            } else if len <= 15 {
                if !drop_short.is_empty() {
                    drop_short.remove(&key15_any_slice(b));
                }
            } else {
                bpe.long.insert(b.to_vec().into_boxed_slice(), id);
            }
        }
        let dropped = drop_short.len() + drop_long.len();
        for b in drop_long {
            bpe.long.remove(&b[..]);
        }
        bpe.max_long_len = bpe.long.keys().map(|k| k.len()).max().unwrap_or(0);
        bpe.long_bloom = build_long_bloom(&bpe.long);
        bpe.fast = FastTable::from_vocab_src_filtered(vocab, n_short, &drop_short);
        (bpe, dropped)
    }

    /// `vocab`: (bytes, id) of every base token; `pairs`: (left, right, rank, merged).
    pub fn new(vocab: &[(Vec<u8>, u32)], pairs: &[(u32, u32, u32, u32)]) -> Result<Bpe, String> {
        let (byte_id, n_short, n_long, engine) = Self::build_engine_and_validate(vocab, pairs)?;
        let (bpe, _) = Self::finish_bpe(vocab, byte_id, n_short, n_long, pairs.len(), engine, true);
        Ok(bpe)
    }

    /// Construct a `Bpe` directly from a contiguous vocabulary arena, taking `pairs` by value so
    /// the merge list is freed immediately after engine construction and before allocating
    /// `FastTable` (and building `FastTable` only once when `ignore_merges == false`).
    pub(crate) fn new_from_arena<V: VocabSource + ?Sized>(
        vocab: &V,
        pairs: Vec<(u32, u32, u32, u32)>,
        ignore_merges: bool,
    ) -> Result<(Bpe, usize), String> {
        let n_pairs = pairs.len();
        let (byte_id, n_short, n_long, engine) = Self::build_engine_and_validate(vocab, &pairs)?;
        drop(pairs);
        Ok(Self::finish_bpe(
            vocab,
            byte_id,
            n_short,
            n_long,
            n_pairs,
            engine,
            ignore_merges,
        ))
    }

    /// Construct a `Bpe` directly from a `TiktokenArena`, building `FastTable` and `long` ONCE
    /// (also enforcing duplicate-byte rejection) and probing `FastTable` directly to synthesize
    /// all tiktoken merge pairs — eliminating the separate `short7`/`short15` hash tables and
    /// double-hashing of all 162K short tokens during `from_tiktoken`.
    pub(crate) fn new_from_tiktoken_arena(
        arena: &crate::kimi::TiktokenArena,
    ) -> Result<Bpe, String> {
        let nb = arena.len();
        let mut n_short = 0usize;
        let mut n_long = 0usize;
        for r in 0..nb {
            let len = (arena.offsets[r + 1] - arena.offsets[r]) as usize;
            if (2..=15).contains(&len) {
                n_short += 1;
            } else if len >= 16 {
                n_long += 1;
            }
        }

        let min_slots = n_short.saturating_mul(3) / 2 + 16;
        let n_lines = min_slots.div_ceil(2).next_power_of_two().max(64);
        let mut fast = FastTable::alloc_empty(n_lines, FAST_OVERFLOW_WORDS);
        let mut byte_id = [u32::MAX; 256];
        let mut pair2_rank = vec![u32::MAX; 65_536];
        let mut long: FxHashMap<Box<[u8]>, u32> =
            FxHashMap::with_capacity_and_hasher(n_long, Default::default());
        let mut max_long_len = 0usize;
        let mut n_static = 0usize;
        let mut seen_empty = false;

        for r in 0..nb {
            let start = arena.offsets[r] as usize;
            let end = arena.offsets[r + 1] as usize;
            let len = end - start;
            let ru = r as u32;
            if len == 0 {
                if seen_empty {
                    return Err("duplicate token bytes in tiktoken.model".into());
                }
                seen_empty = true;
            } else if len == 1 {
                let slot = &mut byte_id[arena.bytes[start] as usize];
                if *slot != u32::MAX {
                    return Err("duplicate token bytes in tiktoken.model".into());
                }
                *slot = ru;
            } else if len <= 15 {
                let (lo, hi) = key15_any_at(&arena.bytes, start, len);
                if len == 2 {
                    let slot = &mut pair2_rank[(lo as u16) as usize];
                    if *slot != u32::MAX {
                        return Err("duplicate token bytes in tiktoken.model".into());
                    }
                    *slot = ru;
                }
                if !fast.insert_static_mut(lo, hi, ru) {
                    return Err("duplicate token bytes in tiktoken.model".into());
                }
                n_static += 1;
            } else {
                let b = &arena.bytes[start..end];
                max_long_len = max_long_len.max(len);
                if long.insert(b.to_vec().into_boxed_slice(), ru).is_some() {
                    return Err("duplicate token bytes in tiktoken.model".into());
                }
            }
        }
        if seen_empty {
            return Err("empty token".into());
        }
        if let Some(b) = byte_id.iter().position(|&x| x == u32::MAX) {
            return Err(format!("byte {b} has no token"));
        }
        fast.finalize_caps(n_static);
        let long_bloom = build_long_bloom(&long);

        #[inline(always)]
        fn lookup_u128(
            raw: u128,
            len: usize,
            byte_id: &[u32; 256],
            pair2_rank: &[u32],
            fast: &mut FastTable,
        ) -> Option<u32> {
            if len == 1 {
                Some(byte_id[(raw & 0xFF) as usize])
            } else if len == 2 {
                let v = pair2_rank[(raw as u16) as usize];
                (v != u32::MAX).then_some(v)
            } else {
                let lo = raw as u64;
                let hi = ((raw >> 64) as u64) | ((len as u64) << 56);
                fast.lookup_static_mut_ref(lo, hi)
            }
        }

        #[inline(always)]
        fn lookup_slice(
            s: &[u8],
            byte_id: &[u32; 256],
            pair2_rank: &[u32],
            fast: &mut FastTable,
            long: &FxHashMap<Box<[u8]>, u32>,
            long_bloom: &[u64; LONG_BLOOM_WORDS],
            max_long_len: usize,
        ) -> Option<u32> {
            let len = s.len();
            if len == 1 {
                Some(byte_id[s[0] as usize])
            } else if len == 2 {
                let v = pair2_rank[(s[0] as usize) | ((s[1] as usize) << 8)];
                (v != u32::MAX).then_some(v)
            } else if len <= 15 {
                let (lo, hi) = key15_any_slice(s);
                fast.lookup_static_mut_ref(lo, hi)
            } else if len <= max_long_len {
                let (bw, bm) = long_bloom_pos(s);
                if (long_bloom[bw] & bm) == bm {
                    long.get(s).copied()
                } else {
                    None
                }
            } else {
                None
            }
        }

        // Synthesize all tiktoken merges directly from `fast`/`pair2_rank`/`byte_id`/`long`.
        let mut pairs = Vec::with_capacity(nb.saturating_mul(2));
        for r in 0..nb {
            let start = arena.offsets[r] as usize;
            let end = arena.offsets[r + 1] as usize;
            let len = end - start;
            if len < 2 {
                continue;
            }
            let ru = r as u32;
            if len <= 15 {
                let (lo, hi) = key15_any_at(&arena.bytes, start, len);
                let raw = (lo as u128) | (((hi & 0x00FF_FFFF_FFFF_FFFF) as u128) << 64);
                for k in 1..len {
                    let rk = len - k;
                    let shift = k * 8;
                    let raw_l = raw & ((1u128 << shift) - 1);
                    let raw_r = raw >> shift;
                    // Probe the longer side first so non-matching splits reject in 1 probe.
                    if k >= rk {
                        if let Some(l) = lookup_u128(raw_l, k, &byte_id, &pair2_rank, &mut fast)
                            && let Some(rr) =
                                lookup_u128(raw_r, rk, &byte_id, &pair2_rank, &mut fast)
                        {
                            pairs.push((l, rr, ru, ru));
                        }
                    } else if let Some(rr) =
                        lookup_u128(raw_r, rk, &byte_id, &pair2_rank, &mut fast)
                        && let Some(l) = lookup_u128(raw_l, k, &byte_id, &pair2_rank, &mut fast)
                    {
                        pairs.push((l, rr, ru, ru));
                    }
                }
            } else {
                let b = &arena.bytes[start..end];
                for k in 1..len {
                    let rk = len - k;
                    if k >= rk {
                        if let Some(l) = lookup_slice(
                            &b[..k],
                            &byte_id,
                            &pair2_rank,
                            &mut fast,
                            &long,
                            &long_bloom,
                            max_long_len,
                        ) && let Some(rr) = lookup_slice(
                            &b[k..],
                            &byte_id,
                            &pair2_rank,
                            &mut fast,
                            &long,
                            &long_bloom,
                            max_long_len,
                        ) {
                            pairs.push((l, rr, ru, ru));
                        }
                    } else if let Some(rr) = lookup_slice(
                        &b[k..],
                        &byte_id,
                        &pair2_rank,
                        &mut fast,
                        &long,
                        &long_bloom,
                        max_long_len,
                    ) && let Some(l) = lookup_slice(
                        &b[..k],
                        &byte_id,
                        &pair2_rank,
                        &mut fast,
                        &long,
                        &long_bloom,
                        max_long_len,
                    ) {
                        pairs.push((l, rr, ru, ru));
                    }
                }
            }
        }

        let n_pairs = pairs.len();
        let engine = match CompactEngine::try_new_src(arena, &byte_id, &pairs) {
            Some(c) => MergeEngine::Compact(c),
            None => MergeEngine::Wide(WideEngine::new(&byte_id, &pairs)),
        };
        drop(pairs);

        let mut ascii2: Box<[u32; 16_384]> = vec![ASCII2_SPLIT; 16_384]
            .into_boxed_slice()
            .try_into()
            .expect("ascii2 LUT length is 16384");
        fill_ascii2_bpe(&mut ascii2, &engine);
        for b0 in 0..128usize {
            let row = b0 << 7;
            for b1 in 0..128usize {
                let id = pair2_rank[b0 | (b1 << 8)];
                if id != u32::MAX {
                    ascii2[row | b1] = encode_ascii2_single(id);
                }
            }
        }
        drop(pair2_rank);

        Ok(Bpe {
            fast,
            long_derived: OnceLock::new(),
            long,
            long_bloom,
            max_long_len,
            byte_id,
            ascii2,
            engine,
            n_pairs,
            simd_cap: crate::SimdCap::Native,
            #[cfg(target_arch = "x86_64")]
            bpe_sse41: std::arch::is_x86_feature_detected!("sse4.1"),
            #[cfg(target_arch = "x86_64")]
            bpe_avx2: std::arch::is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "x86_64")]
            bpe_avx512: std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx2"),
            scan_max: std::env::var("RTOK_SCAN_MAX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(SCAN_MAX)
                .clamp(2, SCAN_CAP),
        })
    }

    pub fn set_simd_cap(&mut self, cap: crate::SimdCap) {
        self.simd_cap = cap;
    }

    /// Lightweight `Copy` home-line probe view over `FastTable` for register-resident batch loops.
    #[inline(always)]
    pub fn home_probe(&self) -> HomeProbe<'_> {
        self.fast.home_probe()
    }

    /// Single-byte token ID table (`byte -> id`, every entry `< u32::MAX`).
    #[inline(always)]
    pub fn byte_id(&self) -> &[u32; 256] {
        &self.byte_id
    }

    /// 64 KiB (`128 × 128 × u32`) direct LUT for all 2-byte ASCII pieces `(b0 << 7) | b1`:
    /// - `< ASCII2_SPLIT`: 1-token `[v]`
    /// - `== ASCII2_SPLIT`: 2-token `[byte_id[b0], byte_id[b1]]`
    /// - `== ASCII2_FALLBACK`: fallback to `FastTable`/BPE (only for IDs `>= u32::MAX - 1`).
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn ascii2(&self) -> &[u32; 16_384] {
        &self.ascii2
    }

    /// Keep the whole-piece shortcut only for entries whose BPE reproduces them (needed when the reference
    /// always runs BPE, i.e. `ignore_merges` is false). Dropped `2..=15 B` vocab entries have their
    /// exact BPE expansions pre-seeded into `FastTable` as derived entries at load time so models like
    /// Qwen3.8 never re-merge them at runtime. Returns the number of entries dropped.
    pub fn restrict_to_self_reaching(&mut self, vocab: &[(Vec<u8>, u32)]) -> usize {
        self.restrict_to_self_reaching_arena(vocab)
    }

    pub(crate) fn restrict_to_self_reaching_arena<V: VocabSource + ?Sized>(
        &mut self,
        vocab: &V,
    ) -> usize {
        let mut drop_short: FxHashMap<(u64, u64), Vec<u32>> = FxHashMap::default();
        let mut drop_long: Vec<Box<[u8]>> = Vec::new();
        let mut n_short = 0usize;
        let mut out = Vec::new();
        for i in 0..vocab.len() {
            let (b, id) = vocab.get(i);
            let len = b.len();
            if len < 2 {
                continue;
            }
            if len <= 15 {
                n_short += 1;
            }
            out.clear();
            self.bpe_any(b, &mut out);
            if out.len() != 1 || out[0] != id {
                if len <= 15 {
                    drop_short.insert(key15_any_slice(b), out.clone());
                } else {
                    drop_long.push(b.to_vec().into_boxed_slice());
                }
            } else if !drop_short.is_empty() && len <= 15 {
                drop_short.remove(&key15_any_slice(b));
            }
        }
        let n = drop_short.len() + drop_long.len();
        if !drop_short.is_empty() {
            // Release the old 8–16 MiB `FastTable` BEFORE allocating its replacement.
            self.fast = FastTable::alloc_empty(64, FAST_OVERFLOW_WORDS);
            self.fast = FastTable::from_vocab_src_filtered(vocab, n_short, &drop_short);
        } else {
            self.fast.clear_derived_if_dirty();
        }
        if !drop_long.is_empty() {
            for b in drop_long {
                self.long.remove(&b[..]);
            }
            self.max_long_len = self.long.keys().map(|k| k.len()).max().unwrap_or(0);
            self.long_bloom = build_long_bloom(&self.long);
        }
        // Rebuild 2-byte ASCII LUT in place from exact BPE merges (dropping any non-self-reaching
        // 2-byte vocab shortcut) and reset lazy LongDerived so no stale entry can survive.
        fill_ascii2_bpe(&mut self.ascii2, &self.engine);
        self.long_derived = OnceLock::new();
        n
    }

    /// Order-isomorphic merge priority and merged token ID for `(a, b)`:
    /// `(priority << 32) | merged_id`, or [`NO_MERGE`] when `(a, b)` does not merge.
    ///
    /// The upper 32 bits preserve the exact strict total order of input merge ranks
    /// (`priority(x) < priority(y) <=> rank(x) < rank(y)`), though when `merged_id` is
    /// strictly monotonic with rank (`CompactEngine` ID-as-rank mode), `priority` equals
    /// `merged_id` rather than the raw input rank.
    #[inline(always)]
    pub fn pair(&self, a: u32, b: u32) -> u64 {
        match &self.engine {
            MergeEngine::Compact(c) => c.pair_u64(a, b),
            MergeEngine::Wide(w) => w.pair_u64(a, b),
        }
    }

    /// Whole-piece lookup of `s[i..e]` (no BPE).
    #[inline(always)]
    pub fn lookup_at(&self, s: &[u8], i: usize, e: usize) -> Option<u32> {
        let len = e.checked_sub(i).expect("slice index starts after end");
        if len <= 15 {
            if len <= 1 {
                return if len == 1 {
                    Some(self.byte_id[s[i] as usize])
                } else {
                    None
                };
            }
            let (lo, hi) = key15_any_at(s, i, len);
            self.fast.lookup_static(lo, hi)
        } else if len <= self.max_long_len {
            let piece = &s[i..e];
            let (bw, bm) = long_bloom_pos(piece);
            // SAFETY: `bw < LONG_BLOOM_WORDS == self.long_bloom.len()`.
            if (unsafe { *self.long_bloom.get_unchecked(bw) } & bm) == bm {
                self.long.get(piece).copied()
            } else {
                None
            }
        } else {
            None
        }
    }

    pub fn lookup(&self, p: &[u8]) -> Option<u32> {
        self.lookup_at(p, 0, p.len())
    }

    /// Encode the piece `s[i..e]`.
    #[inline(always)]
    pub fn encode_piece_at(&self, s: &[u8], i: usize, e: usize, out: &mut Vec<u32>) {
        let len = e.checked_sub(i).expect("slice index starts after end");
        if len <= 2 {
            if len == 1 {
                out.push(self.byte_id[s[i] as usize]);
                return;
            }
            if len == 0 {
                return;
            }
            let b0 = s[i];
            let b1 = s[i + 1];
            if (b0 | b1) < 0x80 {
                // SAFETY: `(b0 | b1) < 0x80` guarantees `((b0 << 7) | b1) < 16384`.
                let v = unsafe {
                    *self
                        .ascii2
                        .get_unchecked(((b0 as usize) << 7) | (b1 as usize))
                };
                if v < ASCII2_SPLIT {
                    out.push(v);
                    return;
                }
                if v == ASCII2_SPLIT {
                    // SAFETY: `b0, b1 < 128 < 256`.
                    unsafe {
                        push_2(
                            out,
                            *self.byte_id.get_unchecked(b0 as usize),
                            *self.byte_id.get_unchecked(b1 as usize),
                        );
                    }
                    return;
                }
            }
        }
        if len <= 15 {
            let (lo, hi) = key15_any_at(s, i, len);
            let h = hash_key15(lo, hi);
            let home = (h >> self.fast.shift) as usize;
            let probe = self.fast.probe_and_push_at(lo, hi, home, out);
            if probe == FastProbe::Hit {
                return;
            }
            self.encode_miss_short_at(lo, hi, home, probe, &s[i..e], out);
            return;
        }
        self.encode_long_piece(&s[i..e], out);
    }

    /// Cold fallback after `HomeProbe::probe_home_idx_ptr` returned `None`: probes the hopscotch
    /// chain directly into `dst` without re-loading `s[a..b]` or re-hashing `(key_lo, key_hi)`.
    ///
    /// # Safety
    /// - `home < self.fast.lines.len()`, `key_hi >= (2 << 56)`, `(key_hi >> 60) == 0`.
    /// - `dst` is valid for writes of at least 4 `u32`s (`16` bytes).
    #[inline(always)]
    pub(crate) unsafe fn probe_short_fallback_ptr(
        &self,
        key_lo: u64,
        key_hi: u64,
        home: usize,
        dst: *mut u32,
    ) -> ShortFallbackOutcome {
        // SAFETY: caller upholds `FastTable::probe_fallback_ptr` preconditions.
        unsafe { self.fast.probe_fallback_ptr(key_lo, key_hi, home, dst) }
    }

    #[inline(always)]
    pub(crate) fn push_short_overflow(&self, off: usize, n: usize, out: &mut Vec<u32>) {
        self.fast.push_overflow(off, n, out);
    }

    #[inline(always)]
    pub(crate) fn encode_miss_short_with_idx(
        &self,
        key_lo: u64,
        key_hi: u64,
        home: usize,
        has_space: bool,
        piece: &[u8],
        out: &mut Vec<u32>,
    ) {
        let probe = if has_space {
            FastProbe::MissHasSpace
        } else {
            FastProbe::MissFull
        };
        self.encode_miss_short_at(key_lo, key_hi, home, probe, piece, out);
    }

    /// Cold fallback after `HomeProbe::probe_home_idx_ptr` returned `None` (hop-chain hit,
    /// `>= 5`-token overflow hit, or true `2..=15 B` miss requiring BPE + derived insertion).
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn encode_short_fallback_idx(
        &self,
        key_lo: u64,
        key_hi: u64,
        home: usize,
        piece: &[u8],
        out: &mut Vec<u32>,
    ) {
        let probe = self.fast.probe_and_push_at(key_lo, key_hi, home, out);
        if probe == FastProbe::Hit {
            return;
        }
        self.encode_miss_short_at(key_lo, key_hi, home, probe, piece, out);
    }

    #[inline(never)]
    fn encode_long_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.len() <= self.max_long_len {
            let (bw, bm) = long_bloom_pos(piece);
            // SAFETY: `bw < LONG_BLOOM_WORDS == self.long_bloom.len()`.
            if (unsafe { *self.long_bloom.get_unchecked(bw) } & bm) == bm
                && let Some(&id) = self.long.get(piece)
            {
                out.push(id);
                return;
            }
        }
        self.encode_miss_long(piece, out);
    }

    #[inline(never)]
    fn encode_miss_short_at(
        &self,
        key_lo: u64,
        key_hi: u64,
        home: usize,
        probe: FastProbe,
        piece: &[u8],
        out: &mut Vec<u32>,
    ) {
        let start = out.len();
        self.bpe_any(piece, out);
        // 2- and 3-byte misses run unrolled inline `bpe_any` in 1–2 L2 `byte_pair` lookups
        // (~2–6 ns), and zero-merge pieces (`n_ids == piece.len()`) exit on the first byte_pair
        // scan (~5 ns). Skipping them avoids filling derived slots with short random fragments.
        if probe == FastProbe::MissHasSpace && piece.len() >= 4 {
            let ids = &out[start..];
            let n_ids = ids.len();
            if (1..=15).contains(&n_ids) && n_ids < piece.len() {
                self.fast.insert_derived_at(key_lo, key_hi, home, ids);
            }
        }
    }

    #[inline(never)]
    fn encode_miss_long(&self, piece: &[u8], out: &mut Vec<u32>) {
        let len = piece.len();
        if len > LONG_DERIVED_MAX_BYTES {
            self.bpe_any(piece, out);
            return;
        }
        let h = hash_long_piece(piece);
        if let Some(Some(ld)) = self.long_derived.get() {
            let probe = ld.get_and_push(h, piece, out);
            if probe == LongProbe::Hit {
                return;
            }
            let start = out.len();
            self.bpe_any(piece, out);
            if probe == LongProbe::MissHasSpace {
                let ids = &out[start..];
                if !ids.is_empty() {
                    ld.insert(h, piece, ids);
                }
            }
            return;
        }
        let start = out.len();
        self.bpe_any(piece, out);
        let ids = &out[start..];
        if !ids.is_empty()
            && let Some(ld) = self.long_derived.get_or_init(LongDerived::new).as_deref()
        {
            ld.insert(h, piece, ids);
        }
    }

    #[inline]
    pub fn bpe_any(&self, p: &[u8], out: &mut Vec<u32>) {
        let n = p.len();
        if n <= 1 {
            if n == 1 {
                out.push(self.byte_id[p[0] as usize]);
            }
            return;
        }
        if let MergeEngine::Compact(c) = &self.engine {
            if n == 2 {
                // SAFETY: `n == 2` guarantees `p[0]` and `p[1]` are in bounds; `byte_pair` has 65,536 entries.
                let r = unsafe {
                    *c.byte_pair.get_unchecked(
                        ((*p.get_unchecked(0) as usize) << 8) | *p.get_unchecked(1) as usize,
                    )
                };
                if r == NO_RANK_U32 {
                    // SAFETY: `n == 2` and `byte_id` has 256 entries.
                    unsafe {
                        push_2(
                            out,
                            *self.byte_id.get_unchecked(*p.get_unchecked(0) as usize),
                            *self.byte_id.get_unchecked(*p.get_unchecked(1) as usize),
                        );
                    }
                } else {
                    out.push(c.merged_of_shifted(r));
                }
                return;
            }
            if n == 3 {
                // SAFETY: `n == 3` guarantees `p[0..3]` are in bounds; `byte_pair` has 65,536 entries.
                unsafe {
                    let (b0, b1, b2) = (
                        *p.get_unchecked(0) as usize,
                        *p.get_unchecked(1) as usize,
                        *p.get_unchecked(2) as usize,
                    );
                    let r0 = *c.byte_pair.get_unchecked((b0 << 8) | b1);
                    let r1 = *c.byte_pair.get_unchecked((b1 << 8) | b2);
                    if (r0 & r1) == NO_RANK_U32 {
                        push_3(
                            out,
                            *self.byte_id.get_unchecked(b0),
                            *self.byte_id.get_unchecked(b1),
                            *self.byte_id.get_unchecked(b2),
                        );
                    } else if r0 <= r1 {
                        let m = c.merged_of_shifted(r0);
                        let t2 = *self.byte_id.get_unchecked(b2);
                        let r2 = c.pair_rank(m, t2);
                        if r2 == NO_RANK_U32 {
                            push_2(out, m, t2);
                        } else {
                            out.push(c.merged_of_shifted(r2));
                        }
                    } else {
                        let m = c.merged_of_shifted(r1);
                        let t0 = *self.byte_id.get_unchecked(b0);
                        let r2 = c.pair_rank(t0, m);
                        if r2 == NO_RANK_U32 {
                            push_2(out, t0, m);
                        } else {
                            out.push(c.merged_of_shifted(r2));
                        }
                    }
                }
                return;
            }
            if n == 4 {
                // Fast unrolled 4-byte specialization: 0 stack arrays, instant exit on 0-merge pieces.
                // SAFETY: `n == 4` guarantees `p[0..4]` are in bounds; `byte_pair` has 65,536 entries.
                unsafe {
                    let (b0, b1, b2, b3) = (
                        *p.get_unchecked(0) as usize,
                        *p.get_unchecked(1) as usize,
                        *p.get_unchecked(2) as usize,
                        *p.get_unchecked(3) as usize,
                    );
                    let r0 = *c.byte_pair.get_unchecked((b0 << 8) | b1);
                    let r1 = *c.byte_pair.get_unchecked((b1 << 8) | b2);
                    let r2 = *c.byte_pair.get_unchecked((b2 << 8) | b3);
                    if (r0 & r1 & r2) == NO_RANK_U32 {
                        push_bytes_inline(out, &self.byte_id, p);
                        return;
                    }
                    let (t0, t1, t2, t3) = (
                        *self.byte_id.get_unchecked(b0),
                        *self.byte_id.get_unchecked(b1),
                        *self.byte_id.get_unchecked(b2),
                        *self.byte_id.get_unchecked(b3),
                    );
                    let (a, b, d, ra, rb) = if r0 <= r1 && r0 <= r2 {
                        let m = c.merged_of_shifted(r0);
                        (m, t2, t3, c.pair_rank(m, t2), r2)
                    } else if r1 <= r2 {
                        let m = c.merged_of_shifted(r1);
                        (t0, m, t3, c.pair_rank(t0, m), c.pair_rank(m, t3))
                    } else {
                        let m = c.merged_of_shifted(r2);
                        (t0, t1, m, r0, c.pair_rank(t1, m))
                    };
                    if (ra & rb) == NO_RANK_U32 {
                        push_3(out, a, b, d);
                    } else if ra <= rb {
                        let m = c.merged_of_shifted(ra);
                        let r_last = c.pair_rank(m, d);
                        if r_last == NO_RANK_U32 {
                            push_2(out, m, d);
                        } else {
                            out.push(c.merged_of_shifted(r_last));
                        }
                    } else {
                        let m = c.merged_of_shifted(rb);
                        let r_last = c.pair_rank(a, m);
                        if r_last == NO_RANK_U32 {
                            push_2(out, a, m);
                        } else {
                            out.push(c.merged_of_shifted(r_last));
                        }
                    }
                }
                return;
            }
            if !c.ascii_premerge.is_empty() {
                match classify_piece(p) {
                    PieceKind::AllAscii => {
                        if n <= 32 {
                            self.bpe_ascii_short(c, p, out);
                        } else {
                            self.bpe_compact_premerge(c, p, out);
                        }
                        return;
                    }
                    PieceKind::HasPremerge => {
                        self.bpe_compact_premerge(c, p, out);
                        return;
                    }
                    PieceKind::RawBytesOnly => {}
                }
            }
        }
        if n <= self.scan_max {
            self.bpe_scan(p, out)
        } else {
            self.bpe_heap(p, out)
        }
    }

    /// Dedicated branchless ASCII pre-merge + round-0 pair lookup + zero-shift 32-bit bitmask
    /// merge for pure-ASCII misses (`5 <= n <= 32`), avoiding intermediate segment copies.
    fn bpe_ascii_short(&self, c: &CompactEngine, p: &[u8], out: &mut Vec<u32>) {
        let n = p.len();
        debug_assert!((5..=32).contains(&n) && !c.ascii_premerge.is_empty());

        let mut ids_m = [const { MaybeUninit::<u32>::uninit() }; 32];
        let mut raw_b_m = [const { MaybeUninit::<u8>::uninit() }; 32];
        let mut key_box = AlignedKey32([const { MaybeUninit::<u32>::uninit() }; 48]);
        let key_ptr = key_box.0.as_mut_ptr() as *mut u32;
        let ids_ptr = ids_m.as_mut_ptr() as *mut u32;
        let raw_b_ptr = raw_b_m.as_mut_ptr() as *mut u8;

        // Pass 1: branchless ASCII bigram collapse (`cmov` on `ok`, zero 50/50 risk-check mispredicts).
        let mut ns = 0usize;
        let mut i = 0usize;
        let mut byte_mask = 0u32;
        while i + 1 < n {
            // SAFETY: `i + 1 < n <= 32`, `p` is pure ASCII (`< 128`), `ascii_premerge` has `128 * 128`
            // entries, and `ns <= i < 32`.
            unsafe {
                let b0 = *p.get_unchecked(i) as usize;
                let b1 = *p.get_unchecked(i + 1) as usize;
                let entry = *c.ascii_premerge.get_unchecked((b0 << 7) | b1);
                let lbit = if i > 0 {
                    *ASCII_LBIT.get_unchecked(*p.get_unchecked(i - 1) as usize)
                } else {
                    0
                };
                let rbit = if i + 2 < n {
                    *ASCII_RBIT.get_unchecked(*p.get_unchecked(i + 2) as usize)
                } else {
                    0
                };
                let ok = (entry & (PM_KIND_MASK | lbit | rbit)) == PM_1TOK;
                let sym = if ok {
                    (entry & PM_TOK_MASK) as u32
                } else {
                    *self.byte_id.get_unchecked(b0)
                };
                ids_ptr.add(ns).write(sym);
                raw_b_ptr.add(ns).write(b0 as u8);
                byte_mask |= (!ok as u32) << ns;
                ns += 1;
                i += 1 + (ok as usize);
            }
        }
        if i < n {
            // SAFETY: `i == n - 1 < 32` and `ns <= i < 32`.
            unsafe {
                let b0 = *p.get_unchecked(i);
                ids_ptr
                    .add(ns)
                    .write(*self.byte_id.get_unchecked(b0 as usize));
                raw_b_ptr.add(ns).write(b0);
                byte_mask |= 1u32 << ns;
                ns += 1;
            }
        }

        // SAFETY: `ids_m[..ns]` and `raw_b_m[..ns]` are initialized (`3 <= ns <= n <= 32`).
        let ids = unsafe { std::slice::from_raw_parts_mut(ids_ptr, ns) };

        // Pass 2: round-0 pair lookup using 1-load `byte_pair` for adjacent raw bytes and `pair_rank` otherwise.
        let m = ns - 1;
        let mut active = 0u32;
        let mut best = NO_RANK_U32;
        let adj_bytes = byte_mask & (byte_mask >> 1);
        for k in 0..m {
            // SAFETY: `k + 1 < ns <= 32 < 48`; `byte_pair` has 65,536 entries.
            unsafe {
                let r = if ((adj_bytes >> k) & 1) != 0 {
                    *c.byte_pair.get_unchecked(
                        ((*raw_b_ptr.add(k) as usize) << 8) | (*raw_b_ptr.add(k + 1) as usize),
                    )
                } else {
                    c.pair_rank(*ids.get_unchecked(k), *ids.get_unchecked(k + 1))
                };
                let packed = r | (k as u32);
                key_ptr.add(k).write(packed);
                if r != NO_RANK_U32 {
                    active |= 1u32 << k;
                    if packed < best {
                        best = packed;
                    }
                }
            }
        }
        if active == 0 {
            push_slice_inline(out, ids);
            return;
        }
        if ns == 3 {
            let m_tok = c.merged_of_shifted(best);
            if (best & 0xFF) == 0 {
                let d = ids[2];
                let r2 = c.pair_rank(m_tok, d);
                if r2 == NO_RANK_U32 {
                    push_2(out, m_tok, d);
                } else {
                    out.push(c.merged_of_shifted(r2));
                }
            } else {
                let a = ids[0];
                let r2 = c.pair_rank(a, m_tok);
                if r2 == NO_RANK_U32 {
                    push_2(out, a, m_tok);
                } else {
                    out.push(c.merged_of_shifted(r2));
                }
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if ns <= 12 {
            self.run_bitmask_merge_impl::<ScalarKeyMin>(c, ids, &mut key_box, active, best, out);
            return;
        }
        self.run_bitmask_merge(c, ids, &mut key_box, active, best, out);
    }

    /// Out-of-line segment flush for `seg_len >= 2` so `bpe_compact_premerge`'s hot loop stays
    /// compact and L1i-resident (never inlining `finish_compact_seg` at every push site).
    ///
    /// # Safety
    /// When `seg_vec.is_empty()`, `seg_buf[..seg_len]` must be initialized (`seg_len <= COMPACT_HEAP_STACK`).
    #[inline(never)]
    unsafe fn flush_compact_seg_multi(
        &self,
        c: &CompactEngine,
        seg_buf: &mut [MaybeUninit<u32>; COMPACT_HEAP_STACK],
        seg_vec: &mut Vec<u32>,
        seg_len: usize,
        out: &mut Vec<u32>,
    ) {
        if seg_vec.is_empty() {
            // SAFETY: caller guarantees `seg_buf[..seg_len]` is initialized and `<= COMPACT_HEAP_STACK`.
            let s = unsafe {
                std::slice::from_raw_parts_mut(seg_buf.as_mut_ptr() as *mut u32, seg_len)
            };
            self.finish_compact_seg(c, s, out);
        } else {
            self.finish_compact_seg(c, seg_vec, out);
            seg_vec.clear();
        }
    }

    /// Single-pass exact neighbor-byte-guarded pre-merge (ASCII bigrams + 3-byte CJK + 2-byte UTF-8)
    /// with exact-safe CJK / 2-byte UTF-8 boundary cutting (64 KiB blocked pair Bloom + transitive
    /// walls) that shatters long CJK/multibyte runs into 1–3 symbol segments before BPE.
    fn bpe_compact_premerge(&self, c: &CompactEngine, p: &[u8], out: &mut Vec<u32>) {
        let n = p.len();
        debug_assert!(n >= 4 && !c.ascii_premerge.is_empty());
        let mut seg_buf = [const { MaybeUninit::<u32>::uninit() }; COMPACT_HEAP_STACK];
        let mut seg_vec: Vec<u32> = Vec::new();
        let mut seg_len = 0usize;
        let mut prev_tok = 0u32;
        let mut prev_bc = 0u16;
        let has_bloom = !c.cjk_pair_bloom.is_empty();

        macro_rules! flush_seg {
            () => {{
                if seg_len == 1 {
                    out.push(prev_tok);
                } else if seg_len > 1 {
                    self.flush_compact_seg_multi(c, &mut seg_buf, &mut seg_vec, seg_len, out);
                }
                seg_len = 0;
            }};
        }

        macro_rules! push_sym_raw {
            ($tok:expr) => {{
                let tok: u32 = $tok;
                if seg_vec.is_empty() && seg_len < COMPACT_HEAP_STACK {
                    // SAFETY: `seg_len < COMPACT_HEAP_STACK == seg_buf.len()`.
                    seg_buf.get_unchecked_mut(seg_len).write(tok);
                    seg_len += 1;
                } else {
                    if seg_vec.is_empty() {
                        seg_vec.reserve(COMPACT_HEAP_STACK * 2);
                        // SAFETY: all `COMPACT_HEAP_STACK` slots of `seg_buf` are initialized.
                        let s = std::slice::from_raw_parts(
                            seg_buf.as_ptr() as *const u32,
                            COMPACT_HEAP_STACK,
                        );
                        seg_vec.extend_from_slice(s);
                    }
                    seg_vec.push(tok);
                    seg_len += 1;
                }
            }};
        }

        macro_rules! push_sym {
            ($tok:expr) => {{
                let tok: u32 = $tok;
                if prev_bc != 0 {
                    // Transition from CJK/2-byte `PM_1TOK` to ASCII/raw byte: cut on transitive wall.
                    if ((c.wall_flags(prev_tok) & WALL_TR_NO_RIGHT)
                        | (c.wall_flags(tok) & WALL_TR_NO_LEFT))
                        != 0
                    {
                        flush_seg!();
                    }
                    prev_bc = 0;
                }
                push_sym_raw!(tok);
                prev_tok = tok;
            }};
        }

        macro_rules! push_bound {
            ($tok:expr, $bc:expr) => {{
                let tok: u32 = $tok;
                let bc: u16 = $bc;
                if seg_len > 0 {
                    let cut = if prev_bc != 0 && has_bloom {
                        let (w, m) = cjk_bloom_pos(prev_bc, bc);
                        // SAFETY: `has_bloom` guarantees `c.cjk_pair_bloom.len() == CJK_BLOOM_WORDS > w`.
                        (*c.cjk_pair_bloom.get_unchecked(w) & m) != m
                    } else {
                        ((c.wall_flags(prev_tok) & WALL_TR_NO_RIGHT)
                            | (c.wall_flags(tok) & WALL_TR_NO_LEFT))
                            != 0
                    };
                    if cut {
                        flush_seg!();
                    }
                }
                push_sym_raw!(tok);
                prev_tok = tok;
                prev_bc = bc;
            }};
        }

        let mut i = 0usize;
        while i < n {
            // SAFETY: `i < n == p.len()`; all `p[i - 1]`, `p[i + 1..=i + 3]` accesses are guarded
            // against `0` and `n`, and premerge tables have exact fixed lengths.
            unsafe {
                let b0 = *p.get_unchecked(i);
                if b0 < 0x80 {
                    if i + 1 < n {
                        let b1 = *p.get_unchecked(i + 1);
                        if b1 < 0x80 {
                            let entry = *c
                                .ascii_premerge
                                .get_unchecked(((b0 as usize) << 7) | (b1 as usize));
                            if entry != PM_NONE {
                                let lbit = if i > 0 {
                                    *ASCII_LBIT.get_unchecked(*p.get_unchecked(i - 1) as usize)
                                } else {
                                    0
                                };
                                let rbit = if i + 2 < n {
                                    *ASCII_RBIT.get_unchecked(*p.get_unchecked(i + 2) as usize)
                                } else {
                                    0
                                };
                                if (entry & (lbit | rbit)) == 0 {
                                    push_sym!((entry & PM_TOK_MASK) as u32);
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                    }
                    push_sym!(*self.byte_id.get_unchecked(b0 as usize));
                    i += 1;
                } else if b0.wrapping_sub(0xE4) < 6 && i + 2 < n {
                    let b1 = *p.get_unchecked(i + 1);
                    let b2 = *p.get_unchecked(i + 2);
                    if ((b1 ^ 0x80) | (b2 ^ 0x80)) < 0x40 {
                        let cp = (((b0 & 0x0F) as usize) << 12)
                            | (((b1 ^ 0x80) as usize) << 6)
                            | ((b2 ^ 0x80) as usize);
                        let idx = cp.wrapping_sub(CJK_BASE);
                        let lbit = if i > 0 {
                            *CJK_LBIT.get_unchecked(*p.get_unchecked(i - 1) as usize)
                        } else {
                            0
                        };
                        if idx < CJK_LEN {
                            let entry = *c.cjk_premerge.get_unchecked(idx);
                            if entry != PM_NONE {
                                let rbit = if i + 3 < n {
                                    *CJK_RBIT.get_unchecked(*p.get_unchecked(i + 3) as usize)
                                } else {
                                    0
                                };
                                let kind_and_risk = entry & (PM_KIND_MASK | lbit | rbit);
                                if kind_and_risk == PM_1TOK {
                                    push_bound!((entry & PM_TOK_MASK) as u32, cp as u16);
                                    i += 3;
                                    continue;
                                }
                                if kind_and_risk == PM_2AB {
                                    push_sym!((entry & PM_TOK_MASK) as u32);
                                    push_sym!(*self.byte_id.get_unchecked(b2 as usize));
                                    i += 3;
                                    continue;
                                }
                            }
                        }
                        // Fallback: recover `[b0, b1] -> t01` even when `PM_1TOK` was blocked by `rbit`.
                        let fb = *c
                            .cjk_2ab_fallback
                            .get_unchecked((((b0 - 0xE4) as usize) << 6) | ((b1 ^ 0x80) as usize));
                        if (fb & (PM_KIND_MASK | lbit)) == PM_2AB {
                            push_sym!((fb & PM_TOK_MASK) as u32);
                            push_sym!(*self.byte_id.get_unchecked(b2 as usize));
                            i += 3;
                            continue;
                        }
                        push_sym!(*self.byte_id.get_unchecked(b0 as usize));
                        push_sym!(*self.byte_id.get_unchecked(b1 as usize));
                        push_sym!(*self.byte_id.get_unchecked(b2 as usize));
                        i += 3;
                        continue;
                    }
                    push_sym!(*self.byte_id.get_unchecked(b0 as usize));
                    i += 1;
                } else if b0.wrapping_sub(UTF8_2B_BASE as u8) < UTF8_2B_LEADS as u8 && i + 1 < n {
                    let b1 = *p.get_unchecked(i + 1);
                    if (b1 ^ 0x80) < 0x40 {
                        let entry = *c.utf8_premerge2.get_unchecked(
                            (((b0 as usize) - UTF8_2B_BASE) << 6) | ((b1 ^ 0x80) as usize),
                        );
                        if entry != PM_NONE {
                            let lbit = if i > 0 {
                                *CJK_LBIT.get_unchecked(*p.get_unchecked(i - 1) as usize)
                            } else {
                                0
                            };
                            let rbit = if i + 2 < n {
                                *CJK_RBIT.get_unchecked(*p.get_unchecked(i + 2) as usize)
                            } else {
                                0
                            };
                            if (entry & (lbit | rbit)) == 0 {
                                let cp = (((b0 & 0x1F) as u16) << 6) | ((b1 ^ 0x80) as u16);
                                push_bound!((entry & PM_TOK_MASK) as u32, cp);
                                i += 2;
                                continue;
                            }
                        }
                    }
                    push_sym!(*self.byte_id.get_unchecked(b0 as usize));
                    i += 1;
                } else {
                    if i + 2 < n
                        && let Some((pidx, cp)) =
                            cjk_punct_index(b0, *p.get_unchecked(i + 1), *p.get_unchecked(i + 2))
                    {
                        let entry = *c.cjk_punct_premerge.get_unchecked(pidx);
                        if entry != PM_NONE {
                            let lbit = if i > 0 {
                                *CJK_LBIT.get_unchecked(*p.get_unchecked(i - 1) as usize)
                            } else {
                                0
                            };
                            let rbit = if i + 3 < n {
                                *CJK_RBIT.get_unchecked(*p.get_unchecked(i + 3) as usize)
                            } else {
                                0
                            };
                            if (entry & (lbit | rbit)) == 0 {
                                push_bound!((entry & PM_TOK_MASK) as u32, cp);
                                i += 3;
                                continue;
                            }
                        }
                    }
                    push_sym!(*self.byte_id.get_unchecked(b0 as usize));
                    i += 1;
                }
            }
        }

        if seg_len == n {
            // No pre-merge fired and no cut occurred: use direct `byte_pair` round-0 path.
            if n <= 32 {
                self.bpe_bitmask_bytes(c, p, out);
            } else {
                self.bpe_heap(p, out);
            }
            return;
        }
        if seg_len == 1 {
            out.push(prev_tok);
        } else if seg_len > 1 {
            // SAFETY: `seg_buf[..seg_len]` is initialized when `seg_vec.is_empty()`.
            unsafe {
                self.flush_compact_seg_multi(c, &mut seg_buf, &mut seg_vec, seg_len, out);
            }
        }
    }

    #[inline(always)]
    fn finish_compact_seg(&self, c: &CompactEngine, seg: &mut [u32], out: &mut Vec<u32>) {
        let len = seg.len();
        match len {
            0 => {}
            1 => out.push(seg[0]),
            2 => {
                let (a, b) = (seg[0], seg[1]);
                let r = c.pair_rank(a, b);
                if r == NO_RANK_U32 {
                    push_2(out, a, b);
                } else {
                    out.push(c.merged_of_shifted(r));
                }
            }
            3 => {
                let (a, b, d) = (seg[0], seg[1], seg[2]);
                let r0 = c.pair_rank(a, b);
                let r1 = c.pair_rank(b, d);
                if (r0 & r1) == NO_RANK_U32 {
                    push_3(out, a, b, d);
                } else if r0 <= r1 {
                    let m = c.merged_of_shifted(r0);
                    let r2 = c.pair_rank(m, d);
                    if r2 == NO_RANK_U32 {
                        push_2(out, m, d);
                    } else {
                        out.push(c.merged_of_shifted(r2));
                    }
                } else {
                    let m = c.merged_of_shifted(r1);
                    let r2 = c.pair_rank(a, m);
                    if r2 == NO_RANK_U32 {
                        push_2(out, a, m);
                    } else {
                        out.push(c.merged_of_shifted(r2));
                    }
                }
            }
            4 => {
                let (t0, t1, t2, t3) = (seg[0], seg[1], seg[2], seg[3]);
                let r0 = c.pair_rank(t0, t1);
                let r1 = c.pair_rank(t1, t2);
                let r2 = c.pair_rank(t2, t3);
                if (r0 & r1 & r2) == NO_RANK_U32 {
                    push_slice_inline(out, seg);
                } else {
                    let (a, b, d, ra, rb) = if r0 <= r1 && r0 <= r2 {
                        let m = c.merged_of_shifted(r0);
                        (m, t2, t3, c.pair_rank(m, t2), r2)
                    } else if r1 <= r2 {
                        let m = c.merged_of_shifted(r1);
                        (t0, m, t3, c.pair_rank(t0, m), c.pair_rank(m, t3))
                    } else {
                        let m = c.merged_of_shifted(r2);
                        (t0, t1, m, r0, c.pair_rank(t1, m))
                    };
                    if (ra & rb) == NO_RANK_U32 {
                        push_3(out, a, b, d);
                    } else if ra <= rb {
                        let m = c.merged_of_shifted(ra);
                        let r_last = c.pair_rank(m, d);
                        if r_last == NO_RANK_U32 {
                            push_2(out, m, d);
                        } else {
                            out.push(c.merged_of_shifted(r_last));
                        }
                    } else {
                        let m = c.merged_of_shifted(rb);
                        let r_last = c.pair_rank(a, m);
                        if r_last == NO_RANK_U32 {
                            push_2(out, a, m);
                        } else {
                            out.push(c.merged_of_shifted(r_last));
                        }
                    }
                }
            }
            _ if len <= 32 => self.bpe_bitmask_syms(c, seg, out),
            _ if len <= COMPACT_HEAP_STACK => self.heap_syms_compact_stack(c, seg, out),
            _ => self.heap_syms_compact_vec(c, seg, out),
        }
    }

    #[inline(always)]
    fn run_bitmask_merge(
        &self,
        c: &CompactEngine,
        ids: &mut [u32],
        key_box: &mut AlignedKey32,
        active: u32,
        best: u32,
        out: &mut Vec<u32>,
    ) {
        match self.simd_cap {
            crate::SimdCap::Scalar => {
                self.run_bitmask_merge_impl::<ScalarKeyMin>(c, ids, key_box, active, best, out)
            }
            crate::SimdCap::Bits128 => {
                #[cfg(target_arch = "x86_64")]
                if ids.len() > 12 && self.bpe_sse41 {
                    // SAFETY: `self.bpe_sse41` was set only after `sse4.1` detection.
                    return unsafe {
                        self.run_bitmask_merge_sse128(c, ids, key_box, active, best, out)
                    };
                }
                #[cfg(target_arch = "aarch64")]
                {
                    self.run_bitmask_merge_impl::<NeonKeyMin>(c, ids, key_box, active, best, out)
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    self.run_bitmask_merge_impl::<ScalarKeyMin>(c, ids, key_box, active, best, out)
                }
            }
            crate::SimdCap::Native => {
                #[cfg(target_arch = "x86_64")]
                if ids.len() > 16 {
                    if self.bpe_avx512 {
                        // SAFETY: `self.bpe_avx512` was set only after `avx512f` + `avx2` detection.
                        return unsafe {
                            self.run_bitmask_merge_avx512(c, ids, key_box, active, best, out)
                        };
                    }
                    if self.bpe_avx2 {
                        // SAFETY: `self.bpe_avx2` was set only after `avx2` detection.
                        return unsafe {
                            self.run_bitmask_merge_avx2(c, ids, key_box, active, best, out)
                        };
                    }
                    if self.bpe_sse41 {
                        // SAFETY: `self.bpe_sse41` was set only after `sse4.1` detection.
                        return unsafe {
                            self.run_bitmask_merge_sse128(c, ids, key_box, active, best, out)
                        };
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    self.run_bitmask_merge_impl::<NeonKeyMin>(c, ids, key_box, active, best, out)
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    self.run_bitmask_merge_impl::<ScalarKeyMin>(c, ids, key_box, active, best, out)
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.1")]
    unsafe fn run_bitmask_merge_sse128(
        &self,
        c: &CompactEngine,
        ids: &mut [u32],
        key_box: &mut AlignedKey32,
        active: u32,
        best: u32,
        out: &mut Vec<u32>,
    ) {
        self.run_bitmask_merge_impl::<Sse128KeyMin>(c, ids, key_box, active, best, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn run_bitmask_merge_avx2(
        &self,
        c: &CompactEngine,
        ids: &mut [u32],
        key_box: &mut AlignedKey32,
        active: u32,
        best: u32,
        out: &mut Vec<u32>,
    ) {
        self.run_bitmask_merge_impl::<Avx2KeyMin>(c, ids, key_box, active, best, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn run_bitmask_merge_avx512(
        &self,
        c: &CompactEngine,
        ids: &mut [u32],
        key_box: &mut AlignedKey32,
        active: u32,
        best: u32,
        out: &mut Vec<u32>,
    ) {
        self.run_bitmask_merge_impl::<Avx512KeyMin>(c, ids, key_box, active, best, out);
    }

    /// Zero-shift O(1) 32-bit `starts`/`active` bitmask BPE merge loop (`3 <= ids.len() <= 32`):
    /// unlinks merged symbols in 1 register XOR without shifting `ids` or `key`, and skips the
    /// min-rank scan entirely when `0`, `1`, or `2` live mergeable pairs remain.
    #[inline(always)]
    fn run_bitmask_merge_impl<M: MinKeyU32>(
        &self,
        c: &CompactEngine,
        ids: &mut [u32],
        key_box: &mut AlignedKey32,
        mut active: u32,
        mut best: u32,
        out: &mut Vec<u32>,
    ) {
        let ns = ids.len();
        debug_assert!((3..=32).contains(&ns) && active != 0 && best != NO_RANK_U32);
        let m = ns - 1;
        let key_ptr = key_box.0.as_mut_ptr() as *mut u32;
        // SAFETY: `m <= 31` and `M::PAD <= 16`, so `m + M::PAD <= 47 < 48 == key_box.0.len()`.
        unsafe { M::pad_tail(key_ptr, m) };
        // SAFETY: `key_box.0[..m]` was initialized by caller and `key_box.0[m..m + M::PAD]` above.
        let key = unsafe { std::slice::from_raw_parts_mut(key_ptr, m + M::PAD) };
        let mut starts: u32 = u32::MAX >> (32 - ns);

        loop {
            let pos = (best & 0xFF) as usize;
            let above = starts & (!1u32 << pos);
            debug_assert!(above != 0);
            let r = above.trailing_zeros() as usize;
            let new = c.merged_of_shifted(best);
            // SAFETY: `pos < r < ns <= ids.len()` and `r <= m < key.len()`.
            unsafe {
                *ids.get_unchecked_mut(pos) = new;
                *key.get_unchecked_mut(r) = NO_RANK_U32;
            }
            starts ^= 1u32 << r;
            let above_r = above ^ (1u32 << r);
            active &= !(1u32 << r);

            if above_r != 0 {
                let rn = above_r.trailing_zeros() as usize;
                // SAFETY: `rn < ns <= ids.len()` and `pos < m < key.len()`.
                let wr = unsafe { c.pair_rank(new, *ids.get_unchecked(rn)) };
                // SAFETY: `pos < m < key.len()`.
                unsafe { *key.get_unchecked_mut(pos) = wr | (pos as u32) };
                active = (active & !(1u32 << pos)) | (((wr != NO_RANK_U32) as u32) << pos);
            } else {
                // SAFETY: `pos < m < key.len()`.
                unsafe { *key.get_unchecked_mut(pos) = NO_RANK_U32 };
                active &= !(1u32 << pos);
            }

            let below = starts & ((1u32 << pos) - 1);
            if below != 0 {
                let l = (31 - below.leading_zeros()) as usize;
                // SAFETY: `l < pos < m < key.len()` and `l < ns <= ids.len()`.
                let wl = unsafe { c.pair_rank(*ids.get_unchecked(l), new) };
                // SAFETY: `l < m < key.len()`.
                unsafe { *key.get_unchecked_mut(l) = wl | (l as u32) };
                active = (active & !(1u32 << l)) | (((wl != NO_RANK_U32) as u32) << l);
            }

            if active == 0 {
                break;
            }
            let rest = active & (active - 1);
            if rest == 0 {
                // SAFETY: every set bit in `active` is `< m < key.len()`.
                best = unsafe { *key.get_unchecked(active.trailing_zeros() as usize) };
            } else if (rest & (rest - 1)) == 0 {
                // SAFETY: both set bits are `< m < key.len()`.
                let a0 = unsafe { *key.get_unchecked(active.trailing_zeros() as usize) };
                let a1 = unsafe { *key.get_unchecked(rest.trailing_zeros() as usize) };
                best = if a0 < a1 { a0 } else { a1 };
            } else {
                let lo = (active.trailing_zeros() as usize) & !(M::PAD - 1);
                let hi = (32 - active.leading_zeros()) as usize;
                // SAFETY: `lo < hi <= m`, `lo` is `M::PAD`-aligned, and `key[..m + M::PAD]` is initialized.
                best = unsafe { M::min_key(key.as_ptr(), lo, hi) };
            }
        }

        let live = starts.count_ones() as usize;
        out.reserve(live);
        let old = out.len();
        let dst = out.as_mut_ptr();
        let mut bits = starts;
        let mut w = 0usize;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            // SAFETY: `i < ns <= ids.len()` and `w < live <= out.capacity() - old`.
            unsafe {
                dst.add(old + w).write(*ids.get_unchecked(i));
            }
            w += 1;
        }
        debug_assert_eq!(w, live);
        // SAFETY: exactly `live` elements were written at `dst[old..old + live]`.
        unsafe {
            out.set_len(old + live);
        }
    }

    /// Zero-shift bitmask BPE over pre-merged `ids` (`5 <= ids.len() <= 32`) with two-pass MLP
    /// prefetch on round-0 cold lookups when `ids.len() >= 8`.
    fn bpe_bitmask_syms(&self, c: &CompactEngine, ids: &mut [u32], out: &mut Vec<u32>) {
        let ns = ids.len();
        debug_assert!((5..=32).contains(&ns));
        let mut key_box = AlignedKey32([const { MaybeUninit::<u32>::uninit() }; 48]);
        let key_ptr = key_box.0.as_mut_ptr() as *mut u32;

        let m = ns - 1;
        let mut active = 0u32;
        let mut best = NO_RANK_U32;
        if m < 7 {
            for k in 0..m {
                // SAFETY: `k + 1 < ns == ids.len() <= 32 < 48`.
                unsafe {
                    let r = c.pair_rank(*ids.get_unchecked(k), *ids.get_unchecked(k + 1));
                    let packed = r | (k as u32);
                    key_ptr.add(k).write(packed);
                    if r != NO_RANK_U32 {
                        active |= 1u32 << k;
                        if packed < best {
                            best = packed;
                        }
                    }
                }
            }
        } else {
            let mut cand_k = [const { MaybeUninit::<u8>::uninit() }; 32];
            let mut cand_key_hi = [const { MaybeUninit::<u64>::uninit() }; 32];
            let mut cand_slot = [const { MaybeUninit::<usize>::uninit() }; 32];
            let mut n_cand = 0usize;
            for k in 0..m {
                // SAFETY: `k + 1 < ns <= 32` and `n_cand <= k < 32`.
                unsafe {
                    let a = *ids.get_unchecked(k);
                    let b = *ids.get_unchecked(k + 1);
                    if let Some(r) = c.hot_pair_if(a, b) {
                        let packed = r | (k as u32);
                        key_ptr.add(k).write(packed);
                        if r != NO_RANK_U32 {
                            active |= 1u32 << k;
                            if packed < best {
                                best = packed;
                            }
                        }
                    } else {
                        key_ptr.add(k).write(NO_RANK_U32);
                        let key = ((a as u64) << 20) | (b as u64);
                        let h = compact_hash(key);
                        if c.merges.bloom_may_contain(h) {
                            let slot = (h >> c.merges.shift) as usize;
                            prefetch_read(c.merges.slots.as_ptr().add(slot));
                            cand_k.get_unchecked_mut(n_cand).write(k as u8);
                            cand_key_hi.get_unchecked_mut(n_cand).write(key << 23);
                            cand_slot.get_unchecked_mut(n_cand).write(slot);
                            n_cand += 1;
                        }
                    }
                }
            }
            for j in 0..n_cand {
                // SAFETY: `j < n_cand <= m < 32`, so `cand_*[j]` are initialized and `k < m`.
                unsafe {
                    let r = c.merges.probe_from(
                        cand_key_hi.get_unchecked(j).assume_init(),
                        cand_slot.get_unchecked(j).assume_init(),
                    );
                    if r != NO_RANK_U32 {
                        let k = cand_k.get_unchecked(j).assume_init() as usize;
                        let packed = r | (k as u32);
                        key_ptr.add(k).write(packed);
                        active |= 1u32 << k;
                        if packed < best {
                            best = packed;
                        }
                    }
                }
            }
        }
        if active == 0 {
            push_slice_inline(out, ids);
            return;
        }
        self.run_bitmask_merge(c, ids, &mut key_box, active, best, out);
    }

    /// Zero-shift bitmask BPE directly from raw bytes (`2 <= p.len() <= 32`) using `byte_pair` on round 0.
    fn bpe_bitmask_bytes(&self, c: &CompactEngine, p: &[u8], out: &mut Vec<u32>) {
        let n = p.len();
        debug_assert!((2..=32).contains(&n));
        if n == 2 {
            // SAFETY: `n == 2` guarantees `p[0]` and `p[1]` are in bounds; `byte_pair` has 65,536 entries.
            let r = unsafe {
                *c.byte_pair.get_unchecked(
                    ((*p.get_unchecked(0) as usize) << 8) | *p.get_unchecked(1) as usize,
                )
            };
            if r == NO_RANK_U32 {
                push_bytes_inline(out, &self.byte_id, p);
            } else {
                out.push(c.merged_of_shifted(r));
            }
            return;
        }
        let mut ids_m = [const { MaybeUninit::<u32>::uninit() }; 32];
        let mut key_box = AlignedKey32([const { MaybeUninit::<u32>::uninit() }; 48]);
        let key_ptr = key_box.0.as_mut_ptr() as *mut u32;
        let ids_ptr = ids_m.as_mut_ptr() as *mut u32;

        let m = n - 1;
        let mut active = 0u32;
        let mut best = NO_RANK_U32;
        for k in 0..m {
            // SAFETY: `k + 1 < n <= 32 < 48`; `byte_pair` has 65,536 entries.
            unsafe {
                let r = *c.byte_pair.get_unchecked(
                    ((*p.get_unchecked(k) as usize) << 8) | *p.get_unchecked(k + 1) as usize,
                );
                let packed = r | (k as u32);
                key_ptr.add(k).write(packed);
                if r != NO_RANK_U32 {
                    active |= 1u32 << k;
                    if packed < best {
                        best = packed;
                    }
                }
            }
        }
        if active == 0 {
            push_bytes_inline(out, &self.byte_id, p);
            return;
        }
        for k in 0..n {
            // SAFETY: `k < n <= 32`.
            unsafe {
                ids_ptr
                    .add(k)
                    .write(*self.byte_id.get_unchecked(*p.get_unchecked(k) as usize));
            }
        }
        // SAFETY: `ids_m[..n]` is initialized above.
        let ids = unsafe { std::slice::from_raw_parts_mut(ids_ptr, n) };
        self.run_bitmask_merge(c, ids, &mut key_box, active, best, out);
    }

    /// Compact 4-ary `u32` stack heap directly over pre-merged `ids` (`len <= 255`).
    #[inline(never)]
    fn heap_syms_compact_stack(&self, c: &CompactEngine, ids: &mut [u32], out: &mut Vec<u32>) {
        const NONE: u8 = u8::MAX;
        let n = ids.len();
        debug_assert!((2..=COMPACT_HEAP_STACK).contains(&n));

        let mut rk_m = [const { MaybeUninit::<u32>::uninit() }; COMPACT_HEAP_STACK];
        let mut hp_m = [const { MaybeUninit::<u32>::uninit() }; COMPACT_HEAP_STACK * 2];
        let mut hl = 0usize;

        let mut cand_k = [const { MaybeUninit::<u8>::uninit() }; COMPACT_HEAP_STACK];
        let mut cand_key_hi = [const { MaybeUninit::<u64>::uninit() }; COMPACT_HEAP_STACK];
        let mut cand_slot = [const { MaybeUninit::<usize>::uninit() }; COMPACT_HEAP_STACK];
        let mut n_cand = 0usize;
        for k in 0..n - 1 {
            // SAFETY: `k + 1 < n <= COMPACT_HEAP_STACK == rk_m.len()`; `n_cand <= k < COMPACT_HEAP_STACK`.
            unsafe {
                let a = *ids.get_unchecked(k);
                let b = *ids.get_unchecked(k + 1);
                if let Some(v) = c.hot_pair_if(a, b) {
                    rk_m.get_unchecked_mut(k).write(v);
                    if v != NO_RANK_U32 {
                        hp_m.get_unchecked_mut(hl).write(v | (k as u32));
                        hl += 1;
                    }
                } else {
                    rk_m.get_unchecked_mut(k).write(NO_RANK_U32);
                    let key = ((a as u64) << 20) | (b as u64);
                    let h = compact_hash(key);
                    if c.merges.bloom_may_contain(h) {
                        let slot = (h >> c.merges.shift) as usize;
                        prefetch_read(c.merges.slots.as_ptr().add(slot));
                        cand_k.get_unchecked_mut(n_cand).write(k as u8);
                        cand_key_hi.get_unchecked_mut(n_cand).write(key << 23);
                        cand_slot.get_unchecked_mut(n_cand).write(slot);
                        n_cand += 1;
                    }
                }
            }
        }
        for j in 0..n_cand {
            // SAFETY: `j < n_cand < n <= COMPACT_HEAP_STACK`; `hl < n - 1 < hp_m.len()`.
            unsafe {
                let v = c.merges.probe_from(
                    cand_key_hi.get_unchecked(j).assume_init(),
                    cand_slot.get_unchecked(j).assume_init(),
                );
                if v != NO_RANK_U32 {
                    let k = cand_k.get_unchecked(j).assume_init() as usize;
                    rk_m.get_unchecked_mut(k).write(v);
                    hp_m.get_unchecked_mut(hl).write(v | (k as u32));
                    hl += 1;
                }
            }
        }
        if hl == 0 {
            push_slice_inline(out, ids);
            return;
        }
        // SAFETY: `2 <= n <= COMPACT_HEAP_STACK == rk_m.len()`.
        unsafe { rk_m.get_unchecked_mut(n - 1).write(NO_RANK_U32) };

        let mut nx_m = [const { MaybeUninit::<u8>::uninit() }; COMPACT_HEAP_STACK];
        let mut pv_m = [const { MaybeUninit::<u8>::uninit() }; COMPACT_HEAP_STACK];
        for k in 0..n {
            // SAFETY: `k < n <= COMPACT_HEAP_STACK`.
            unsafe {
                nx_m.get_unchecked_mut(k)
                    .write(if k + 1 < n { (k + 1) as u8 } else { NONE });
                pv_m.get_unchecked_mut(k)
                    .write(if k > 0 { (k - 1) as u8 } else { NONE });
            }
        }

        // SAFETY: `nx_m`, `pv_m`, and `rk_m` are initialized over `0..n`.
        let (nx, pv, rk) = unsafe {
            (
                std::slice::from_raw_parts_mut(nx_m.as_mut_ptr() as *mut u8, n),
                std::slice::from_raw_parts_mut(pv_m.as_mut_ptr() as *mut u8, n),
                std::slice::from_raw_parts_mut(rk_m.as_mut_ptr() as *mut u32, n),
            )
        };

        if hl > 1 {
            for i in (0..=((hl - 2) >> 2)).rev() {
                // SAFETY: `hp_m[..hl]` is initialized and `i <= (hl - 2) / 4 < hl`.
                unsafe {
                    let v = hp_m.get_unchecked(i).assume_init();
                    sift_down_4ary(&mut hp_m, hl, i, v);
                }
            }
        }

        let mut live = n;
        while hl > 0 {
            // SAFETY: `hl > 0` and `hp_m[..hl]` is initialized.
            let top = unsafe { pop_4ary(&mut hp_m, &mut hl) };
            let pos = (top & 0xFF) as usize;
            let r_sh = top & !0xFF;
            // SAFETY: every pushed `pos` is `< n`; stale entries are skipped by exact rank check.
            unsafe {
                if *rk.get_unchecked(pos) != r_sh {
                    continue;
                }
                let r = *nx.get_unchecked(pos) as usize;
                let new = c.merged_of_shifted(r_sh);
                *ids.get_unchecked_mut(pos) = new;
                *rk.get_unchecked_mut(r) = NO_RANK_U32;
                let nr = *nx.get_unchecked(r);
                *nx.get_unchecked_mut(pos) = nr;
                if nr != NONE {
                    *pv.get_unchecked_mut(nr as usize) = pos as u8;
                }
                live -= 1;
                let q = *pv.get_unchecked(pos);
                let nw = c.wall_flags(new);
                let wl = if q != NONE && (nw & WALL_TR_NO_LEFT) == 0 {
                    c.pair_rank(*ids.get_unchecked(q as usize), new)
                } else {
                    NO_RANK_U32
                };
                let wr = if nr != NONE && (nw & WALL_TR_NO_RIGHT) == 0 {
                    c.pair_rank(new, *ids.get_unchecked(nr as usize))
                } else {
                    NO_RANK_U32
                };
                if q != NONE {
                    *rk.get_unchecked_mut(q as usize) = wl;
                    if wl != NO_RANK_U32 {
                        push_4ary(&mut hp_m, &mut hl, wl | (q as u32));
                    }
                }
                *rk.get_unchecked_mut(pos) = wr;
                if wr != NO_RANK_U32 {
                    push_4ary(&mut hp_m, &mut hl, wr | (pos as u32));
                }
            }
        }

        out.reserve(live);
        let old_len = out.len();
        let dst = out.as_mut_ptr();
        let mut written = 0usize;
        let mut k = 0u8;
        while k != NONE {
            // SAFETY: node `0` is always live and `nx` links exactly `live` distinct indices `< n`.
            unsafe {
                dst.add(old_len + written)
                    .write(*ids.get_unchecked(k as usize));
                k = *nx.get_unchecked(k as usize);
            }
            written += 1;
        }
        debug_assert_eq!(written, live);
        // SAFETY: `written == live` elements were written into reserved capacity.
        unsafe {
            out.set_len(old_len + written);
        }
    }

    /// Compact 4-ary `u32`-rank heap directly over pre-merged `ids` (`len > 255`).
    #[inline(never)]
    fn heap_syms_compact_vec(&self, c: &CompactEngine, ids: &mut [u32], out: &mut Vec<u32>) {
        const NONE: u32 = u32::MAX;
        let n = ids.len();
        assert!(
            n <= u32::MAX as usize,
            "BPE segment length {n} exceeds u32::MAX"
        );
        let mut rk = Vec::<u32>::with_capacity(n);
        let mut hp = Vec::<u64>::with_capacity(n * 2);
        let rk_m = &mut rk.spare_capacity_mut()[..n];
        let hp_m = &mut hp.spare_capacity_mut()[..n * 2];
        let mut hl = 0usize;

        for (k, slot) in rk_m.iter_mut().enumerate().take(n - 1) {
            // SAFETY: `k + 1 < n == ids.len()`.
            let v = unsafe { c.pair_rank(*ids.get_unchecked(k), *ids.get_unchecked(k + 1)) };
            slot.write(v);
            if v != NO_RANK_U32 {
                hp_m[hl].write(((v as u64) << 32) | (k as u64));
                hl += 1;
            }
        }
        if hl == 0 {
            push_slice_inline(out, ids);
            return;
        }
        rk_m[n - 1].write(NO_RANK_U32);

        let mut nx = Vec::<u32>::with_capacity(n);
        let mut pv = Vec::<u32>::with_capacity(n);
        let nx_m = &mut nx.spare_capacity_mut()[..n];
        let pv_m = &mut pv.spare_capacity_mut()[..n];
        for k in 0..n {
            nx_m[k].write(if k + 1 < n { (k + 1) as u32 } else { NONE });
            pv_m[k].write(if k > 0 { (k - 1) as u32 } else { NONE });
        }

        // SAFETY: `nx_m`, `pv_m`, and `rk_m` are initialized over `0..n`.
        let (nx, pv, rk) = unsafe {
            (
                std::slice::from_raw_parts_mut(nx_m.as_mut_ptr() as *mut u32, n),
                std::slice::from_raw_parts_mut(pv_m.as_mut_ptr() as *mut u32, n),
                std::slice::from_raw_parts_mut(rk_m.as_mut_ptr() as *mut u32, n),
            )
        };

        if hl > 1 {
            for i in (0..=((hl - 2) >> 2)).rev() {
                // SAFETY: `hp_m[..hl]` is initialized and `i <= (hl - 2) / 4 < hl`.
                unsafe {
                    let v = hp_m.get_unchecked(i).assume_init();
                    sift_down_4ary(hp_m, hl, i, v);
                }
            }
        }

        let mut live = n;
        while hl > 0 {
            // SAFETY: `hl > 0` and `hp_m[..hl]` is initialized.
            let top = unsafe { pop_4ary(hp_m, &mut hl) };
            let pos = (top & 0xFFFF_FFFF) as usize;
            let r_sh = (top >> 32) as u32;
            // SAFETY: every pushed `pos` is `< n`; live linked indices stay `< n`.
            unsafe {
                if *rk.get_unchecked(pos) != r_sh {
                    continue;
                }
                let r = *nx.get_unchecked(pos) as usize;
                let new = c.merged_of_shifted(r_sh);
                *ids.get_unchecked_mut(pos) = new;
                *rk.get_unchecked_mut(r) = NO_RANK_U32;
                let nr = *nx.get_unchecked(r);
                *nx.get_unchecked_mut(pos) = nr;
                if nr != NONE {
                    *pv.get_unchecked_mut(nr as usize) = pos as u32;
                }
                live -= 1;
                let q = *pv.get_unchecked(pos);
                let nw = c.wall_flags(new);
                let wl = if q != NONE && (nw & WALL_TR_NO_LEFT) == 0 {
                    c.pair_rank(*ids.get_unchecked(q as usize), new)
                } else {
                    NO_RANK_U32
                };
                let wr = if nr != NONE && (nw & WALL_TR_NO_RIGHT) == 0 {
                    c.pair_rank(new, *ids.get_unchecked(nr as usize))
                } else {
                    NO_RANK_U32
                };
                if q != NONE {
                    *rk.get_unchecked_mut(q as usize) = wl;
                    if wl != NO_RANK_U32 {
                        push_4ary(hp_m, &mut hl, ((wl as u64) << 32) | (q as u64));
                    }
                }
                *rk.get_unchecked_mut(pos) = wr;
                if wr != NO_RANK_U32 {
                    push_4ary(hp_m, &mut hl, ((wr as u64) << 32) | (pos as u64));
                }
            }
        }

        out.reserve(live);
        let old_len = out.len();
        let dst = out.as_mut_ptr();
        let mut written = 0usize;
        let mut k = 0u32;
        while k != NONE {
            // SAFETY: node `0` is live and `nx` links `live` indices `< n`.
            unsafe {
                dst.add(old_len + written)
                    .write(*ids.get_unchecked(k as usize));
                k = *nx.get_unchecked(k as usize);
            }
            written += 1;
        }
        debug_assert_eq!(written, live);
        // SAFETY: `written == live` elements written into reserved capacity.
        unsafe {
            out.set_len(old_len + written);
        }
    }

    /// Repeatedly merge the leftmost lowest-rank pair. For `n <= 32` uses the zero-shift 32-bit
    /// `starts`/`active` bitmask engine; for `33..=SCAN_CAP` uses a zero-shift `u8` linked list
    /// with pre-packed `(rank << 8) | pos` keys and SIMD/scalar `MinKeyU32` minimum reduction.
    pub fn bpe_scan(&self, p: &[u8], out: &mut Vec<u32>) {
        let n = p.len();
        if n < 2 {
            if n == 1 {
                out.push(self.byte_id[p[0] as usize]);
            }
            return;
        }
        if n > SCAN_CAP {
            self.bpe_heap(p, out);
            return;
        }
        match &self.engine {
            MergeEngine::Compact(c) => {
                if n <= 32 {
                    self.bpe_bitmask_bytes(c, p, out);
                    return;
                }
                match self.simd_cap {
                    crate::SimdCap::Scalar => {
                        self.bpe_scan_long_compact_impl::<ScalarKeyMin>(c, p, out)
                    }
                    crate::SimdCap::Bits128 => {
                        #[cfg(target_arch = "x86_64")]
                        if self.bpe_sse41 {
                            // SAFETY: `self.bpe_sse41` was set only after `sse4.1` detection.
                            return unsafe { self.bpe_scan_long_compact_sse128(c, p, out) };
                        }
                        #[cfg(target_arch = "aarch64")]
                        {
                            self.bpe_scan_long_compact_impl::<NeonKeyMin>(c, p, out)
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            self.bpe_scan_long_compact_impl::<ScalarKeyMin>(c, p, out)
                        }
                    }
                    crate::SimdCap::Native => {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if self.bpe_avx512 {
                                // SAFETY: `self.bpe_avx512` was set only after `avx512f` + `avx2` detection.
                                return unsafe { self.bpe_scan_long_compact_avx512(c, p, out) };
                            }
                            if self.bpe_avx2 {
                                // SAFETY: `self.bpe_avx2` was set only after `avx2` detection.
                                return unsafe { self.bpe_scan_long_compact_avx2(c, p, out) };
                            }
                            if self.bpe_sse41 {
                                // SAFETY: `self.bpe_sse41` was set only after `sse4.1` detection.
                                return unsafe { self.bpe_scan_long_compact_sse128(c, p, out) };
                            }
                        }
                        #[cfg(target_arch = "aarch64")]
                        {
                            self.bpe_scan_long_compact_impl::<NeonKeyMin>(c, p, out)
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            self.bpe_scan_long_compact_impl::<ScalarKeyMin>(c, p, out)
                        }
                    }
                }
            }
            _ => self.bpe_scan_wide(p, out),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.1")]
    unsafe fn bpe_scan_long_compact_sse128(&self, c: &CompactEngine, p: &[u8], out: &mut Vec<u32>) {
        self.bpe_scan_long_compact_impl::<Sse128KeyMin>(c, p, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn bpe_scan_long_compact_avx2(&self, c: &CompactEngine, p: &[u8], out: &mut Vec<u32>) {
        self.bpe_scan_long_compact_impl::<Avx2KeyMin>(c, p, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn bpe_scan_long_compact_avx512(&self, c: &CompactEngine, p: &[u8], out: &mut Vec<u32>) {
        self.bpe_scan_long_compact_impl::<Avx512KeyMin>(c, p, out);
    }

    /// Zero-shift `u8` linked-list scan for `33 <= p.len() <= SCAN_CAP` when `bpe_scan` is invoked
    /// directly or `scan_max > 32`.
    #[inline(always)]
    fn bpe_scan_long_compact_impl<M: MinKeyU32>(
        &self,
        c: &CompactEngine,
        p: &[u8],
        out: &mut Vec<u32>,
    ) {
        const NONE: u8 = u8::MAX;
        let n = p.len();
        debug_assert!((2..=SCAN_CAP).contains(&n));

        let mut ids_m = [const { MaybeUninit::<u32>::uninit() }; SCAN_CAP];
        let mut nx_m = [const { MaybeUninit::<u8>::uninit() }; SCAN_CAP];
        let mut pv_m = [const { MaybeUninit::<u8>::uninit() }; SCAN_CAP];
        let mut key_box = AlignedKeyCap([const { MaybeUninit::<u32>::uninit() }; SCAN_CAP + 16]);
        let key_ptr = key_box.0.as_mut_ptr() as *mut u32;

        let m = n - 1;
        let mut best = NO_RANK_U32;
        for k in 0..m {
            // SAFETY: `k + 1 < n <= SCAN_CAP < SCAN_CAP + 16`; `byte_pair` has 65,536 entries.
            unsafe {
                let r = *c.byte_pair.get_unchecked(
                    ((*p.get_unchecked(k) as usize) << 8) | *p.get_unchecked(k + 1) as usize,
                );
                let packed = r | (k as u32);
                key_ptr.add(k).write(packed);
                if packed < best {
                    best = packed;
                }
            }
        }
        if best == NO_RANK_U32 {
            push_bytes_inline(out, &self.byte_id, p);
            return;
        }
        // SAFETY: `m <= SCAN_CAP - 1` and `M::PAD <= 16`, so `m + M::PAD <= SCAN_CAP + 16`.
        unsafe { M::pad_tail(key_ptr, m) };
        for k in 0..n {
            // SAFETY: `k < n <= SCAN_CAP`.
            unsafe {
                ids_m
                    .get_unchecked_mut(k)
                    .write(*self.byte_id.get_unchecked(*p.get_unchecked(k) as usize));
                nx_m.get_unchecked_mut(k)
                    .write(if k + 1 < n { (k + 1) as u8 } else { NONE });
                pv_m.get_unchecked_mut(k)
                    .write(if k > 0 { (k - 1) as u8 } else { NONE });
            }
        }
        // SAFETY: `ids_m`, `nx_m`, `pv_m` are initialized on `0..n`, and `key_box.0` on `0..m + M::PAD`.
        let (ids, nx, pv, key) = unsafe {
            (
                std::slice::from_raw_parts_mut(ids_m.as_mut_ptr() as *mut u32, n),
                std::slice::from_raw_parts_mut(nx_m.as_mut_ptr() as *mut u8, n),
                std::slice::from_raw_parts_mut(pv_m.as_mut_ptr() as *mut u8, n),
                std::slice::from_raw_parts_mut(key_ptr, m + M::PAD),
            )
        };

        let mut live = n;
        while best != NO_RANK_U32 {
            let pos = (best & 0xFF) as usize;
            let new = c.merged_of_shifted(best);
            // SAFETY: `pos < m < n`; linked indices `r`, `nr`, `l` are `< n` when `!= NONE`.
            unsafe {
                let r = *nx.get_unchecked(pos) as usize;
                let nr = *nx.get_unchecked(r);
                let l = *pv.get_unchecked(pos);
                *ids.get_unchecked_mut(pos) = new;
                *key.get_unchecked_mut(r) = NO_RANK_U32;
                *nx.get_unchecked_mut(pos) = nr;
                live -= 1;
                if nr != NONE {
                    *pv.get_unchecked_mut(nr as usize) = pos as u8;
                    let wr = c.pair_rank(new, *ids.get_unchecked(nr as usize));
                    *key.get_unchecked_mut(pos) = wr | (pos as u32);
                } else {
                    *key.get_unchecked_mut(pos) = NO_RANK_U32;
                }
                if l != NONE {
                    let wl = c.pair_rank(*ids.get_unchecked(l as usize), new);
                    *key.get_unchecked_mut(l as usize) = wl | (l as u32);
                }
                best = M::min_key(key.as_ptr(), 0, m);
            }
        }

        out.reserve(live);
        let old = out.len();
        let dst = out.as_mut_ptr();
        let mut written = 0usize;
        let mut k = 0u8;
        while k != NONE {
            // SAFETY: node `0` is always live and `nx` links exactly `live` indices `< n`.
            unsafe {
                dst.add(old + written).write(*ids.get_unchecked(k as usize));
                k = *nx.get_unchecked(k as usize);
            }
            written += 1;
        }
        debug_assert_eq!(written, live);
        // SAFETY: `written == live` elements written into reserved capacity.
        unsafe {
            out.set_len(old + written);
        }
    }

    #[cold]
    #[inline(never)]
    fn bpe_scan_wide(&self, p: &[u8], out: &mut Vec<u32>) {
        let mut n = p.len();
        debug_assert!((2..=SCAN_CAP).contains(&n));
        let mut ids_m = [const { MaybeUninit::<u32>::uninit() }; SCAN_CAP];
        let mut pr_m = [const { MaybeUninit::<u64>::uninit() }; SCAN_CAP];
        let (mut best, mut bi) = (NO_MERGE, 0);
        for k in 0..n - 1 {
            let r = match &self.engine {
                MergeEngine::Wide(w) => w.byte_pair[((p[k] as usize) << 8) | p[k + 1] as usize],
                MergeEngine::Compact(c) => {
                    let r_sh = c.byte_pair[((p[k] as usize) << 8) | p[k + 1] as usize];
                    if r_sh == NO_RANK_U32 {
                        NO_MERGE
                    } else {
                        (((r_sh >> 8) as u64) << 32) | (c.merged_of_shifted(r_sh) as u64)
                    }
                }
            };
            pr_m[k].write(r);
            if r < best {
                (best, bi) = (r, k);
            }
        }
        if best == NO_MERGE {
            push_bytes_inline(out, &self.byte_id, p);
            return;
        }
        pr_m[n - 1].write(NO_MERGE);
        for k in 0..n {
            ids_m[k].write(self.byte_id[p[k] as usize]);
        }
        // SAFETY: `ids_m[..n]` and `pr_m[..n]` are initialized above.
        let ids = unsafe { std::slice::from_raw_parts_mut(ids_m.as_mut_ptr() as *mut u32, n) };
        let pr = unsafe { std::slice::from_raw_parts_mut(pr_m.as_mut_ptr() as *mut u64, n) };
        while best != NO_MERGE {
            let new = best as u32;
            let last = n - 1;
            ids[bi] = new;
            let mut k = bi + 1;
            while k < last {
                ids[k] = ids[k + 1];
                pr[k] = pr[k + 1];
                k += 1;
            }
            pr[last - 1] = NO_MERGE;
            n = last;
            if n == 1 {
                break;
            }
            if bi > 0 {
                pr[bi - 1] = self.pair(ids[bi - 1], new);
            }
            if bi + 1 < n {
                pr[bi] = self.pair(new, ids[bi + 1]);
            }
            (best, bi) = min_first_scalar(&pr[..n - 1]);
        }
        push_slice_inline(out, &ids[..n]);
    }

    /// Heap of `(rank, position)`: the same lowest-(rank, position) order as HF's `Word::merge_all`
    /// and tiktoken's `_byte_pair_merge_large`, O(n log n). Stale entries are skipped by re-checking the
    /// pair's rank (equal rank ⇒ the same merged token for HF and tiktoken alike).
    pub fn bpe_heap(&self, p: &[u8], out: &mut Vec<u32>) {
        let n = p.len();
        if n < 2 {
            if n == 1 {
                out.push(self.byte_id[p[0] as usize]);
            }
            return;
        }
        assert!(
            n <= u32::MAX as usize,
            "BPE piece length {n} exceeds u32::MAX"
        );
        match &self.engine {
            MergeEngine::Compact(c) => {
                if n <= COMPACT_HEAP_STACK {
                    self.heap_compact_stack(c, p, out)
                } else {
                    self.heap_compact_vec(c, p, out)
                }
            }
            MergeEngine::Wide(w) => self.bpe_heap_wide(w, p, out),
        }
    }

    /// Compact 4-ary `u32` stack heap for `n <= 255`: ~4.5 KiB total stack frame (vs 11.3 KiB wide).
    /// Heap entries pack `(rank << 8) | (pos as u32)`; `nx`/`pv` are `u8` with `NONE = 255`.
    fn heap_compact_stack(&self, c: &CompactEngine, p: &[u8], out: &mut Vec<u32>) {
        const NONE: u8 = u8::MAX;
        let n = p.len();
        debug_assert!((2..=COMPACT_HEAP_STACK).contains(&n));

        let mut rk_m = [const { MaybeUninit::<u32>::uninit() }; COMPACT_HEAP_STACK];
        let mut hp_m = [const { MaybeUninit::<u32>::uninit() }; COMPACT_HEAP_STACK * 2];
        let mut hl = 0usize;

        for k in 0..n - 1 {
            // SAFETY: `k + 1 < n <= COMPACT_HEAP_STACK == rk_m.len()`; `byte_pair` has 65,536 entries.
            let v = unsafe {
                let v = *c.byte_pair.get_unchecked(
                    ((*p.get_unchecked(k) as usize) << 8) | *p.get_unchecked(k + 1) as usize,
                );
                rk_m.get_unchecked_mut(k).write(v);
                v
            };
            if v != NO_RANK_U32 {
                // SAFETY: `hl <= k < n - 1 < hp_m.len()`.
                unsafe { hp_m.get_unchecked_mut(hl).write(v | (k as u32)) };
                hl += 1;
            }
        }
        if hl == 0 {
            push_bytes_inline(out, &self.byte_id, p);
            return;
        }
        // SAFETY: `2 <= n <= COMPACT_HEAP_STACK == rk_m.len()`, so `n - 1 < rk_m.len()`.
        unsafe { rk_m.get_unchecked_mut(n - 1).write(NO_RANK_U32) };

        let mut ids_m = [const { MaybeUninit::<u32>::uninit() }; COMPACT_HEAP_STACK];
        let mut nx_m = [const { MaybeUninit::<u8>::uninit() }; COMPACT_HEAP_STACK];
        let mut pv_m = [const { MaybeUninit::<u8>::uninit() }; COMPACT_HEAP_STACK];
        for k in 0..n {
            // SAFETY: `k < n <= COMPACT_HEAP_STACK`.
            unsafe {
                ids_m
                    .get_unchecked_mut(k)
                    .write(*self.byte_id.get_unchecked(*p.get_unchecked(k) as usize));
                nx_m.get_unchecked_mut(k)
                    .write(if k + 1 < n { (k + 1) as u8 } else { NONE });
                pv_m.get_unchecked_mut(k)
                    .write(if k > 0 { (k - 1) as u8 } else { NONE });
            }
        }

        // SAFETY: `ids_m`, `nx_m`, `pv_m`, and `rk_m` are all initialized over `0..n` above.
        let (ids, nx, pv, rk) = unsafe {
            (
                std::slice::from_raw_parts_mut(ids_m.as_mut_ptr() as *mut u32, n),
                std::slice::from_raw_parts_mut(nx_m.as_mut_ptr() as *mut u8, n),
                std::slice::from_raw_parts_mut(pv_m.as_mut_ptr() as *mut u8, n),
                std::slice::from_raw_parts_mut(rk_m.as_mut_ptr() as *mut u32, n),
            )
        };

        if hl > 1 {
            for i in (0..=((hl - 2) >> 2)).rev() {
                // SAFETY: `hp_m[..hl]` is initialized and `i <= (hl - 2) / 4 < hl`.
                unsafe {
                    let v = hp_m.get_unchecked(i).assume_init();
                    sift_down_4ary(&mut hp_m, hl, i, v);
                }
            }
        }

        let mut live = n;
        while hl > 0 {
            // SAFETY: `hl > 0` and `hp_m[..hl]` is initialized.
            let top = unsafe { pop_4ary(&mut hp_m, &mut hl) };
            let pos = (top & 0xFF) as usize;
            let r_sh = top & !0xFF;
            // SAFETY: every pushed `pos` is `< n`; setting `rk[dead] = NO_RANK_U32` and
            // `rk[tail] = NO_RANK_U32` guarantees `rk[pos] == r_sh` iff `pos` is alive, has a right
            // neighbor, and still forms the same-ranked pair. At most `2 * n - 2 < hp_m.len()`
            // entries are live in `hp_m` at any time.
            unsafe {
                if *rk.get_unchecked(pos) != r_sh {
                    continue;
                }
                let r = *nx.get_unchecked(pos) as usize;
                let new = c.merged_of_shifted(r_sh);
                *ids.get_unchecked_mut(pos) = new;
                *rk.get_unchecked_mut(r) = NO_RANK_U32;
                let nr = *nx.get_unchecked(r);
                *nx.get_unchecked_mut(pos) = nr;
                if nr != NONE {
                    *pv.get_unchecked_mut(nr as usize) = pos as u8;
                }
                live -= 1;
                let q = *pv.get_unchecked(pos);
                let nw = c.wall_flags(new);
                let wl = if q != NONE && (nw & WALL_TR_NO_LEFT) == 0 {
                    c.pair_rank(*ids.get_unchecked(q as usize), new)
                } else {
                    NO_RANK_U32
                };
                let wr = if nr != NONE && (nw & WALL_TR_NO_RIGHT) == 0 {
                    c.pair_rank(new, *ids.get_unchecked(nr as usize))
                } else {
                    NO_RANK_U32
                };
                if q != NONE {
                    *rk.get_unchecked_mut(q as usize) = wl;
                    if wl != NO_RANK_U32 {
                        push_4ary(&mut hp_m, &mut hl, wl | (q as u32));
                    }
                }
                *rk.get_unchecked_mut(pos) = wr;
                if wr != NO_RANK_U32 {
                    push_4ary(&mut hp_m, &mut hl, wr | (pos as u32));
                }
            }
        }

        out.reserve(live);
        let old_len = out.len();
        let dst = out.as_mut_ptr();
        let mut written = 0usize;
        let mut k = 0u8;
        while k != NONE {
            // SAFETY: node `0` is always live and `nx` links exactly `live` distinct indices `< n`.
            unsafe {
                dst.add(old_len + written)
                    .write(*ids.get_unchecked(k as usize));
                k = *nx.get_unchecked(k as usize);
            }
            written += 1;
        }
        debug_assert_eq!(written, live);
        // SAFETY: `written == live` elements were written into reserved capacity.
        unsafe {
            out.set_len(old_len + written);
        }
    }

    /// Compact 4-ary `u32`-rank heap backed by `Vec`s for long pieces `n > 255`.
    #[inline(never)]
    fn heap_compact_vec(&self, c: &CompactEngine, p: &[u8], out: &mut Vec<u32>) {
        const NONE: u32 = u32::MAX;
        let n = p.len();
        assert!(
            n <= u32::MAX as usize,
            "BPE piece length {n} exceeds u32::MAX"
        );
        let mut rk = Vec::<u32>::with_capacity(n);
        let mut hp = Vec::<u64>::with_capacity(n * 2);
        let rk_m = &mut rk.spare_capacity_mut()[..n];
        let hp_m = &mut hp.spare_capacity_mut()[..n * 2];
        let mut hl = 0usize;

        for (k, slot) in rk_m.iter_mut().enumerate().take(n - 1) {
            // SAFETY: `k + 1 < n == p.len()`; `byte_pair` has 65,536 entries.
            let v = unsafe {
                *c.byte_pair.get_unchecked(
                    ((*p.get_unchecked(k) as usize) << 8) | *p.get_unchecked(k + 1) as usize,
                )
            };
            slot.write(v);
            if v != NO_RANK_U32 {
                hp_m[hl].write(((v as u64) << 32) | (k as u64));
                hl += 1;
            }
        }
        if hl == 0 {
            push_bytes_inline(out, &self.byte_id, p);
            return;
        }
        rk_m[n - 1].write(NO_RANK_U32);

        let mut ids = Vec::<u32>::with_capacity(n);
        let mut nx = Vec::<u32>::with_capacity(n);
        let mut pv = Vec::<u32>::with_capacity(n);
        let ids_m = &mut ids.spare_capacity_mut()[..n];
        let nx_m = &mut nx.spare_capacity_mut()[..n];
        let pv_m = &mut pv.spare_capacity_mut()[..n];
        for k in 0..n {
            ids_m[k].write(self.byte_id[p[k] as usize]);
            nx_m[k].write(if k + 1 < n { (k + 1) as u32 } else { NONE });
            pv_m[k].write(if k > 0 { (k - 1) as u32 } else { NONE });
        }

        // SAFETY: `ids_m`, `nx_m`, `pv_m`, and `rk_m` are all initialized over `0..n` above.
        let (ids, nx, pv, rk) = unsafe {
            (
                std::slice::from_raw_parts_mut(ids_m.as_mut_ptr() as *mut u32, n),
                std::slice::from_raw_parts_mut(nx_m.as_mut_ptr() as *mut u32, n),
                std::slice::from_raw_parts_mut(pv_m.as_mut_ptr() as *mut u32, n),
                std::slice::from_raw_parts_mut(rk_m.as_mut_ptr() as *mut u32, n),
            )
        };

        if hl > 1 {
            for i in (0..=((hl - 2) >> 2)).rev() {
                // SAFETY: `hp_m[..hl]` is initialized and `i <= (hl - 2) / 4 < hl`.
                unsafe {
                    let v = hp_m.get_unchecked(i).assume_init();
                    sift_down_4ary(hp_m, hl, i, v);
                }
            }
        }

        let mut live = n;
        while hl > 0 {
            // SAFETY: `hl > 0` and `hp_m[..hl]` is initialized.
            let top = unsafe { pop_4ary(hp_m, &mut hl) };
            let pos = (top & 0xFFFF_FFFF) as usize;
            let r_sh = (top >> 32) as u32;
            // SAFETY: every pushed `pos` is `< n`; live linked indices in `nx`/`pv` stay `< n`,
            // and `hp_m` holds at most `2 * n - 2 < hp_m.len() == 2 * n` entries.
            unsafe {
                if *rk.get_unchecked(pos) != r_sh {
                    continue;
                }
                let r = *nx.get_unchecked(pos) as usize;
                let new = c.merged_of_shifted(r_sh);
                *ids.get_unchecked_mut(pos) = new;
                *rk.get_unchecked_mut(r) = NO_RANK_U32;
                let nr = *nx.get_unchecked(r);
                *nx.get_unchecked_mut(pos) = nr;
                if nr != NONE {
                    *pv.get_unchecked_mut(nr as usize) = pos as u32;
                }
                live -= 1;
                let q = *pv.get_unchecked(pos);
                let nw = c.wall_flags(new);
                let wl = if q != NONE && (nw & WALL_TR_NO_LEFT) == 0 {
                    c.pair_rank(*ids.get_unchecked(q as usize), new)
                } else {
                    NO_RANK_U32
                };
                let wr = if nr != NONE && (nw & WALL_TR_NO_RIGHT) == 0 {
                    c.pair_rank(new, *ids.get_unchecked(nr as usize))
                } else {
                    NO_RANK_U32
                };
                if q != NONE {
                    *rk.get_unchecked_mut(q as usize) = wl;
                    if wl != NO_RANK_U32 {
                        push_4ary(hp_m, &mut hl, ((wl as u64) << 32) | (q as u64));
                    }
                }
                *rk.get_unchecked_mut(pos) = wr;
                if wr != NO_RANK_U32 {
                    push_4ary(hp_m, &mut hl, ((wr as u64) << 32) | (pos as u64));
                }
            }
        }

        out.reserve(live);
        let old_len = out.len();
        let dst = out.as_mut_ptr();
        let mut written = 0usize;
        let mut k = 0u32;
        while k != NONE {
            // SAFETY: node `0` is live and `nx` links `live` indices `< n`.
            unsafe {
                dst.add(old_len + written)
                    .write(*ids.get_unchecked(k as usize));
                k = *nx.get_unchecked(k as usize);
            }
            written += 1;
        }
        debug_assert_eq!(written, live);
        // SAFETY: `written == live` elements written into reserved capacity.
        unsafe {
            out.set_len(old_len + written);
        }
    }

    #[cold]
    #[inline(never)]
    fn bpe_heap_wide(&self, w: &WideEngine, p: &[u8], out: &mut Vec<u32>) {
        let n = p.len();
        if n <= HEAP_STACK {
            let mut ids = [const { MaybeUninit::<u32>::uninit() }; HEAP_STACK];
            let mut nx = [const { MaybeUninit::<u32>::uninit() }; HEAP_STACK];
            let mut pv = [const { MaybeUninit::<u32>::uninit() }; HEAP_STACK];
            let mut rk = [const { MaybeUninit::<u64>::uninit() }; HEAP_STACK];
            let mut hp = [const { MaybeUninit::<u64>::uninit() }; HEAP_STACK * 3];
            self.heap_impl_wide(
                w,
                p,
                (&mut ids[..n], &mut nx[..n], &mut pv[..n], &mut rk[..n]),
                &mut hp[..n * 3],
                out,
            )
        } else {
            let mut ids = Vec::<u32>::with_capacity(n);
            let mut nx = Vec::<u32>::with_capacity(n);
            let mut pv = Vec::<u32>::with_capacity(n);
            let mut rk = Vec::<u64>::with_capacity(n);
            let mut hp = Vec::<u64>::with_capacity(n * 3);
            self.heap_impl_wide(
                w,
                p,
                (
                    &mut ids.spare_capacity_mut()[..n],
                    &mut nx.spare_capacity_mut()[..n],
                    &mut pv.spare_capacity_mut()[..n],
                    &mut rk.spare_capacity_mut()[..n],
                ),
                &mut hp.spare_capacity_mut()[..n * 3],
                out,
            )
        }
    }

    #[inline(always)]
    fn heap_impl_wide(
        &self,
        w: &WideEngine,
        p: &[u8],
        (ids_m, nx_m, pv_m, rk_m): HeapLists<'_>,
        hp_m: &mut [MaybeUninit<u64>],
        out: &mut Vec<u32>,
    ) {
        const NONE: u32 = u32::MAX;
        const DEAD: u32 = u32::MAX;
        let n = p.len();
        let mut hl = 0usize;
        for k in 0..n {
            ids_m[k].write(self.byte_id[p[k] as usize]);
            nx_m[k].write(if k + 1 < n { (k + 1) as u32 } else { NONE });
            pv_m[k].write(if k > 0 { (k - 1) as u32 } else { NONE });
        }
        for k in 0..n - 1 {
            let v = w.byte_pair[((p[k] as usize) << 8) | p[k + 1] as usize];
            rk_m[k].write(v);
            if v != NO_MERGE {
                hp_m[hl].write((v & 0xFFFF_FFFF_0000_0000) | k as u64);
                hl += 1;
            }
        }
        rk_m[n - 1].write(NO_MERGE);
        // SAFETY: `ids_m`, `nx_m`, `pv_m`, and `rk_m` are all initialized over `0..n` above.
        let (ids, nx, pv, rk) = unsafe {
            (
                std::slice::from_raw_parts_mut(ids_m.as_mut_ptr() as *mut u32, n),
                std::slice::from_raw_parts_mut(nx_m.as_mut_ptr() as *mut u32, n),
                std::slice::from_raw_parts_mut(pv_m.as_mut_ptr() as *mut u32, n),
                std::slice::from_raw_parts_mut(rk_m.as_mut_ptr() as *mut u64, n),
            )
        };
        if hl > 1 {
            for i in (0..=((hl - 2) >> 2)).rev() {
                // SAFETY: `hp_m[..hl]` is initialized above and `i <= (hl - 2) / 4 < hl`.
                unsafe {
                    let v = hp_m.get_unchecked(i).assume_init();
                    sift_down_4ary(hp_m, hl, i, v);
                }
            }
        }
        while hl > 0 {
            // SAFETY: `hl > 0` and `hp_m[..hl]` is initialized.
            let top = unsafe { pop_4ary(hp_m, &mut hl) };
            let pos = (top & 0xFFFF_FFFF) as usize;
            let rank = top >> 32;
            if ids[pos] == DEAD || nx[pos] == NONE {
                continue;
            }
            let v = rk[pos];
            if v == NO_MERGE || (v >> 32) != rank {
                continue;
            }
            let r = nx[pos] as usize;
            ids[pos] = v as u32;
            ids[r] = DEAD;
            nx[pos] = nx[r];
            if nx[r] != NONE {
                pv[nx[r] as usize] = pos as u32;
            }
            if pv[pos] != NONE {
                let q = pv[pos] as usize;
                let pw = w.pair_u64(ids[q], ids[pos]);
                rk[q] = pw;
                if pw != NO_MERGE {
                    // SAFETY: at most `2 * n - 2 < hp_m.len()` entries live.
                    unsafe { push_4ary(hp_m, &mut hl, (pw & 0xFFFF_FFFF_0000_0000) | q as u64) };
                }
            }
            let pw = if nx[pos] != NONE {
                w.pair_u64(ids[pos], ids[nx[pos] as usize])
            } else {
                NO_MERGE
            };
            rk[pos] = pw;
            if pw != NO_MERGE {
                // SAFETY: at most `2 * n - 2 < hp_m.len()` entries live.
                unsafe { push_4ary(hp_m, &mut hl, (pw & 0xFFFF_FFFF_0000_0000) | pos as u64) };
            }
        }
        let mut k = 0u32;
        while k != NONE {
            out.push(ids[k as usize]);
            k = nx[k as usize];
        }
    }
}

#[inline(always)]
pub fn min_first_scalar(v: &[u64]) -> (u64, usize) {
    let mut best = u64::MAX;
    let mut bi = 0;
    for (k, &r) in v.iter().enumerate() {
        if r < best {
            best = r;
            bi = k;
        }
    }
    (best, bi)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_byte_vocab() -> Vec<(Vec<u8>, u32)> {
        (0..256u32).map(|b| (vec![b as u8], b)).collect()
    }

    fn verify_min_key_impl<M: MinKeyU32>(
        pad_tail: impl Fn(*mut u32, usize),
        run: impl Fn(*const u32, usize, usize) -> u32,
    ) {
        #[cfg(not(miri))]
        let lengths: Vec<usize> = (1..=SCAN_CAP - 1).collect();
        #[cfg(miri)]
        let lengths: Vec<usize> = vec![1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 95];
        for m in lengths {
            let mut key = AlignedKeyCap([const { MaybeUninit::<u32>::uninit() }; SCAN_CAP + 16]);
            let ptr = key.0.as_mut_ptr() as *mut u32;
            let padded = (m + M::PAD) & !(M::PAD - 1);

            // 1. All NO_RANK_U32
            for k in 0..padded {
                // SAFETY: `k < padded <= SCAN_CAP + 16 == key.0.len()`.
                unsafe { ptr.add(k).write(NO_RANK_U32) };
            }
            assert_eq!(run(ptr, 0, m), NO_RANK_U32, "all NO_RANK m={m}");

            // 2. Single live pre-packed key at every position 0..m (including MAX_COMPACT_RANK
            //    and non-zero `M::PAD`-aligned `lo` offsets)
            #[cfg(not(miri))]
            let positions: Vec<usize> = (0..m).collect();
            #[cfg(miri)]
            let positions: Vec<usize> = [0, 1, 3, 4, 7, 8, 15, 16, m.saturating_sub(1)]
                .into_iter()
                .filter(|&p| p < m)
                .collect();
            for pos in positions {
                for k in 0..m {
                    // SAFETY: `k < m < SCAN_CAP < key.0.len()`.
                    unsafe { ptr.add(k).write(NO_RANK_U32) };
                }
                pad_tail(ptr, m);
                let r = if pos % 2 == 0 {
                    MAX_COMPACT_RANK << 8
                } else {
                    (pos as u32) << 8
                };
                let packed = r | (pos as u32);
                // SAFETY: `pos < m < SCAN_CAP` and `key[..m + M::PAD]` is initialized above.
                unsafe { ptr.add(pos).write(packed) };
                assert_eq!(run(ptr, 0, m), packed, "single lo=0 pos={pos} m={m}");
                let lo = pos & !(M::PAD - 1);
                assert_eq!(
                    run(ptr, lo, pos + 1),
                    packed,
                    "single lo={lo} pos={pos} m={m}"
                );
            }

            // 3. Leftmost tie-breaking across lane boundaries
            if m >= 2 {
                for first in [0, 3, 4, 7, 8, 15, 16, m - 2] {
                    if first + 1 >= m {
                        continue;
                    }
                    for k in 0..m {
                        // SAFETY: `k < m < SCAN_CAP < key.0.len()`.
                        unsafe { ptr.add(k).write((500u32 << 8) | (k as u32)) };
                    }
                    pad_tail(ptr, m);
                    // SAFETY: `first + 1 < m` so `first`, `first + 1`, and `m - 1` are all `< m`.
                    unsafe {
                        ptr.add(first).write((42u32 << 8) | (first as u32));
                        ptr.add(first + 1)
                            .write((42u32 << 8) | ((first + 1) as u32));
                        ptr.add(m - 1).write((42u32 << 8) | ((m - 1) as u32));
                    }
                    let want = (42u32 << 8) | (first as u32);
                    assert_eq!(run(ptr, 0, m), want, "tie lo=0 first={first} m={m}");
                    let lo = first & !(M::PAD - 1);
                    assert_eq!(run(ptr, lo, m), want, "tie lo={lo} first={first} m={m}");
                }
            }
        }
    }

    #[test]
    fn simd_min_key_matches_scalar_all_lengths_and_ties() {
        verify_min_key_impl::<ScalarKeyMin>(
            // SAFETY: `verify_min_key_impl` passes `m < SCAN_CAP` into a `SCAN_CAP + 16` buffer.
            |p, m| unsafe { ScalarKeyMin::pad_tail(p, m) },
            // SAFETY: `verify_min_key_impl` initializes `p[..m + PAD]` with `NO_RANK_U32` tail.
            |p, lo, hi| unsafe { ScalarKeyMin::min_key(p, lo, hi) },
        );

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("sse4.1") {
            #[target_feature(enable = "sse4.1")]
            unsafe fn pad_sse128(p: *mut u32, m: usize) {
                // SAFETY: `sse4.1` feature checked by caller; `m + 4 <= SCAN_CAP + 16`.
                unsafe { Sse128KeyMin::pad_tail(p, m) }
            }
            #[target_feature(enable = "sse4.1")]
            unsafe fn run_sse128(p: *const u32, lo: usize, hi: usize) -> u32 {
                // SAFETY: `sse4.1` feature checked by caller; `p` is 64-byte aligned and padded.
                unsafe { Sse128KeyMin::min_key(p, lo, hi) }
            }
            verify_min_key_impl::<Sse128KeyMin>(
                // SAFETY: guarded by `is_x86_feature_detected!("sse4.1")` above.
                |p, m| unsafe { pad_sse128(p, m) },
                // SAFETY: guarded by `is_x86_feature_detected!("sse4.1")` above.
                |p, lo, hi| unsafe { run_sse128(p, lo, hi) },
            );
        }

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            unsafe fn pad_avx2(p: *mut u32, m: usize) {
                // SAFETY: `avx2` feature checked by caller; `m + 8 <= SCAN_CAP + 16`.
                unsafe { Avx2KeyMin::pad_tail(p, m) }
            }
            #[target_feature(enable = "avx2")]
            unsafe fn run_avx2(p: *const u32, lo: usize, hi: usize) -> u32 {
                // SAFETY: `avx2` feature checked by caller; `p` is 64-byte aligned and padded.
                unsafe { Avx2KeyMin::min_key(p, lo, hi) }
            }
            verify_min_key_impl::<Avx2KeyMin>(
                // SAFETY: guarded by `is_x86_feature_detected!("avx2")` above.
                |p, m| unsafe { pad_avx2(p, m) },
                // SAFETY: guarded by `is_x86_feature_detected!("avx2")` above.
                |p, lo, hi| unsafe { run_avx2(p, lo, hi) },
            );
        }

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            #[target_feature(enable = "avx512f,avx2")]
            unsafe fn pad_avx512(p: *mut u32, m: usize) {
                // SAFETY: `avx512f`+`avx2` checked by caller; `m + 16 <= SCAN_CAP + 16`.
                unsafe { Avx512KeyMin::pad_tail(p, m) }
            }
            #[target_feature(enable = "avx512f,avx2")]
            unsafe fn run_avx512(p: *const u32, lo: usize, hi: usize) -> u32 {
                // SAFETY: `avx512f`+`avx2` checked by caller; `p` is 64-byte aligned and padded.
                unsafe { Avx512KeyMin::min_key(p, lo, hi) }
            }
            verify_min_key_impl::<Avx512KeyMin>(
                // SAFETY: guarded by `avx512f`+`avx2` detection above.
                |p, m| unsafe { pad_avx512(p, m) },
                // SAFETY: guarded by `avx512f`+`avx2` detection above.
                |p, lo, hi| unsafe { run_avx512(p, lo, hi) },
            );
        }

        #[cfg(target_arch = "aarch64")]
        verify_min_key_impl::<NeonKeyMin>(
            // SAFETY: NEON is mandatory on aarch64; `m + 4 <= SCAN_CAP + 16`.
            |p, m| unsafe { NeonKeyMin::pad_tail(p, m) },
            // SAFETY: NEON is mandatory on aarch64; `p` is initialized and padded.
            |p, lo, hi| unsafe { NeonKeyMin::min_key(p, lo, hi) },
        );
    }

    /// Reference O(n^2) exact BPE merge over `(a, b) -> (rank, merged)` for unit testing.
    fn ref_bpe(byte_id: &[u32; 256], pairs: &[(u32, u32, u32, u32)], p: &[u8]) -> Vec<u32> {
        let mut map = FxHashMap::default();
        for &(a, b, r, m) in pairs {
            map.insert((a, b), (r, m));
        }
        let mut ids: Vec<u32> = p.iter().map(|&b| byte_id[b as usize]).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for k in 0..ids.len().saturating_sub(1) {
                if let Some(&(r, m)) = map.get(&(ids[k], ids[k + 1]))
                    && best.is_none_or(|(br, _, _)| r < br)
                {
                    best = Some((r, k, m));
                }
            }
            let Some((_, bi, m)) = best else { break };
            ids[bi] = m;
            ids.remove(bi + 1);
        }
        ids
    }

    #[test]
    fn compact_scan_and_heap_match_reference_across_boundaries() {
        let mut vocab = base_byte_vocab();
        // Mix hot (< 512) and cold (>= 512) token ids, non-constant rank->merged offsets, and ties.
        vocab.push((b"ab".to_vec(), 300));
        vocab.push((b"cd".to_vec(), 600));
        vocab.push((b"abcd".to_vec(), 700));
        vocab.push((b"aa".to_vec(), 301));
        vocab.push((b"aaa".to_vec(), 800));
        vocab.push((b"ba".to_vec(), 302));
        vocab.push((b"aba".to_vec(), 900));

        let pairs = vec![
            (b'a' as u32, b'b' as u32, 10, 300),
            (b'c' as u32, b'd' as u32, 20, 600),
            (300, 600, 5, 700),
            (b'a' as u32, b'a' as u32, 15, 301),
            (301, b'a' as u32, 8, 800),
            (b'b' as u32, b'a' as u32, 12, 302),
            (300, b'a' as u32, 7, 900),
            (b'a' as u32, 302, 7, 900), // shared rank, same merged id (tiktoken style)
        ];
        let bpe = Bpe::new(&vocab, &pairs).unwrap();
        assert!(matches!(bpe.engine, MergeEngine::Compact(_)));

        let mut samples: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"x".to_vec(),
            b"ab".to_vec(),
            b"xz".to_vec(),
            b"aaaa".to_vec(),
            b"ababab".to_vec(),
            b"abcdabcd".to_vec(),
            b"zzzzzzzzzzzzzzzzzz".to_vec(), // zero-merge
        ];
        // Exercise scan lengths 2..=96 (including AVX2/AVX-512 n > 16 path) and heap stack/vec boundary 254..=260, 400.
        let pat = b"abcdabaazaaacd";
        for &len in &[
            2, 3, 4, 8, 9, 15, 16, 17, 24, 32, 33, 64, 95, 96, 254, 255, 256, 257, 400,
        ] {
            let s: Vec<u8> = (0..len).map(|i| pat[i % pat.len()]).collect();
            samples.push(s);
            samples.push(vec![b'z'; len]); // zero-merge at every boundary
        }

        for s in &samples {
            let want = ref_bpe(&bpe.byte_id, &pairs, s);
            let mut got_any = Vec::new();
            bpe.bpe_any(s, &mut got_any);
            assert_eq!(got_any, want, "bpe_any len={}", s.len());

            let mut got_heap = Vec::new();
            bpe.bpe_heap(s, &mut got_heap);
            assert_eq!(got_heap, want, "bpe_heap len={}", s.len());

            if s.len() <= SCAN_CAP {
                let mut got_scan = Vec::new();
                bpe.bpe_scan(s, &mut got_scan);
                assert_eq!(got_scan, want, "bpe_scan len={}", s.len());
            }
        }
    }

    #[test]
    fn duplicate_pair_last_wins_and_const_offset_and_empty_pairs() {
        let vocab = base_byte_vocab();
        // Empty pairs (a byte-only vocabulary with no merges)
        let empty_bpe = Bpe::new(&vocab, &[]).unwrap();
        assert!(matches!(empty_bpe.engine, MergeEngine::Compact(_)));
        let mut out = Vec::new();
        empty_bpe.bpe_any(b"hello world", &mut out);
        assert_eq!(
            out,
            b"hello world".iter().map(|&b| b as u32).collect::<Vec<_>>()
        );
        assert_eq!(empty_bpe.pair(b'h' as u32, b'e' as u32), NO_MERGE);

        // Constant offset (DeepSeek / tiktoken style) + duplicate (a, b) last-wins
        let mut v2 = vocab.clone();
        v2.push((b"ab".to_vec(), 259));
        v2.push((b"cd".to_vec(), 260));
        let pairs = vec![
            (b'a' as u32, b'b' as u32, 5, 999), // overwritten below
            (b'a' as u32, b'b' as u32, 0, 259),
            (b'c' as u32, b'd' as u32, 1, 260),
        ];
        let bpe = Bpe::new(&v2, &pairs).unwrap();
        assert!(matches!(
            bpe.engine,
            MergeEngine::Compact(CompactEngine {
                rank_offset: Some(259),
                ..
            })
        ));
        assert_eq!(bpe.pair(b'a' as u32, b'b' as u32), 259);
        assert_eq!(bpe.pair(b'c' as u32, b'd' as u32), (1u64 << 32) | 260);
        let mut out = Vec::new();
        bpe.bpe_any(b"abcd", &mut out);
        assert_eq!(out, vec![259, 260]);
    }

    #[test]
    fn wide_fallback_triggers_on_out_of_range_and_rank_conflict() {
        let mut vocab = base_byte_vocab();
        vocab.push((b"ab".to_vec(), 300));
        vocab.push((b"cd".to_vec(), 301));

        // 1. Conflicting rank -> merged
        let conflict_pairs = vec![
            (b'a' as u32, b'b' as u32, 5, 300),
            (b'c' as u32, b'd' as u32, 5, 301),
        ];
        let bpe = Bpe::new(&vocab, &conflict_pairs).unwrap();
        assert!(matches!(bpe.engine, MergeEngine::Wide(_)));
        let mut out = Vec::new();
        bpe.bpe_any(b"abcd", &mut out);
        assert_eq!(out, vec![300, 301]);

        // 2. Rank > MAX_COMPACT_RANK
        let high_rank_pairs = vec![(b'a' as u32, b'b' as u32, MAX_COMPACT_RANK + 1, 300)];
        let bpe = Bpe::new(&vocab, &high_rank_pairs).unwrap();
        assert!(matches!(bpe.engine, MergeEngine::Wide(_)));
        out.clear();
        bpe.bpe_any(b"ab", &mut out);
        assert_eq!(out, vec![300]);

        // 3. Sparse huge rank (non-constant offset) falls back instead of huge allocation
        let sparse_pairs = vec![
            (b'a' as u32, b'b' as u32, 0, 300),
            (b'c' as u32, b'd' as u32, 2_000_000, 301),
        ];
        let bpe = Bpe::new(&vocab, &sparse_pairs).unwrap();
        assert!(matches!(bpe.engine, MergeEngine::Wide(_)));
        out.clear();
        bpe.bpe_any(b"abcd", &mut out);
        assert_eq!(out, vec![300, 301]);
    }

    #[test]
    fn restrict_to_self_reaching_drops_unreachable_short_and_long() {
        let mut vocab = base_byte_vocab();
        vocab.push((b"ab".to_vec(), 300)); // self-reaching via merge
        vocab.push((b"xy".to_vec(), 301)); // unreachable short
        vocab.push((b"0123456789abcdef".to_vec(), 302)); // unreachable long (>15 B)
        let pairs = vec![(b'a' as u32, b'b' as u32, 0, 300)];
        let mut bpe = Bpe::new(&vocab, &pairs).unwrap();
        assert_eq!(bpe.lookup(b"ab"), Some(300));
        assert_eq!(bpe.lookup(b"xy"), Some(301));
        assert_eq!(bpe.lookup(b"0123456789abcdef"), Some(302));

        let dropped = bpe.restrict_to_self_reaching(&vocab);
        assert_eq!(dropped, 2);
        assert_eq!(bpe.lookup(b"ab"), Some(300));
        assert_eq!(bpe.lookup(b"xy"), None);
        assert_eq!(bpe.lookup(b"0123456789abcdef"), None);
    }

    #[test]
    fn lookup_and_key15_exactness_all_lengths_and_nul_ff_bytes() {
        let mut vocab = base_byte_vocab();
        let mut next_id = 300u32;
        let mut entries: Vec<(Vec<u8>, u32)> = Vec::new();
        // Every length 2..=32 with distinct bytes, plus all-0x00 and all-0xFF keys for 2..=16.
        for len in 2..=32usize {
            let pat: Vec<u8> = (0..len)
                .map(|j| ((len * 31 + j * 17) & 0xFF) as u8)
                .collect();
            entries.push((pat.clone(), next_id));
            vocab.push((pat, next_id));
            next_id += 1;
        }
        for len in 2..=16usize {
            let z = vec![0x00u8; len];
            entries.push((z.clone(), next_id));
            vocab.push((z, next_id));
            next_id += 1;

            let f = vec![0xFFu8; len];
            entries.push((f.clone(), next_id));
            vocab.push((f, next_id));
            next_id += 1;
        }
        // Length distinguishes trailing NUL bytes.
        for s in [
            &b"ab"[..],
            &b"ab\0"[..],
            &b"ab\0\0"[..],
            &b"abcdefgh"[..],
            &b"abcdefgh\0"[..],
        ] {
            entries.push((s.to_vec(), next_id));
            vocab.push((s.to_vec(), next_id));
            next_id += 1;
        }

        let bpe = Bpe::new(&vocab, &[]).unwrap();
        assert_eq!(bpe.lookup(b""), None);
        for b in 0..=255u8 {
            assert_eq!(bpe.lookup(&[b]), Some(b as u32));
        }

        for (bytes, want_id) in &entries {
            assert_eq!(
                bpe.lookup(bytes),
                Some(*want_id),
                "lookup len={}",
                bytes.len()
            );
            // Exercise `lookup_at` both with >= 16 bytes trailing headroom and at the exact end of a buffer.
            for pad_after in [0usize, 1, 7, 15, 16, 32] {
                let mut buf = vec![0xA5u8; 5];
                let start = buf.len();
                buf.extend_from_slice(bytes);
                let end = buf.len();
                buf.extend(std::iter::repeat_n(0x5Au8, pad_after));
                assert_eq!(
                    bpe.lookup_at(&buf, start, end),
                    Some(*want_id),
                    "lookup_at len={} pad_after={pad_after}",
                    bytes.len()
                );
                let mut out = Vec::new();
                bpe.encode_piece_at(&buf, start, end, &mut out);
                assert_eq!(out, vec![*want_id]);
            }
        }

        // Absent keys (including near-matches differing by 1 byte or 1 trailing NUL) must return None.
        assert_eq!(bpe.lookup(b"ab\0\0\0"), None);
        assert_eq!(bpe.lookup(b"abcdefgh\0\0"), None);
        assert_eq!(bpe.lookup(&[0xFFu8; 17]), None);
        assert_eq!(bpe.lookup(&[0x00u8; 17]), None);
    }

    #[test]
    fn multi_bpe_instance_isolation_on_same_thread() {
        // Two distinct Bpe instances mapping identical byte strings to disjoint merged token IDs.
        let mut v1 = base_byte_vocab();
        v1.push((b"ab".to_vec(), 400));
        v1.push((b"cd".to_vec(), 401));
        v1.push((b"ef".to_vec(), 402));
        v1.push((b"gh".to_vec(), 403));
        let p1 = vec![
            (b'a' as u32, b'b' as u32, 0, 400),
            (b'c' as u32, b'd' as u32, 1, 401),
            (b'e' as u32, b'f' as u32, 2, 402),
            (b'g' as u32, b'h' as u32, 3, 403),
        ];

        let mut v2 = base_byte_vocab();
        v2.push((b"ab".to_vec(), 700));
        v2.push((b"cd".to_vec(), 701));
        v2.push((b"ef".to_vec(), 702));
        v2.push((b"gh".to_vec(), 703));
        let p2 = vec![
            (b'a' as u32, b'b' as u32, 0, 700),
            (b'c' as u32, b'd' as u32, 1, 701),
            (b'e' as u32, b'f' as u32, 2, 702),
            (b'g' as u32, b'h' as u32, 3, 703),
        ];

        let bpe1 = Bpe::new(&v1, &p1).unwrap();
        let bpe2 = Bpe::new(&v2, &p2).unwrap();

        // Exercise FastTable inline (1..=4 toks), FastTable overflow (5..=15 toks), and LongDerived
        // on the same thread across two disjoint Bpe instances.
        let mut samples: Vec<Vec<u8>> = Vec::new();
        for k in 0..1400u32 {
            // 5..=6 token short pieces (`> 4` tokens -> exercise FastTable overflow arena!)
            samples.push(format!("ab{k:04}cd").into_bytes());
        }
        // Long pieces `16..=200 B` (exercise shared LongDerived!)
        for k in 0..200u32 {
            let mut s = format!("abcdefgh_{k:04}_").into_bytes();
            s.extend_from_slice(b"abcdefgh_abcdefgh_abcdefgh_abcdefgh_abcdefgh");
            samples.push(s);
        }
        // Short 2..=4 token pieces (exercise FastTable inline derived)
        for s in [
            &b"abcd"[..],
            &b"abcdefgh"[..],
            &b"ab\0cd"[..],
            &b"ab\xffcd"[..],
        ] {
            samples.push(s.to_vec());
        }

        let mut o1 = Vec::new();
        let mut o2 = Vec::new();
        for _round in 0..3 {
            for s in &samples {
                o1.clear();
                o2.clear();
                bpe1.encode_piece_at(s, 0, s.len(), &mut o1);
                bpe2.encode_piece_at(s, 0, s.len(), &mut o2);
                assert_eq!(o1, ref_bpe(&bpe1.byte_id, &p1, s), "bpe1 mismatch");
                assert_eq!(o2, ref_bpe(&bpe2.byte_id, &p2, s), "bpe2 mismatch");
                assert_ne!(o1, o2, "disjoint bpe instances returned same ids");
            }
        }
    }

    #[test]
    fn restrict_to_self_reaching_invalidates_derived_and_tls_caches() {
        let mut vocab = base_byte_vocab();
        vocab.push((b"ab".to_vec(), 300)); // self-reaching via merge
        vocab.push((b"xy".to_vec(), 301)); // unreachable short -> expands to [x, y] (2 toks)
        vocab.push((b"abxyz01".to_vec(), 303)); // unreachable short -> expands to [300, x, y, z, 0, 1] (6 toks, overflow!)
        vocab.push((b"0123456789abcdef".to_vec(), 302)); // unreachable long
        let pairs = vec![(b'a' as u32, b'b' as u32, 0, 300)];
        let mut bpe = Bpe::new(&vocab, &pairs).unwrap();

        // Populate FastTable derived & LongDerived before calling restrict_to_self_reaching.
        let mut out = Vec::new();
        bpe.encode_piece_at(b"abxy", 0, 4, &mut out);
        assert_eq!(out, vec![300, b'x' as u32, b'y' as u32]);
        assert!(bpe.fast.derived_count() > 0);
        out.clear();
        bpe.encode_piece_at(b"xy", 0, 2, &mut out);
        assert_eq!(out, vec![301]);
        out.clear();
        bpe.encode_piece_at(b"0123456789abcdef", 0, 16, &mut out);
        assert_eq!(out, vec![302]);
        out.clear();
        bpe.encode_piece_at(b"ab_long_miss_0123456789", 0, 23, &mut out);
        assert!(bpe.long_derived.get().is_some());

        let dropped = bpe.restrict_to_self_reaching(&vocab);
        assert_eq!(dropped, 3);
        // Only the 2 dropped short entries (`xy`, `abxyz01`) are pre-seeded as derived entries;
        // the earlier runtime `abxy` entry and `long_derived` are both cleared.
        assert_eq!(bpe.fast.derived_count(), 2);
        assert!(bpe.long_derived.get().is_none());
        // Whole-piece static lookup returns None for dropped entries even though their BPE
        // expansions are pre-seeded as derived entries in FastTable.
        assert_eq!(bpe.lookup(b"xy"), None);
        assert_eq!(bpe.lookup(b"abxyz01"), None);
        assert_eq!(bpe.lookup(b"0123456789abcdef"), None);

        out.clear();
        bpe.encode_piece_at(b"xy", 0, 2, &mut out);
        assert_eq!(out, vec![b'x' as u32, b'y' as u32]);
        out.clear();
        bpe.encode_piece_at(b"abxyz01", 0, 7, &mut out);
        assert_eq!(out, ref_bpe(&bpe.byte_id, &pairs, b"abxyz01"));
        out.clear();
        bpe.encode_piece_at(b"0123456789abcdef", 0, 16, &mut out);
        assert_eq!(out, ref_bpe(&bpe.byte_id, &pairs, b"0123456789abcdef"));
    }

    #[test]
    fn concurrent_16_thread_stress_matches_reference() {
        use std::sync::Arc;

        let mut vocab = base_byte_vocab();
        vocab.push((b"ab".to_vec(), 300));
        vocab.push((b"cd".to_vec(), 600));
        vocab.push((b"abcd".to_vec(), 700));
        vocab.push((b"aa".to_vec(), 301));
        vocab.push((b"aaa".to_vec(), 800));
        vocab.push((b"\xe4\xb8".to_vec(), 900));
        vocab.push((b"\xe4\xb8\xad".to_vec(), 901));
        vocab.push((b"\xe6\x96\x87".to_vec(), 902));
        vocab.push((b"\xe4\xb8\xad\xe6\x96\x87".to_vec(), 903));

        let pairs = vec![
            (b'a' as u32, b'b' as u32, 10, 300),
            (b'c' as u32, b'd' as u32, 20, 600),
            (300, 600, 5, 700),
            (b'a' as u32, b'a' as u32, 15, 301),
            (301, b'a' as u32, 8, 800),
            (0xE4u32, 0xB8u32, 1, 900),
            (900, 0xADu32, 2, 901),
            (0xE6u32, 0x96u32, 3, 904),
            (904, 0x87u32, 4, 902),
            (901, 902, 6, 903),
        ];
        vocab.push((b"\xe6\x96".to_vec(), 904));

        let bpe = Arc::new(Bpe::new(&vocab, &pairs).unwrap());

        // Build diverse pieces: short (2..=15 B), Chinese UTF-8, NUL/0xFF adversarial, medium (16..=200 B),
        // and huge (> 8 KiB) pieces, each with exact reference expected IDs.
        let mut cases: Vec<(Vec<u8>, Vec<u32>)> = Vec::new();
        let raw_samples: Vec<Vec<u8>> = vec![
            b"ab".to_vec(),
            b"abcd".to_vec(),
            b"abcde".to_vec(),
            b"aaabbbccc".to_vec(),
            b"ab\0cd\0ef".to_vec(),
            b"\xff\xffab\xffcd".to_vec(),
            vec![0x00; 7],
            vec![0xFF; 15],
            "中文测试中文中文测试中文".as_bytes().to_vec(),
            "中文测试".repeat(12).into_bytes(),
            b"abcdabaazaaacd".repeat(15),
            b" ".repeat(8192),
        ];
        for s in raw_samples {
            let want = if let Some(id) = bpe.lookup(&s) {
                vec![id]
            } else {
                ref_bpe(&bpe.byte_id, &pairs, &s)
            };
            cases.push((s, want));
        }
        // Add 600 distinct short & medium unseen pieces to stress DerivedTable (4..=15 B, 2..=4
        // output tokens) plus TLS inline overflow and long-piece caches under concurrent races.
        for i in 0..600u32 {
            let x = b'0' + (i % 10) as u8;
            let y = b'A' + ((i / 10) % 26) as u8;
            let s = if i < 200 {
                // 6 B -> [700 ("abcd"), x, y] = 3 tokens (DerivedTable eligible!)
                vec![b'a', b'b', b'c', b'd', x, y]
            } else if i < 400 {
                // 7 B -> [x, 800 ("aaa"), y, 600 ("cd")] = 4 tokens (DerivedTable eligible!)
                vec![x, b'a', b'a', b'a', y, b'c', b'd']
            } else if i < 500 {
                // 8 B -> [903 ("中文"), x, y] = 3 tokens (DerivedTable eligible!)
                vec![0xE4, 0xB8, 0xAD, 0xE6, 0x96, 0x87, x, y]
            } else {
                // > 15 B -> exercises TlsLongCache under concurrent load
                format!("中文{i:04}abcd中文{i:02}测试").into_bytes()
            };
            let want = if let Some(id) = bpe.lookup(&s) {
                vec![id]
            } else {
                ref_bpe(&bpe.byte_id, &pairs, &s)
            };
            if i < 500 {
                assert!(
                    (2..=4).contains(&want.len()) && want.len() < s.len(),
                    "case {i} must exercise DerivedTable"
                );
            }
            cases.push((s, want));
        }
        let cases = Arc::new(cases);
        let barrier = Arc::new(std::sync::Barrier::new(16));

        let mut handles = Vec::with_capacity(16);
        for tid in 0..16usize {
            let bpe = Arc::clone(&bpe);
            let cases = Arc::clone(&cases);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let mut out = Vec::new();
                let n = cases.len();
                barrier.wait();
                for round in 0..5usize {
                    for j in 0..n {
                        // Permute order per thread so all 16 threads race on the exact same slots!
                        let idx = (j + tid * 37 + round * 13) % n;
                        let (bytes, want) = &cases[idx];
                        out.clear();
                        bpe.encode_piece_at(bytes, 0, bytes.len(), &mut out);
                        assert_eq!(&out, want, "tid={tid} round={round} idx={idx}");
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("stress worker panicked");
        }
        assert!(
            bpe.fast.derived_count() > 0,
            "stress test must publish derived entries into FastTable"
        );
        assert!(
            bpe.fast.derived_count() <= bpe.fast.max_derived,
            "FastTable derived count must respect hard cap"
        );
        assert!(
            bpe.long_derived.get().is_some(),
            "stress test must lazily initialize LongDerived"
        );
    }

    #[test]
    fn lookup_at_and_encode_piece_at_reject_overflowing_bounds_safely() {
        let vocab = base_byte_vocab();
        let bpe = Bpe::new(&vocab, &[]).unwrap();

        // Previously `i + 16 <= s.len()` wrapped in release builds and read OOB.
        assert!(
            std::panic::catch_unwind(|| bpe.lookup_at(b"a", usize::MAX - 15, usize::MAX - 13))
                .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                let mut out = Vec::new();
                bpe.encode_piece_at(b"a", usize::MAX - 15, usize::MAX - 13, &mut out);
            })
            .is_err()
        );
        // Reversed bounds `i > e` must panic safely instead of wrapping `e - i`.
        assert!(std::panic::catch_unwind(|| bpe.lookup_at(b"abcd", 3, 1)).is_err());
        assert!(
            std::panic::catch_unwind(|| {
                let mut out = Vec::new();
                bpe.encode_piece_at(b"abcd", 3, 1, &mut out);
            })
            .is_err()
        );
    }

    #[test]
    fn fast_table_and_long_derived_edge_cases_and_hard_caps() {
        // 1. Verify FastTable static + derived (1..=4 inline & 5..=15 overflow), HomeProbe,
        //    0x00/0xFF keys, and exact hard-cap bounds (single-threaded, Miri-checked).
        let mut vocab = base_byte_vocab();
        vocab.push((vec![0x00; 4], 300));
        vocab.push((vec![0xFF; 4], 301));
        vocab.push((vec![0x00; 15], 302));
        vocab.push((vec![0xFF; 15], 303));
        vocab.push((b"ab".to_vec(), 304));
        let pairs = vec![(b'a' as u32, b'b' as u32, 0, 304)];
        let bpe = Bpe::new(&vocab, &pairs).unwrap();

        // Lazy LongDerived and FastOverflowArena allocate 0 bytes before first miss!
        assert!(bpe.long_derived.get().is_none());
        assert!(bpe.fast.overflow.get().is_none());

        // Check HomeProbe on static and inline-derived hits.
        let hp = bpe.home_probe();
        for (bytes, want_id) in [
            (&vec![0x00u8; 4][..], 300u32),
            (&vec![0xFFu8; 4][..], 301),
            (&vec![0x00u8; 15][..], 302),
            (&vec![0xFFu8; 15][..], 303),
            (&b"ab"[..], 304),
        ] {
            let (lo, hi) = key15_any_slice(bytes);
            let h = hash_key15(lo, hi);
            hp.prefetch(h);
            let mut out = Vec::new();
            assert!(hp.probe_home_inline(lo, hi, h, &mut out));
            assert_eq!(out, vec![want_id]);
        }

        // Check HomeProbe rejects sentinel/invalid key_hi values (EMPTY = 0, BUSY = 1, MULTI bit).
        for bad_hi in [0u64, 1u64, 1u64 << 56, (2u64 << 56) | (1u64 << 60)] {
            let mut out = Vec::new();
            assert!(!hp.probe_home_inline(0, bad_hi, 0, &mut out));
            assert!(out.is_empty());
        }
        assert!(FastOverflowArena::with_capacity(0).is_none());

        // Regression test: existing single hop bit at d >= FAST_DERIVED_MAX_LINES (e.g. d == 20)
        // with allow_new_hop == true must probe d == 20 directly and never leak FastOverflowArena.
        {
            let mut ft = FastTable::with_config(&[], 64, 32);
            let k_probe = b"hop20test";
            let (lo, hi) = key15_any_slice(k_probe);
            let h = hash_key15(lo, hi);
            let home = (h >> ft.shift) as usize;
            // Occupy both slots on `home` with synthetic static entries and set single hop bit d=20.
            *ft.lines[home].0[0].hi.get_mut() = (2u64 << 56) | 0x1111;
            *ft.lines[home].0[0].lo.get_mut() = 0x2222;
            *ft.lines[home].0[0].w1.get_mut() = 1u64 << (20 - 1);
            *ft.lines[home].0[1].hi.get_mut() = (2u64 << 56) | 0x3333;
            *ft.lines[home].0[1].lo.get_mut() = 0x4444;
            let toks = [10u32, 20, 30, 40, 50, 60];
            assert!(ft.insert_derived(lo, hi, h, &toks));
            let ov_used = ft
                .overflow
                .get()
                .unwrap()
                .as_ref()
                .unwrap()
                .len
                .0
                .load(Ordering::Relaxed);
            assert_eq!(ov_used, 6);
            let mut out = Vec::new();
            assert_eq!(ft.probe_and_push(lo, hi, h, &mut out), FastProbe::Hit);
            assert_eq!(out, toks);
            // Re-inserting must deduplicate cleanly without leaking additional overflow words.
            assert!(ft.insert_derived(lo, hi, h, &toks));
            assert_eq!(
                ft.overflow
                    .get()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .len
                    .0
                    .load(Ordering::Relaxed),
                6
            );
        }

        // Exercise 1..=4 inline derived and 5..=15 overflow derived including 0x00 & 0xFF bytes.
        let derived_cases: Vec<Vec<u8>> = vec![
            vec![b'a', b'b', 0x00, 0xFF],                   // 3 tokens (inline)
            vec![b'a', b'b', 0xFF, 0xFF, 0x00],             // 4 tokens (inline)
            vec![b'a', b'b', 0x00, 0xFF, 0x01, 0x02, 0x03], // 6 tokens (overflow arena!)
            vec![
                b'a', b'b', 0xFF, 0x00, 0xFF, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
                0x09,
            ], // 14 tokens (overflow arena!)
        ];
        for bytes in &derived_cases {
            let want = ref_bpe(&bpe.byte_id, &pairs, bytes);
            let mut out = Vec::new();
            bpe.encode_piece_at(bytes, 0, bytes.len(), &mut out);
            assert_eq!(out, want);
            // Second encode must hit FastTable and produce identical IDs.
            out.clear();
            bpe.encode_piece_at(bytes, 0, bytes.len(), &mut out);
            assert_eq!(out, want);
            // Static lookup must still return None for derived entries.
            assert_eq!(bpe.lookup(bytes), None);
        }
        assert!(bpe.fast.overflow.get().is_some());

        // 2. Verify tiny FastTable hard-cap exhaustion (both `max_derived` and `overflow_cap`).
        let tiny_ft = FastTable::with_config(&[], 64, 32);
        assert_eq!(tiny_ft.max_derived, 112); // 128 slots * 7/8 = 112
        assert_eq!(tiny_ft.hard_cap_bytes(), 64 * 64 + 32 * 4);
        for k in 0..300u32 {
            let key = format!("k{k:05}z").into_bytes();
            let (lo, hi) = key15_any_slice(&key);
            let h = hash_key15(lo, hi);
            let toks = if k % 3 == 0 {
                vec![1, 2, 3, 4, 5, 6] // overflow (6 words)
            } else {
                vec![10, 20, 30] // inline
            };
            tiny_ft.insert_derived(lo, hi, h, &toks);
        }
        assert!(tiny_ft.derived_count() <= tiny_ft.max_derived);
        let ov = tiny_ft.overflow.get().unwrap().as_ref().unwrap();
        assert!(ov.len.0.load(Ordering::Relaxed) as usize <= ov.words.len());
        // Verify zero zombie BUSY (hi == 1) slots.
        for line in tiny_ft.lines.iter() {
            for slot in &line.0 {
                assert_ne!(slot.hi.load(Ordering::Relaxed), 1);
            }
        }

        // 3. Verify LongDerived exactness, 0x00/0xFF keys, >255 B 25% cap, and arena cap exhaustion.
        let ld = LongDerived::with_capacity(16, 128).expect("alloc tiny LongDerived");
        assert_eq!(
            ld.hard_cap_bytes(),
            LONG_DERIVED_BLOOM_WORDS * 8 + 16 * 64 + 128 * 8
        );
        // Oversized (>255 B) piece exceeding 25% of 128 qwords (= 32 qwords) must be rejected cleanly
        // without consuming arena space meant for 16..=255 B pieces.
        let huge = vec![0xFFu8; 300];
        let huge_h = hash_long_piece(&huge);
        assert!(!ld.insert(huge_h, &huge, &[1, 2, 3]));
        assert_eq!(ld.total_arena_used(), 0);

        // Insert 16..=31 B pieces (including NUL & 0xFF tails across all len % 8 remainders) until full.
        let mut stored = Vec::new();
        for k in 0..80u32 {
            let len = 16 + (k as usize % 8);
            let mut p = vec![if k % 2 == 0 { 0x00 } else { 0xFF }; len];
            p[0..4].copy_from_slice(&k.to_le_bytes());
            let toks = vec![1000 + k, 2000 + k, 3000 + k];
            let h = hash_long_piece(&p);
            if ld.insert(h, &p, &toks) {
                stored.push((p, toks));
            }
        }
        assert!(!stored.is_empty());
        assert!(ld.total_arena_used() <= ld.arena.len());
        for (p, want) in &stored {
            let h = hash_long_piece(p);
            let mut out = Vec::new();
            assert_eq!(ld.get_and_push(h, p, &mut out), LongProbe::Hit);
            assert_eq!(&out, want);
        }
        // The real `LongDerived` constants: the hard memory cap is exact.
        assert_eq!(
            LONG_DERIVED_BLOOM_WORDS * std::mem::size_of::<AtomicU64>()
                + LONG_DERIVED_BUCKETS * std::mem::size_of::<LongBucket>()
                + LONG_DERIVED_ARENA_QWORDS * std::mem::size_of::<AtomicU64>(),
            16 * 1024 + 512 * 1024 + 3 * 1024 * 1024
        );
    }

    #[test]
    fn concurrent_fast_table_and_long_derived_16_thread_stress_with_caps() {
        use std::sync::Arc;

        // Stress BOTH FastTable (with tiny `max_derived` & tiny overflow cap) AND LongDerived
        // (with tiny 16-bucket, 512-word cap) under 16 concurrent threads hammering overlapping
        // 0x00/0xFF, 1..=4 inline, 5..=15 overflow, and 16..=320 B long pieces into cap exhaustion!
        let mut static_entries = Vec::new();
        for k in 0..20u32 {
            let b = format!("st{k:02}").into_bytes();
            let (lo, hi) = key15_any_slice(&b);
            static_entries.push((lo, hi, 500 + k));
        }
        // Include all-0x00 and all-0xFF static keys too.
        let (z_lo, z_hi) = key15_any_slice(&[0x00u8; 8]);
        static_entries.push((z_lo, z_hi, 600));
        let (f_lo, f_hi) = key15_any_slice(&[0xFFu8; 15]);
        static_entries.push((f_lo, f_hi, 601));

        let ft = Arc::new(FastTable::with_config(&static_entries, 64, 96));
        let ld = Arc::new(LongDerived::with_capacity(16, 512).expect("alloc LongDerived"));

        let mut short_cases: Vec<(Vec<u8>, Vec<u32>)> = Vec::new();
        for k in 0..200u32 {
            let (bytes, toks) = match k % 4 {
                0 => {
                    let mut b = vec![0x00u8; 6];
                    b[0..4].copy_from_slice(&k.to_le_bytes());
                    (b, vec![10 + k, 20 + k]) // 2 inline tokens
                }
                1 => {
                    let mut b = vec![0xFFu8; 11];
                    b[0..4].copy_from_slice(&k.to_le_bytes());
                    (b, vec![10 + k, 20 + k, 30 + k, 40 + k]) // 4 inline tokens
                }
                2 => {
                    let mut b = vec![0xAAu8; 15];
                    b[0..4].copy_from_slice(&k.to_le_bytes());
                    (b, vec![1 + k, 2 + k, 3 + k, 4 + k, 5 + k, 6 + k, 7 + k]) // 7 overflow tokens
                }
                _ => {
                    let mut b = vec![0x55u8; 12];
                    b[0..4].copy_from_slice(&k.to_le_bytes());
                    (b, vec![100 + k, 200 + k, 300 + k, 400 + k, 500 + k]) // 5 overflow tokens
                }
            };
            short_cases.push((bytes, toks));
        }
        let mut long_cases: Vec<(Vec<u8>, Vec<u32>)> = Vec::new();
        for k in 0..150u32 {
            let len = if k % 15 == 0 {
                300 // oversized (>255 B) exercising 25% cap path
            } else {
                16 + (k as usize % 33)
            };
            let mut b = vec![if k % 2 == 0 { 0x00 } else { 0xFF }; len];
            b[0..4].copy_from_slice(&k.to_le_bytes());
            let toks = vec![10_000 + k, 20_000 + k, 30_000 + k, 40_000 + k];
            long_cases.push((b, toks));
        }

        let short_cases = Arc::new(short_cases);
        let long_cases = Arc::new(long_cases);
        let static_entries = Arc::new(static_entries);
        let barrier = Arc::new(std::sync::Barrier::new(16));

        let mut handles = Vec::with_capacity(16);
        for tid in 0..16usize {
            let ft = Arc::clone(&ft);
            let ld = Arc::clone(&ld);
            let short_cases = Arc::clone(&short_cases);
            let long_cases = Arc::clone(&long_cases);
            let static_entries = Arc::clone(&static_entries);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let mut out = Vec::new();
                barrier.wait();
                for round in 0..4usize {
                    // Verify every static entry remains visible and exact under concurrent derived writes.
                    for &(lo, hi, id) in static_entries.iter() {
                        assert_eq!(ft.lookup_static(lo, hi), Some(id));
                        out.clear();
                        let h = hash_key15(lo, hi);
                        assert_eq!(ft.probe_and_push(lo, hi, h, &mut out), FastProbe::Hit);
                        assert_eq!(out, vec![id]);
                    }
                    // Hammer short derived entries (inline + overflow + cap exhaustion).
                    let ns = short_cases.len();
                    for j in 0..ns {
                        let idx = (j + tid * 19 + round * 7) % ns;
                        let (bytes, want) = &short_cases[idx];
                        let (lo, hi) = key15_any_slice(bytes);
                        let h = hash_key15(lo, hi);
                        out.clear();
                        let probe = ft.probe_and_push(lo, hi, h, &mut out);
                        if probe == FastProbe::Hit {
                            assert_eq!(&out, want, "FastTable corruption tid={tid} idx={idx}");
                        } else if probe == FastProbe::MissHasSpace {
                            ft.insert_derived(lo, hi, h, want);
                        }
                        assert_eq!(ft.lookup_static(lo, hi), None);
                    }
                    // Hammer long derived entries into bucket & arena cap exhaustion.
                    let nl = long_cases.len();
                    for j in 0..nl {
                        let idx = (j + tid * 23 + round * 11) % nl;
                        let (bytes, want) = &long_cases[idx];
                        let h = hash_long_piece(bytes);
                        out.clear();
                        let probe = ld.get_and_push(h, bytes, &mut out);
                        if probe == LongProbe::Hit {
                            assert_eq!(&out, want, "LongDerived corruption tid={tid} idx={idx}");
                        } else if probe == LongProbe::MissHasSpace {
                            ld.insert(h, bytes, want);
                        }
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("concurrent cap-stress worker panicked");
        }

        // Assert strict hard-cap and zero-zombie invariants after 16-thread stress.
        assert!(ft.derived_count() > 0);
        assert!(ft.derived_count() <= ft.max_derived);
        for line in ft.lines.iter() {
            for slot in &line.0 {
                assert_ne!(slot.hi.load(Ordering::Relaxed), 1, "zombie BUSY slot");
            }
        }
        if let Some(Some(ov)) = ft.overflow.get() {
            assert!(ov.len.0.load(Ordering::Relaxed) as usize <= ov.words.len());
        }
        assert!(ld.total_arena_used() > 0);
        assert!(ld.total_arena_used() <= ld.arena.len());
    }

    #[test]
    fn tls_piece_cache_safe_during_thread_exit_destructors() {
        use std::cell::RefCell;
        use std::sync::Arc;

        let mut vocab = base_byte_vocab();
        vocab.push((b"ab".to_vec(), 300));
        let pairs = vec![(b'a' as u32, b'b' as u32, 0, 300)];
        let bpe = Arc::new(Bpe::new(&vocab, &pairs).unwrap());

        struct ExitEncoder(Option<Arc<Bpe>>);
        impl Drop for ExitEncoder {
            fn drop(&mut self) {
                if let Some(bpe) = self.0.take() {
                    let mut out = Vec::new();
                    bpe.encode_piece_at(b"ab_short_miss", 0, 13, &mut out);
                    let long = b"ab_long_miss_0123456789abcdef_0123456789abcdef";
                    out.clear();
                    bpe.encode_piece_at(long, 0, long.len(), &mut out);
                    assert_eq!(out[0], 300);
                }
            }
        }

        // Register a TLS destructor both before and after warming `TLS_PIECE_CACHE` so at least
        // one destructor runs after `TLS_PIECE_CACHE` is destroyed during thread teardown.
        thread_local! {
            static EXIT_A: RefCell<ExitEncoder> = const { RefCell::new(ExitEncoder(None)) };
            static EXIT_B: RefCell<ExitEncoder> = const { RefCell::new(ExitEncoder(None)) };
        }

        let bpe_t = Arc::clone(&bpe);
        std::thread::spawn(move || {
            EXIT_A.with(|c| c.borrow_mut().0 = Some(Arc::clone(&bpe_t)));
            let mut out = Vec::new();
            // Warm both inline and long TLS caches on this thread.
            for k in 0..1200u32 {
                let s = format!("ab{k:04}cd");
                out.clear();
                bpe_t.encode_piece_at(s.as_bytes(), 0, s.len(), &mut out);
            }
            for k in 0..300u32 {
                let s = format!("ab_long_piece_{k:04}_0123456789abcdef0123456789");
                out.clear();
                bpe_t.encode_piece_at(s.as_bytes(), 0, s.len(), &mut out);
            }
            EXIT_B.with(|c| c.borrow_mut().0 = Some(bpe_t));
        })
        .join()
        .expect("thread exit destructors must not panic or abort");
    }

    #[test]
    fn cjk_premerge_order_a_order_b_2ab_fallback_and_utf8_2b_exactness() {
        let mut vocab = base_byte_vocab();
        let mut pairs = Vec::new();

        // Char A: "中" (U+4E2D = E4 B8 AD) -> Order A: (E4, B8)->300 @ r=10, (300, AD)->301 @ r=20
        let zhong = "中".as_bytes();
        vocab.push((zhong[..2].to_vec(), 300));
        vocab.push((zhong.to_vec(), 301));
        pairs.push((zhong[0] as u32, zhong[1] as u32, 10, 300));
        pairs.push((300, zhong[2] as u32, 20, 301));

        // Char B: "文" (U+6587 = E6 96 87) -> Order B: (96, 87)->302 @ r=12, (E6, 302)->303 @ r=22
        let wen = "文".as_bytes();
        vocab.push((wen[1..].to_vec(), 302));
        vocab.push((wen.to_vec(), 303));
        pairs.push((wen[1] as u32, wen[2] as u32, 12, 302));
        pairs.push((wen[0] as u32, 302, 22, 303));

        // Char C: "国" (U+56FD = E5 9B BD) -> PM_2AB only: (E5, 9B)->304 @ r=14, no 3-byte token
        let guo = "国".as_bytes();
        vocab.push((guo[..2].to_vec(), 304));
        pairs.push((guo[0] as u32, guo[1] as u32, 14, 304));

        // Char D: "人" (U+4EBA = E4 BA BA) -> Order A: (E4, BA)->305 @ r=11, (305, BA)->306 @ r=40
        // plus a right-neighbor steal (BA, E6)->307 @ r=30 (< 40) so PM_1TOK is blocked when
        // followed by "文" (starts with E6), exercising `cjk_2ab_fallback`!
        let ren = "人".as_bytes();
        vocab.push((ren[..2].to_vec(), 305));
        vocab.push((ren.to_vec(), 306));
        vocab.push((vec![ren[2], wen[0]], 307));
        pairs.push((ren[0] as u32, ren[1] as u32, 11, 305));
        pairs.push((305, ren[2] as u32, 40, 306));
        pairs.push((ren[2] as u32, wen[0] as u32, 30, 307));

        // 2-byte UTF-8: "é" (U+00E9 = C3 A9) -> 308 @ r=15
        let eacute = "é".as_bytes();
        vocab.push((eacute.to_vec(), 308));
        pairs.push((eacute[0] as u32, eacute[1] as u32, 15, 308));

        // 2-char CJK word: ("中", "文") -> 600 @ r=50 (cold pair >= 512, wall token!)
        vocab.push(("中文".as_bytes().to_vec(), 600));
        pairs.push((301, 303, 50, 600));

        let bpe = Bpe::new(&vocab, &pairs).unwrap();
        let MergeEngine::Compact(c) = &bpe.engine else {
            panic!("expected CompactEngine");
        };
        assert_eq!(c.cjk_premerge[0x4E2D - CJK_BASE] & PM_KIND_MASK, PM_1TOK);
        assert_eq!(c.cjk_premerge[0x6587 - CJK_BASE] & PM_KIND_MASK, PM_1TOK);
        assert_eq!(c.cjk_premerge[0x56FD - CJK_BASE] & PM_KIND_MASK, PM_2AB);
        assert_eq!(c.cjk_premerge[0x4EBA - CJK_BASE] & PM_KIND_MASK, PM_1TOK);
        assert_eq!(c.cjk_2ab_fallback[0xBA ^ 0x80] & PM_KIND_MASK, PM_2AB);
        assert_eq!(
            c.utf8_premerge2[((0xC3 - UTF8_2B_BASE) << 6) | (0xA9 ^ 0x80)] & PM_KIND_MASK,
            PM_1TOK
        );
        // Token 600 ("中文") never merges left or right -> both transitive walls set!
        assert_eq!(c.wall_flags(600), WALL_TR_NO_RIGHT | WALL_TR_NO_LEFT);

        let samples: Vec<Vec<u8>> = vec![
            "中文".as_bytes().to_vec(),
            "中文国人é".as_bytes().to_vec(),
            "人文".as_bytes().to_vec(), // right-neighbor steal blocks PM_1TOK on "人", hits fallback!
            "中文人文国中文é中文".as_bytes().to_vec(),
            // Invalid UTF-8 bytes starting with CJK / 2-byte leads must never panic or mismatch.
            vec![0xE4, 0x20, 0xAD, 0xE6, 0xFF, 0xC3, 0x00, 0xE4, 0xB8, 0xAD],
            // Exercise scan (4..32 syms), stack heap (33..255 syms), and vec heap (>255 syms).
            "中文人文国é".repeat(5).into_bytes(),
            "中文人文国é".repeat(20).into_bytes(),
            "中文人文国é".repeat(70).into_bytes(),
        ];
        for s in &samples {
            let want = ref_bpe(&bpe.byte_id, &pairs, s);
            let mut got = Vec::new();
            bpe.bpe_any(s, &mut got);
            assert_eq!(got, want, "bpe_any mismatch on len={}", s.len());
        }
    }

    #[test]
    fn premerge_blocks_boundary_steals_ties_and_rank_inversions() {
        let mut vocab = base_byte_vocab();
        let mut pairs = Vec::new();

        // "中" = E4 B8 AD: (E4, B8)->300 @ r=50, (300, AD)->301 @ r=100
        let zhong = "中".as_bytes();
        vocab.push((zhong[..2].to_vec(), 300));
        vocab.push((zhong.to_vec(), 301));
        pairs.push((zhong[0] as u32, zhong[1] as u32, 50, 300));
        pairs.push((300, zhong[2] as u32, 100, 301));

        // 1. Left-neighbor steal of b0 at r=49 (< 50): ('x', E4)->310 @ r=49
        vocab.push((vec![b'x', zhong[0]], 310));
        pairs.push((b'x' as u32, zhong[0] as u32, 49, 310));

        // 2. Left-neighbor steal of intermediate t01 at r=80 (< 100): ('y', 300)->311 @ r=80
        vocab.push((vec![b'y', zhong[0], zhong[1]], 311));
        pairs.push((b'y' as u32, 300, 80, 311));

        // 3. Rank-inversion early-fire counterexample:
        //    ('c', 'd')->320 @ r=81 (< 100), AND (301 "中", 'c')->321 @ r=60 (< 81 < 100)!
        //    In exact BPE on "中cd":
        //      r=50: (E4, B8)->300
        //      r=81: ('c', 'd')->320  (301 does NOT exist yet!)
        //      r=100: (300, AD)->301
        //      Result: [301, 320].
        //    If "中" were naively pre-merged to 301 at time 0, (301, 'c')->321 would fire at r=60!
        vocab.push((b"cd".to_vec(), 320));
        let mut zhong_c = zhong.to_vec();
        zhong_c.push(b'c');
        vocab.push((zhong_c, 321));
        pairs.push((b'c' as u32, b'd' as u32, 81, 320));
        pairs.push((301, b'c' as u32, 60, 321));

        // 4. Right-neighbor steal of b2 at r=95 (< 100): (AD, 'z')->322 @ r=95
        vocab.push((vec![zhong[2], b'z'], 322));
        pairs.push((zhong[2] as u32, b'z' as u32, 95, 322));

        // 5. Internal competition where (b1, b2) beats (b0, b1) on "一" (U+4E00 = E4 B8 80):
        //    (E4, B8)->300 @ r=50, (B8, 80)->330 @ r=45 (< 50), (300, 80)->331 @ r=90
        //    Order A must NOT pre-merge because r1=50 > r(B8,80)=45!
        let yi = "一".as_bytes();
        vocab.push((yi[1..].to_vec(), 330));
        vocab.push((yi.to_vec(), 331));
        pairs.push((yi[1] as u32, yi[2] as u32, 45, 330));
        pairs.push((300, yi[2] as u32, 90, 331));

        // 6. Rank-inversion on 2-byte UTF-8 "é" (C3 A9): (C3, A9)->340 @ r=91,
        //    (340, 'c')->341 @ r=61 (< 81 < 91). Exact BPE on "écd" must yield [340, 320]!
        let eacute = "é".as_bytes();
        vocab.push((eacute.to_vec(), 340));
        let mut ec = eacute.to_vec();
        ec.push(b'c');
        vocab.push((ec, 341));
        pairs.push((eacute[0] as u32, eacute[1] as u32, 91, 340));
        pairs.push((340, b'c' as u32, 61, 341));

        let bpe = Bpe::new(&vocab, &pairs).unwrap();
        assert!(
            matches!(bpe.engine, MergeEngine::Compact(_)),
            "counterexample fixture must exercise CompactEngine premerge"
        );
        let cases: Vec<Vec<u8>> = vec![
            "x中".as_bytes().to_vec(),
            "y中".as_bytes().to_vec(),
            "中cd".as_bytes().to_vec(),
            "中z".as_bytes().to_vec(),
            "一".as_bytes().to_vec(),
            "x一y中cd中z".as_bytes().to_vec(),
            "écd".as_bytes().to_vec(),
            "y中cdécdx中z".as_bytes().to_vec(),
        ];
        for s in &cases {
            let want = ref_bpe(&bpe.byte_id, &pairs, s);
            let mut got = Vec::new();
            bpe.bpe_any(s, &mut got);
            assert_eq!(got, want, "counterexample mismatch on {s:?}");
        }
        // Explicitly assert the rank-inversion outputs did NOT fire early.
        let mut out = Vec::new();
        bpe.bpe_any("中cd".as_bytes(), &mut out);
        assert_eq!(out, vec![301, 320]);
        out.clear();
        bpe.bpe_any("écd".as_bytes(), &mut out);
        assert_eq!(out, vec![340, 320]);
    }

    #[test]
    fn short_len_2_3_4_and_restrict_long_bloom_exactness() {
        let mut vocab = base_byte_vocab();
        vocab.push((b"aa".to_vec(), 300));
        vocab.push((b"aaa".to_vec(), 301));
        vocab.push((b"ab".to_vec(), 302));
        vocab.push((b"bc".to_vec(), 303));
        vocab.push((b"cd".to_vec(), 304));
        vocab.push((b"abc".to_vec(), 305));
        vocab.push((b"bcd".to_vec(), 306));
        vocab.push((b"abcd".to_vec(), 307));
        // Unreachable long token (>15 B) to verify `restrict_to_self_reaching` rebuilds `long_bloom`.
        let unreachable_long = b"unreachable_long_token_123456".to_vec();
        vocab.push((unreachable_long.clone(), 400));

        // Shared-rank merges (tiktoken style) to exercise every tie branch in len=3 and len=4.
        let pairs = vec![
            (b'a' as u32, b'a' as u32, 10, 300),
            (300, b'a' as u32, 20, 301),
            (b'a' as u32, b'b' as u32, 15, 302),
            (b'b' as u32, b'c' as u32, 15, 303), // same rank as ab!
            (b'c' as u32, b'd' as u32, 15, 304), // same rank as ab & bc!
            (302, b'c' as u32, 25, 305),
            (b'a' as u32, 303, 25, 305),
            (303, b'd' as u32, 25, 306),
            (305, b'd' as u32, 30, 307),
            (b'a' as u32, 306, 30, 307),
            (302, 304, 30, 307),
        ];
        // Note: shared rank with distinct merged ids falls back to WideEngine, so test CompactEngine
        // with distinct ranks first, plus repeated-byte ties (`"aaa"`, `"aaaa"`).
        let compact_pairs = vec![
            (b'a' as u32, b'a' as u32, 10, 300),
            (300, b'a' as u32, 20, 301),
            (b'a' as u32, b'b' as u32, 15, 302),
            (b'b' as u32, b'c' as u32, 16, 303),
            (b'c' as u32, b'd' as u32, 14, 304),
            (302, b'c' as u32, 25, 305),
            (b'a' as u32, 303, 25, 305),
            (303, b'd' as u32, 26, 306),
            (b'b' as u32, 304, 26, 306),
            (305, b'd' as u32, 30, 307),
            (b'a' as u32, 306, 30, 307),
            (302, 304, 30, 307),
        ];
        let mut bpe = Bpe::new(&vocab, &compact_pairs).unwrap();
        assert!(matches!(bpe.engine, MergeEngine::Compact(_)));

        for s in [
            &b"aa"[..],
            b"az",
            b"aaa",
            b"aab",
            b"baa",
            b"abc",
            b"bcd",
            b"xyz",
            b"aaaa",
            b"abcd",
            b"abcz",
            b"zabc",
            b"zbcd",
            b"aabb",
            b"zzzz",
        ] {
            let want = ref_bpe(&bpe.byte_id, &compact_pairs, s);
            let mut got = Vec::new();
            bpe.bpe_any(s, &mut got);
            assert_eq!(got, want, "short compact len={} s={s:?}", s.len());
        }

        // Verify `long_bloom` serves the long token before restriction and stops after restriction.
        assert_eq!(bpe.lookup(&unreachable_long), Some(400));
        let mut out = Vec::new();
        bpe.encode_piece_at(&unreachable_long, 0, unreachable_long.len(), &mut out);
        assert_eq!(out, vec![400]);

        let dropped = bpe.restrict_to_self_reaching(&vocab);
        assert_eq!(dropped, 1);
        assert_eq!(bpe.lookup(&unreachable_long), None);
        out.clear();
        bpe.encode_piece_at(&unreachable_long, 0, unreachable_long.len(), &mut out);
        assert_eq!(
            out,
            ref_bpe(&bpe.byte_id, &compact_pairs, &unreachable_long)
        );

        // Also check the WideEngine shared-rank case still matches ref_bpe.
        let wide_bpe = Bpe::new(&vocab, &pairs).unwrap();
        assert!(matches!(wide_bpe.engine, MergeEngine::Wide(_)));
        for s in [&b"abc"[..], b"bcd", b"abcd", b"aaaa"] {
            let want = ref_bpe(&wide_bpe.byte_id, &pairs, s);
            let mut got = Vec::new();
            wide_bpe.bpe_any(s, &mut got);
            assert_eq!(got, want, "wide tie s={s:?}");
        }
    }

    #[test]
    fn premerge_clamps_public_scan_max_to_scan_cap() {
        let mut vocab = base_byte_vocab();
        let zhong = "中".as_bytes();
        let wen = "文".as_bytes();
        vocab.push((zhong[..2].to_vec(), 300));
        vocab.push((zhong.to_vec(), 301));
        vocab.push((wen[..2].to_vec(), 302));
        vocab.push((wen.to_vec(), 303));
        vocab.push(("中文".as_bytes().to_vec(), 304));
        vocab.push(("文中".as_bytes().to_vec(), 305));
        let pairs = vec![
            (zhong[0] as u32, zhong[1] as u32, 0, 300),
            (300, zhong[2] as u32, 1, 301),
            (wen[0] as u32, wen[1] as u32, 2, 302),
            (302, wen[2] as u32, 3, 303),
            // Keep 301 and 303 non-walls so `"中文".repeat(reps)` stays one unbroken >SCAN_CAP segment.
            (301, 303, 4, 304),
            (303, 301, 5, 305),
        ];
        let mut bpe = Bpe::new(&vocab, &pairs).unwrap();
        // Safe public callers may set `scan_max > SCAN_CAP`; pre-merged segments with `> SCAN_CAP`
        // symbols must still route to heap paths without overflowing `bpe_scan_syms_impl`'s stack.
        bpe.scan_max = usize::MAX;
        for reps in [60usize, 140, 300] {
            let s = "中文".repeat(reps).into_bytes();
            let want = ref_bpe(&bpe.byte_id, &pairs, &s);
            let mut got = Vec::new();
            bpe.bpe_any(&s, &mut got);
            assert_eq!(got, want, "scan_max=MAX mismatch on reps={reps}");
        }
    }

    #[test]
    fn ascii_premerge_exactness_ties_steals_inversions_and_all_lengths() {
        let mut vocab = base_byte_vocab();
        let mut pairs = Vec::new();

        // Direct ASCII merges across low (<512), mid (512..2048), and high (>=2048) token IDs.
        vocab.push((b"ab".to_vec(), 300));
        vocab.push((b"aa".to_vec(), 301));
        vocab.push((b"  ".to_vec(), 302));
        vocab.push((b"cd".to_vec(), 700)); // in 512..2048 (remapped hot!)
        vocab.push((b"ef".to_vec(), 2500)); // >= 2048 (cold!)
        vocab.push((b"gh".to_vec(), 701));
        vocab.push((b"xy".to_vec(), 702));
        vocab.push((b"pq".to_vec(), 703));
        vocab.push((b"qr".to_vec(), 704));
        vocab.push((b"yz".to_vec(), 705));

        // Core ASCII byte-pair merges.
        pairs.push((b'a' as u32, b'b' as u32, 50, 300));
        pairs.push((b'a' as u32, b'a' as u32, 20, 301)); // repeated-char leftmost tie ("aaa", "aaaa")
        pairs.push((b' ' as u32, b' ' as u32, 10, 302)); // repeated-space leftmost tie ("   ", "    ")
        pairs.push((b'c' as u32, b'd' as u32, 40, 700));
        pairs.push((b'e' as u32, b'f' as u32, 30, 2500));
        pairs.push((b'g' as u32, b'h' as u32, 100, 701));
        pairs.push((b'x' as u32, b'y' as u32, 80, 702));
        pairs.push((b'p' as u32, b'q' as u32, 60, 703));
        pairs.push((b'q' as u32, b'r' as u32, 55, 704)); // steals 'q' from ('p','q') at r=55 < 60
        pairs.push((b'y' as u32, b'z' as u32, 90, 705));

        // 1. Multi-byte left token ending in 'd' stealing 'a' from ("ab" @ r=50) at r=45 (< 50):
        //    ("cd", 'a') -> 710 @ r=45. Exact BPE on "cdab" must merge cd (40) -> (cd,a) (45) -> [710, 'b']!
        vocab.push((b"cda".to_vec(), 710));
        pairs.push((700, b'a' as u32, 45, 710));

        // 2. Multi-byte right token starting in 'e' stealing 'b' from ("ab" @ r=50) at r=48 (< 50):
        //    ('b', "ef") -> 711 @ r=48. Exact BPE on "abef" must merge ef (30) -> ('b',ef) (48) -> ['a', 711]!
        vocab.push((b"bef".to_vec(), 711));
        pairs.push((b'b' as u32, 2500, 48, 711));

        // 3. Left rank-inversion early-fire counterexample:
        //    ("gh" @ r=100), ("xy" @ r=80), ('y', "gh") -> 712 @ r=61 (< 80 < 100).
        //    Exact BPE on "xygh" merges xy (80) before gh (100) exists -> [702, 701], NOT ['x', 712]!
        vocab.push((b"ygh".to_vec(), 712));
        pairs.push((b'y' as u32, 701, 61, 712));

        // 4. Right rank-inversion early-fire counterexample:
        //    ("gh" @ r=100), ("yz" @ r=90), ("gh", 'y') -> 713 @ r=65 (< 90 < 100).
        //    Exact BPE on "ghyz" merges yz (90) before gh (100) exists -> [701, 705], NOT [713, 'z']!
        vocab.push((b"ghy".to_vec(), 713));
        pairs.push((701, b'y' as u32, 65, 713));

        // 5. Higher-level chain merges + repeated-char continuation + non-ASCII neighbor steal.
        vocab.push((b"aaa".to_vec(), 714));
        pairs.push((301, b'a' as u32, 25, 714));
        vocab.push((b"   ".to_vec(), 715));
        pairs.push((302, b' ' as u32, 15, 715));
        vocab.push((b"abab".to_vec(), 716));
        pairs.push((300, 300, 120, 716));
        // Non-ASCII byte 0xFF stealing 'e' from ("ef" @ r=30) at r=28 (< 30)!
        vocab.push((vec![0xFF, b'e'], 717));
        pairs.push((0xFFu32, b'e' as u32, 28, 717));
        // Non-ASCII byte 0x00 merging with 'f' at r=29 (< 30)!
        vocab.push((vec![b'f', 0x00], 718));
        pairs.push((b'f' as u32, 0x00u32, 29, 718));
        // CJK "中" interacting next to ASCII pairs.
        let zhong = "中".as_bytes();
        vocab.push((zhong[..2].to_vec(), 719));
        vocab.push((zhong.to_vec(), 720));
        pairs.push((zhong[0] as u32, zhong[1] as u32, 12, 719));
        pairs.push((719, zhong[2] as u32, 13, 720));
        // Unreachable vocab token to exercise `restrict_to_self_reaching` (`ignore_merges = false`).
        vocab.push((b"cdab".to_vec(), 799));

        let mut bpe = Bpe::new(&vocab, &pairs).unwrap();
        let MergeEngine::Compact(c) = &bpe.engine else {
            panic!("expected CompactEngine");
        };
        assert!(!c.ascii_premerge.is_empty());
        // Verify `cd` (700) was remapped into the dense 512x512 hot grid even though 700 >= 512.
        assert!(c.hot_remap[700] < HOT_GRID_DIM as u16);

        // Explicit counterexample assertions.
        let mut out = Vec::new();
        bpe.bpe_any(b"cdab", &mut out);
        assert_eq!(out, vec![710, b'b' as u32]);
        out.clear();
        bpe.bpe_any(b"abef", &mut out);
        assert_eq!(out, vec![b'a' as u32, 711]);
        out.clear();
        bpe.bpe_any(b"xygh", &mut out);
        assert_eq!(out, vec![702, 701]);
        out.clear();
        bpe.bpe_any(b"ghyz", &mut out);
        assert_eq!(out, vec![701, 705]);
        out.clear();
        bpe.bpe_any(b"xyghyz", &mut out);
        assert_eq!(out, ref_bpe(&bpe.byte_id, &pairs, b"xyghyz"));

        // Exercise `restrict_to_self_reaching` (`ignore_merges = false`) — "cdab" (799) must be dropped.
        assert_eq!(bpe.lookup(b"cdab"), Some(799));
        let dropped = bpe.restrict_to_self_reaching(&vocab);
        assert!(dropped >= 1);
        assert_eq!(bpe.lookup(b"cdab"), None);

        // Exhaustive check across ALL lengths n = 2..=64, 0x00..=0xFF, mixed ASCII+CJK, and all 3 SimdCaps.
        let mut cases: Vec<Vec<u8>> = vec![
            b"aaa".to_vec(),
            b"aaaa".to_vec(),
            b"aaaaa".to_vec(),
            b"   ".to_vec(),
            b"    ".to_vec(),
            b"     ".to_vec(),
            b"cdabef".to_vec(),
            b"pqrst".to_vec(),
            b"abpqrab".to_vec(),
            b"xyghyzabefcdab".to_vec(),
            vec![0xFF, b'e', b'f', 0x00, b'a', b'b', 0x80, 0xFE],
            vec![0xF0, 0x9F, 0x98, 0x80, 0xF0, 0x9F, 0x98, 0x81], // pure 4-byte emoji (RawBytesOnly)
            [b"abab".as_slice(), zhong, b"efghyz".as_slice()].concat(),
        ];
        let pat_ascii = b"abaa  cdabefxyghyzpqrabef  aaa";
        let pat_mixed: Vec<u8> = [
            b"ab".as_slice(),
            zhong,
            &[0xFF, b'e', b'f', 0x00],
            b"xyghyzpqr  aaa",
        ]
        .concat();
        #[cfg(not(miri))]
        let test_lens: Vec<usize> = (2..=64).collect();
        #[cfg(miri)]
        let test_lens: Vec<usize> = vec![4, 5, 16, 32, 33, 48];
        for len in test_lens {
            cases.push((0..len).map(|i| pat_ascii[i % pat_ascii.len()]).collect());
            cases.push((0..len).map(|i| pat_mixed[i % pat_mixed.len()]).collect());
            // Deterministic pseudo-random byte pattern over full 0x00..=0xFF.
            cases.push(
                (0..len)
                    .map(|i| ((len * 73 + i * 41 + 19) & 0xFF) as u8)
                    .collect(),
            );
        }

        let expected: Vec<Vec<u32>> = cases
            .iter()
            .map(|s| ref_bpe(&bpe.byte_id, &pairs, s))
            .collect();
        for cap in [
            crate::SimdCap::Native,
            crate::SimdCap::Bits128,
            crate::SimdCap::Scalar,
        ] {
            bpe.set_simd_cap(cap);
            for (s, want) in cases.iter().zip(&expected) {
                let mut got_any = Vec::new();
                bpe.bpe_any(s, &mut got_any);
                assert_eq!(
                    &got_any,
                    want,
                    "bpe_any cap={cap:?} len={} s={s:?}",
                    s.len()
                );

                let mut got_scan = Vec::new();
                bpe.bpe_scan(s, &mut got_scan);
                assert_eq!(
                    &got_scan,
                    want,
                    "bpe_scan cap={cap:?} len={} s={s:?}",
                    s.len()
                );

                let mut got_heap = Vec::new();
                bpe.bpe_heap(s, &mut got_heap);
                assert_eq!(
                    &got_heap,
                    want,
                    "bpe_heap cap={cap:?} len={} s={s:?}",
                    s.len()
                );

                if bpe.lookup(s).is_none() {
                    let mut got_enc = Vec::new();
                    bpe.encode_piece_at(s, 0, s.len(), &mut got_enc);
                    assert_eq!(
                        &got_enc,
                        want,
                        "encode_piece_at cap={cap:?} len={} s={s:?}",
                        s.len()
                    );
                }
            }
        }
    }

    #[test]
    fn strict_monotonic_merged_id_uses_id_as_rank_without_rank_table() {
        // Non-constant offsets (`m - r` jumps from 256 to 267 to 289, Qwen4/Qwen3.8 style) with
        // strictly monotonic `(r, m)` must compress `rank_to_merged` to empty (`rank_offset = Some(0)`)
        // and match exact reference BPE both without and with last-wins duplicate overwrites.
        let mut vocab = base_byte_vocab();
        vocab.push((b"ab".to_vec(), 256));
        vocab.push((b"cd".to_vec(), 268)); // gap of 11 (e.g. skipped special tokens)
        vocab.push((b"abcd".to_vec(), 291)); // another gap
        vocab.push((b"ef".to_vec(), 292));
        vocab.push((b"cdef".to_vec(), 350));

        let pairs = vec![
            (b'a' as u32, b'b' as u32, 0, 256),
            (b'c' as u32, b'd' as u32, 1, 268),
            (256, 268, 2, 291),
            (b'e' as u32, b'f' as u32, 3, 292),
            (268, 292, 4, 350),
        ];
        let bpe = Bpe::new(&vocab, &pairs).unwrap();
        let MergeEngine::Compact(c) = &bpe.engine else {
            panic!("expected CompactEngine");
        };
        assert_eq!(c.rank_offset, Some(0));
        assert!(c.rank_to_merged.is_empty());
        // Verify `Bpe::pair`'s order-isomorphic priority contract under ID-as-rank mode.
        let p_ab = bpe.pair(b'a' as u32, b'b' as u32);
        let p_cd = bpe.pair(b'c' as u32, b'd' as u32);
        let p_ef = bpe.pair(b'e' as u32, b'f' as u32);
        assert_eq!(p_ab as u32, 256);
        assert_eq!(p_cd as u32, 268);
        assert_eq!(p_ef as u32, 292);
        assert!((p_ab >> 32) < (p_cd >> 32) && (p_cd >> 32) < (p_ef >> 32));
        assert_eq!(bpe.pair(b'z' as u32, b'z' as u32), NO_MERGE);

        for s in [
            &b"abcd"[..],
            b"cdef",
            b"abcdef",
            b"abcdcdefabcd",
            b"zzzzabcdefzzzz",
        ] {
            let want = ref_bpe(&bpe.byte_id, &pairs, s);
            let mut got = Vec::new();
            bpe.bpe_any(s, &mut got);
            assert_eq!(got, want, "use_id_as_rank mismatch on {s:?}");
        }

        // Also test duplicate last-wins overwrite while strictly monotonic.
        let dup_pairs = vec![
            (b'a' as u32, b'b' as u32, 0, 256),
            (b'c' as u32, b'd' as u32, 1, 268),
            (b'a' as u32, b'b' as u32, 2, 291), // overwrites (a,b) to merged=291 at higher rank
            (291, 268, 3, 350),
        ];
        let mut vocab_dup = base_byte_vocab();
        vocab_dup.push((b"ab".to_vec(), 256));
        vocab_dup.push((b"cd".to_vec(), 268));
        vocab_dup.push((b"ab".to_vec(), 291));
        vocab_dup.push((b"abcd".to_vec(), 350));
        let bpe_dup = Bpe::new(&vocab_dup, &dup_pairs).unwrap();
        let MergeEngine::Compact(cd) = &bpe_dup.engine else {
            panic!("expected CompactEngine on monotonic overwrite");
        };
        assert_eq!(cd.rank_offset, Some(0));
        assert!(cd.rank_to_merged.is_empty());
        let mut out = Vec::new();
        bpe_dup.bpe_any(b"abcdabcd", &mut out);
        assert_eq!(out, ref_bpe(&bpe_dup.byte_id, &dup_pairs, b"abcdabcd"));
    }

    #[test]
    fn aliased_single_byte_token_ids_preserve_all_byte_pair_merges() {
        // Two distinct single-byte entries sharing the same token ID (`b'a'` and `b'z'` both map to
        // `b'a' as u32`): `CompactEngine::try_new` must still populate `byte_pair` for BOTH `b'a'`
        // and `b'z'` rather than letting the later alias overwrite `byte_of_id[tid]`.
        let mut vocab = base_byte_vocab();
        vocab[b'z' as usize].1 = b'a' as u32;
        vocab.push((b"ab".to_vec(), 300));
        vocab.push((b"ca".to_vec(), 301));
        vocab.push((b"cab".to_vec(), 302));
        let tid_a = b'a' as u32;
        let pairs = vec![
            (tid_a, b'b' as u32, 0, 300),
            (b'c' as u32, tid_a, 1, 301),
            (b'c' as u32, 300, 2, 302),
        ];
        let bpe = Bpe::new(&vocab, &pairs).unwrap();
        let MergeEngine::Compact(c) = &bpe.engine else {
            panic!("expected CompactEngine");
        };
        assert_ne!(
            c.byte_pair[((b'a' as usize) << 8) | (b'b' as usize)],
            NO_RANK_U32
        );
        assert_ne!(
            c.byte_pair[((b'z' as usize) << 8) | (b'b' as usize)],
            NO_RANK_U32
        );
        assert_ne!(
            c.byte_pair[((b'c' as usize) << 8) | (b'a' as usize)],
            NO_RANK_U32
        );
        assert_ne!(
            c.byte_pair[((b'c' as usize) << 8) | (b'z' as usize)],
            NO_RANK_U32
        );

        for s in [
            &b"ab"[..],
            b"zb",
            b"cab",
            b"czb",
            b"abzbczbcabzb",
            b"xxabxxzbxxczbxxcabxxabzbczb",
        ] {
            let want = ref_bpe(&bpe.byte_id, &pairs, s);
            let mut got = Vec::new();
            bpe.bpe_any(s, &mut got);
            assert_eq!(got, want, "bpe_any mismatch on aliased bytes {s:?}");
            got.clear();
            bpe.bpe_scan(s, &mut got);
            assert_eq!(got, want, "bpe_scan mismatch on aliased bytes {s:?}");
            got.clear();
            bpe.bpe_heap(s, &mut got);
            assert_eq!(got, want, "bpe_heap mismatch on aliased bytes {s:?}");
        }
    }

    #[test]
    fn ascii2_lut_exact_ignore_merges_and_restrict_and_wide_u32_max() {
        let mut vocab = base_byte_vocab();
        vocab.push((b"ab".to_vec(), 300)); // self-reaching via merge
        vocab.push((b"xy".to_vec(), 301)); // unreachable short -> [x, y] after restrict
        vocab.push((b"cd".to_vec(), 302)); // vocab differs from merge target 303
        vocab.push((b"c_d".to_vec(), 303)); // target id for ('c', 'd') merge
        vocab.push((b"ef".to_vec(), 304)); // overwritten by duplicate below (last wins)
        vocab.push((b"ef".to_vec(), 305));
        vocab.push((vec![0x00, 0x00], 306)); // NUL pair
        vocab.push((vec![0x7F, 0x7F], 307)); // DEL pair
        vocab.push((vec![0x80, 0xFF], 308)); // non-ASCII 2-byte
        vocab.push((vec![0x7F, 0x80], 309)); // ASCII + non-ASCII 2-byte
        vocab.push((vec![0x80, 0x7F], 310)); // non-ASCII + ASCII 2-byte

        let pairs = vec![
            (b'a' as u32, b'b' as u32, 0, 300),
            (b'c' as u32, b'd' as u32, 1, 303),
            (0x00u32, 0x00u32, 2, 306),
        ];
        let mut bpe = Bpe::new(&vocab, &pairs).unwrap();
        assert!(matches!(bpe.engine, MergeEngine::Compact(_)));

        let check_piece = |bpe: &Bpe, pair: [u8; 2], want: &[u32]| {
            let mut got = Vec::new();
            bpe.encode_piece_at(&pair, 0, 2, &mut got);
            assert_eq!(got, want, "encode_piece_at mismatch for {pair:?}");
            if (pair[0] | pair[1]) < 0x80 {
                let v = bpe.ascii2()[((pair[0] as usize) << 7) | (pair[1] as usize)];
                let lut_ids = if v < ASCII2_SPLIT {
                    vec![v]
                } else if v == ASCII2_SPLIT {
                    vec![
                        bpe.byte_id()[pair[0] as usize],
                        bpe.byte_id()[pair[1] as usize],
                    ]
                } else {
                    let mut fb = Vec::new();
                    let (lo, hi) = key15_any_slice(&pair);
                    let h = hash_key15(lo, hi);
                    bpe.encode_short_fallback_idx(
                        lo,
                        hi,
                        bpe.home_probe().line_index(h),
                        &pair,
                        &mut fb,
                    );
                    fb
                };
                assert_eq!(lut_ids, want, "ascii2 LUT mismatch for {pair:?}");
            }
        };

        // ignore_merges = true: whole-vocab entries win (last-wins on duplicates).
        check_piece(&bpe, *b"ab", &[300]);
        check_piece(&bpe, *b"xy", &[301]);
        check_piece(&bpe, *b"cd", &[302]);
        check_piece(&bpe, *b"ef", &[305]);
        check_piece(&bpe, [0x00, 0x00], &[306]);
        check_piece(&bpe, [0x7F, 0x7F], &[307]);
        check_piece(&bpe, *b"az", &[b'a' as u32, b'z' as u32]);
        check_piece(&bpe, [0x80, 0xFF], &[308]);
        check_piece(&bpe, [0x7F, 0x80], &[309]);
        check_piece(&bpe, [0x80, 0x7F], &[310]);
        check_piece(&bpe, [0xC3, 0xA9], &[0xC3, 0xA9]);

        // ignore_merges = false (`restrict_to_self_reaching`): exact BPE rules win for all pairs.
        bpe.restrict_to_self_reaching(&vocab);
        check_piece(&bpe, *b"ab", &[300]);
        check_piece(&bpe, *b"xy", &[b'x' as u32, b'y' as u32]);
        check_piece(&bpe, *b"cd", &[303]);
        check_piece(&bpe, *b"ef", &[b'e' as u32, b'f' as u32]);
        check_piece(&bpe, [0x00, 0x00], &[306]);
        check_piece(&bpe, [0x7F, 0x7F], &[0x7F, 0x7F]);
        check_piece(&bpe, *b"az", &[b'a' as u32, b'z' as u32]);
        check_piece(&bpe, [0x80, 0xFF], &[0x80, 0xFF]);
        check_piece(&bpe, [0x7F, 0x80], &[0x7F, 0x80]);
        check_piece(&bpe, [0x80, 0x7F], &[0x80, 0x7F]);

        // Exhaustive check across key ASCII rows against reference BPE after restriction.
        for b0 in [0x00u8, 0x01, b' ', b'0', b'a', b'c', b'e', b'x', 0x7F] {
            for b1 in 0u8..128 {
                let pair = [b0, b1];
                let want = ref_bpe(bpe.byte_id(), &pairs, &pair);
                check_piece(&bpe, pair, &want);
            }
        }

        // WideEngine edge cases: 2-byte ASCII vocab/merge tokens with IDs `u32::MAX` (`ASCII2_FALLBACK`)
        // and `u32::MAX - 1` (`ASCII2_SPLIT`), single-byte `byte_id == u32::MAX - 1`, and aliased
        // single-byte IDs (`byte_id[b'p'] == byte_id[b'q']`) must not collide with LUT sentinels.
        let mut wide_vocab = base_byte_vocab();
        wide_vocab[b'k' as usize].1 = ASCII2_SPLIT; // single-byte id == u32::MAX - 1
        wide_vocab[b'q' as usize].1 = b'p' as u32; // aliased single-byte id: 'q' -> byte_id['p']
        wide_vocab.push((b"zz".to_vec(), u32::MAX));
        wide_vocab.push((b"yy".to_vec(), ASCII2_SPLIT));
        wide_vocab.push((b"ab".to_vec(), (1 << 20) + 7));
        wide_vocab.push((b"mn".to_vec(), ASCII2_SPLIT));
        wide_vocab.push((b"pr".to_vec(), (1 << 20) + 8));
        let wide_pairs = vec![
            (b'a' as u32, b'b' as u32, 0, (1 << 20) + 7),
            (b'm' as u32, b'n' as u32, 1, ASCII2_SPLIT), // merge target == ASCII2_SPLIT
            (b'p' as u32, b'r' as u32, 2, (1 << 20) + 8), // aliased 'p'/'q' merge target
        ];
        let mut wide_bpe = Bpe::new(&wide_vocab, &wide_pairs).unwrap();
        assert!(matches!(wide_bpe.engine, MergeEngine::Wide(_)));
        assert_eq!(
            wide_bpe.ascii2()[((b'z' as usize) << 7) | (b'z' as usize)],
            ASCII2_FALLBACK
        );
        assert_eq!(
            wide_bpe.ascii2()[((b'y' as usize) << 7) | (b'y' as usize)],
            ASCII2_FALLBACK
        );
        assert_eq!(
            wide_bpe.ascii2()[((b'm' as usize) << 7) | (b'n' as usize)],
            ASCII2_FALLBACK
        );
        check_piece(&wide_bpe, *b"zz", &[u32::MAX]);
        check_piece(&wide_bpe, *b"yy", &[ASCII2_SPLIT]);
        check_piece(&wide_bpe, *b"mn", &[ASCII2_SPLIT]);
        check_piece(&wide_bpe, *b"ab", &[(1 << 20) + 7]);
        check_piece(&wide_bpe, *b"pr", &[(1 << 20) + 8]);
        check_piece(&wide_bpe, *b"qr", &[(1 << 20) + 8]);
        check_piece(&wide_bpe, *b"kw", &[ASCII2_SPLIT, b'w' as u32]);
        check_piece(&wide_bpe, *b"qw", &[b'p' as u32, b'w' as u32]);
        wide_bpe.restrict_to_self_reaching(&wide_vocab);
        check_piece(&wide_bpe, *b"zz", &[b'z' as u32, b'z' as u32]);
        check_piece(&wide_bpe, *b"yy", &[b'y' as u32, b'y' as u32]);
        check_piece(&wide_bpe, *b"mn", &[ASCII2_SPLIT]);
        check_piece(&wide_bpe, *b"ab", &[(1 << 20) + 7]);
        check_piece(&wide_bpe, *b"pr", &[(1 << 20) + 8]);
        check_piece(&wide_bpe, *b"qr", &[(1 << 20) + 8]);
        check_piece(&wide_bpe, *b"kw", &[ASCII2_SPLIT, b'w' as u32]);
    }

    #[test]
    fn home_probe_ptr_static_derived_overflow_and_miss() {
        let mut vocab = base_byte_vocab();
        vocab.push((b"abc".to_vec(), 300));
        vocab.push((b"ab".to_vec(), 301));
        let pairs = vec![(b'a' as u32, b'b' as u32, 0, 301)];
        let bpe = Bpe::new(&vocab, &pairs).unwrap();

        // Pre-populate derived entries of lengths 2, 3, 4 (inline) and 6 (overflow).
        let mut tmp = Vec::new();
        for piece in [&b"abx"[..], &b"abxy"[..], &b"abxyz"[..], &b"abxyz01"[..]] {
            tmp.clear();
            bpe.encode_piece_at(piece, 0, piece.len(), &mut tmp);
        }

        let probe = bpe.home_probe();
        // Static vocab hit ("abc" -> [300])
        let (lo, hi) = key15_any_slice(b"abc");
        let idx = probe.line_index(hash_key15(lo, hi));
        let mut buf = [0xDEAD_BEEFu32; 4];
        // SAFETY: `idx` came from `probe.line_index(_)`, `buf` has 4 `u32`s.
        let end = unsafe { probe.probe_home_idx_ptr(lo, hi, idx, buf.as_mut_ptr()) };
        assert_eq!(
            end.map(|p| unsafe { p.offset_from(buf.as_ptr()) as usize }),
            Some(1)
        );
        assert_eq!(buf[0], 300);

        // Derived inline 3-token hit ("abxy" -> [301, 'x', 'y'])
        let (lo, hi) = key15_any_slice(b"abxy");
        let idx = probe.line_index(hash_key15(lo, hi));
        let end = unsafe { probe.probe_home_idx_ptr(lo, hi, idx, buf.as_mut_ptr()) };
        assert_eq!(
            end.map(|p| unsafe { p.offset_from(buf.as_ptr()) as usize }),
            Some(3)
        );
        assert_eq!(&buf[..3], &[301, b'x' as u32, b'y' as u32]);

        // Derived inline 4-token hit ("abxyz" -> [301, 'x', 'y', 'z'])
        let (lo, hi) = key15_any_slice(b"abxyz");
        let idx = probe.line_index(hash_key15(lo, hi));
        let end = unsafe { probe.probe_home_idx_ptr(lo, hi, idx, buf.as_mut_ptr()) };
        assert_eq!(
            end.map(|p| unsafe { p.offset_from(buf.as_ptr()) as usize }),
            Some(4)
        );
        assert_eq!(&buf[..4], &[301, b'x' as u32, b'y' as u32, b'z' as u32]);

        // Derived overflow 6-token entry ("abxyz01" -> must return None to trigger fallback)
        let (lo, hi) = key15_any_slice(b"abxyz01");
        let idx = probe.line_index(hash_key15(lo, hi));
        let end = unsafe { probe.probe_home_idx_ptr(lo, hi, idx, buf.as_mut_ptr()) };
        assert_eq!(end, None);

        // Unseen miss ("never_seen" -> must return None)
        let (lo, hi) = key15_any_slice(b"never_seen");
        let idx = probe.line_index(hash_key15(lo, hi));
        let end = unsafe { probe.probe_home_idx_ptr(lo, hi, idx, buf.as_mut_ptr()) };
        assert_eq!(end, None);
    }

    #[test]
    fn ascii_bit_tables_and_hash_key15_line_index_key() {
        for b in 0..256usize {
            assert_eq!(ASCII_LBIT[b], 1u64 << (PM_LSHIFT + ASCII_CLASS[b] as u32));
            assert_eq!(ASCII_RBIT[b], 1u64 << (PM_RSHIFT + ASCII_CLASS[b] as u32));
        }

        let bpe = Bpe::new(&base_byte_vocab(), &[]).unwrap();
        let probe = bpe.home_probe();
        let patterns: [&[u8]; 4] = [
            &[0x00; 16],
            &[0xFF; 16],
            &[
                0x00, 0x7F, 0x80, 0xFF, 0x01, 0xFE, 0x55, 0xAA, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66,
                0x77, 0x88,
            ],
            b"0123456789abcdef",
        ];
        for pat in patterns {
            for len in 2..=15usize {
                let (lo, hi) = key15_any_slice(&pat[..len]);
                assert_eq!(
                    probe.line_index_key(lo, hi),
                    probe.line_index(hash_key15(lo, hi))
                );
            }
        }

        // Trailing-space 2B vs 3B keys must not suffer exact 64-bit hash collisions.
        for (a, b) in [
            (&b"  "[..], &b"   "[..]),
            (&b"\n "[..], &b"\n  "[..]),
            (&b"\t "[..], &b"\t  "[..]),
            (&b"\r\n"[..], &b"\r\n "[..]),
            (&b"ab"[..], &b"ab "[..]),
        ] {
            let (lo_a, hi_a) = key15_any_slice(a);
            let (lo_b, hi_b) = key15_any_slice(b);
            assert_ne!(hash_key15(lo_a, hi_a), hash_key15(lo_b, hi_b));
        }
    }

    #[test]
    fn arena_new_and_restrict_match_public_api_sorted_and_unsorted() {
        let mut sorted_vocab = base_byte_vocab();
        sorted_vocab.push((b"ab".to_vec(), 300)); // self-reaching short
        sorted_vocab.push((b"xy".to_vec(), 301)); // unreachable short
        sorted_vocab.push((b"abc".to_vec(), 302)); // self-reaching 3B
        sorted_vocab.push((b"unreach_short".to_vec(), 303)); // unreachable 13B
        sorted_vocab.push((b"0123456789abcdef".to_vec(), 304)); // unreachable long
        sorted_vocab.push((b"ab_long_self_01234".to_vec(), 305)); // unreachable long
        let pairs = vec![
            (b'a' as u32, b'b' as u32, 0, 300),
            (300, b'c' as u32, 1, 302),
            // Also exercise duplicate cold pair overwrite path in CompactMerges.
            (b'a' as u32, b'b' as u32, 2, 300),
        ];

        // Build both sorted and unsorted ByteArenas (reversing entry order).
        let to_arena = |v: &[(Vec<u8>, u32)]| -> crate::ByteArena {
            let mut arena = crate::ByteArena::default();
            for (b, id) in v {
                let start = arena.bytes.len() as u32;
                arena.bytes.extend_from_slice(b);
                arena.entries.push((start, b.len() as u32, *id));
            }
            arena
        };
        let mut unsorted_vocab = sorted_vocab.clone();
        unsorted_vocab.reverse();

        for (label, vocab) in [("sorted", &sorted_vocab), ("unsorted", &unsorted_vocab)] {
            let arena = to_arena(vocab);
            for ignore_merges in [true, false] {
                let mut ref_bpe = Bpe::new(vocab, &pairs).unwrap();
                let ref_dropped = if ignore_merges {
                    0
                } else {
                    ref_bpe.restrict_to_self_reaching(vocab)
                };
                let (got_bpe, got_dropped) =
                    Bpe::new_from_arena(&arena, pairs.clone(), ignore_merges).unwrap();
                assert_eq!(got_dropped, ref_dropped, "{label} ignore={ignore_merges}");
                for sample in [
                    &b"ab"[..],
                    b"xy",
                    b"abc",
                    b"abxy",
                    b"unreach_short",
                    b"0123456789abcdef",
                    b"ab_long_self_01234",
                    b"abcxyabc",
                ] {
                    assert_eq!(
                        got_bpe.lookup(sample),
                        ref_bpe.lookup(sample),
                        "{label} ignore={ignore_merges} lookup {sample:?}"
                    );
                    let mut a = Vec::new();
                    let mut b = Vec::new();
                    got_bpe.encode_piece_at(sample, 0, sample.len(), &mut a);
                    ref_bpe.encode_piece_at(sample, 0, sample.len(), &mut b);
                    assert_eq!(a, b, "{label} ignore={ignore_merges} encode {sample:?}");
                }
            }
        }
    }

    #[test]
    fn new_from_tiktoken_arena_matches_bpe_new_and_rejects_invalid_inputs_miri() {
        let make_arena = |toks: &[&[u8]]| -> crate::kimi::TiktokenArena {
            let mut bytes = Vec::new();
            let mut offsets = Vec::with_capacity(toks.len() + 1);
            offsets.push(0u32);
            for &t in toks {
                bytes.extend_from_slice(t);
                offsets.push(bytes.len() as u32);
            }
            crate::kimi::TiktokenArena { bytes, offsets }
        };

        // 1. Valid tiktoken arena covering 1B, 2B (ASCII + non-ASCII), 3..=7B, 8..=15B, >=16B,
        //    and enough tokens to exercise `FastTable::lookup_static_mut_ref` hop chains.
        let mut toks_owned: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
        toks_owned.push(b"ab".to_vec()); // 256
        toks_owned.push(b"cd".to_vec()); // 257
        toks_owned.push(vec![0xC3, 0xA9]); // 258 (2B non-ASCII)
        toks_owned.push(b"abc".to_vec()); // 259 (3B = 256 + 'c')
        toks_owned.push(b"abcd".to_vec()); // 260 (4B = 256 + 257 = 259 + 'd')
        toks_owned.push(b"defgh".to_vec()); // 261 (5B)
        toks_owned.push(b"abcdefgh".to_vec()); // 262 (8B = 259 + 261)
        toks_owned.push(b"abcdefghijklmno".to_vec()); // 263 (15B)
        toks_owned.push(b"0123456789abcdef".to_vec()); // 264 (16B)
        toks_owned.push(b"0123456789abcdefab".to_vec()); // 265 (18B = 264 + 256)
        toks_owned.push(vec![0x00, 0xFF, 0x00]); // 266 (NUL/0xFF 3B)
        let extra = if cfg!(miri) { 40usize } else { 300usize };
        for k in 0..extra {
            toks_owned.push(format!("tk{k:04}z").into_bytes());
        }
        let toks_refs: Vec<&[u8]> = toks_owned.iter().map(Vec::as_slice).collect();
        let arena = make_arena(&toks_refs);

        // Reference `Bpe::new` built with naive HashMap pair synthesis.
        let mut by_bytes: FxHashMap<&[u8], u32> = FxHashMap::default();
        let mut vocab = Vec::with_capacity(toks_owned.len());
        for (r, b) in toks_owned.iter().enumerate() {
            by_bytes.insert(b.as_slice(), r as u32);
            vocab.push((b.clone(), r as u32));
        }
        let mut ref_pairs = Vec::new();
        for (r, b) in toks_owned.iter().enumerate() {
            for k in 1..b.len() {
                if let (Some(&l), Some(&rr)) = (by_bytes.get(&b[..k]), by_bytes.get(&b[k..])) {
                    ref_pairs.push((l, rr, r as u32, r as u32));
                }
            }
        }
        let ref_bpe = Bpe::new(&vocab, &ref_pairs).unwrap();
        let got_bpe = Bpe::new_from_tiktoken_arena(&arena).unwrap();
        assert_eq!(got_bpe.n_pairs, ref_bpe.n_pairs);
        assert_eq!(got_bpe.ascii2(), ref_bpe.ascii2());
        for sample in [
            &b"ab"[..],
            b"cd",
            &[0xC3, 0xA9],
            b"abc",
            b"abcd",
            b"abcdefgh",
            b"abcdefghijklmno",
            b"0123456789abcdef",
            b"0123456789abcdefab",
            b"abcd_unseen_abcd",
            b"0123456789abcdefabz",
            &[0x00, 0xFF, 0x00, b'a', b'b'],
        ] {
            assert_eq!(got_bpe.lookup(sample), ref_bpe.lookup(sample));
            let mut a = Vec::new();
            let mut b = Vec::new();
            got_bpe.encode_piece_at(sample, 0, sample.len(), &mut a);
            ref_bpe.encode_piece_at(sample, 0, sample.len(), &mut b);
            assert_eq!(a, b, "tiktoken arena encode mismatch on {sample:?}");
        }

        // 2. Error cases: single empty token, duplicate empty token, missing byte, duplicate in
        //    every length bucket (`1`, `2`, `3..=15`, `>=16`).
        let mut with_empty = toks_refs.clone();
        with_empty.push(b"");
        assert!(
            Bpe::new_from_tiktoken_arena(&make_arena(&with_empty))
                .err()
                .unwrap()
                .contains("empty")
        );
        with_empty.push(b"");
        assert!(
            Bpe::new_from_tiktoken_arena(&make_arena(&with_empty))
                .err()
                .unwrap()
                .contains("duplicate")
        );

        let missing_byte = make_arena(&toks_refs[1..256]);
        assert!(
            Bpe::new_from_tiktoken_arena(&missing_byte)
                .err()
                .unwrap()
                .contains("no token")
        );

        for dup in [&b"a"[..], b"ab", b"abc", b"abcdefgh", b"0123456789abcdef"] {
            let mut with_dup = toks_refs.clone();
            with_dup.push(dup);
            assert!(
                Bpe::new_from_tiktoken_arena(&make_arena(&with_dup))
                    .err()
                    .unwrap()
                    .contains("duplicate"),
                "duplicate {dup:?} must fail"
            );
        }
    }

    #[test]
    fn transitive_walls_cjk_bloom_and_punct_exactness_adversarial_chains() {
        let mut vocab = base_byte_vocab();
        let mut pairs = Vec::new();
        let mut next_id = 300u32;
        let mut next_rank = 10u32;

        // Helper to register a 3-byte UTF-8 char with deduplicated 2-byte prefix `(b0, b1)->t01`,
        // then `(t01, b2)->t012`, so every char is self-reaching with distinct non-overwriting merges.
        let mut pfx2: FxHashMap<(u8, u8), u32> = FxHashMap::default();
        let mut add_char3 = |ch: &str,
                             vocab: &mut Vec<(Vec<u8>, u32)>,
                             pairs: &mut Vec<(u32, u32, u32, u32)>|
         -> u32 {
            let b = ch.as_bytes();
            assert_eq!(b.len(), 3);
            let t01 = *pfx2.entry((b[0], b[1])).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                vocab.push((b[..2].to_vec(), id));
                let r1 = next_rank;
                next_rank += 1;
                pairs.push((b[0] as u32, b[1] as u32, r1, id));
                id
            });
            let t012 = next_id;
            next_id += 1;
            vocab.push((b.to_vec(), t012));
            let r2 = next_rank;
            next_rank += 1;
            pairs.push((t01, b[2] as u32, r2, t012));
            t012
        };

        // CJK chars + CJK punctuation + 2-byte UTF-8.
        let tok_x = add_char3("一", &mut vocab, &mut pairs);
        let tok_y = add_char3("二", &mut vocab, &mut pairs);
        let tok_z = add_char3("三", &mut vocab, &mut pairs);
        let tok_a = add_char3("四", &mut vocab, &mut pairs);
        let tok_b = add_char3("五", &mut vocab, &mut pairs);
        let tok_c = add_char3("六", &mut vocab, &mut pairs);
        let tok_d = add_char3("七", &mut vocab, &mut pairs); // dead-end wall char
        let tok_u = add_char3("八", &mut vocab, &mut pairs);
        let tok_v = add_char3("九", &mut vocab, &mut pairs);
        let tok_w = add_char3("十", &mut vocab, &mut pairs);
        let tok_comma = add_char3("，", &mut vocab, &mut pairs); // U+FF0C
        let tok_period = add_char3("。", &mut vocab, &mut pairs); // U+3002
        let tok_quote = add_char3("“", &mut vocab, &mut pairs); // U+201C

        let eacute = "é".as_bytes();
        let tok_e = next_id;
        next_id += 1;
        vocab.push((eacute.to_vec(), tok_e));
        pairs.push((eacute[0] as u32, eacute[1] as u32, next_rank, tok_e));
        next_rank += 1;

        let agrave = "à".as_bytes();
        let tok_ag = next_id;
        next_id += 1;
        vocab.push((agrave.to_vec(), tok_ag));
        pairs.push((agrave[0] as u32, agrave[1] as u32, next_rank, tok_ag));
        next_rank += 1;

        // 1. Adversarial RIGHT-chain: `(X, Y) -> XY`, `(XY, Z) -> XYZ`.
        //    `Y` NEVER directly appears as left child of any merge (1-step WALL_NO_RIGHT would be true!),
        //    yet transitively `Y` merges left into `XY` which merges right with `Z`!
        let tok_xy = next_id;
        next_id += 1;
        let tok_xyz = next_id;
        next_id += 1;
        vocab.push(("一二".as_bytes().to_vec(), tok_xy));
        vocab.push(("一二三".as_bytes().to_vec(), tok_xyz));
        pairs.push((tok_x, tok_y, next_rank, tok_xy));
        next_rank += 1;
        pairs.push((tok_xy, tok_z, next_rank, tok_xyz));
        next_rank += 1;

        // 2. Adversarial LEFT-chain: `(B, C) -> BC`, `(A, BC) -> ABC`.
        //    `B` NEVER directly appears as right child of any merge (1-step WALL_NO_LEFT would be true!),
        //    yet transitively `B` merges right into `BC` which merges left with `A`!
        let tok_bc = next_id;
        next_id += 1;
        let tok_abc = next_id;
        next_id += 1;
        vocab.push(("五六".as_bytes().to_vec(), tok_bc));
        vocab.push(("四五六".as_bytes().to_vec(), tok_abc));
        pairs.push((tok_b, tok_c, next_rank, tok_bc));
        next_rank += 1;
        pairs.push((tok_a, tok_bc, next_rank, tok_abc));
        next_rank += 1;

        // 3. Multi-hop 3-step chain listed in forward order to stress reverse propagation:
        //    `(U, V) -> UV`, `(UV, W) -> UVW`, `(UVW, Z) -> UVWZ`.
        let tok_uv = next_id;
        next_id += 1;
        let tok_uvw = next_id;
        next_id += 1;
        let tok_uvwz = next_id;
        next_id += 1;
        vocab.push(("八九".as_bytes().to_vec(), tok_uv));
        vocab.push(("八九十".as_bytes().to_vec(), tok_uvw));
        vocab.push(("八九十三".as_bytes().to_vec(), tok_uvwz));
        pairs.push((tok_u, tok_v, next_rank, tok_uv));
        next_rank += 1;
        pairs.push((tok_uv, tok_w, next_rank, tok_uvw));
        next_rank += 1;
        pairs.push((tok_uvw, tok_z, next_rank, tok_uvwz));
        next_rank += 1;

        // 4. CJK punctuation -> Han merge `(，, 一)` and 2-byte UTF-8 merge `(é, à)`, while `。`
        //    and `“` remain unmerged punctuation that must cut cleanly.
        let tok_comma_x = next_id;
        next_id += 1;
        vocab.push(("，一".as_bytes().to_vec(), tok_comma_x));
        pairs.push((tok_comma, tok_x, next_rank, tok_comma_x));
        next_rank += 1;

        let tok_e_ag = next_id;
        next_id += 1;
        vocab.push(("éà".as_bytes().to_vec(), tok_e_ag));
        pairs.push((tok_e, tok_ag, next_rank, tok_e_ag));
        next_rank += 1;

        // Keep an unreachable vocab entry to exercise `ignore_merges = false` (`restrict_to_self_reaching`).
        vocab.push(("七七".as_bytes().to_vec(), next_id));
        let _ = next_rank;

        let mut bpe = Bpe::new(&vocab, &pairs).unwrap();
        let MergeEngine::Compact(c) = &bpe.engine else {
            panic!("expected CompactEngine");
        };
        assert!(!c.cjk_pair_bloom.is_empty());
        // Transitive right/left flags MUST be cleared on `Y`, `B`, `W`, `V` despite zero direct merges!
        assert_eq!(c.wall_flags(tok_y) & WALL_TR_NO_RIGHT, 0);
        assert_eq!(c.wall_flags(tok_b) & WALL_TR_NO_LEFT, 0);
        assert_eq!(c.wall_flags(tok_w) & WALL_TR_NO_RIGHT, 0);
        assert_eq!(c.wall_flags(tok_v) & WALL_TR_NO_RIGHT, 0);
        // Dead-end token `D` ("七") and `。` / `“` never merge in either direction -> both transitive walls set!
        assert_eq!(c.wall_flags(tok_d), WALL_TR_NO_RIGHT | WALL_TR_NO_LEFT);
        assert_eq!(c.wall_flags(tok_period), WALL_TR_NO_RIGHT | WALL_TR_NO_LEFT);
        assert_eq!(c.wall_flags(tok_quote), WALL_TR_NO_RIGHT | WALL_TR_NO_LEFT);
        // Punctuation pre-merge entries populated cleanly.
        assert_ne!(c.cjk_punct_premerge[64 + (0x8C ^ 0x80)], PM_NONE); // ，
        assert_ne!(c.cjk_punct_premerge[0x82 ^ 0x80], PM_NONE); // 。
        assert_ne!(c.cjk_punct_premerge[128 + (0x9C - 0x90)], PM_NONE); // “

        // Verify Bloom contains transitive boundary `(last(XY) = 二, first(Z) = 三)`!
        let (bw, bm) = cjk_bloom_pos('二' as u16, '三' as u16);
        assert_eq!(c.cjk_pair_bloom[bw] & bm, bm);

        let mut samples: Vec<Vec<u8>> = vec![
            "一二三".as_bytes().to_vec(),
            "四五六".as_bytes().to_vec(),
            "八九十三".as_bytes().to_vec(),
            "七一二三七四五六七八九十三七".as_bytes().to_vec(),
            "，一二三。四五六“八九十三”éà七àé".as_bytes().to_vec(),
            "abc一二三xyz四五六éà，一。七七".as_bytes().to_vec(),
        ];
        if !cfg!(miri) {
            samples.push("一二".repeat(140).into_bytes()); // 280 syms > COMPACT_HEAP_STACK
            samples
                .push(format!("{}七{}七", "一二三".repeat(95), "四五六".repeat(15)).into_bytes());
        }

        for restrict in [false, true] {
            if restrict {
                let dropped = bpe.restrict_to_self_reaching(&vocab);
                assert_eq!(dropped, 1);
            }
            for cap in [
                crate::SimdCap::Native,
                crate::SimdCap::Bits128,
                crate::SimdCap::Scalar,
            ] {
                if cfg!(miri) && cap != crate::SimdCap::Scalar {
                    continue;
                }
                bpe.set_simd_cap(cap);
                for s in &samples {
                    let want = ref_bpe(&bpe.byte_id, &pairs, s);
                    let mut got = Vec::new();
                    bpe.bpe_any(s, &mut got);
                    assert_eq!(
                        got,
                        want,
                        "bpe_any mismatch restrict={restrict} cap={cap:?} len={}",
                        s.len()
                    );
                }
            }
        }

        // Verify mismatched synthetic vocab bytes safely disable `cjk_pair_bloom` while staying exact.
        let mut bad_vocab = vocab.clone();
        // Remap `tok_xy` ("一二") to bytes that violate `last_bound_char` preservation while keeping endpoints.
        for (bytes, id) in &mut bad_vocab {
            if *id == tok_xy {
                *bytes = vec!["一".as_bytes()[0], b'?', b'?', "二".as_bytes()[2]];
            }
        }
        let bad_bpe = Bpe::new(&bad_vocab, &pairs).unwrap();
        let MergeEngine::Compact(bc) = &bad_bpe.engine else {
            panic!("expected CompactEngine");
        };
        assert!(bc.cjk_pair_bloom.is_empty());
        let mut got = Vec::new();
        bad_bpe.bpe_any("一二三四五六".as_bytes(), &mut got);
        assert_eq!(
            got,
            ref_bpe(&bad_bpe.byte_id, &pairs, "一二三四五六".as_bytes())
        );
    }

    #[test]
    fn probe_short_fallback_ptr_hop_chain_inline_overflow_and_miss_miri() {
        let mut ft = FastTable::with_config(&[], 128, 64);
        let mask = ft.lines.len() - 1;

        let k_home_ov = b"home_ov_key";
        let (h_lo, h_hi) = key15_any_slice(k_home_ov);
        let home = (hash_key15(h_lo, h_hi) >> ft.shift) as usize;

        // Place a static token on `home.0[0]` (holding hop mask) and an `n=6` overflow derived on `home.0[1]`.
        let k_st0 = b"st_home0";
        let (s0_lo, s0_hi) = key15_any_slice(k_st0);
        *ft.lines[home].0[0].lo.get_mut() = s0_lo;
        *ft.lines[home].0[0].w0.get_mut() = 777;
        *ft.lines[home].0[0].hi.get_mut() = s0_hi;

        let ov_home_toks = [11u32, 22, 33, 44, 55, 66];
        let ov_home_off = ft.alloc_overflow(&ov_home_toks).unwrap();
        *ft.lines[home].0[1].lo.get_mut() = h_lo;
        *ft.lines[home].0[1].w0.get_mut() = ov_home_off as u64;
        *ft.lines[home].0[1].hi.get_mut() = h_hi | (6u64 << 60);

        // Place displaced static hit at d=1, inline 3-token derived hit at d=20, overflow 5-token hit at d=65 (FAST_HOP_OVERFLOW).
        let (d1_lo, d1_hi) = key15_any_slice(b"hop_d1_st");
        let l1 = (home + 1) & mask;
        *ft.lines[l1].0[0].lo.get_mut() = d1_lo;
        *ft.lines[l1].0[0].w0.get_mut() = 888;
        *ft.lines[l1].0[0].hi.get_mut() = d1_hi;

        let (d20_lo, d20_hi) = key15_any_slice(b"hop_d20_der");
        let l20 = (home + 20) & mask;
        *ft.lines[l20].0[1].lo.get_mut() = d20_lo;
        *ft.lines[l20].0[1].w0.get_mut() = 101u64 | (202u64 << 32);
        *ft.lines[l20].0[1].w1.get_mut() = 303u64;
        *ft.lines[l20].0[1].hi.get_mut() = d20_hi | (3u64 << 60);

        // Occupy line `home + 64` so overflow linear scan advances cleanly to `home + 65`.
        let l64 = (home + 64) & mask;
        *ft.lines[l64].0[0].hi.get_mut() = (2u64 << 56) | 1;
        *ft.lines[l64].0[1].hi.get_mut() = (2u64 << 56) | 2;
        let (d65_lo, d65_hi) = key15_any_slice(b"hop_d65_ov");
        let ov_d65_toks = [91u32, 92, 93, 94, 95];
        let ov_d65_off = ft.alloc_overflow(&ov_d65_toks).unwrap();
        let l65 = (home + 65) & mask;
        *ft.lines[l65].0[0].lo.get_mut() = d65_lo;
        *ft.lines[l65].0[0].w0.get_mut() = ov_d65_off as u64;
        *ft.lines[l65].0[0].hi.get_mut() = d65_hi | (5u64 << 60);

        *ft.lines[home].0[0].w1.get_mut() = 1u64 | (1u64 << 19) | FAST_HOP_OVERFLOW;

        let mut buf = [0u32; 8];
        let dst = buf.as_mut_ptr();

        // 1. Home static hit (concurrent race case) -> Written(+1).
        match unsafe { ft.probe_fallback_ptr(s0_lo, s0_hi, home, dst) } {
            ShortFallbackOutcome::Written(p) => {
                assert_eq!(unsafe { p.offset_from(dst) }, 1);
                assert_eq!(buf[0], 777);
            }
            _ => panic!("expected home static Written"),
        }
        // 2. Home overflow hit -> Overflow(ov_home_off, 6).
        match unsafe { ft.probe_fallback_ptr(h_lo, h_hi, home, dst) } {
            ShortFallbackOutcome::Overflow { off, n } => {
                assert_eq!((off, n), (ov_home_off, 6));
                let mut out = Vec::new();
                ft.push_overflow(off, n, &mut out);
                assert_eq!(out, ov_home_toks);
            }
            _ => panic!("expected home Overflow"),
        }
        // 3. Displaced d=1 static hit -> Written(+1).
        match unsafe { ft.probe_fallback_ptr(d1_lo, d1_hi, home, dst) } {
            ShortFallbackOutcome::Written(p) => {
                assert_eq!(unsafe { p.offset_from(dst) }, 1);
                assert_eq!(buf[0], 888);
            }
            _ => panic!("expected d=1 static Written"),
        }
        // 4. Displaced d=20 inline 3-token derived hit -> Written(+3).
        match unsafe { ft.probe_fallback_ptr(d20_lo, d20_hi, home, dst) } {
            ShortFallbackOutcome::Written(p) => {
                assert_eq!(unsafe { p.offset_from(dst) }, 3);
                assert_eq!(&buf[..3], &[101, 202, 303]);
            }
            _ => panic!("expected d=20 derived Written"),
        }
        // 5. Overflow walk d=65 5-token derived hit -> Overflow(ov_d65_off, 5).
        match unsafe { ft.probe_fallback_ptr(d65_lo, d65_hi, home, dst) } {
            ShortFallbackOutcome::Overflow { off, n } => {
                assert_eq!((off, n), (ov_d65_off, 5));
                let mut out = Vec::new();
                ft.push_overflow(off, n, &mut out);
                assert_eq!(out, ov_d65_toks);
            }
            _ => panic!("expected d=65 Overflow"),
        }
        // 6. Miss on `home` (hop_has_empty == true on l1.0[1]) -> Miss { has_space: true }.
        let (m_lo, m_hi) = key15_any_slice(b"absent_key_xyz");
        match unsafe { ft.probe_fallback_ptr(m_lo, m_hi, home, dst) } {
            ShortFallbackOutcome::Miss { has_space } => assert!(has_space),
            _ => panic!("expected Miss"),
        }
        // Fill empty slots on d=1 & d=20 and confirm Miss { has_space: false } when hop bits == FAST_DERIVED_MAX_HOP_BITS.
        *ft.lines[l1].0[1].hi.get_mut() = (2u64 << 56) | 3;
        *ft.lines[l20].0[0].hi.get_mut() = (2u64 << 56) | 4;
        match unsafe { ft.probe_fallback_ptr(m_lo, m_hi, home, dst) } {
            ShortFallbackOutcome::Miss { has_space } => assert!(!has_space),
            _ => panic!("expected MissFull"),
        }
    }
}
