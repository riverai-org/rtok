//! `rtok`: a lean byte-level BPE tokenizer for **GLM-5.3**, **Kimi K3.1**, **DeepSeek V4.1**,
//! **Qwen4** and **Qwen3.5/3.6/3.8**, with SIMD pre-tokenizers for x86-64 (SSSE3, AVX2, AVX-512),
//! AArch64 (NEON) and RISC-V (RVV 1.0).
//!
//! Every model's tokenizer file is loaded at runtime (HF `tokenizer.json`, or Kimi's `tiktoken.model`
//! with the pattern, special tokens and chunking of `tokenization_kimi.py`). The loader recognizes the
//! pipeline and **refuses** anything it does not reproduce exactly (a different pattern, normalizer, BPE
//! option, added-token option, post-processor or decoder). The output ids equal the reference's:
//! HF `tokenizers` 0.23.2 for GLM-5.3, DeepSeek, Qwen and Kimi's converted `tokenizer.json`; tiktoken
//! via `TikTokenTokenizer.encode` for Kimi's `tiktoken.model`.
//!
//! Pipeline: added/special tokens (leftmost-longest, HF's two passes) → normalizer (none, or NFC for
//! Qwen; [`normalize`]) → pre-tokenizer (atom DFA; SIMD front end for the Llama-3, Qwen4, Kimi and
//! DeepSeek patterns) → whole-piece lookup → BPE over ids (scan / heap).
pub mod added;
pub mod bpe;
pub mod kimi;
pub mod llama3;
pub mod normalize;
pub mod pretok;
pub mod simd;
pub mod tables;

use added::AddedSet;
use bpe::Bpe;
pub use pretok::Pattern;
use serde_json::Value;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};

#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
fn err<T>(m: impl Into<String>) -> Result<T, Error> {
    Err(Error(m.into()))
}

/// The supported models (recognized from the pipeline, not from file names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    /// Llama-3 pattern, `ignore_merges`.
    Glm,
    /// Qwen4 pattern (`[\p{L}\p{M}]+`, single-digit `\p{N}`), `ignore_merges`.
    Qwen4,
    /// Qwen3.5, Qwen3.6 and Qwen3.8: the Qwen4 pattern after NFC, BPE always (`ignore_merges`
    /// false).
    Qwen35,
    /// Three-Split cascade, BPE always (`ignore_merges` false), 1,283 added tokens in two passes.
    DeepSeek,
    /// Kimi pattern: from `tiktoken.model` (rank-ordered merges, the reference's chunking), or from the
    /// `tokenizer.json` converted from it (`scripts/fetch-tokenizers.sh`; `ignore_merges`, no chunking
    /// unless [`Tokenizer::set_kimi_chunking`] turns it on).
    Kimi,
}

/// Runtime cap on SIMD instruction width across every module of `rtok`
/// (pre-tokenizer, added-token scanner, BPE min-rank scan, NFC normalizer, and Kimi chunker).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdCap {
    /// Use the widest SIMD supported by the current CPU (default).
    Native,
    /// Cap every module to 128-bit SIMD (SSE2/SSSE3/SSE4.1 on x86_64, NEON on aarch64).
    Bits128,
    /// Pure scalar across every single-threaded encode module (pre-tokenizer, added-token scanner,
    /// BPE min-rank scan, NFC normalizer, and Kimi chunker); `encode_parallel`/`encode_cut` still
    /// use `safe_cuts` (`memchr2`) for chunk boundary discovery.
    Scalar,
}

/// Pre-tokenizer engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// Generic table-driven atom DFA (all patterns).
    Dfa,
    /// The hand-written matcher (Llama-3 pattern only).
    Hand,
    /// The SIMD bitmask front end (Llama-3, Qwen4, Kimi and DeepSeek patterns), with the scalar
    /// matcher for non-ASCII (hand-written for Llama-3, the DFA for Qwen4, Kimi and DeepSeek; for
    /// DeepSeek also ASCII control characters), plus `Mode::Scalar` (pure-scalar SWAR run scanner).
    Simd(simd::Mode),
}

impl Engine {
    pub fn parse(s: &str) -> Option<Engine> {
        Some(match s {
            "dfa" => Engine::Dfa,
            "hand" => Engine::Hand,
            other => Engine::Simd(simd::Mode::parse(other)?),
        })
    }
}

pub struct Tokenizer {
    model: Model,
    /// Applied to each stretch of text between pass-1 added tokens, before the pre-tokenizer.
    normalizer: normalize::Normalizer,
    pattern: Pattern,
    engine: Engine,
    simd_cap: SimdCap,
    bpe: Bpe,
    /// Pass 1: added tokens matched on the raw text (HF: `normalized: false`; Kimi: all specials).
    added_a: AddedSet,
    added_a_all_special: bool,
    /// Pass 2: added tokens matched inside the text left by pass 1 (HF: `normalized: true`).
    added_b: Option<AddedSet>,
    /// True when `added_b`'s prefilter (with `added_a`'s 4-byte Bloom merged in) admits every
    /// `added_a` candidate, letting [`Self::split_added`] scan both sets in one pass.
    added_b_subsumes_a: bool,
    /// True when no added token in `added_a` or `added_b` contains `'\n'` or `' '`, allowing long
    /// documents (`> L1_TILE_MIN`) to be tiled at safe ASCII newline/word boundaries so `AddedSet`,
    /// `Normalizer`, and the pre-tokenizer all hit the same L1d-hot slice.
    added_tile_safe: bool,
    is_special: Vec<bool>,
    tok_off: Vec<u32>,
    tok_bytes: Vec<u8>,
    kimi_chunking: bool,
    /// Whether [`Tokenizer::encode_with_offsets`] reproduces HF's offsets: a `tokenizer.json` whose
    /// post-processor does not trim them.
    offsets: bool,
    /// Whether every token id has a unique byte length across `vocab`, `opaque`, and `added_tokens`,
    /// guaranteeing that single-token pieces spell their exact UTF-8 pre-token span.
    unique_id_len: bool,
    added_list: Vec<(Vec<u8>, u32)>,
    /// Whole-piece shortcut entries dropped because they do not self-reach (ignore_merges = false).
    pub dropped_whole: usize,
}

/// HF's `Encoding` of a text, as [`Tokenizer::encode_with_offsets`] gives it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Encoded {
    pub ids: Vec<u32>,
    /// `get_offsets()`: each token's byte span of the text.
    pub offsets: Vec<(usize, usize)>,
    /// `get_word_ids()`: each token's split, numbered in order.
    pub words: Vec<u32>,
}

/// The start of the UTF-8 character holding byte `at` of `s` (`at` itself at the end of `s`).
#[inline]
fn char_start(s: &[u8], mut at: usize) -> usize {
    while at > 0 && s.get(at).is_some_and(|&b| b & 0xC0 == 0x80) {
        at -= 1;
    }
    at
}

/// The end of the UTF-8 character holding byte `end - 1` of `s`.
#[inline]
fn char_end(s: &[u8], mut end: usize) -> usize {
    while s.get(end).is_some_and(|&b| b & 0xC0 == 0x80) {
        end += 1;
    }
    end
}

/// One segment of the special-token split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddedSegment {
    Text(usize, usize),
    /// An added token and the byte span of its match.
    Tok(u32, usize, usize),
}

type Seg = AddedSegment;

/// Batched `PieceSink` for `encode_plain`. Accumulates up to `ENCODE_BATCH_HIGH` contiguous piece
/// endpoints before flushing out-of-line between SIMD windows. Because `ENCODE_BATCH_CAP` leaves 64
/// spare slots above `ENCODE_BATCH_HIGH`, `piece_window()` is completely branch-free and call-free,
/// letting LLVM hoist all SIMD constants out of the inner window loop with zero `vzeroupper` per
/// window while keeping the input slice hot in L1d.
const ENCODE_BATCH_HIGH: usize = 256;
const ENCODE_BATCH_CAP: usize = ENCODE_BATCH_HIGH + 64;
/// Default software prefetch toggle for `encode_hits` (`false` = zero-spill single-pass leaf loop;
/// `true` = zero-spill 8-piece two-pass chunked home-line prefetch). Off by default: a CPU may drop
/// `prefetcht0` on an L1 DTLB miss inside an 8–16 MiB `FastTable` (4 KiB pages), while out-of-order
/// execution already overlaps `FastTable` probes across the compact single-pass loop.
const BATCH_PREFETCH: bool = false;

/// Cold fallback context kept on the stack so `encode_hits`'s hot loop never holds `bpe`, `s.len()`,
/// `out`, `base`, or `rem` in callee-saved registers (eliminating hot-loop register spills).
struct BatchFallbackCtx<'a> {
    bpe: &'a Bpe,
    s: &'a [u8],
    out: &'a mut Vec<u32>,
    base: *mut u32,
    end_end: *const usize,
}

/// Unified cold out-of-line fallback for `>= 16 B` long pieces inside `encode_hits`.
///
/// # Safety
/// - `dst` lies in `[ctx.base, ctx.base + ctx.out.capacity()]` and `[ctx.base, dst)` are initialized.
/// - `end_p < ctx.end_end` and `a <= b <= ctx.s.len()`.
#[cold]
#[inline(never)]
unsafe fn fallback_piece(
    ctx: &mut BatchFallbackCtx<'_>,
    a: usize,
    b: usize,
    dst: *mut u32,
    end_p: *const usize,
) -> *mut u32 {
    // SAFETY: caller guarantees `[ctx.base, dst)` are initialized and `dst <= ctx.base + cap`.
    let written = unsafe { dst.offset_from(ctx.base) as usize };
    unsafe { ctx.out.set_len(written) };
    ctx.bpe.encode_piece_at(ctx.s, a, b, ctx.out);
    // SAFETY: caller guarantees `end_p < ctx.end_end` within the same `ends` slice.
    let rem = unsafe { ctx.end_end.offset_from(end_p) as usize - 1 };
    if rem > 0 {
        ctx.out.reserve(rem * 4);
    }
    ctx.base = ctx.out.as_mut_ptr();
    // SAFETY: `ctx.out.len() <= ctx.out.capacity()`.
    unsafe { ctx.base.add(ctx.out.len()) }
}

/// Zero-rehash, zero-reload cold fallback for `2..=15 B` pieces after `HomeProbe::probe_home_idx_ptr`
/// missed the home line's inline slots. Exactly 6 register arguments (0 stack spills on x86_64 and
/// aarch64): static and `1..=4`-token derived hop-chain hits write straight to `dst` and return
/// immediately with zero `s[a..b]` reload, zero re-hash, and zero `Vec::set_len`/`reserve`.
///
/// # Safety
/// - `dst` lies in `[ctx.base, ctx.base + ctx.out.capacity()]` with at least 4 spare `u32` slots
///   and `[ctx.base, dst)` initialized.
/// - `end_p < ctx.end_end`, `idx` came from `HomeProbe::line_index_key(lo, hi)`, and `(lo, hi)`
///   encodes `ctx.s[(*end_p - (hi >> 56))..*end_p]` (`2 <= len <= 15`, `(hi >> 60) == 0`).
#[cold]
#[inline(never)]
unsafe fn fallback_piece_short(
    ctx: &mut BatchFallbackCtx<'_>,
    lo: u64,
    hi: u64,
    idx: usize,
    dst: *mut u32,
    end_p: *const usize,
) -> *mut u32 {
    // SAFETY: caller guarantees `idx < lines.len()`, valid `(lo, hi)`, and `>= 4` spare `u32`s at `dst`.
    match unsafe { ctx.bpe.probe_short_fallback_ptr(lo, hi, idx, dst) } {
        bpe::ShortFallbackOutcome::Written(next_dst) => next_dst,
        outcome => {
            // SAFETY: caller guarantees `[ctx.base, dst)` are initialized and `dst <= ctx.base + cap`.
            let written = unsafe { dst.offset_from(ctx.base) as usize };
            unsafe { ctx.out.set_len(written) };
            match outcome {
                bpe::ShortFallbackOutcome::Overflow { off, n } => {
                    ctx.bpe.push_short_overflow(off, n, ctx.out);
                }
                bpe::ShortFallbackOutcome::Miss { has_space } => {
                    // SAFETY: `end_p < ctx.end_end`; `len == (hi >> 56)` is in `2..=15` and `<= b <= s.len()`.
                    let b = unsafe { *end_p };
                    let a = b - ((hi >> 56) as usize);
                    ctx.bpe.encode_miss_short_with_idx(
                        lo,
                        hi,
                        idx,
                        has_space,
                        &ctx.s[a..b],
                        ctx.out,
                    );
                }
                bpe::ShortFallbackOutcome::Written(_) => unreachable!(),
            }
            // SAFETY: caller guarantees `end_p < ctx.end_end` within the same `ends` slice.
            let rem = unsafe { ctx.end_end.offset_from(end_p) as usize - 1 };
            if rem > 0 {
                ctx.out.reserve(rem * 4);
            }
            ctx.base = ctx.out.as_mut_ptr();
            // SAFETY: `ctx.out.len() <= ctx.out.capacity()`.
            unsafe { ctx.base.add(ctx.out.len()) }
        }
    }
}

/// Zero-spill dedicated leaf loop for `encode_hits::<false>`: keeping this out-of-line from
/// `BatchEncodeSink::flush_inner` prevents `flush_inner`'s stack/frame state from stealing GPRs,
/// keeping `s_ptr`, `end_p`, `end_end`, `a`, `dst`, `probe` (`lines`, `mul`, `shift`), and
/// `byte_id` resident in registers across every piece.
///
/// # Safety
/// - `fast_ends` must be monotonic (`start <= fast_ends[0] <= ... <= s.len()`).
/// - Every piece start `a` (`start`, and `fast_ends[k]` for `k + 1 < fast_ends.len()`) must
///   satisfy `a + 16 <= s.len()` so 16-byte unaligned loads at `s.as_ptr().add(a)` are in bounds.
#[inline(never)]
unsafe fn encode_fast_leaf(
    bpe: &Bpe,
    s: &[u8],
    start: usize,
    fast_ends: &[usize],
    out: &mut Vec<u32>,
) {
    out.reserve(fast_ends.len() * 4);
    let base = out.as_mut_ptr();
    // SAFETY: `out.len() <= out.capacity()`.
    let mut dst = unsafe { base.add(out.len()) };

    let probe = bpe.home_probe();
    let byte_id = bpe.byte_id().as_ptr();
    let s_ptr = s.as_ptr();

    let mut end_p = fast_ends.as_ptr();
    // SAFETY: `fast_ends.len()` elements lie in `fast_ends`.
    let end_end = unsafe { end_p.add(fast_ends.len()) };

    let mut ctx = BatchFallbackCtx {
        bpe,
        s,
        out,
        base,
        end_end,
    };

    let mut a = start;
    while end_p < end_end {
        // SAFETY: `end_p < end_end <= fast_ends.as_ptr().add(fast_ends.len())`.
        let b = unsafe { *end_p };
        debug_assert!(a <= b && b <= s.len() && a + 16 <= s.len());
        let len = b - a;

        if len.wrapping_sub(2) <= 13 {
            // SAFETY: `fast_ends` guarantees `a + 16 <= s.len()` and `2 <= len <= 15`.
            let (lo, hi) = unsafe { bpe::key15_any_at_16(s_ptr.add(a), len) };
            let idx = probe.line_index_key(lo, hi);
            // SAFETY: `idx` came from `probe.line_index_key(_)`, `dst` has >= 4 spare `u32`s.
            if let Some(next_dst) = unsafe { probe.probe_home_idx_ptr(lo, hi, idx, dst) } {
                dst = next_dst;
            } else {
                // SAFETY: `[ctx.base, dst)` initialized with >= 4 spare slots, `end_p < ctx.end_end`.
                dst = unsafe { fallback_piece_short(&mut ctx, lo, hi, idx, dst, end_p) };
            }
        } else if len == 1 {
            // SAFETY: `a < b <= s.len()`, `byte_id` has 256 entries, `dst` has >= 4 spare `u32`s.
            unsafe {
                dst.write(*byte_id.add(*s_ptr.add(a) as usize));
                dst = dst.add(1);
            }
        } else if len != 0 {
            // `len >= 16` long piece.
            dst = unsafe { fallback_piece(&mut ctx, a, b, dst, end_p) };
        }

        a = b;
        // SAFETY: `end_p < end_end`.
        end_p = unsafe { end_p.add(1) };
    }

    // SAFETY: `[ctx.base, dst)` are initialized and `dst <= ctx.base + ctx.out.capacity()`.
    unsafe { ctx.out.set_len(dst.offset_from(ctx.base) as usize) };
}

/// Register-resident leaf batch piece encoder shared across all `SimdCap` modes (`Scalar`,
/// `Bits128`, `Native`). Splits off the final `< 16 B` buffer tail once per batch so the hot loop
/// has zero `a + 16 <= s.len()` checks, zero inlined `key15_any_slice` code, zero per-piece `Vec`
/// capacity checks, and zero register spills (`s_ptr`, `end_p`, `end_end`, `a`, `dst`, `HomeProbe`,
/// and `byte_id` stay in GPRs; all cold fallback state lives in `BatchFallbackCtx`):
/// - `2..=15 B`: unified straight-line `key15_any_at_16` -> `hash_key15` -> `HomeProbe` aligned
///   `u32` store (zero `len == 2` vs `3..=15` branch misprediction)
/// - `len == 1`: single L1 load from `byte_id`
/// - hop-chain / miss / `>= 5`-token overflow: zero-rehash `fallback_piece_short`
/// - `>= 16 B`: `fallback_piece`
#[inline(always)]
fn encode_hits<const PREFETCH: bool>(
    bpe: &Bpe,
    s: &[u8],
    start: usize,
    ends: &[usize],
    out: &mut Vec<u32>,
) {
    let count = ends.len();
    if count == 0 {
        return;
    }

    // Hoist the `a + 16 <= s.len()` headroom check ONCE per batch so the hot loop never checks
    // `s.len()` or inlines `key15_any_slice` (99.9% of batches satisfy `fast_count == count`).
    let s_len = s.len();
    let fast_count = if s_len < 16 {
        0
    } else {
        let safe_end = s_len - 16;
        // SAFETY: `count > 0`.
        if unsafe { *ends.get_unchecked(count - 1) } <= safe_end {
            count
        } else {
            let mut fc = count;
            while fc > 0 {
                let a_last = if fc == 1 {
                    start
                } else {
                    // SAFETY: `fc >= 2` -> `fc - 2 < count`.
                    unsafe { *ends.get_unchecked(fc - 2) }
                };
                if a_last <= safe_end {
                    break;
                }
                fc -= 1;
            }
            fc
        }
    };

    let mut a = start;
    let (fast_ends, tail_ends) = ends.split_at(fast_count);
    if !fast_ends.is_empty() {
        if !PREFETCH || fast_ends.len() <= 4 {
            // SAFETY: `fast_ends` is non-empty, monotonic in `start..=s.len()`, and `fast_count`
            // guarantees `a + 16 <= s.len()` for every piece start in `fast_ends`.
            let last_end = unsafe { *fast_ends.get_unchecked(fast_ends.len() - 1) };
            unsafe { encode_fast_leaf(bpe, s, start, fast_ends, out) };
            a = last_end;
        } else {
            out.reserve(fast_ends.len() * 4);
            let base = out.as_mut_ptr();
            // SAFETY: `out.len() <= out.capacity()`.
            let mut dst = unsafe { base.add(out.len()) };

            let probe = bpe.home_probe();
            let byte_id = bpe.byte_id().as_ptr();
            let s_ptr = s.as_ptr();

            let mut end_p = fast_ends.as_ptr();
            // SAFETY: `fast_ends.len()` elements lie in `fast_ends`.
            let end_end = unsafe { end_p.add(fast_ends.len()) };

            let mut ctx = BatchFallbackCtx {
                bpe,
                s,
                out,
                base,
                end_end,
            };

            // Zero-spill 8-piece two-pass chunked home-line prefetch over the unified `2..=15 B` path.
            const PF_CHUNK: usize = 8;
            const TAG_1TOK: u64 = 0;
            const TAG_LONG: u64 = 1;
            const TAG_EMPTY: u64 = 2;

            #[repr(C)]
            #[derive(Clone, Copy)]
            struct PrepSlot {
                hi: u64,
                lo: u64,
                idx: usize,
            }

            let mut slots = [const { std::mem::MaybeUninit::<PrepSlot>::uninit() }; PF_CHUNK];
            while end_p < end_end {
                // SAFETY: `end_p < end_end` in the same `ends` slice.
                let chunk_len = (unsafe { end_end.offset_from(end_p) as usize }).min(PF_CHUNK);
                let mut pa = a;
                let mut k = 0usize;
                while k < chunk_len {
                    // SAFETY: `end_p.add(k) < end_end`.
                    let pb = unsafe { *end_p.add(k) };
                    debug_assert!(pa <= pb && pb <= s_len && pa + 16 <= s_len);
                    let len = pb - pa;
                    let slot = if len.wrapping_sub(2) <= 13 {
                        // SAFETY: `pa + 16 <= s_len` and `2 <= len <= 15`.
                        let (lo, hi) = unsafe { bpe::key15_any_at_16(s_ptr.add(pa), len) };
                        let idx = probe.line_index_key(lo, hi);
                        // SAFETY: `idx` came from `probe.line_index_key(_) < lines.len()`.
                        unsafe { probe.prefetch_idx(idx) };
                        PrepSlot { hi, lo, idx }
                    } else if len == 1 {
                        let id = unsafe { *byte_id.add(*s_ptr.add(pa) as usize) };
                        PrepSlot {
                            hi: TAG_1TOK,
                            lo: id as u64,
                            idx: 0,
                        }
                    } else if len != 0 {
                        PrepSlot {
                            hi: TAG_LONG,
                            lo: 0,
                            idx: 0,
                        }
                    } else {
                        PrepSlot {
                            hi: TAG_EMPTY,
                            lo: 0,
                            idx: 0,
                        }
                    };
                    // SAFETY: `k < chunk_len <= PF_CHUNK`.
                    unsafe { slots.get_unchecked_mut(k).write(slot) };
                    pa = pb;
                    k += 1;
                }

                let mut ca = a;
                let mut k = 0usize;
                while k < chunk_len {
                    // SAFETY: Pass 1 initialized `slots[0..chunk_len]`.
                    let sl = unsafe { slots.get_unchecked(k).assume_init() };
                    // SAFETY: `end_p.add(k) < end_end`.
                    let ep = unsafe { end_p.add(k) };
                    let cb = unsafe { *ep };
                    if sl.hi >= (2u64 << 56) {
                        if let Some(next_dst) =
                            unsafe { probe.probe_home_idx_ptr(sl.lo, sl.hi, sl.idx, dst) }
                        {
                            dst = next_dst;
                        } else {
                            dst = unsafe {
                                fallback_piece_short(&mut ctx, sl.lo, sl.hi, sl.idx, dst, ep)
                            };
                        }
                    } else if sl.hi == TAG_1TOK {
                        unsafe {
                            dst.write(sl.lo as u32);
                            dst = dst.add(1);
                        }
                    } else if sl.hi == TAG_LONG {
                        dst = unsafe { fallback_piece(&mut ctx, ca, cb, dst, ep) };
                    }
                    ca = cb;
                    k += 1;
                }

                a = pa;
                // SAFETY: `end_p.add(chunk_len) <= end_end`.
                end_p = unsafe { end_p.add(chunk_len) };
            }

            // SAFETY: `[ctx.base, dst)` are initialized and `dst <= ctx.base + ctx.out.capacity()`.
            unsafe { ctx.out.set_len(dst.offset_from(ctx.base) as usize) };
        }
    }

    // Epilogue for the final `< 16 B` tail of `s` (at most a handful of pieces per document).
    for &b in tail_ends {
        bpe.encode_piece_at(s, a, b, out);
        a = b;
    }
}

struct BatchEncodeSink<'a> {
    bpe: &'a Bpe,
    s: &'a [u8],
    out: &'a mut Vec<u32>,
    start: usize,
    len: usize,
    ends: [std::mem::MaybeUninit<usize>; ENCODE_BATCH_CAP],
}

impl<'a> BatchEncodeSink<'a> {
    #[inline(always)]
    fn new(bpe: &'a Bpe, s: &'a [u8], out: &'a mut Vec<u32>) -> Self {
        Self {
            bpe,
            s,
            out,
            start: 0,
            len: 0,
            ends: [const { std::mem::MaybeUninit::uninit() }; ENCODE_BATCH_CAP],
        }
    }

    #[inline(never)]
    fn flush_inner(&mut self) {
        let count = self.len;
        if count == 0 {
            return;
        }
        // SAFETY: `self.ends[..count]` were all written by `piece`/`piece_window` since last flush.
        let ends = unsafe { std::slice::from_raw_parts(self.ends.as_ptr() as *const usize, count) };
        encode_hits::<BATCH_PREFETCH>(self.bpe, self.s, self.start, ends, self.out);
        self.start = ends[count - 1];
        self.len = 0;
    }
}

impl simd::PieceSink for &mut BatchEncodeSink<'_> {
    #[inline(always)]
    fn flush_ready(&self) -> bool {
        self.len >= ENCODE_BATCH_HIGH
    }

    #[inline(always)]
    fn flush(&mut self) {
        self.flush_inner();
    }

    #[inline(always)]
    fn piece_window(&mut self, a: usize, b: usize) {
        debug_assert!(self.len < ENCODE_BATCH_CAP);
        debug_assert_eq!(
            a,
            if self.len == 0 {
                self.start
            } else {
                // SAFETY: `self.len - 1 < ENCODE_BATCH_CAP` was written on the prior call.
                unsafe { self.ends[self.len - 1].assume_init() }
            }
        );
        // SAFETY: callers only enter a 64-byte window when `!flush_ready()` (`len < 256`), and one
        // 64-byte window emits at most 64 pieces, so `self.len < ENCODE_BATCH_CAP` (320).
        unsafe {
            self.ends.get_unchecked_mut(self.len).write(b);
        }
        self.len += 1;
    }

    #[inline(always)]
    fn piece(&mut self, a: usize, b: usize) {
        // Buffer tail/scalar pieces into the same batch whenever contiguous so they flow through
        // `encode_hits` without breaking the batch or falling back to per-piece `encode_piece_at`.
        if self.len == 0 {
            self.start = a;
        } else {
            // SAFETY: `self.len - 1 < ENCODE_BATCH_CAP` was written on the prior call.
            let prev = unsafe { self.ends[self.len - 1].assume_init() };
            if a != prev || self.len >= ENCODE_BATCH_HIGH {
                self.flush_inner();
                self.start = a;
            }
        }
        // SAFETY: `self.len < ENCODE_BATCH_HIGH < ENCODE_BATCH_CAP`.
        unsafe {
            self.ends.get_unchecked_mut(self.len).write(b);
        }
        self.len += 1;
    }
}

struct BatchOffsetsSink<'a> {
    tok: &'a Tokenizer,
    s: &'a [u8],
    t: &'a [u8],
    base: usize,
    e: &'a mut Encoded,
    word: &'a mut u32,
    spelled: &'a mut bool,
    start: usize,
    len: usize,
    ends: [std::mem::MaybeUninit<usize>; ENCODE_BATCH_CAP],
}

impl<'a> BatchOffsetsSink<'a> {
    #[inline(always)]
    fn new(
        tok: &'a Tokenizer,
        s: &'a [u8],
        t: &'a [u8],
        base: usize,
        e: &'a mut Encoded,
        word: &'a mut u32,
        spelled: &'a mut bool,
    ) -> Self {
        Self {
            tok,
            s,
            t,
            base,
            e,
            word,
            spelled,
            start: 0,
            len: 0,
            ends: [const { std::mem::MaybeUninit::uninit() }; ENCODE_BATCH_CAP],
        }
    }

    #[inline(never)]
    fn flush_inner(&mut self) {
        let count = self.len;
        if count == 0 {
            return;
        }
        // SAFETY: `self.ends[..count]` were all written by `piece_window` since last flush.
        let ends = unsafe { std::slice::from_raw_parts(self.ends.as_ptr() as *const usize, count) };
        let mut pa = self.start;
        let tok = self.tok;
        let bpe = &tok.bpe;
        let unique_id_len = tok.unique_id_len;
        let s = self.s;
        let t = self.t;
        let base = self.base;
        let e = &mut *self.e;
        let mut word = *self.word;
        let mut spelled = *self.spelled;
        e.ids.reserve(count);
        e.offsets.reserve(count);
        e.words.reserve(count);
        for &pb in ends {
            let first = e.ids.len();
            bpe.encode_piece_at(t, pa, pb, &mut e.ids);
            if unique_id_len && e.ids.len() == first + 1 {
                e.offsets.push((base + pa, base + pb));
                e.words.push(word);
            } else {
                spelled &= tok.push_multi_offsets(s, base + pa, base + pb, first, word, e);
            }
            word += 1;
            pa = pb;
        }
        *self.word = word;
        *self.spelled = spelled;
        self.start = pa;
        self.len = 0;
    }
}

impl simd::PieceSink for &mut BatchOffsetsSink<'_> {
    #[inline(always)]
    fn flush_ready(&self) -> bool {
        self.len >= ENCODE_BATCH_HIGH
    }

    #[inline(always)]
    fn flush(&mut self) {
        self.flush_inner();
    }

    #[inline(always)]
    fn piece_window(&mut self, a: usize, b: usize) {
        debug_assert!(self.len < ENCODE_BATCH_CAP);
        debug_assert_eq!(
            a,
            if self.len == 0 {
                self.start
            } else {
                // SAFETY: `self.len - 1 < ENCODE_BATCH_CAP` was written on the prior call.
                unsafe { self.ends[self.len - 1].assume_init() }
            }
        );
        // SAFETY: callers only enter a 64-byte window when `!flush_ready()` (`len < 256`), and one
        // 64-byte window emits at most 64 pieces, so `self.len < ENCODE_BATCH_CAP` (320).
        unsafe {
            self.ends.get_unchecked_mut(self.len).write(b);
        }
        self.len += 1;
    }

    #[inline(always)]
    fn piece(&mut self, a: usize, b: usize) {
        if self.len != 0 {
            self.flush_inner();
        }
        let first = self.e.ids.len();
        self.tok.bpe.encode_piece_at(self.t, a, b, &mut self.e.ids);
        if self.tok.unique_id_len && self.e.ids.len() == first + 1 {
            self.e.offsets.push((self.base + a, self.base + b));
            self.e.words.push(*self.word);
        } else {
            *self.spelled &= self.tok.push_multi_offsets(
                self.s,
                self.base + a,
                self.base + b,
                first,
                *self.word,
                self.e,
            );
        }
        *self.word += 1;
        self.start = b;
    }
}

/// GPT-2 `bytes_to_unicode`, inverted at compile time: Unicode scalar `< 324` -> byte (`0x100` = invalid).
const BYTE_LEVEL_TABLE_LEN: usize = 324;
const BYTE_LEVEL_INVALID: u16 = 0x100;

const fn build_byte_level_table() -> [u16; BYTE_LEVEL_TABLE_LEN] {
    let mut table = [BYTE_LEVEL_INVALID; BYTE_LEVEL_TABLE_LEN];
    let mut direct = [false; 256];
    let mut b = 0usize;
    while b < 256 {
        if (b >= b'!' as usize && b <= b'~' as usize)
            || (b >= 0xA1 && b <= 0xAC)
            || (b >= 0xAE && b <= 0xFF)
        {
            direct[b] = true;
            table[b] = b as u16;
        }
        b += 1;
    }
    let mut n = 0usize;
    let mut b = 0usize;
    while b < 256 {
        if !direct[b] {
            table[256 + n] = b as u16;
            n += 1;
        }
        b += 1;
    }
    table
}

const BYTE_LEVEL_DEC: [u16; BYTE_LEVEL_TABLE_LEN] = build_byte_level_table();

/// Decode a GPT-2 ByteLevel byte slice (valid UTF-8 if `true`) directly into `out`, or return
/// `false` if any byte/sequence lies outside GPT-2's 256-character ByteLevel alphabet
/// (`U+0021..=U+0143`). On `false`, callers should truncate `out` back to its prior length.
#[inline]
fn decode_byte_level_into(bytes: &[u8], out: &mut Vec<u8>) -> bool {
    out.reserve(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b0 = bytes[i];
        if b0 < 0x80 {
            if (b'!'..=b'~').contains(&b0) {
                out.push(b0);
                i += 1;
                continue;
            }
            return false;
        }
        // Every non-ASCII GPT-2 ByteLevel character lies in U+00A1..=U+0143, which is always a
        // valid 2-byte UTF-8 sequence with leading byte 0xC2..=0xC5 and continuation 0x80..=0xBF.
        if (0xC2..=0xC5).contains(&b0) && i + 1 < bytes.len() {
            let b1 = bytes[i + 1];
            if b1 & 0xC0 == 0x80 {
                let cp = (((b0 & 0x1F) as usize) << 6) | ((b1 & 0x3F) as usize);
                if cp < BYTE_LEVEL_TABLE_LEN {
                    let v = BYTE_LEVEL_DEC[cp];
                    if v != BYTE_LEVEL_INVALID {
                        out.push(v as u8);
                        i += 2;
                        continue;
                    }
                }
            }
        }
        return false;
    }
    true
}

/// Decode a GPT-2 ByteLevel byte slice (valid UTF-8 if `Some`) into its raw bytes, or `None` if
/// any byte/sequence is outside GPT-2's 256-character ByteLevel alphabet (`U+0021..=U+0143`).
#[inline]
fn decode_byte_level_bytes(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(bytes.len());
    if decode_byte_level_into(bytes, &mut out) {
        Some(out)
    } else {
        None
    }
}

#[inline]
fn decode_byte_level(s: &str) -> Option<Vec<u8>> {
    decode_byte_level_bytes(s.as_bytes())
}

/// Contiguous byte arena for `from_json` vocabulary and opaque tokens, eliminating 128K–248K
/// separate small `Vec<u8>` heap allocations and allocator fragmentation during cold load.
#[derive(Default)]
pub(crate) struct ByteArena {
    pub(crate) bytes: Vec<u8>,
    /// `(start, len, id)` for each entry.
    pub(crate) entries: Vec<(u32, u32, u32)>,
}

impl ByteArena {
    fn with_capacity(entries: usize, bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes),
            entries: Vec::with_capacity(entries),
        }
    }

    fn clear(&mut self) {
        self.bytes.clear();
        self.entries.clear();
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline(always)]
    fn slice(&self, idx: usize) -> &[u8] {
        let (start, len, _) = self.entries[idx];
        &self.bytes[start as usize..start as usize + len as usize]
    }
}

/// Fast non-cryptographic hasher with a Murmur3 fmix64 finalizer so BOTH the low bucket bits and
/// top 7 SwissTable tag bits depend uniformly on all key bits (including the high 32 bits of
/// `(ia << 32) | ib` and tokens sharing a common `"Ġ"` prefix).
#[derive(Default)]
struct FastMixer(u64);

impl Hasher for FastMixer {
    #[inline(always)]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut i = 0;
        while let Some(chunk) = bytes.get(i..).and_then(<[u8]>::first_chunk::<8>) {
            let w = u64::from_le_bytes(*chunk);
            h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
            i += 8;
        }
        if i < bytes.len() {
            let mut tail = 0u64;
            let mut sh = 0;
            while i < bytes.len() {
                tail |= (bytes[i] as u64) << sh;
                sh += 8;
                i += 1;
            }
            h = (h.rotate_left(5) ^ tail).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastMixer>>;

#[inline(always)]
fn pack7_slice(b: &[u8]) -> u64 {
    debug_assert!(b.len() <= 7);
    let len = b.len();
    let mut v = 0u64;
    let mut i = 0;
    while i < len {
        v |= (b[i] as u64) << (i * 8);
        i += 1;
    }
    v | ((len as u64) << 56)
}

#[inline(always)]
fn pack_slice_u128(b: &[u8]) -> u128 {
    debug_assert!(b.len() <= 15);
    let mut buf = [0u8; 16];
    let len = b.len();
    if len >= 8 {
        buf[..8].copy_from_slice(&b[..8]);
        buf[len - 8..len].copy_from_slice(&b[len - 8..len]);
    } else if len >= 4 {
        buf[..4].copy_from_slice(&b[..4]);
        buf[len - 4..len].copy_from_slice(&b[len - 4..len]);
    } else if len >= 2 {
        buf[..2].copy_from_slice(&b[..2]);
        buf[len - 1] = b[len - 1];
    } else if len == 1 {
        buf[0] = b[0];
    }
    u128::from_le_bytes(buf)
}

#[inline(always)]
fn pack_raw_u128(input: &[u8], start: usize, len: usize) -> u128 {
    debug_assert!(len <= 15);
    if let Some(chunk) = input.get(start..).and_then(<[u8]>::first_chunk::<16>) {
        let w = u128::from_le_bytes(*chunk);
        w & ((1u128 << (len * 8)) - 1)
    } else {
        pack_slice_u128(&input[start..start + len])
    }
}

/// 8..=15 byte inline key with 4-byte alignment so `(Key15, u32)` is 20 B instead of 32 B (`u128`).
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key15([u32; 4]);

impl Key15 {
    #[inline(always)]
    fn from_raw_u128(raw: u128, len: usize) -> Self {
        debug_assert!((8..=15).contains(&len));
        let v = raw | ((len as u128) << 120);
        Self([
            v as u32,
            (v >> 32) as u32,
            (v >> 64) as u32,
            (v >> 96) as u32,
        ])
    }

    #[inline(always)]
    fn pack(b: &[u8]) -> Self {
        debug_assert!((8..=15).contains(&b.len()));
        let mut v = 0u128;
        let mut i = 0;
        while i < b.len() {
            v |= (b[i] as u128) << (i * 8);
            i += 1;
        }
        Self::from_raw_u128(v, b.len())
    }
}

impl Hash for Key15 {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        let lo = (self.0[0] as u64) | ((self.0[1] as u64) << 32);
        let hi = (self.0[2] as u64) | ((self.0[3] as u64) << 32);
        state.write_u64(lo);
        state.write_u64(hi);
    }
}

/// Vocabulary UTF-8 bytes -> token id index.
/// Keys `<= 15 B` (80–93% of all vocabulary tokens) are stored inline by value in `short7` (`u64`)
/// and `short15` (`Key15`), eliminating pointer chasing into the 6–20 MB JSON buffer during the
/// ~965K merge lookups. Longer keys stay zero-copy `&'a [u8]` when unescaped.
struct VocabIndex<'a> {
    short7: FastMap<u64, u32>,
    short15: FastMap<Key15, u32>,
    long_borrowed: FastMap<&'a [u8], u32>,
    long_owned: FastMap<Vec<u8>, u32>,
}

impl<'a> VocabIndex<'a> {
    fn new() -> Self {
        Self {
            short7: Default::default(),
            short15: Default::default(),
            long_borrowed: Default::default(),
            long_owned: Default::default(),
        }
    }

    fn with_est(est: usize) -> Self {
        let cap7 = ((est * 45) / 100).clamp(64, 105_000);
        let cap15 = ((est * 45) / 100).clamp(64, 110_000);
        let cap_long = (est / 6).clamp(32, 54_000);
        Self {
            short7: FastMap::with_capacity_and_hasher(cap7, Default::default()),
            short15: FastMap::with_capacity_and_hasher(cap15, Default::default()),
            long_borrowed: FastMap::with_capacity_and_hasher(cap_long, Default::default()),
            long_owned: Default::default(),
        }
    }

    #[inline(always)]
    fn get(&self, b: &[u8]) -> Option<u32> {
        let len = b.len();
        if len <= 7 {
            self.short7.get(&pack7_slice(b)).copied()
        } else if len <= 15 {
            self.short15.get(&Key15::pack(b)).copied()
        } else {
            self.get_long(b)
        }
    }

    #[inline(always)]
    fn get_short_u128(&self, raw: u128, len: usize) -> Option<u32> {
        debug_assert!(len <= 15);
        if len <= 7 {
            let k = (raw as u64) | ((len as u64) << 56);
            self.short7.get(&k).copied()
        } else {
            self.short15.get(&Key15::from_raw_u128(raw, len)).copied()
        }
    }

    #[inline(always)]
    fn get_long(&self, b: &[u8]) -> Option<u32> {
        if let Some(&id) = self.long_borrowed.get(b) {
            return Some(id);
        }
        if !self.long_owned.is_empty() {
            return self.long_owned.get(b).copied();
        }
        None
    }

    fn len(&self) -> usize {
        self.short7.len() + self.short15.len() + self.long_borrowed.len() + self.long_owned.len()
    }

    #[inline(always)]
    fn insert_borrowed(
        &mut self,
        input: &'a [u8],
        start: usize,
        len: usize,
        id: u32,
    ) -> Option<u32> {
        if len <= 7 {
            let raw = pack_raw_u128(input, start, len);
            let k = (raw as u64) | ((len as u64) << 56);
            self.short7.insert(k, id)
        } else if len <= 15 {
            let raw = pack_raw_u128(input, start, len);
            self.short15.insert(Key15::from_raw_u128(raw, len), id)
        } else {
            let b = &input[start..start + len];
            let prev_owned = if !self.long_owned.is_empty() {
                self.long_owned.remove(b)
            } else {
                None
            };
            self.long_borrowed.insert(b, id).or(prev_owned)
        }
    }

    fn insert_slice(&mut self, b: &[u8], id: u32) -> Option<u32> {
        let len = b.len();
        if len <= 7 {
            self.short7.insert(pack7_slice(b), id)
        } else if len <= 15 {
            self.short15.insert(Key15::pack(b), id)
        } else {
            let prev_borrowed = self.long_borrowed.remove(b);
            self.long_owned.insert(b.to_vec(), id).or(prev_borrowed)
        }
    }
}

/// Compact 4-byte-per-slot open-addressing index for deduplicating `(ia, ib)` merge pairs (last
/// rank wins). Uses `u32` indices (`idx + 1`, `0` = empty), requiring 2–4 MiB instead of 9 MiB.
struct PairDedup {
    slots: Vec<u32>,
    mask: usize,
    shift: u32,
    count: usize,
}

impl PairDedup {
    fn with_capacity(est: usize) -> Self {
        let cap = (est + est / 2 + 16).next_power_of_two();
        Self {
            slots: vec![0u32; cap],
            mask: cap - 1,
            shift: 64 - cap.trailing_zeros(),
            count: 0,
        }
    }

    #[inline(always)]
    fn hash(&self, ia: u32, ib: u32) -> usize {
        let k = ((ia as u64) << 32) | (ib as u64);
        let mixed = (k ^ (k >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (mixed >> self.shift) as usize
    }

    #[cold]
    fn grow(&mut self, pairs: &[(u32, u32, u32, u32)]) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let new_shift = 64 - new_cap.trailing_zeros();
        let mut new_slots = vec![0u32; new_cap];
        for (idx, &(ia, ib, _, _)) in pairs.iter().enumerate() {
            let k = ((ia as u64) << 32) | (ib as u64);
            let mut i =
                (((k ^ (k >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> new_shift) as usize;
            while new_slots[i] != 0 {
                i = (i + 1) & new_mask;
            }
            new_slots[i] = (idx as u32) + 1;
        }
        self.slots = new_slots;
        self.mask = new_mask;
        self.shift = new_shift;
    }

    #[inline(always)]
    fn insert_or_update(
        &mut self,
        pairs: &mut Vec<(u32, u32, u32, u32)>,
        ia: u32,
        ib: u32,
        rank: u32,
        inew: u32,
    ) -> Result<(), Error> {
        if self.count * 10 >= self.slots.len() * 7 {
            self.grow(pairs);
        }
        let mut i = self.hash(ia, ib);
        loop {
            let slot = self.slots[i];
            if slot == 0 {
                let idx =
                    u32::try_from(pairs.len()).map_err(|_| Error("too many merges".into()))?;
                self.slots[i] = idx
                    .checked_add(1)
                    .ok_or_else(|| Error("too many merges".into()))?;
                pairs.push((ia, ib, rank, inew));
                self.count += 1;
                return Ok(());
            }
            let idx = (slot - 1) as usize;
            let p = pairs[idx];
            if p.0 == ia && p.1 == ib {
                pairs[idx] = (ia, ib, rank, inew);
                return Ok(());
            }
            i = (i + 1) & self.mask;
        }
    }
}

enum OpaqueSet {
    Empty,
    Small(Vec<u32>),
    Large(rustc_hash::FxHashSet<u32>),
}

impl OpaqueSet {
    fn from_opaque(opaque: &ByteArena) -> Self {
        if opaque.is_empty() {
            Self::Empty
        } else if opaque.len() <= 16 {
            Self::Small(opaque.entries.iter().map(|e| e.2).collect())
        } else {
            Self::Large(opaque.entries.iter().map(|e| e.2).collect())
        }
    }

    #[inline(always)]
    fn contains(&self, id: u32) -> bool {
        match self {
            Self::Empty => false,
            Self::Small(v) => v.contains(&id),
            Self::Large(s) => s.contains(&id),
        }
    }
}

const MAX_JSON_DEPTH: usize = 128;

const fn build_str_special() -> [bool; 256] {
    let mut t = [false; 256];
    let mut i = 0;
    while i < 0x20 {
        t[i] = true;
        i += 1;
    }
    t[b'"' as usize] = true;
    t[b'\\' as usize] = true;
    t
}

const STR_SPECIAL: [bool; 256] = build_str_special();

#[inline]
fn hex_nibble(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u16),
        b'a'..=b'f' => Some((b - b'a' + 10) as u16),
        b'A'..=b'F' => Some((b - b'A' + 10) as u16),
        _ => None,
    }
}

struct ParsedModel<'a> {
    model_type: Option<&'a [u8]>,
    dropout: Option<&'a [u8]>,
    continuing_subword_prefix: Option<&'a [u8]>,
    end_of_word_suffix: Option<&'a [u8]>,
    byte_fallback: Option<&'a [u8]>,
    fuse_unk: Option<&'a [u8]>,
    ignore_merges: Option<&'a [u8]>,
    vocab_present: bool,
    vocab_err: Option<Error>,
    vocab: ByteArena,
    opaque: ByteArena,
    by_str: VocabIndex<'a>,
    max_id: u32,
    merges_present: bool,
    merges_err: Option<Error>,
    merges_range: Option<(usize, usize)>,
    merges_parsed: bool,
    pairs: Vec<(u32, u32, u32, u32)>,
}

impl<'a> ParsedModel<'a> {
    fn new() -> Self {
        Self {
            model_type: None,
            dropout: None,
            continuing_subword_prefix: None,
            end_of_word_suffix: None,
            byte_fallback: None,
            fuse_unk: None,
            ignore_merges: None,
            vocab_present: false,
            vocab_err: None,
            vocab: ByteArena::default(),
            opaque: ByteArena::default(),
            by_str: VocabIndex::new(),
            max_id: 0,
            merges_present: false,
            merges_err: None,
            merges_range: None,
            merges_parsed: false,
            pairs: Vec::new(),
        }
    }
}

enum KeySpan {
    Borrowed(usize, usize),
    Escaped,
}

/// Zero-DOM streaming RFC 8259 JSON scanner directly over `&'a [u8]` (validating UTF-8 on the fly).
/// Streams `model.vocab` and `model.merges` directly into compact tables without building a
/// `serde_json::Value` DOM, while capturing byte sub-slices of the small config sections for
/// `serde_json::from_slice`.
struct JsonScanner<'a> {
    input: &'a [u8],
    pos: usize,
    vocab_prealloc_used: bool,
    merges_prealloc_used: bool,
}

impl<'a> JsonScanner<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self {
            input,
            pos: 0,
            vocab_prealloc_used: false,
            merges_prealloc_used: false,
        }
    }

    #[inline(always)]
    fn skip_ws(&mut self) {
        let bytes = self.input;
        let mut p = self.pos;
        if p < bytes.len() && bytes[p] > b' ' {
            return;
        }
        while p < bytes.len() {
            let b = bytes[p];
            if b == b' ' {
                while let Some(chunk) = bytes.get(p..).and_then(<[u8]>::first_chunk::<8>) {
                    if *chunk == [b' '; 8] {
                        p += 8;
                    } else {
                        break;
                    }
                }
                if let Some(chunk) = bytes.get(p..).and_then(<[u8]>::first_chunk::<4>)
                    && *chunk == [b' '; 4]
                {
                    p += 4;
                }
                while p < bytes.len() && bytes[p] == b' ' {
                    p += 1;
                }
            } else if b == b'\n' || b == b'\r' || b == b'\t' {
                p += 1;
            } else {
                break;
            }
        }
        self.pos = p;
    }

    #[inline(always)]
    fn peek(&self) -> Option<u8> {
        self.input.get(self.pos).copied()
    }

    #[inline(always)]
    fn expect_byte(&mut self, expected: u8) -> Result<(), Error> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            err(format!("expected '{}'", expected as char))
        }
    }

    #[inline]
    fn parse_hex4(&mut self) -> Result<u16, Error> {
        let b = self.input;
        if self.pos + 4 > b.len() {
            return err("EOF while parsing unicode escape");
        }
        let h0 = hex_nibble(b[self.pos]).ok_or_else(|| Error("invalid unicode escape".into()))?;
        let h1 =
            hex_nibble(b[self.pos + 1]).ok_or_else(|| Error("invalid unicode escape".into()))?;
        let h2 =
            hex_nibble(b[self.pos + 2]).ok_or_else(|| Error("invalid unicode escape".into()))?;
        let h3 =
            hex_nibble(b[self.pos + 3]).ok_or_else(|| Error("invalid unicode escape".into()))?;
        self.pos += 4;
        Ok((h0 << 12) | (h1 << 8) | (h2 << 4) | h3)
    }

    fn parse_unicode_escape(&mut self) -> Result<char, Error> {
        let code = self.parse_hex4()?;
        if (0xD800..=0xDBFF).contains(&code) {
            if self.pos + 2 > self.input.len()
                || self.input[self.pos] != b'\\'
                || self.input[self.pos + 1] != b'u'
            {
                return err("lone leading surrogate in unicode escape");
            }
            self.pos += 2;
            let low = self.parse_hex4()?;
            if !(0xDC00..=0xDFFF).contains(&low) {
                return err("unexpected second surrogate in unicode escape");
            }
            let cp = 0x10000 + (((code - 0xD800) as u32) << 10) + ((low - 0xDC00) as u32);
            char::from_u32(cp).ok_or_else(|| Error("invalid unicode scalar".into()))
        } else if (0xDC00..=0xDFFF).contains(&code) {
            err("lone trailing surrogate in unicode escape")
        } else {
            char::from_u32(code as u32).ok_or_else(|| Error("invalid unicode scalar".into()))
        }
    }

    fn parse_str_escaped_bytes(
        &mut self,
        start: usize,
        first_bs: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let bytes = self.input;
        out.clear();
        let prefix = &bytes[start..first_bs];
        if prefix.iter().any(|&b| b >= 0x80) && std::str::from_utf8(prefix).is_err() {
            return err("invalid UTF-8 in JSON string");
        }
        out.extend_from_slice(prefix);
        self.pos = first_bs;
        loop {
            // `self.pos` points at '\\'.
            self.pos += 1;
            if self.pos >= bytes.len() {
                return err("EOF while parsing escape sequence");
            }
            match bytes[self.pos] {
                b'"' => {
                    out.push(b'"');
                    self.pos += 1;
                }
                b'\\' => {
                    out.push(b'\\');
                    self.pos += 1;
                }
                b'/' => {
                    out.push(b'/');
                    self.pos += 1;
                }
                b'b' => {
                    out.push(0x08);
                    self.pos += 1;
                }
                b'f' => {
                    out.push(0x0C);
                    self.pos += 1;
                }
                b'n' => {
                    out.push(b'\n');
                    self.pos += 1;
                }
                b'r' => {
                    out.push(b'\r');
                    self.pos += 1;
                }
                b't' => {
                    out.push(b'\t');
                    self.pos += 1;
                }
                b'u' => {
                    self.pos += 1;
                    let c = self.parse_unicode_escape()?;
                    let mut ubuf = [0u8; 4];
                    out.extend_from_slice(c.encode_utf8(&mut ubuf).as_bytes());
                }
                _ => return err("invalid escape sequence"),
            }
            let seg_start = self.pos;
            let mut p = self.pos;
            let mut non_ascii = false;
            while p < bytes.len() {
                let b = bytes[p];
                if STR_SPECIAL[b as usize] {
                    break;
                }
                non_ascii |= b >= 0x80;
                p += 1;
            }
            if p >= bytes.len() {
                return err("EOF while parsing string");
            }
            let seg = &bytes[seg_start..p];
            if non_ascii && std::str::from_utf8(seg).is_err() {
                return err("invalid UTF-8 in JSON string");
            }
            out.extend_from_slice(seg);
            match bytes[p] {
                b'"' => {
                    self.pos = p + 1;
                    return Ok(());
                }
                b'\\' => self.pos = p,
                _ => return err("control character in string"),
            }
        }
    }

    /// Parse a JSON string starting at `self.pos` (caller already skipped whitespace and checked
    /// `bytes[self.pos] == b'"'`). Returns either a zero-copy span in `self.input` or writes the
    /// unescaped bytes into `esc_buf` (reusing its allocation across keys). UTF-8 validity is
    /// guaranteed for escaped segments and checked by caller for unescaped segments.
    #[inline(always)]
    fn parse_str_span_at_quote(&mut self, esc_buf: &mut Vec<u8>) -> Result<KeySpan, Error> {
        let bytes = self.input;
        let start = self.pos + 1;
        let mut p = start;
        while p < bytes.len() && !STR_SPECIAL[bytes[p] as usize] {
            p += 1;
        }
        if p >= bytes.len() {
            return err("EOF while parsing string");
        }
        match bytes[p] {
            b'"' => {
                self.pos = p + 1;
                Ok(KeySpan::Borrowed(start, p))
            }
            b'\\' => {
                self.parse_str_escaped_bytes(start, p, esc_buf)?;
                Ok(KeySpan::Escaped)
            }
            _ => err("control character in string"),
        }
    }

    /// Parse a JSON string starting at `self.pos` (caller already verified `bytes[self.pos] == b'"'`)
    /// into `&'b [u8]` without allocating (reusing `buf` only when JSON escapes are present).
    #[inline(always)]
    fn parse_str_bytes_at_quote<'b>(&mut self, buf: &'b mut Vec<u8>) -> Result<&'b [u8], Error>
    where
        'a: 'b,
    {
        let bytes = self.input;
        let start = self.pos + 1;
        let mut p = start;
        while p < bytes.len() && !STR_SPECIAL[bytes[p] as usize] {
            p += 1;
        }
        if p >= bytes.len() {
            return err("EOF while parsing string");
        }
        match bytes[p] {
            b'"' => {
                self.pos = p + 1;
                Ok(&bytes[start..p])
            }
            b'\\' => {
                self.parse_str_escaped_bytes(start, p, buf)?;
                Ok(buf.as_slice())
            }
            _ => err("control character in string"),
        }
    }

    /// Parse a UTF-8 validated JSON string (for object keys).
    #[inline(always)]
    fn parse_str_utf8<'b>(&mut self, buf: &'b mut Vec<u8>) -> Result<&'b str, Error>
    where
        'a: 'b,
    {
        self.skip_ws();
        if self.peek() != Some(b'"') {
            return err("expected string");
        }
        let raw = self.parse_str_bytes_at_quote(buf)?;
        std::str::from_utf8(raw).map_err(|e| Error(e.to_string()))
    }

    fn skip_string(&mut self) -> Result<(), Error> {
        self.skip_ws();
        let bytes = self.input;
        if self.pos >= bytes.len() || bytes[self.pos] != b'"' {
            return err("expected string");
        }
        let mut p = self.pos + 1;
        loop {
            let seg_start = p;
            let mut non_ascii = false;
            while p < bytes.len() {
                let b = bytes[p];
                if STR_SPECIAL[b as usize] {
                    break;
                }
                non_ascii |= b >= 0x80;
                p += 1;
            }
            if p >= bytes.len() {
                return err("EOF while parsing string");
            }
            if non_ascii && std::str::from_utf8(&bytes[seg_start..p]).is_err() {
                return err("invalid UTF-8 in JSON string");
            }
            match bytes[p] {
                b'"' => {
                    self.pos = p + 1;
                    return Ok(());
                }
                b'\\' => {
                    p += 1;
                    if p >= bytes.len() {
                        return err("EOF while parsing escape sequence");
                    }
                    match bytes[p] {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => p += 1,
                        b'u' => {
                            self.pos = p + 1;
                            self.parse_unicode_escape()?;
                            p = self.pos;
                        }
                        _ => return err("invalid escape sequence"),
                    }
                }
                _ => return err("control character in string"),
            }
        }
    }

    fn skip_number(&mut self) -> Result<(), Error> {
        let bytes = self.input;
        let mut p = self.pos;
        if p < bytes.len() && bytes[p] == b'-' {
            p += 1;
        }
        if p >= bytes.len() {
            return err("EOF while parsing number");
        }
        match bytes[p] {
            b'0' => {
                p += 1;
                if p < bytes.len() && bytes[p].is_ascii_digit() {
                    return err("invalid number: leading zero");
                }
            }
            b'1'..=b'9' => {
                p += 1;
                while p < bytes.len() && bytes[p].is_ascii_digit() {
                    p += 1;
                }
            }
            _ => return err("invalid number"),
        }
        if p < bytes.len() && bytes[p] == b'.' {
            p += 1;
            if p >= bytes.len() || !bytes[p].is_ascii_digit() {
                return err("invalid number: missing fraction digits");
            }
            while p < bytes.len() && bytes[p].is_ascii_digit() {
                p += 1;
            }
        }
        if p < bytes.len() && matches!(bytes[p], b'e' | b'E') {
            p += 1;
            if p < bytes.len() && matches!(bytes[p], b'+' | b'-') {
                p += 1;
            }
            if p >= bytes.len() || !bytes[p].is_ascii_digit() {
                return err("invalid number: missing exponent digits");
            }
            while p < bytes.len() && bytes[p].is_ascii_digit() {
                p += 1;
            }
        }
        self.pos = p;
        Ok(())
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), Error> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return err("EOF while parsing JSON value");
        };
        match b {
            b'"' => self.skip_string(),
            b'-' | b'0'..=b'9' => self.skip_number(),
            b't' => {
                if self.input[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(())
                } else {
                    err("expected 'true'")
                }
            }
            b'f' => {
                if self.input[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(())
                } else {
                    err("expected 'false'")
                }
            }
            b'n' => {
                if self.input[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(())
                } else {
                    err("expected 'null'")
                }
            }
            b'[' => {
                if depth >= MAX_JSON_DEPTH {
                    return err("recursion limit exceeded");
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return err("expected ',' or ']' in array"),
                    }
                }
            }
            b'{' => {
                if depth >= MAX_JSON_DEPTH {
                    return err("recursion limit exceeded");
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_string()?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return err("expected ',' or '}' in object"),
                    }
                }
            }
            _ => err("unexpected token in JSON"),
        }
    }

    fn capture_value(&mut self) -> Result<&'a [u8], Error> {
        self.skip_ws();
        let start = self.pos;
        self.skip_value(0)?;
        Ok(&self.input[start..self.pos])
    }

    /// Parse a vocabulary entry value. Returns `Err(_)` only on malformed JSON syntax (which must
    /// abort immediately even if a later duplicate key overwrites it); returns `Ok(Err(_))` for a
    /// syntactically valid JSON value that is not a valid `u32` vocab ID so a later duplicate key
    /// can still overwrite it cleanly (matching `serde_json::Value`'s last-key-wins semantics).
    #[inline(always)]
    fn parse_vocab_id(&mut self) -> Result<Result<u32, Error>, Error> {
        self.skip_ws();
        let bytes = self.input;
        let start = self.pos;
        if start >= bytes.len() {
            return err("EOF while parsing vocab id");
        }
        let first = bytes[start];
        if !first.is_ascii_digit() {
            self.skip_value(2)?;
            return Ok(Err(Error("vocab id".into())));
        }
        self.pos = start + 1;
        let mut val = (first - b'0') as u64;
        if first == b'0' {
            if self.pos < bytes.len() && bytes[self.pos].is_ascii_digit() {
                return err("invalid number: leading zero");
            }
        } else {
            while self.pos < bytes.len() {
                let b = bytes[self.pos];
                if b.is_ascii_digit() {
                    if let Some(next) = val
                        .checked_mul(10)
                        .and_then(|v| v.checked_add((b - b'0') as u64))
                    {
                        val = next;
                        self.pos += 1;
                    } else {
                        self.pos = start;
                        self.skip_number()?;
                        return Ok(Err(Error("vocab id does not fit in u32".into())));
                    }
                } else {
                    break;
                }
            }
        }
        if self.pos < bytes.len() && matches!(bytes[self.pos], b'.' | b'e' | b'E') {
            self.pos = start;
            self.skip_number()?;
            return Ok(Err(Error("vocab id".into())));
        }
        match u32::try_from(val) {
            Ok(id) => Ok(Ok(id)),
            Err(_) => Ok(Err(Error(format!("vocab id {val} does not fit in u32")))),
        }
    }

    fn parse_vocab(&mut self, m: &mut ParsedModel<'a>) -> Result<(), Error> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            self.skip_value(1)?;
            return err("vocab");
        }
        self.pos += 1;
        self.skip_ws();
        m.vocab.clear();
        m.opaque.clear();
        m.by_str = VocabIndex::new();
        m.max_id = 0;
        m.vocab_present = true;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        if !self.vocab_prealloc_used {
            self.vocab_prealloc_used = true;
            let rem = self.input.len().saturating_sub(self.pos);
            let est = if rem >= 1_000_000 {
                (rem / 48).clamp(128_000, 260_000)
            } else {
                (rem / 64).clamp(64, 16_384)
            };
            m.vocab = ByteArena::with_capacity(est, est.saturating_mul(8));
            m.by_str = VocabIndex::with_est(est);
        }
        let mut vocab_pos: Option<FastMap<Vec<u8>, usize>> = None;
        let mut opaque_pos: Option<FastMap<Vec<u8>, usize>> = None;
        let mut invalid_keys: Option<FastMap<Vec<u8>, Error>> = None;
        let mut esc_buf: Vec<u8> = Vec::new();
        let mut had_dup = false;
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return err("expected string");
            }
            let key = self.parse_str_span_at_quote(&mut esc_buf)?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let parsed_id = self.parse_vocab_id()?;
            let key_bytes: &[u8] = match key {
                KeySpan::Borrowed(s, e) => &self.input[s..e],
                KeySpan::Escaped => esc_buf.as_slice(),
            };
            let id = match parsed_id {
                Ok(id) => {
                    if let Some(bad) = invalid_keys.as_mut() {
                        bad.remove(key_bytes);
                    }
                    id
                }
                Err(e) => {
                    if matches!(key, KeySpan::Borrowed(..))
                        && key_bytes.iter().any(|&b| b >= 0x80)
                        && std::str::from_utf8(key_bytes).is_err()
                    {
                        return err("invalid UTF-8 in vocab key");
                    }
                    invalid_keys
                        .get_or_insert_with(Default::default)
                        .insert(key_bytes.to_vec(), e);
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                            continue;
                        }
                        Some(b'}') => {
                            self.pos += 1;
                            break;
                        }
                        _ => return err("expected ',' or '}' in vocab"),
                    }
                }
            };
            let v_start = m.vocab.bytes.len();
            let is_byte_level = decode_byte_level_into(key_bytes, &mut m.vocab.bytes);
            if !is_byte_level {
                m.vocab.bytes.truncate(v_start);
                // Non-ByteLevel vocab key: validate UTF-8 strictly before storing as opaque.
                if std::str::from_utf8(key_bytes).is_err() {
                    return err("invalid UTF-8 in vocab key");
                }
            }
            let prev = match key {
                KeySpan::Borrowed(s, e) => m.by_str.insert_borrowed(self.input, s, e - s, id),
                KeySpan::Escaped => m.by_str.insert_slice(&esc_buf, id),
            };
            if prev.is_none() {
                if is_byte_level {
                    let v_end = m.vocab.bytes.len();
                    if u32::try_from(v_end).is_err() {
                        return err("vocab byte table exceeds u32");
                    }
                    let start_u32 = v_start as u32;
                    let len_u32 = (v_end - v_start) as u32;
                    let idx = m.vocab.entries.len();
                    if let Some(map) = vocab_pos.as_mut() {
                        map.insert(m.vocab.bytes[v_start..].to_vec(), idx);
                    }
                    m.vocab.entries.push((start_u32, len_u32, id));
                } else {
                    let o_start = m.opaque.bytes.len();
                    m.opaque.bytes.extend_from_slice(key_bytes);
                    let o_end = m.opaque.bytes.len();
                    if u32::try_from(o_end).is_err() {
                        return err("opaque byte table exceeds u32");
                    }
                    let start_u32 = o_start as u32;
                    let len_u32 = (o_end - o_start) as u32;
                    let idx = m.opaque.entries.len();
                    if let Some(map) = opaque_pos.as_mut() {
                        map.insert(key_bytes.to_vec(), idx);
                    }
                    m.opaque.entries.push((start_u32, len_u32, id));
                }
                m.max_id = m.max_id.max(id);
            } else {
                had_dup = true;
                if is_byte_level {
                    let map = vocab_pos.get_or_insert_with(|| {
                        (0..m.vocab.entries.len())
                            .map(|i| (m.vocab.slice(i).to_vec(), i))
                            .collect()
                    });
                    if let Some(&idx) = map.get(&m.vocab.bytes[v_start..]) {
                        m.vocab.entries[idx].2 = id;
                    }
                    m.vocab.bytes.truncate(v_start);
                } else {
                    let map = opaque_pos.get_or_insert_with(|| {
                        (0..m.opaque.entries.len())
                            .map(|i| (m.opaque.slice(i).to_vec(), i))
                            .collect()
                    });
                    if let Some(&idx) = map.get(key_bytes) {
                        m.opaque.entries[idx].2 = id;
                    }
                }
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return err("expected ',' or '}' in vocab"),
            }
        }
        if let Some(bad) = invalid_keys
            && let Some((_, e)) = bad.into_iter().next()
        {
            return Err(e);
        }
        if had_dup {
            m.max_id = m
                .vocab
                .entries
                .iter()
                .chain(m.opaque.entries.iter())
                .map(|e| e.2)
                .max()
                .unwrap_or(0);
        }
        Ok(())
    }

    fn parse_merges(
        &mut self,
        by_str: &VocabIndex<'_>,
        opaque: &ByteArena,
        pairs: &mut Vec<(u32, u32, u32, u32)>,
    ) -> Result<(), Error> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            self.skip_value(1)?;
            return err("merges");
        }
        self.pos += 1;
        self.skip_ws();
        pairs.clear();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        let mut seen = if !self.merges_prealloc_used {
            self.merges_prealloc_used = true;
            let rem = self.input.len().saturating_sub(self.pos);
            let div = if self.peek() == Some(b'[') { 48 } else { 24 };
            let est = (rem / div).clamp(64, 524_288);
            pairs.reserve(est);
            PairDedup::with_capacity(est)
        } else {
            PairDedup::with_capacity(0)
        };
        let opaque_ids = OpaqueSet::from_opaque(opaque);
        let has_opaque = !matches!(opaque_ids, OpaqueSet::Empty);
        let mut scratch: Vec<u8> = Vec::with_capacity(64);
        let mut buf_a: Vec<u8> = Vec::new();
        let mut buf_b: Vec<u8> = Vec::new();
        let mut rank = 0usize;
        loop {
            self.skip_ws();
            let (a, b): (&[u8], &[u8]) = match self.peek() {
                Some(b'"') => {
                    let s = self.parse_str_bytes_at_quote(&mut buf_a)?;
                    let sp = memchr::memchr(b' ', s).ok_or_else(|| Error("merge".into()))?;
                    (&s[..sp], &s[sp + 1..])
                }
                Some(b'[') => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() != Some(b'"') {
                        return err("merge");
                    }
                    let a = self.parse_str_bytes_at_quote(&mut buf_a)?;
                    self.skip_ws();
                    if self.peek() != Some(b',') {
                        return err("merge");
                    }
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() != Some(b'"') {
                        return err("merge");
                    }
                    let b = self.parse_str_bytes_at_quote(&mut buf_b)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b']') => self.pos += 1,
                        Some(b',') => loop {
                            self.pos += 1;
                            self.skip_value(2)?;
                            self.skip_ws();
                            match self.peek() {
                                Some(b',') => {}
                                Some(b']') => {
                                    self.pos += 1;
                                    break;
                                }
                                _ => return err("expected ',' or ']' in merge array"),
                            }
                        },
                        _ => return err("expected ']' in merge array"),
                    }
                    (a, b)
                }
                _ => return err("merge"),
            };
            let alen = a.len();
            let blen = b.len();
            let (ia, ib, inew) = if alen <= 15 && blen <= 15 {
                let ra = pack_slice_u128(a);
                let rb = pack_slice_u128(b);
                let (Some(ia), Some(ib)) = (
                    by_str.get_short_u128(ra, alen),
                    by_str.get_short_u128(rb, blen),
                ) else {
                    return err(format!(
                        "merge {:?} {:?}: part not in vocab",
                        String::from_utf8_lossy(a),
                        String::from_utf8_lossy(b)
                    ));
                };
                let ab_len = alen + blen;
                let inew = if ab_len <= 15 {
                    let rab = ra | (rb << (alen * 8));
                    by_str.get_short_u128(rab, ab_len)
                } else {
                    scratch.clear();
                    scratch.extend_from_slice(a);
                    scratch.extend_from_slice(b);
                    by_str.get_long(&scratch)
                };
                let Some(inew) = inew else {
                    return err(format!(
                        "merge {:?} {:?}: result not in vocab",
                        String::from_utf8_lossy(a),
                        String::from_utf8_lossy(b)
                    ));
                };
                (ia, ib, inew)
            } else {
                let (Some(ia), Some(ib)) = (by_str.get(a), by_str.get(b)) else {
                    return err(format!(
                        "merge {:?} {:?}: part not in vocab",
                        String::from_utf8_lossy(a),
                        String::from_utf8_lossy(b)
                    ));
                };
                scratch.clear();
                scratch.extend_from_slice(a);
                scratch.extend_from_slice(b);
                let Some(inew) = by_str.get_long(&scratch) else {
                    return err(format!(
                        "merge {:?} {:?}: result not in vocab",
                        String::from_utf8_lossy(a),
                        String::from_utf8_lossy(b)
                    ));
                };
                (ia, ib, inew)
            };
            if has_opaque
                && (opaque_ids.contains(ia) || opaque_ids.contains(ib) || opaque_ids.contains(inew))
            {
                return err(format!(
                    "merge {:?} {:?} involves a non-ByteLevel token",
                    String::from_utf8_lossy(a),
                    String::from_utf8_lossy(b)
                ));
            }
            let rank_u32 = u32::try_from(rank).map_err(|_| Error("merge rank overflow".into()))?;
            seen.insert_or_update(pairs, ia, ib, rank_u32, inew)?;
            rank += 1;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return err("expected ',' or ']' in merges"),
            }
        }
    }

    /// Stream `added_tokens` directly without materializing a `serde_json::Value` DOM
    /// (avoiding ~10K small DOM heap allocations on DeepSeek's 1,283 added tokens).
    #[allow(clippy::type_complexity)]
    fn parse_added_tokens(
        &mut self,
        by_str: &VocabIndex<'_>,
        max_id: &mut u32,
    ) -> Result<
        (
            Vec<(Vec<u8>, u32)>,
            Vec<(Vec<u8>, u32)>,
            Vec<(u32, Vec<u8>, bool)>,
        ),
        Error,
    > {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return err("added_tokens");
        }
        self.pos += 1;
        self.skip_ws();
        let mut set_a = Vec::new();
        let mut set_b = Vec::new();
        let mut added: Vec<(u32, Vec<u8>, bool)> = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok((set_a, set_b, added));
        }
        let mut added_seen: rustc_hash::FxHashSet<Vec<u8>> = Default::default();
        let mut next_added =
            u32::try_from(by_str.len()).map_err(|_| Error("vocab too large".into()))?;
        let mut key_buf = Vec::new();
        let mut content_buf = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() != Some(b'{') {
                return err("added content");
            }
            self.pos += 1;
            self.skip_ws();
            let mut content_span: Option<KeySpan> = None;
            let mut id_res: Option<Result<u32, Error>> = None;
            let mut lstrip = false;
            let mut rstrip = false;
            let mut single_word = false;
            let mut normalized = false;
            let mut special = false;
            if self.peek() == Some(b'}') {
                self.pos += 1;
            } else {
                loop {
                    let key = self.parse_str_utf8(&mut key_buf)?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    match key {
                        "content" => {
                            self.skip_ws();
                            if self.peek() == Some(b'"') {
                                let span = self.parse_str_span_at_quote(&mut content_buf)?;
                                if let KeySpan::Borrowed(s, e) = span
                                    && std::str::from_utf8(&self.input[s..e]).is_err()
                                {
                                    return err("invalid UTF-8 in added content");
                                }
                                content_span = Some(span);
                            } else {
                                self.skip_value(2)?;
                                content_span = None;
                            }
                        }
                        "id" => {
                            id_res = Some(self.parse_vocab_id()?);
                        }
                        "lstrip" => {
                            lstrip = self.capture_value()? == b"true";
                        }
                        "rstrip" => {
                            rstrip = self.capture_value()? == b"true";
                        }
                        "single_word" => {
                            single_word = self.capture_value()? == b"true";
                        }
                        "normalized" => {
                            normalized = self.capture_value()? == b"true";
                        }
                        "special" => {
                            special = self.capture_value()? == b"true";
                        }
                        _ => self.skip_value(2)?,
                    }
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            break;
                        }
                        _ => return err("expected ',' or '}' in added_tokens entry"),
                    }
                }
            }
            let content_bytes: &[u8] = match content_span {
                Some(KeySpan::Borrowed(s, e)) => &self.input[s..e],
                Some(KeySpan::Escaped) => content_buf.as_slice(),
                None => return err("added content"),
            };
            let content =
                std::str::from_utf8(content_bytes).map_err(|_| Error("added content".into()))?;
            let id = match id_res {
                Some(Ok(id)) => id,
                Some(Err(_)) | None => return err("added id"),
            };
            if lstrip || rstrip || single_word {
                return err(format!("unsupported added-token options on {content:?}"));
            }
            if content.is_empty() {
                return err("empty added token");
            }
            // HF keeps one entry per content, with the last properties; rtok would keep both.
            if !added_seen.insert(content_bytes.to_vec()) {
                return err(format!(
                    "unsupported: added token {content:?} appears twice"
                ));
            }
            // HF ignores the serialized id: a token in the vocabulary takes its vocabulary id, and
            // any other token takes the next id from the vocabulary's size up, in file order.
            let effective = match by_str.get(content_bytes) {
                Some(vid) => vid,
                None => {
                    let cur = next_added;
                    next_added = next_added
                        .checked_add(1)
                        .ok_or_else(|| Error("added id overflow".into()))?;
                    cur
                }
            };
            if effective != id {
                return err(format!(
                    "added token {content:?} has id {id}, but HF would give it {effective}"
                ));
            }
            if normalized { &mut set_b } else { &mut set_a }.push((content_bytes.to_vec(), id));
            // decode bytes: HF's ByteLevel decoder maps the token's chars if all are in the map, else uses
            // the raw UTF-8
            let b = decode_byte_level(content).unwrap_or_else(|| content_bytes.to_vec());
            added.push((id, b, special));
            *max_id = (*max_id).max(id);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok((set_a, set_b, added));
                }
                _ => return err("expected ',' or ']' in added_tokens"),
            }
        }
    }

    fn parse_model(&mut self) -> Result<ParsedModel<'a>, Error> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            self.skip_value(0)?;
            return err("unsupported: BPE model options");
        }
        self.pos += 1;
        self.skip_ws();
        let mut m = ParsedModel::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(m);
        }
        let mut key_buf = Vec::new();
        loop {
            let key = self.parse_str_utf8(&mut key_buf)?;
            self.skip_ws();
            self.expect_byte(b':')?;
            match key {
                "type" => m.model_type = Some(self.capture_value()?),
                "dropout" => m.dropout = Some(self.capture_value()?),
                "continuing_subword_prefix" => {
                    m.continuing_subword_prefix = Some(self.capture_value()?);
                }
                "end_of_word_suffix" => m.end_of_word_suffix = Some(self.capture_value()?),
                "byte_fallback" => m.byte_fallback = Some(self.capture_value()?),
                "fuse_unk" => m.fuse_unk = Some(self.capture_value()?),
                "ignore_merges" => m.ignore_merges = Some(self.capture_value()?),
                "vocab" => {
                    self.skip_ws();
                    let start = self.pos;
                    if m.vocab_present || m.vocab_err.is_some() {
                        // Duplicate "vocab" key: invalidate any earlier merges parsed against old vocab.
                        m.merges_parsed = false;
                        m.merges_err = None;
                        m.pairs.clear();
                    }
                    match self.parse_vocab(&mut m) {
                        Ok(()) => {
                            m.vocab_err = None;
                        }
                        Err(e) => {
                            self.pos = start;
                            self.skip_value(1)?;
                            m.vocab.clear();
                            m.opaque.clear();
                            m.by_str = VocabIndex::new();
                            m.max_id = 0;
                            m.vocab_present = false;
                            m.vocab_err = Some(e);
                            m.merges_parsed = false;
                            m.pairs.clear();
                        }
                    }
                }
                "merges" => {
                    self.skip_ws();
                    let start = self.pos;
                    if m.vocab_present && m.vocab_err.is_none() {
                        match self.parse_merges(&m.by_str, &m.opaque, &mut m.pairs) {
                            Ok(()) => {
                                m.merges_present = true;
                                m.merges_parsed = true;
                                m.merges_err = None;
                                m.merges_range = Some((start, self.pos));
                            }
                            Err(e) => {
                                self.pos = start;
                                self.skip_value(1)?;
                                m.pairs.clear();
                                m.merges_present = true;
                                m.merges_parsed = false;
                                m.merges_err = Some(e);
                                m.merges_range = Some((start, self.pos));
                            }
                        }
                    } else {
                        self.skip_value(1)?;
                        m.merges_present = true;
                        m.merges_parsed = false;
                        m.merges_err = None;
                        m.merges_range = Some((start, self.pos));
                    }
                }
                _ => self.skip_value(1)?,
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(m);
                }
                _ => return err("expected ',' or '}' in model"),
            }
        }
    }
}

fn parse_opt_value(slice: Option<&[u8]>) -> Result<Value, Error> {
    match slice {
        Some(bytes) => serde_json::from_slice(bytes).map_err(|e| Error(e.to_string())),
        None => Ok(Value::Null),
    }
}

const OWNER_EMPTY: u32 = u32::MAX;
const OWNER_TAG_SHIFT: u32 = 30;
const OWNER_IDX_MASK: u32 = (1 << OWNER_TAG_SHIFT) - 1;
const OWNER_VOCAB: u32 = 0 << OWNER_TAG_SHIFT;
const OWNER_OPAQUE: u32 = 1 << OWNER_TAG_SHIFT;
const OWNER_ADDED: u32 = 2 << OWNER_TAG_SHIFT;

#[inline]
fn owner_bytes<'a>(
    entry: u32,
    vocab: &'a ByteArena,
    opaque: &'a ByteArena,
    added: &'a [(u32, Vec<u8>, bool)],
) -> &'a [u8] {
    let idx = (entry & OWNER_IDX_MASK) as usize;
    match entry & !OWNER_IDX_MASK {
        OWNER_VOCAB => vocab.slice(idx),
        OWNER_OPAQUE => opaque.slice(idx),
        OWNER_ADDED => &added[idx].1,
        _ => &[],
    }
}

const DSV_SPLITS: [&str; 3] = [
    r"\p{N}{1,3}",
    "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
];
pub const LLAMA3_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub const QWEN4_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn default_engine(p: Pattern) -> Engine {
    if let Ok(v) = std::env::var("RTOK_PRETOK")
        && let Some(e) = Engine::parse(&v)
        && engine_exists(p, e)
    {
        return e;
    }
    match p {
        Pattern::Llama3 | Pattern::Qwen4 | Pattern::Kimi | Pattern::DeepSeek => {
            Engine::Simd(simd::Mode::best())
        }
    }
}

/// Whether rtok has pre-tokenizer `e` for pattern `p`: the DFA for every pattern, the hand-written
/// matcher for Llama-3, and the SIMD front end for Llama-3, Qwen4, Kimi and DeepSeek.
fn engine_exists(p: Pattern, e: Engine) -> bool {
    match e {
        Engine::Dfa => true,
        Engine::Hand => p == Pattern::Llama3,
        Engine::Simd(_) => matches!(
            p,
            Pattern::Llama3 | Pattern::Qwen4 | Pattern::Kimi | Pattern::DeepSeek
        ),
    }
}

impl Tokenizer {
    /// Load `tokenizer.json`, or a Kimi `tiktoken.model` (with `tokenizer_config.json` and
    /// `tokenization_kimi.py` next to it). A directory loads whichever of the two it holds.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, Error> {
        let p = path.as_ref();
        let io = |e: std::io::Error| Error(format!("{}: {e}", p.display()));
        if p.is_dir() {
            if p.join("tokenizer.json").exists() && !p.join("tiktoken.model").exists() {
                return Self::from_file(p.join("tokenizer.json"));
            }
            return Self::from_file(p.join("tiktoken.model"));
        }
        if p.file_name().and_then(|f| f.to_str()) == Some("tiktoken.model") {
            let dir = p.parent().unwrap_or(std::path::Path::new("."));
            let model = std::fs::read_to_string(p).map_err(io)?;
            let cfg = std::fs::read_to_string(dir.join("tokenizer_config.json")).map_err(io)?;
            let py = std::fs::read_to_string(dir.join("tokenization_kimi.py")).map_err(io)?;
            return Self::from_tiktoken(&model, &cfg, &py);
        }
        Self::from_json(&std::fs::read(p).map_err(io)?)
    }

    /// HF `tokenizer.json` (GLM-5.3, DeepSeek V4.1, Qwen4, Qwen3.5/3.6/3.8, and the Kimi file
    /// converted from `tiktoken.model`).
    pub fn from_json(json: &[u8]) -> Result<Self, Error> {
        let mut scanner = JsonScanner::new(json);
        scanner.skip_ws();
        if scanner.peek() != Some(b'{') {
            scanner.skip_value(0)?;
            scanner.skip_ws();
            if scanner.pos != scanner.input.len() {
                return err("trailing characters");
            }
            return err("unsupported: pre_tokenizer");
        }
        scanner.pos += 1;
        scanner.skip_ws();

        let mut truncation_slice: Option<&[u8]> = None;
        let mut padding_slice: Option<&[u8]> = None;
        let mut added_tokens_slice: Option<&[u8]> = None;
        let mut normalizer_slice: Option<&[u8]> = None;
        let mut pre_tokenizer_slice: Option<&[u8]> = None;
        let mut post_processor_slice: Option<&[u8]> = None;
        let mut decoder_slice: Option<&[u8]> = None;
        let mut parsed_model: Option<Result<ParsedModel<'_>, Error>> = None;

        if scanner.peek() == Some(b'}') {
            scanner.pos += 1;
        } else {
            let mut key_buf = Vec::new();
            loop {
                let key = scanner.parse_str_utf8(&mut key_buf)?;
                scanner.skip_ws();
                scanner.expect_byte(b':')?;
                match key {
                    "truncation" => truncation_slice = Some(scanner.capture_value()?),
                    "padding" => padding_slice = Some(scanner.capture_value()?),
                    "added_tokens" => added_tokens_slice = Some(scanner.capture_value()?),
                    "normalizer" => normalizer_slice = Some(scanner.capture_value()?),
                    "pre_tokenizer" => pre_tokenizer_slice = Some(scanner.capture_value()?),
                    "post_processor" => post_processor_slice = Some(scanner.capture_value()?),
                    "decoder" => decoder_slice = Some(scanner.capture_value()?),
                    "model" => {
                        scanner.skip_ws();
                        let start = scanner.pos;
                        match scanner.parse_model() {
                            Ok(m) => parsed_model = Some(Ok(m)),
                            Err(e) => {
                                scanner.pos = start;
                                scanner.skip_value(0)?;
                                parsed_model = Some(Err(e));
                            }
                        }
                    }
                    _ => scanner.skip_value(0)?,
                }
                scanner.skip_ws();
                match scanner.peek() {
                    Some(b',') => scanner.pos += 1,
                    Some(b'}') => {
                        scanner.pos += 1;
                        break;
                    }
                    _ => return err("expected ',' or '}' in top-level JSON object"),
                }
            }
        }
        scanner.skip_ws();
        if scanner.pos != scanner.input.len() {
            return err("trailing characters");
        }
        // rtok implements neither: HF would cut or pad the IDs
        for (unsupported, slice) in [("truncation", truncation_slice), ("padding", padding_slice)] {
            if !parse_opt_value(slice)?.is_null() {
                return err(format!("unsupported: {unsupported}"));
            }
        }
        let normalizer = normalize::Normalizer::from_json(&parse_opt_value(normalizer_slice)?)?;
        // pre-tokenizer: Split(…, Isolated)+ then ByteLevel(no prefix space, no regex)
        let pre = parse_opt_value(pre_tokenizer_slice)?;
        let pts = pre["pretokenizers"]
            .as_array()
            .filter(|_| pre["type"] == "Sequence")
            .ok_or(Error("unsupported: pre_tokenizer".into()))?;
        let (last, splits) = pts
            .split_last()
            .ok_or(Error("empty pre_tokenizer".into()))?;
        if last["type"] != "ByteLevel"
            || last["add_prefix_space"] != false
            || last["use_regex"] != false
        {
            return err(
                "unsupported: pre_tokenizer must end with ByteLevel(add_prefix_space=false, use_regex=false)",
            );
        }
        let mut pats = vec![];
        for s in splits {
            if s["type"] != "Split" || s["behavior"] != "Isolated" || s["invert"] != false {
                return err("unsupported: pre_tokenizer step");
            }
            pats.push(
                s["pattern"]["Regex"]
                    .as_str()
                    .ok_or(Error("unsupported: Split pattern".into()))?
                    .to_string(),
            );
        }
        drop(pre);
        let pattern = if pats == [LLAMA3_PATTERN] {
            Pattern::Llama3
        } else if pats == [QWEN4_PATTERN] {
            Pattern::Qwen4
        } else if pats == DSV_SPLITS {
            Pattern::DeepSeek
        } else if pats == [kimi::KIMI_PATTERN_PARTS.join("|")] {
            Pattern::Kimi
        } else {
            return err(format!("unsupported pre-tokenizer pattern(s) {pats:?}"));
        };

        // model options & deferred merges (if "merges" appeared before "vocab")
        let mut m = match parsed_model {
            Some(Ok(m)) => m,
            Some(Err(e)) => return Err(e),
            None => return err("unsupported: BPE model options"),
        };
        let empty_or_null = |val: &Value| val.is_null() || val.as_str() == Some("");
        let model_type = parse_opt_value(m.model_type)?;
        let dropout = parse_opt_value(m.dropout)?;
        let continuing_subword_prefix = parse_opt_value(m.continuing_subword_prefix)?;
        let end_of_word_suffix = parse_opt_value(m.end_of_word_suffix)?;
        let byte_fallback = parse_opt_value(m.byte_fallback)?;
        let fuse_unk = parse_opt_value(m.fuse_unk)?;
        let ignore_merges_val = parse_opt_value(m.ignore_merges)?;
        if model_type != "BPE"
            || !dropout.is_null()
            || !empty_or_null(&continuing_subword_prefix)
            || !empty_or_null(&end_of_word_suffix)
            || byte_fallback == true
            || fuse_unk == true
        {
            return err("unsupported: BPE model options");
        }
        let ignore_merges = ignore_merges_val == true;
        if let Some(e) = m.vocab_err {
            return Err(e);
        }
        if !m.vocab_present {
            return err("vocab");
        }
        if let Some(e) = m.merges_err {
            return Err(e);
        }
        if !m.merges_present {
            return err("merges");
        }
        if !m.merges_parsed {
            let (ms, me) = m.merges_range.ok_or_else(|| Error("merges".into()))?;
            let mut sub = JsonScanner::new(&json[ms..me]);
            sub.parse_merges(&m.by_str, &m.opaque, &mut m.pairs)?;
        }
        let ParsedModel {
            vocab,
            opaque,
            by_str,
            mut max_id,
            pairs,
            ..
        } = m;

        // added tokens (streamed directly from the captured slice with zero DOM allocation)
        let (set_a, set_b, added) = match added_tokens_slice {
            Some(slice) => JsonScanner::new(slice).parse_added_tokens(&by_str, &mut max_id)?,
            None => return err("added_tokens"),
        };
        // Free the vocab string index before Bpe::new_from_arena allocates its resident tables.
        drop(by_str);

        // HF matches `normalized` added tokens in the normalized text; rtok matches them in the
        // raw text, the same text only without a normalizer.
        if normalizer != normalize::Normalizer::None && !set_b.is_empty() {
            return err("unsupported: normalized added tokens with a normalizer");
        }
        // post-processor & decoder
        let post_val = parse_opt_value(post_processor_slice)?;
        let trims_offsets = trims_offsets(&post_val)?;
        drop(post_val);
        if parse_opt_value(decoder_slice)?["type"] != "ByteLevel" {
            return err("unsupported decoder");
        }
        let model = match (pattern, ignore_merges) {
            (Pattern::Llama3, true) => Model::Glm,
            (Pattern::Qwen4, true) => Model::Qwen4,
            (Pattern::Qwen4, false) => Model::Qwen35,
            (Pattern::DeepSeek, false) => Model::DeepSeek,
            (Pattern::Kimi, true) => Model::Kimi,
            other => {
                return err(format!(
                    "unsupported combination (pattern, ignore_merges) = {other:?}"
                ));
            }
        };

        // id -> bytes. These tables are indexed by id, so a sparse vocabulary would size them by its
        // largest id rather than by its entries. HF keys ids by map and serves such a file; rtok
        // refuses it before allocating, and HF encodes alone.
        if vocab.len() > OWNER_IDX_MASK as usize
            || opaque.len() > OWNER_IDX_MASK as usize
            || added.len() > OWNER_IDX_MASK as usize
        {
            return err("vocabulary exceeds addressable table size");
        }
        let upper_ids = vocab.len() as u64 + opaque.len() as u64 + added.len() as u64;
        if upper_ids == 0 || u64::from(max_id) + 1 > 2 * upper_ids {
            return err(format!(
                "unsupported: sparse ids (largest {max_id} for {upper_ids} ids)"
            ));
        }
        let n = max_id as usize + 1;
        // Fast path for contiguous 0..vocab_len + vocab_len..n (glm, kimi, qwen4, qwen38):
        // avoids allocating `owner` and reuses `vocab.bytes` directly as `tok_bytes` with zero copy.
        let contiguous_fast = opaque.is_empty()
            && n == vocab.len() + added.len()
            && {
                let mut prev_end = 0u32;
                vocab.entries.iter().enumerate().all(|(i, &(s, l, id))| {
                    let ok = id == i as u32 && s == prev_end;
                    prev_end = s + l;
                    ok
                })
            }
            && added
                .iter()
                .enumerate()
                .all(|(j, (id, _, _))| *id == (vocab.len() + j) as u32);

        let (bpe, dropped_whole, unique_id_len, is_special, tok_off, tok_bytes) = if contiguous_fast
        {
            drop(opaque);
            let (bpe, dropped_whole) =
                Bpe::new_from_arena(&vocab, pairs, ignore_merges).map_err(Error)?;
            let mut tok_off = Vec::with_capacity(n + 1);
            tok_off.push(0u32);
            for &(s, l, _) in &vocab.entries {
                tok_off.push(s + l);
            }
            let ByteArena {
                bytes: mut tok_bytes,
                entries: vocab_entries,
            } = vocab;
            drop(vocab_entries);
            let extra_bytes: usize = added.iter().map(|(_, b, _)| b.len()).sum();
            tok_bytes.reserve(extra_bytes);
            let mut is_special = vec![false; n];
            for (id, b, sp) in added {
                tok_bytes.extend_from_slice(&b);
                tok_off.push(
                    u32::try_from(tok_bytes.len())
                        .map_err(|_| Error("vocab byte table exceeds u32".into()))?,
                );
                is_special[id as usize] = sp;
            }
            (bpe, dropped_whole, true, is_special, tok_off, tok_bytes)
        } else {
            let mut is_special = vec![false; n];
            let mut owner = vec![OWNER_EMPTY; n];
            let mut distinct_ids = 0u64;
            let mut unique_id_len = true;
            for (idx, &(_, len, id)) in vocab.entries.iter().enumerate() {
                let slot = &mut owner[id as usize];
                if *slot == OWNER_EMPTY {
                    distinct_ids += 1;
                } else if owner_bytes(*slot, &vocab, &opaque, &added).len() != len as usize {
                    unique_id_len = false;
                }
                *slot = OWNER_VOCAB | (idx as u32);
            }
            for (idx, &(_, len, id)) in opaque.entries.iter().enumerate() {
                let slot = &mut owner[id as usize];
                if *slot == OWNER_EMPTY {
                    distinct_ids += 1;
                } else if owner_bytes(*slot, &vocab, &opaque, &added).len() != len as usize {
                    unique_id_len = false;
                }
                *slot = OWNER_OPAQUE | (idx as u32);
            }
            for (idx, (id, b, sp)) in added.iter().enumerate() {
                let slot = &mut owner[*id as usize];
                if *slot == OWNER_EMPTY {
                    distinct_ids += 1;
                } else if owner_bytes(*slot, &vocab, &opaque, &added).len() != b.len() {
                    unique_id_len = false;
                }
                *slot = OWNER_ADDED | (idx as u32);
                is_special[*id as usize] = *sp;
            }
            if u64::from(max_id) + 1 > 2 * distinct_ids {
                return err(format!(
                    "unsupported: sparse ids (largest {max_id} for {distinct_ids} ids)"
                ));
            }

            let (bpe, dropped_whole) =
                Bpe::new_from_arena(&vocab, pairs, ignore_merges).map_err(Error)?;

            // Allocate resident `tok_off`/`tok_bytes` AFTER `Bpe::new_from_arena` so they reuse
            // freed `build_premerge_tables` heap space rather than leaving dead `brk` tail slack.
            let total_tok_bytes: usize = owner
                .iter()
                .map(|&entry| {
                    if entry == OWNER_EMPTY {
                        0
                    } else {
                        owner_bytes(entry, &vocab, &opaque, &added).len()
                    }
                })
                .sum();
            let mut tok_off = Vec::with_capacity(n + 1);
            let mut tok_bytes = Vec::with_capacity(total_tok_bytes);
            tok_off.push(0u32);
            for &entry in &owner {
                if entry != OWNER_EMPTY {
                    tok_bytes.extend_from_slice(owner_bytes(entry, &vocab, &opaque, &added));
                }
                tok_off.push(
                    u32::try_from(tok_bytes.len())
                        .map_err(|_| Error("vocab byte table exceeds u32".into()))?,
                );
            }
            drop(owner);
            drop(vocab);
            drop(opaque);
            drop(added);
            (
                bpe,
                dropped_whole,
                unique_id_len,
                is_special,
                tok_off,
                tok_bytes,
            )
        };

        let mut tokenizer = Self::assemble(
            model,
            pattern,
            bpe,
            set_a,
            set_b,
            is_special,
            tok_off,
            tok_bytes,
            false,
            dropped_whole,
            unique_id_len,
        );
        tokenizer.offsets = !trims_offsets;
        tokenizer.normalizer = normalizer;
        Ok(tokenizer)
    }

    /// Kimi: `tiktoken.model`, `tokenizer_config.json` (special-token names) and `tokenization_kimi.py`
    /// (checked for the pattern, the special-token count and the chunking constants).
    pub fn from_tiktoken(model: &str, config_json: &str, kimi_py: &str) -> Result<Self, Error> {
        let parts = kimi::pattern_from_py(kimi_py)
            .ok_or(Error("tokenization_kimi.py: pat_str not found".into()))?;
        if parts != kimi::KIMI_PATTERN_PARTS {
            return err(format!("unsupported Kimi pattern {parts:?}"));
        }
        for needle in [
            "TIKTOKEN_MAX_ENCODE_CHARS = 400_000",
            "MAX_NO_WHITESPACES_CHARS = 25_000",
            "num_reserved_special_tokens = 256",
            "if current_slice_len > max_consecutive_slice_len:",
            "allowed_special=\"all\"",
            "disallowed_special=()",
        ] {
            if !kimi_py.contains(needle) {
                return err(format!(
                    "tokenization_kimi.py differs from the supported version (missing {needle:?})"
                ));
            }
        }
        let arena = kimi::load_tiktoken_arena(model).map_err(Error)?;
        let nb = arena.len();
        // Room for the 256 reserved ids after the ranks, in u32 (the id type).
        if u32::try_from(nb + 256).is_err() {
            return err("tiktoken.model has more ranks than u32 ids");
        }
        let specials = {
            let cfg: Value = serde_json::from_str(config_json).map_err(|e| Error(e.to_string()))?;
            let dec = cfg["added_tokens_decoder"].as_object();
            let mut specials = Vec::with_capacity(256);
            for i in nb..nb + 256 {
                let name = match dec.and_then(|m| m.get(&i.to_string())) {
                    Some(t) => t["content"]
                        .as_str()
                        .ok_or(Error("added_tokens_decoder content".into()))?
                        .to_string(),
                    None => format!("<|reserved_token_{i}|>"),
                };
                specials.push((name.into_bytes(), i as u32));
            }
            if let Some(dec) = dec {
                for k in dec.keys() {
                    let i: usize = k
                        .parse()
                        .map_err(|_| Error("added_tokens_decoder key".into()))?;
                    if i < nb || i >= nb + 256 {
                        return err(format!("added token id {i} outside the reserved range"));
                    }
                }
            }
            let mut seen: rustc_hash::FxHashSet<&[u8]> =
                rustc_hash::FxHashSet::with_capacity_and_hasher(specials.len(), Default::default());
            for (b, _) in &specials {
                if !seen.insert(b.as_slice()) {
                    return err("duplicate special token name");
                }
            }
            // tiktoken's special regex is an alternation in hash order: exact only if no name is a prefix of another
            for (a, _) in &specials {
                for (b, _) in &specials {
                    if a != b && b.starts_with(a) {
                        return err(
                            "a special token is a prefix of another (tiktoken's match order would be unspecified)",
                        );
                    }
                }
            }
            specials
        };

        let bpe = Bpe::new_from_tiktoken_arena(&arena).map_err(Error)?;
        let n = nb + 256;
        // Reuse `arena.bytes` and `arena.offsets` directly as `tok_bytes` / `tok_off` (zero copy).
        let kimi::TiktokenArena {
            bytes: mut tok_bytes,
            offsets: mut tok_off,
        } = arena;
        tok_off.reserve(256);
        let extra_bytes: usize = specials.iter().map(|(b, _)| b.len()).sum();
        tok_bytes.reserve(extra_bytes);
        let mut is_special = vec![false; n];
        for (b, id) in &specials {
            tok_bytes.extend_from_slice(b);
            tok_off.push(
                u32::try_from(tok_bytes.len())
                    .map_err(|_| Error("vocab bytes exceed u32".into()))?,
            );
            is_special[*id as usize] = true;
        }
        Ok(Self::assemble(
            Model::Kimi,
            Pattern::Kimi,
            bpe,
            specials,
            vec![],
            is_special,
            tok_off,
            tok_bytes,
            true,
            0,
            true,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        model: Model,
        pattern: Pattern,
        bpe: Bpe,
        set_a: Vec<(Vec<u8>, u32)>,
        set_b: Vec<(Vec<u8>, u32)>,
        is_special: Vec<bool>,
        tok_off: Vec<u32>,
        tok_bytes: Vec<u8>,
        kimi_chunking: bool,
        dropped_whole: usize,
        unique_id_len: bool,
    ) -> Tokenizer {
        let added_a_all_special = set_a.iter().all(|(_, id)| is_special[*id as usize]);
        let added_list: Vec<(Vec<u8>, u32)> = set_a.iter().chain(set_b.iter()).cloned().collect();
        let added_tile_safe = set_a
            .iter()
            .chain(set_b.iter())
            .all(|(b, _)| !b.contains(&b'\n') && !b.contains(&b' '));
        let added_a = AddedSet::new(&set_a);
        let mut added_b = if set_b.is_empty() {
            None
        } else {
            Some(AddedSet::new(&set_b))
        };
        let added_b_subsumes_a = if let Some(b) = added_b.as_mut()
            && b.subsumes_prefilter(&added_a)
        {
            b.merge_h4_bloom(&added_a);
            true
        } else {
            false
        };
        Tokenizer {
            model,
            normalizer: normalize::Normalizer::None,
            pattern,
            engine: default_engine(pattern),
            simd_cap: SimdCap::Native,
            bpe,
            added_a,
            added_a_all_special,
            added_b,
            added_b_subsumes_a,
            added_tile_safe,
            is_special,
            tok_off,
            tok_bytes,
            kimi_chunking,
            offsets: false,
            unique_id_len,
            added_list,
            dropped_whole,
        }
    }

    pub fn model(&self) -> Model {
        self.model
    }
    pub fn pattern(&self) -> Pattern {
        self.pattern
    }
    pub fn engine(&self) -> Engine {
        self.engine
    }
    pub fn simd_cap(&self) -> SimdCap {
        self.simd_cap
    }
    /// Cap SIMD width across every module of this tokenizer (`Native`, `Bits128`, or `Scalar`).
    pub fn set_simd_cap(&mut self, cap: SimdCap) {
        self.simd_cap = cap;
        self.engine = Engine::Simd(simd::Mode::best_for_cap(cap));
        self.bpe.set_simd_cap(cap);
        self.added_a.set_simd_cap(cap);
        if let Some(b) = self.added_b.as_mut() {
            b.set_simd_cap(cap);
        }
    }
    /// Select the pre-tokenizer engine (`Hand` applies to the Llama-3 pattern only, `Simd` to the
    /// Llama-3, Qwen4, Kimi and DeepSeek patterns).
    pub fn set_engine(&mut self, e: Engine) -> Result<(), Error> {
        if !engine_exists(self.pattern, e) {
            return err(format!(
                "no {e:?} pre-tokenizer for the {:?} pattern",
                self.pattern
            ));
        }
        if let Engine::Simd(mode) = e
            && !mode.supported()
        {
            return err(format!("{mode:?} needs instructions this CPU lacks"));
        }
        self.engine = e;
        Ok(())
    }
    /// Kimi only: encode in `tokenization_kimi.py`'s 25,000/400,000-code-point chunks. On by default
    /// from `tiktoken.model`, like the reference; off from the converted `tokenizer.json`, like HF.
    pub fn set_kimi_chunking(&mut self, on: bool) {
        self.kimi_chunking = on && self.model == Model::Kimi;
    }
    pub fn bpe(&self) -> &Bpe {
        &self.bpe
    }
    pub fn vocab_size(&self) -> usize {
        self.tok_off.len() - 1
    }
    /// Added tokens (content bytes, id), pass-1 set first.
    pub fn added_tokens(&self) -> &[(Vec<u8>, u32)] {
        &self.added_list
    }

    // ------------------------------------------------------------------ encode

    /// Encode like HF `Tokenizer::encode(text, add_special_tokens)` (special tokens in the text are split
    /// out), or Kimi's `encode(text)` (`allow_special_tokens=True`). `add_special_tokens` makes no
    /// difference: the loader refuses a post-processor that adds tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with(text, true)
    }

    /// [`Tokenizer::encode`], choosing whether special tokens in the text are matched.
    /// `split_special_tokens = false` is HF `encode_special_tokens = true` (tokens marked `special` are
    /// encoded as text; other added tokens still split) / Kimi `allow_special_tokens=False`.
    pub fn encode_with(&self, text: &str, split_special_tokens: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 2);
        self.encode_into(text, split_special_tokens, &mut out);
        out
    }

    /// [`Tokenizer::encode_with`], appending to `out`.
    pub fn encode_into(&self, text: &str, split_special: bool, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        out.reserve(text.len() / 3 + 1);
        if self.kimi_chunking {
            for chunk in kimi::encode_chunks_with_cap(text, self.simd_cap) {
                self.encode_segment_str(&text[chunk], split_special, out);
            }
        } else {
            self.encode_segment_str(text, split_special, out);
        }
    }

    /// Find a safe ASCII tile boundary at or after `min_pos` inside `s` (when `added_tile_safe` is
    /// true, so no added token contains `'\n'` or `' '`):
    /// - right after `'\n'` followed by printable ASCII `0x21..=0x7E`, or
    /// - at `' '` immediately between two ASCII letters (`[A-Za-z] [A-Za-z]`).
    ///
    /// Both are exact piece and NFC boundaries across all four BPE patterns and never split an added
    /// token, keeping `AddedSet`, `Normalizer`, and the pre-tokenizer inside the same L1d tile.
    #[inline]
    fn find_l1_tile_cut(s: &[u8], min_pos: usize) -> Option<usize> {
        // Bound the probe window to 4 KiB so long pure-CJK, minified JSON, or hex/base64 documents
        // without ASCII word/line boundaries fall back immediately instead of scanning to EOF.
        let limit = s.len().saturating_sub(1).min(min_pos.saturating_add(4096));
        let mut i = min_pos;
        while i < limit {
            let b = s[i];
            if b == b' ' {
                if i > 0 && s[i - 1].is_ascii_alphabetic() && s[i + 1].is_ascii_alphabetic() {
                    return Some(i);
                }
            } else if b == b'\n' && (0x21..=0x7E).contains(&s[i + 1]) {
                return Some(i + 1);
            }
            i += 1;
        }
        None
    }

    #[inline]
    fn encode_segment_str(&self, text: &str, split_special: bool, out: &mut Vec<u32>) {
        if self.normalizer == normalize::Normalizer::Nfc {
            self.encode_segment_nfc(text, split_special, out);
            return;
        }
        let s = text.as_bytes();
        self.split_added(s, split_special, &mut |seg| match seg {
            Seg::Text(a, b) => self.encode_normalized_bytes(&s[a..b], out),
            Seg::Tok(id, ..) => out.push(id),
        });
    }

    #[inline(never)]
    fn encode_segment_nfc(&self, text: &str, split_special: bool, out: &mut Vec<u32>) {
        // Tile long NFC documents (> 24 KiB) into ~16 KiB L1d-resident slices at safe ASCII
        // boundaries when no added token contains `'\n'` or `' '`: a stray non-ASCII char
        // (`>= 0xCC`, e.g. a smart quote) or NFD combining mark only triggers `nfc_from` (and any
        // normalized copy) within that single 16 KiB tile instead of the whole 1 MiB / 64 MiB doc.
        const NFC_TILE_BYTES: usize = 16 * 1024;
        const NFC_TILE_MIN: usize = 24 * 1024;
        if text.len() > NFC_TILE_MIN && self.added_tile_safe {
            let s = text.as_bytes();
            let mut start = 0usize;
            while start + NFC_TILE_MIN < s.len() {
                let Some(cut) = Self::find_l1_tile_cut(s, start + NFC_TILE_BYTES) else {
                    break;
                };
                self.encode_segment_nfc_flat(&text[start..cut], split_special, out);
                start = cut;
            }
            if start < s.len() {
                self.encode_segment_nfc_flat(&text[start..], split_special, out);
            }
            return;
        }
        self.encode_segment_nfc_flat(text, split_special, out);
    }

    #[inline]
    fn encode_segment_nfc_flat(&self, text: &str, split_special: bool, out: &mut Vec<u32>) {
        let s = text.as_bytes();
        self.split_added_nfc(s, split_special, &mut |seg, first_cc| match seg {
            Seg::Text(a, b) => {
                if let Some(cc) = first_cc
                    && let Some(norm) = normalize::nfc_from(&text[a..b], cc, self.simd_cap)
                {
                    self.encode_normalized_bytes(norm.as_bytes(), out);
                } else {
                    self.encode_normalized_bytes(&s[a..b], out);
                }
            }
            Seg::Tok(id, ..) => out.push(id),
        });
    }

    /// Single-pass added-token extraction fused with NFC (`>= 0xCC`) quick-check for tokenizers
    /// with `Normalizer::Nfc` (which reject `added_b` at load).
    #[inline]
    fn split_added_nfc(
        &self,
        s: &[u8],
        split_special: bool,
        f: &mut impl FnMut(Seg, Option<usize>),
    ) {
        debug_assert!(self.added_b.is_none());
        if s.is_empty() {
            return;
        }
        if self.added_a.len == 0 || (!split_special && self.added_a_all_special) {
            let first_cc = normalize::next_ge_cc(s, 0, self.simd_cap);
            f(Seg::Text(0, s.len()), first_cc);
            return;
        }
        let mut start = 0usize;
        let mut from = 0usize;
        let mut seg_cc: Option<usize> = None;
        loop {
            let hit = if seg_cc.is_none() {
                let res = self.added_a.find_with_ge_cc(s, from);
                seg_cc = res.first_cc;
                res.hit
            } else {
                self.added_a.find(s, from)
            };
            let Some((p, e, id)) = hit else {
                if start < s.len() {
                    f(Seg::Text(start, s.len()), seg_cc.map(|c| c - start));
                }
                return;
            };
            from = e;
            if !split_special && self.is_special[id as usize] {
                if seg_cc.is_none() {
                    seg_cc = normalize::next_ge_cc(&s[..e], p, self.simd_cap);
                }
                continue;
            }
            if p > start {
                f(Seg::Text(start, p), seg_cc.map(|c| c - start));
            }
            f(Seg::Tok(id, p, e), None);
            start = e;
            seg_cc = None;
        }
    }

    /// HF's added-token extraction: pass 1 (non-normalized tokens) over the text, pass 2 (normalized tokens)
    /// over what pass 1 left. With `split_special` false, matches of `special` tokens are skipped but their
    /// span is consumed (HF `encode_special_tokens`: the non-overlapping iterator has moved past them).
    #[inline]
    fn split_added(&self, s: &[u8], split_special: bool, f: &mut impl FnMut(Seg)) {
        if self.added_a.len == 0 || (!split_special && self.added_a_all_special) {
            return self.split_b(s, 0, s.len(), split_special, f);
        }
        if self.added_b_subsumes_a
            && let Some(set_b) = &self.added_b
        {
            match set_b.find_first_any(s, 0, &self.added_a) {
                added::FirstAny::None => {
                    if !s.is_empty() {
                        f(Seg::Text(0, s.len()));
                    }
                    return;
                }
                first => {
                    self.split_added_subsumed_hit(s, first, split_special, f);
                    return;
                }
            }
        }
        let mut start = 0;
        let mut from = 0;
        while let Some((p, e, id)) = self.added_a.find(s, from) {
            from = e;
            if !split_special && self.is_special[id as usize] {
                continue;
            }
            self.split_b(s, start, p, split_special, f);
            f(Seg::Tok(id, p, e));
            start = e;
        }
        self.split_b(s, start, s.len(), split_special, f);
    }

    #[cold]
    #[inline(never)]
    fn split_added_subsumed_hit(
        &self,
        s: &[u8],
        first: added::FirstAny,
        split_special: bool,
        f: &mut impl FnMut(Seg),
    ) {
        let (mut start, mut from, mut b_from) = match first {
            added::FirstAny::Primary(p, e, id) => {
                if split_special || !self.is_special[id as usize] {
                    if p > 0 {
                        f(Seg::Text(0, p));
                    }
                    f(Seg::Tok(id, p, e));
                    (e, e, e)
                } else {
                    (0, e, p)
                }
            }
            added::FirstAny::Secondary(p, ..) => (0, p + 1, p),
            added::FirstAny::None => return,
        };
        while let Some((pa, ea, ida)) = self.added_a.find(s, from) {
            from = ea;
            if !split_special && self.is_special[ida as usize] {
                continue;
            }
            self.split_b_from(s, start, pa, b_from, split_special, f);
            f(Seg::Tok(ida, pa, ea));
            start = ea;
            b_from = ea;
        }
        self.split_b_from(s, start, s.len(), b_from, split_special, f);
    }

    #[inline]
    fn split_b(&self, s: &[u8], a: usize, b: usize, split_special: bool, f: &mut impl FnMut(Seg)) {
        self.split_b_from(s, a, b, a, split_special, f);
    }

    #[inline]
    fn split_b_from(
        &self,
        s: &[u8],
        a: usize,
        b: usize,
        first_from: usize,
        split_special: bool,
        f: &mut impl FnMut(Seg),
    ) {
        if a >= b {
            return;
        }
        let Some(set) = &self.added_b else {
            return f(Seg::Text(a, b));
        };
        let t = &s[a..b];
        let mut start = 0;
        let mut from = first_from.saturating_sub(a).min(t.len());
        while let Some((p, e, id)) = set.find(t, from) {
            from = e;
            if !split_special && self.is_special[id as usize] {
                continue;
            }
            if p > start {
                f(Seg::Text(a + start, a + p));
            }
            f(Seg::Tok(id, a + p, a + e));
            start = e;
        }
        if start < t.len() {
            f(Seg::Text(a + start, b));
        }
    }

    /// Pre-tokenize and encode bytes that are already normalized and contain no added tokens.
    #[inline]
    fn encode_normalized_bytes(&self, s: &[u8], out: &mut Vec<u32>) {
        if matches!(self.engine, Engine::Simd(_)) && s.len() >= 64 {
            let mut sink = BatchEncodeSink::new(&self.bpe, s, out);
            self.for_each_piece_sink(s, &mut sink);
            sink.flush_inner();
        } else {
            let bpe = &self.bpe;
            self.for_each_piece(s, |a, b| bpe.encode_piece_at(s, a, b, out));
        }
    }

    /// Normalize, pre-tokenize and encode an already-validated UTF-8 segment with no added tokens.
    #[inline]
    fn encode_plain_str(&self, text: &str, out: &mut Vec<u32>) {
        let normalized = self.normalizer.apply_str_with_cap(text, self.simd_cap);
        let s = normalized
            .as_ref()
            .map_or(text.as_bytes(), |n| n.as_bytes());
        self.encode_normalized_bytes(s, out);
    }

    /// Normalize, pre-tokenize and encode a segment with no added tokens in it.
    #[inline]
    pub fn encode_plain(&self, s: &[u8], out: &mut Vec<u32>) {
        let normalized = self.normalizer.apply_with_cap(s, self.simd_cap);
        let s = normalized.as_ref().map_or(s, |n| n.as_bytes());
        self.encode_normalized_bytes(s, out);
    }

    /// The normalizer this tokenizer applies before pre-tokenizing.
    pub fn normalizer(&self) -> normalize::Normalizer {
        self.normalizer
    }

    /// Split `text` into HF two-pass added-token matches and the plain text
    /// segments between them (no pre-tokenization or BPE).
    pub fn added_segments(&self, text: &str, split_special: bool) -> Vec<AddedSegment> {
        let mut out = Vec::new();
        self.split_added(text.as_bytes(), split_special, &mut |seg| out.push(seg));
        out
    }

    /// Each pre-token piece of a segment with no added tokens, via a `PieceSink`.
    #[inline(always)]
    fn for_each_piece_sink(&self, s: &[u8], mut f: impl simd::PieceSink) {
        match (self.pattern, self.engine) {
            (Pattern::Llama3, Engine::Simd(m)) => simd::for_each_piece_simd(m, s, f),
            (Pattern::Llama3, Engine::Hand) => llama3::for_each_piece(s, |a, b| f.piece(a, b)),
            (Pattern::Llama3, _) => {
                tables::llama3_dfa::LLAMA3.for_each_piece(s, |a, b| f.piece(a, b))
            }
            (Pattern::Qwen4, Engine::Simd(m)) => simd::for_each_piece_simd_qwen4(m, s, f),
            (Pattern::Qwen4, _) => tables::qwen4_dfa::QWEN4.for_each_piece(s, |a, b| f.piece(a, b)),
            (Pattern::DeepSeek, Engine::Simd(m)) => simd::for_each_piece_simd_deepseek(m, s, f),
            (Pattern::DeepSeek, _) => {
                tables::deepseek_dfa::DEEPSEEK.for_each_piece(s, |a, b| f.piece(a, b))
            }
            (Pattern::Kimi, Engine::Simd(m)) => simd::for_each_piece_simd_kimi(m, s, f),
            (Pattern::Kimi, _) => tables::kimi_dfa::KIMI.for_each_piece(s, |a, b| f.piece(a, b)),
        }
    }

    /// Each pre-token piece of a segment with no added tokens, as `encode_plain` splits it.
    #[inline]
    fn for_each_piece(&self, s: &[u8], f: impl FnMut(usize, usize)) {
        self.for_each_piece_sink(s, f);
    }

    /// Slow-path offset/word_id recovery for multi-token pieces (or vocabularies with non-unique
    /// token byte lengths). Returns whether the emitted tokens spelled `start..end_bound`.
    #[inline]
    fn push_multi_offsets(
        &self,
        s: &[u8],
        start: usize,
        end_bound: usize,
        first: usize,
        word: u32,
        e: &mut Encoded,
    ) -> bool {
        let mut at = start;
        for &id in &e.ids[first..] {
            let end = at + self.token_bytes(id).map_or(0, <[u8]>::len);
            e.offsets.push((char_start(s, at), char_end(s, end)));
            e.words.push(word);
            at = end;
        }
        at == end_bound
    }

    /// HF `Tokenizer::encode(text, false)` with what its `Encoding` holds beside the ids: the
    /// offsets and word ids. `split_special` as in [`Tokenizer::encode_with`]. `None` for a tokenizer whose
    /// offsets this does not reproduce (one from `tiktoken.model`, or a post-processor that trims
    /// them), for text the normalizer changes (HF maps those offsets back through it), and,
    /// defensively, when a piece's tokens do not spell its bytes.
    ///
    /// With no normalizer, HF's `ByteLevel` aligns every byte it writes for a character to that
    /// character's span of the text, so a token's offsets run from the start of the character
    /// holding its first byte to the end of the character holding its last: a character split
    /// across two tokens is in the offsets of both. An added token's offsets are its match. Word
    /// ids number the splits in order: each added token, and each pre-token piece of the text
    /// between them.
    pub fn encode_with_offsets(&self, text: &str, split_special: bool) -> Option<Encoded> {
        if !self.offsets || self.kimi_chunking {
            return None;
        }
        let s = text.as_bytes();
        let capacity = s.len() / 3 + 2;
        let mut e = Encoded {
            ids: Vec::with_capacity(capacity),
            offsets: Vec::with_capacity(capacity),
            words: Vec::with_capacity(capacity),
        };
        let mut word = 0u32;
        let mut spelled = true;
        let mut normalized = false;
        let push_text =
            |a: usize, b: usize, e: &mut Encoded, word: &mut u32, spelled: &mut bool| {
                let t = &s[a..b];
                if matches!(self.engine, Engine::Simd(_)) && t.len() >= 64 {
                    let mut sink = BatchOffsetsSink::new(self, s, t, a, e, word, spelled);
                    self.for_each_piece_sink(t, &mut sink);
                    sink.flush_inner();
                } else {
                    let bpe = &self.bpe;
                    let unique_id_len = self.unique_id_len;
                    self.for_each_piece(t, |pa, pb| {
                        let first = e.ids.len();
                        bpe.encode_piece_at(t, pa, pb, &mut e.ids);
                        if unique_id_len && e.ids.len() == first + 1 {
                            e.offsets.push((a + pa, a + pb));
                            e.words.push(*word);
                        } else {
                            *spelled &= self.push_multi_offsets(s, a + pa, a + pb, first, *word, e);
                        }
                        *word += 1;
                    });
                }
            };
        if self.normalizer == normalize::Normalizer::Nfc {
            self.split_added_nfc(s, split_special, &mut |seg, first_cc| match seg {
                Seg::Tok(id, a, b) => {
                    e.ids.push(id);
                    e.offsets.push((a, b));
                    e.words.push(word);
                    word += 1;
                }
                Seg::Text(a, b) => {
                    if normalized
                        || first_cc.is_some_and(|cc| {
                            normalize::nfc_from(&text[a..b], cc, self.simd_cap).is_some()
                        })
                    {
                        normalized = true;
                        return;
                    }
                    push_text(a, b, &mut e, &mut word, &mut spelled);
                }
            });
        } else {
            self.split_added(s, split_special, &mut |seg| match seg {
                Seg::Tok(id, a, b) => {
                    e.ids.push(id);
                    e.offsets.push((a, b));
                    e.words.push(word);
                    word += 1;
                }
                Seg::Text(a, b) => push_text(a, b, &mut e, &mut word, &mut spelled),
            });
        }
        (spelled && !normalized).then_some(e)
    }

    /// The pre-tokenizer's splits of `s`, as byte ranges: HF's `pre_tokenize` of the text with its
    /// added tokens taken as text.
    pub fn pieces(&self, s: &[u8]) -> Vec<(usize, usize)> {
        let mut v = vec![];
        self.for_each_piece(s, |a, b| v.push((a, b)));
        v
    }

    /// Pre-tokenize only (special split + pre-tokenizer), returning the piece count. For profiling.
    pub fn pretokenize_count(&self, text: &str) -> usize {
        let s = text.as_bytes();
        let mut n = 0usize;
        let mut count = |seg: &[u8]| {
            self.for_each_piece(seg, |a, b| {
                std::hint::black_box((a, b));
                n += 1
            })
        };
        self.split_added(s, true, &mut |seg| match seg {
            Seg::Text(a, b) => count(&s[a..b]),
            Seg::Tok(..) => {}
        });
        n
    }

    /// The independent jobs of one encode: text ranges (no added tokens inside, cut at safe positions about
    /// every `target` bytes) and added-token ids, in order.
    fn jobs(
        &self,
        text: &str,
        split_special: bool,
        target: usize,
    ) -> Vec<Result<(usize, usize), u32>> {
        let s = text.as_bytes();
        let chunks = if self.kimi_chunking {
            kimi::encode_chunks_with_cap(text, self.simd_cap)
        } else {
            std::iter::once(0..s.len()).collect()
        };
        let mut jobs = vec![];
        for chunk in chunks {
            let ca = chunk.start;
            let c = &s[chunk];
            self.split_added(c, split_special, &mut |seg| match seg {
                Seg::Tok(id, ..) => jobs.push(Err(id)),
                Seg::Text(a, b) => {
                    if b - a > target {
                        let cuts = self.pattern.safe_cuts(&c[a..b], target);
                        for w in cuts.windows(2) {
                            jobs.push(Ok((ca + a + w[0], ca + a + w[1])));
                        }
                    } else {
                        jobs.push(Ok((ca + a, ca + b)));
                    }
                }
            });
        }
        jobs
    }

    /// Encode one long text on the current rayon pool, split at safe cuts about every `target` bytes.
    /// Same ids as `encode_with`.
    #[cfg(feature = "parallel")]
    pub fn encode_parallel(
        &self,
        text: &str,
        split_special_tokens: bool,
        target: usize,
    ) -> Vec<u32> {
        use rayon::prelude::*;
        let s = text.as_bytes();
        if s.len() <= target {
            return self.encode_with(text, split_special_tokens);
        }
        let jobs = self.jobs(text, split_special_tokens, target);
        let parts: Vec<Vec<u32>> = jobs
            .par_iter()
            .map(|j| match *j {
                Ok((a, b)) => {
                    let mut v = Vec::with_capacity((b - a) / 3 + 1);
                    self.encode_plain_str(&text[a..b], &mut v);
                    v
                }
                Err(id) => vec![id],
            })
            .collect();
        let mut out = Vec::with_capacity(parts.iter().map(|p| p.len()).sum::<usize>());
        for p in parts {
            out.extend_from_slice(&p);
        }
        out
    }

    /// Sequential version of `encode_parallel` (same jobs, run in order): for checking the cut rules
    /// without threads.
    pub fn encode_cut(&self, text: &str, split_special_tokens: bool, target: usize) -> Vec<u32> {
        let mut out = vec![];
        for j in self.jobs(text, split_special_tokens, target) {
            match j {
                Ok((a, b)) => self.encode_plain_str(&text[a..b], &mut out),
                Err(id) => out.push(id),
            }
        }
        out
    }

    // ------------------------------------------------------------------ decode

    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        let i = id as usize;
        if i + 1 < self.tok_off.len() {
            Some(&self.tok_bytes[self.tok_off[i] as usize..self.tok_off[i + 1] as usize])
        } else {
            None
        }
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    /// Raw bytes of `ids` (unknown ids are skipped, as HF does).
    pub fn decode_bytes_into(&self, ids: &[u32], skip_special_tokens: bool, out: &mut Vec<u8>) {
        for &i in ids {
            let i = i as usize;
            if i + 1 < self.tok_off.len() && !(skip_special_tokens && self.is_special[i]) {
                out.extend_from_slice(
                    &self.tok_bytes[self.tok_off[i] as usize..self.tok_off[i + 1] as usize],
                );
            }
        }
    }

    pub fn decode_bytes(&self, ids: &[u32], skip_special_tokens: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        self.decode_bytes_into(ids, skip_special_tokens, &mut out);
        out
    }

    /// HF `decode` (ByteLevel decoder, lossy UTF-8) / tiktoken `decode` (`errors="replace"`).
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, skip_special_tokens)).into_owned()
    }

    pub fn decode_stream(&self, skip_special_tokens: bool) -> DecodeStream<'_> {
        DecodeStream {
            tok: self,
            skip_special_tokens,
            ids: vec![],
            ends: vec![],
            bytes: vec![],
            prefix: String::new(),
            prefix_index: 0,
        }
    }
}

/// Whether the post-processor trims offsets. rtok supports none, or a `ByteLevel` one, whose
/// `trim_offsets` (true when absent) changes HF's offsets but not its ids. It refuses every other
/// post-processor, such as a template that adds tokens.
fn trims_offsets(pp: &Value) -> Result<bool, Error> {
    if pp.is_null() {
        return Ok(false);
    }
    match pp["type"].as_str() {
        Some("ByteLevel") => Ok(pp["trim_offsets"] != false),
        other => err(format!("unsupported post_processor {other:?}")),
    }
}

/// Incremental detokenizer with HF `DecodeStream` semantics: `step`
/// returns the newly completed text, or `None` while the text ends in U+FFFD (an incomplete character).
///
/// Same algorithm and outputs as `tokenizers::step_decode_stream` (the window keeps the ids of the last
/// emitted chunk as context; a step emits when the decoded window grows and does not end in U+FFFD), but the
/// window's bytes are kept incrementally and decoded without allocating unless the bytes are invalid UTF-8.
pub struct DecodeStream<'a> {
    tok: &'a Tokenizer,
    skip_special_tokens: bool,
    /// ids in the window and the end offset of each one's bytes in `bytes`
    ids: Vec<u32>,
    ends: Vec<u32>,
    bytes: Vec<u8>,
    prefix: String,
    prefix_index: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct InvalidPrefix;

impl DecodeStream<'_> {
    pub fn step(&mut self, id: u32) -> Result<Option<String>, InvalidPrefix> {
        if self.prefix.is_empty() && !self.ids.is_empty() {
            let np = String::from_utf8_lossy(&self.bytes);
            if !np.ends_with('\u{FFFD}') {
                self.prefix = np.into_owned();
                self.prefix_index = self.ids.len();
            }
        }
        self.ids.push(id);
        let i = id as usize;
        if i + 1 < self.tok.tok_off.len() && !(self.skip_special_tokens && self.tok.is_special[i]) {
            self.bytes.extend_from_slice(
                &self.tok.tok_bytes[self.tok.tok_off[i] as usize..self.tok.tok_off[i + 1] as usize],
            );
        }
        self.ends.push(self.bytes.len() as u32);
        let string = String::from_utf8_lossy(&self.bytes);
        if string.len() > self.prefix.len() && !string.ends_with('\u{FFFD}') {
            if !string.starts_with(self.prefix.as_str()) {
                return Err(InvalidPrefix);
            }
            let new_text = string[self.prefix.len()..].to_string();
            let new_prefix_index = self.ids.len() - self.prefix_index;
            // drop the old prefix's ids (and their bytes) from the window
            let cut = if self.prefix_index == 0 {
                0
            } else {
                self.ends[self.prefix_index - 1] as usize
            };
            self.ids.drain(..self.prefix_index);
            self.ends.drain(..self.prefix_index);
            for e in self.ends.iter_mut() {
                *e -= cut as u32;
            }
            self.bytes.drain(..cut);
            self.prefix.clear();
            self.prefix.push_str(&String::from_utf8_lossy(&self.bytes));
            self.prefix_index = new_prefix_index;
            Ok(Some(new_text))
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_value(name: &str) -> Value {
        let path = format!(
            "{}/testdata/{name}.json",
            std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR")
        );
        serde_json::from_slice(&std::fs::read(path).expect("read fixture")).expect("parse fixture")
    }

    /// Reference GPT-2 `bytes_to_unicode` inverse built with a HashMap.
    fn ref_byte_level_map() -> rustc_hash::FxHashMap<char, u8> {
        let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
            .chain(0xA1..=0xAC)
            .chain(0xAE..=0xFF)
            .collect();
        let mut cs = bs.clone();
        let mut n = 0;
        for b in 0..256u32 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        bs.iter()
            .zip(cs.iter())
            .map(|(&b, &c)| (char::from_u32(c).unwrap(), b as u8))
            .collect()
    }

    #[test]
    fn byte_level_table_matches_reference_exhaustively() {
        let reference = ref_byte_level_map();
        let mut valid_count = 0usize;
        for cp in 0u32..=0x10_FFFF {
            let Some(c) = char::from_u32(cp) else {
                continue;
            };
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf);
            let got = decode_byte_level(s);
            let want = reference.get(&c).map(|&b| vec![b]);
            assert_eq!(got, want, "mismatch at U+{cp:04X}");
            if got.is_some() {
                valid_count += 1;
            }
        }
        assert_eq!(valid_count, 256);
        assert_eq!(decode_byte_level("ĠhelloĊ"), Some(b" hello\n".to_vec()));
        assert_eq!(decode_byte_level("abc def"), None);
        assert_eq!(decode_byte_level("｜DSML｜"), None);
    }

    #[test]
    fn from_json_merge_formats_field_order_and_escapes() {
        let glm = fixture_value("glm");
        let glm_bytes = serde_json::to_vec(&glm).unwrap();
        let base_glm = Tokenizer::from_json(&glm_bytes).unwrap();
        let sample = "Hello, world! Don't stop: 12345 {\"k\":\"v\"}\n  水的沸点 😀";

        // 1. Convert array merges ["a", "b"] -> string merges "a b".
        let mut glm_str_merges = glm.clone();
        let merges_arr = glm_str_merges["model"]["merges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                Value::String(format!(
                    "{} {}",
                    e[0].as_str().unwrap(),
                    e[1].as_str().unwrap()
                ))
            })
            .collect();
        glm_str_merges["model"]["merges"] = Value::Array(merges_arr);
        let tok_str = Tokenizer::from_json(&serde_json::to_vec(&glm_str_merges).unwrap()).unwrap();
        assert_eq!(tok_str.encode(sample), base_glm.encode(sample));
        assert_eq!(
            tok_str.encode_with_offsets(sample, true),
            base_glm.encode_with_offsets(sample, true)
        );

        // 2. Convert dsv string merges "a b" -> array merges ["a", "b"].
        let dsv = fixture_value("dsv");
        let base_dsv = Tokenizer::from_json(&serde_json::to_vec(&dsv).unwrap()).unwrap();
        let mut dsv_arr_merges = dsv.clone();
        let arr_merges = dsv_arr_merges["model"]["merges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                let (a, b) = e.as_str().unwrap().split_once(' ').unwrap();
                serde_json::json!([a, b])
            })
            .collect();
        dsv_arr_merges["model"]["merges"] = Value::Array(arr_merges);
        let tok_dsv = Tokenizer::from_json(&serde_json::to_vec(&dsv_arr_merges).unwrap()).unwrap();
        assert_eq!(tok_dsv.encode(sample), base_dsv.encode(sample));

        // 3. Reversed key order: "merges" BEFORE "vocab" inside "model", and "model" FIRST at top-level.
        let model_obj = glm["model"].as_object().unwrap();
        let merges_json = serde_json::to_string(&model_obj["merges"]).unwrap();
        let vocab_json = serde_json::to_string(&model_obj["vocab"]).unwrap();
        let reversed_json = format!(
            concat!(
                "{{",
                "\"extra_surrogate\":\"\\ud83d\\ude00\",",
                "\"model\":{{",
                "\"merges\":{},",
                "\"vocab\":{},",
                "\"ignore_merges\":true,",
                "\"byte_fallback\":false,",
                "\"fuse_unk\":false,",
                "\"end_of_word_suffix\":null,",
                "\"continuing_subword_prefix\":null,",
                "\"dropout\":null,",
                "\"type\":\"BPE\"",
                "}},",
                "\"decoder\":{},",
                "\"post_processor\":{},",
                "\"pre_tokenizer\":{},",
                "\"normalizer\":{},",
                "\"added_tokens\":{},",
                "\"padding\":null,",
                "\"truncation\":null",
                "}}"
            ),
            merges_json,
            vocab_json,
            serde_json::to_string(&glm["decoder"]).unwrap(),
            serde_json::to_string(&glm["post_processor"]).unwrap(),
            serde_json::to_string(&glm["pre_tokenizer"]).unwrap(),
            serde_json::to_string(&glm["normalizer"]).unwrap(),
            serde_json::to_string(&glm["added_tokens"]).unwrap(),
        );
        let tok_rev = Tokenizer::from_json(reversed_json.as_bytes()).unwrap();
        assert_eq!(tok_rev.encode(sample), base_glm.encode(sample));
        assert_eq!(
            tok_rev.encode_with_offsets(sample, true),
            base_glm.encode_with_offsets(sample, true)
        );

        // 4. Escaped Unicode (\u0120 for Ġ) in vocab keys AND merges.
        let escaped_json = reversed_json.replace('Ġ', "\\u0120");
        assert!(escaped_json.contains("\\u0120"));
        let tok_esc = Tokenizer::from_json(escaped_json.as_bytes()).unwrap();
        assert_eq!(tok_esc.encode(sample), base_glm.encode(sample));
        assert_eq!(
            tok_esc.encode_with_offsets(sample, true),
            base_glm.encode_with_offsets(sample, true)
        );

        // 5. Duplicate merge pair: later rank overrides earlier rank.
        let mut glm_dup_merge = glm.clone();
        let first_merge = glm_dup_merge["model"]["merges"][0].clone();
        glm_dup_merge["model"]["merges"]
            .as_array_mut()
            .unwrap()
            .push(first_merge);
        let tok_dup = Tokenizer::from_json(&serde_json::to_vec(&glm_dup_merge).unwrap()).unwrap();
        let hf_dup =
            tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&glm_dup_merge).unwrap()).unwrap();
        assert_eq!(
            tok_dup.encode(sample),
            hf_dup.encode(sample, false).unwrap().get_ids()
        );
    }

    #[test]
    fn from_json_refusal_and_malformed_syntax_parity() {
        let base = fixture_value("glm");
        let load = |v: &Value| Tokenizer::from_json(&serde_json::to_vec(v).unwrap());

        // BPE option refusals
        for (field, bad_val) in [
            ("type", serde_json::json!("WordPiece")),
            ("dropout", serde_json::json!(0.1)),
            ("continuing_subword_prefix", serde_json::json!("##")),
            ("end_of_word_suffix", serde_json::json!("</w>")),
            ("byte_fallback", serde_json::json!(true)),
            ("fuse_unk", serde_json::json!(true)),
        ] {
            let mut v = base.clone();
            v["model"][field] = bad_val;
            assert!(load(&v).is_err(), "model.{field} should be refused");
        }

        // Top-level component refusals
        {
            let mut v = base.clone();
            v["decoder"]["type"] = serde_json::json!("Metaspace");
            assert!(load(&v).is_err());
        }
        {
            let mut v = base.clone();
            v["normalizer"] = serde_json::json!({"type": "NFKC"});
            assert!(load(&v).is_err());
        }
        {
            let mut v = base.clone();
            v["pre_tokenizer"]["type"] = serde_json::json!("Whitespace");
            assert!(load(&v).is_err());
        }

        // Invalid vocab IDs (negative, float, string, null, overflow u32)
        for bad_id in [
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!("0"),
            serde_json::json!(null),
            serde_json::json!(u64::from(u32::MAX) + 1),
        ] {
            let mut v = base.clone();
            v["model"]["vocab"]["!"] = bad_id.clone();
            assert!(load(&v).is_err(), "bad vocab id {bad_id} should be refused");
        }

        // Invalid merge entries
        for bad_merge in [
            serde_json::json!("no_space"),
            serde_json::json!(["only_one"]),
            serde_json::json!([1, "a"]),
            serde_json::json!(42),
        ] {
            let mut v = base.clone();
            v["model"]["merges"]
                .as_array_mut()
                .unwrap()
                .push(bad_merge.clone());
            assert!(load(&v).is_err(), "bad merge {bad_merge} should be refused");
        }

        // Overwritten invalid vocab IDs: a later valid duplicate entry overwrites an earlier
        // invalid ID (matching serde_json::Value last-key-wins semantics), whereas a trailing
        // invalid duplicate or syntactically malformed JSON must still fail.
        let base_str = serde_json::to_string(&base).unwrap();
        let base_tok = Tokenizer::from_json(base_str.as_bytes()).unwrap();
        let sample = "Hello, world! 12345";
        assert!(base_str.contains("\"!\":0"));
        for replacement in [
            "\"!\":4294967296,\"!\":0",
            "\"!\":-1,\"!\":1.5,\"!\":\"0\",\"!\":null,\"!\":[1,{\"k\":true}],\"!\":99999999999999999999999999999,\"!\":0",
            "\"\\u0021\":4294967296,\"!\":0",
            "\"!\":4294967296,\"\\u0021\":0",
            "\"!\":999999,\"!\":-1,\"!\":0",
        ] {
            let patched = base_str.replacen("\"!\":0", replacement, 1);
            let tok = Tokenizer::from_json(patched.as_bytes())
                .unwrap_or_else(|e| panic!("overwritten vocab id {replacement} should load: {e}"));
            assert_eq!(tok.encode(sample), base_tok.encode(sample));
        }
        for bad_replacement in [
            "\"!\":0,\"!\":4294967296",
            "\"!\":0,\"!\":-1",
            "\"!\":4294967296,\"!\":\"still_bad\"",
            "\"!\":01,\"!\":0",
            "\"!\":1.,\"!\":0",
            "\"!\":1e+,\"!\":0",
            "\"!\":[1,],\"!\":0",
            "\"!\":+0,\"!\":0",
        ] {
            let patched = base_str.replacen("\"!\":0", bad_replacement, 1);
            assert!(
                Tokenizer::from_json(patched.as_bytes()).is_err(),
                "invalid/malformed vocab override {bad_replacement} should be refused"
            );
        }
        {
            // Invalid UTF-8 key paired with an invalid vocab ID must fail immediately.
            let marker = "\"!\":0";
            let pos = base_str.find(marker).unwrap();
            let mut raw = Vec::with_capacity(base_str.len() + 32);
            raw.extend_from_slice(&base_str.as_bytes()[..pos]);
            raw.extend_from_slice(b"\"\xff\":4294967296,");
            raw.extend_from_slice(&base_str.as_bytes()[pos..]);
            assert!(Tokenizer::from_json(&raw).is_err());
        }

        // Malformed RFC 8259 JSON syntax (both standalone and embedded in an otherwise valid
        // fixture's unknown field so syntax validation itself must reject them).
        let valid_bytes = serde_json::to_vec(&base).unwrap();
        let mut with_trailing = valid_bytes.clone();
        with_trailing.extend_from_slice(b" trailing");
        assert!(Tokenizer::from_json(&with_trailing).is_err());

        let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        for bad_val in [
            b"01".as_slice(),
            b"1.",
            b"1e+",
            b"+1",
            b"[1,]",
            b"{\"k\":1,}",
            b"\"\x01\"",
            b"\"\\uD800\"",
            b"\"\\uDC00\"",
            b"\"\\x\"",
            b"\"\xff\xfe\"",
            deep.as_bytes(),
        ] {
            // Embed inside an unknown top-level field of an otherwise valid GLM fixture.
            let mut embedded = Vec::with_capacity(valid_bytes.len() + bad_val.len() + 16);
            embedded.extend_from_slice(b"{\"ignored\":");
            embedded.extend_from_slice(bad_val);
            embedded.push(b',');
            embedded.extend_from_slice(&valid_bytes[1..]);
            assert!(
                Tokenizer::from_json(&embedded).is_err(),
                "malformed value {:?} in valid fixture should be refused",
                String::from_utf8_lossy(bad_val)
            );
        }
        for bad_raw in [
            b"".as_slice(),
            b"null",
            b"[]",
            b"{}",
            b"\xff\xfe",
            deep.as_bytes(),
        ] {
            assert!(
                Tokenizer::from_json(bad_raw).is_err(),
                "malformed input {:?} should be refused",
                String::from_utf8_lossy(bad_raw)
            );
        }
    }

    #[test]
    fn encode_with_offsets_fast_path_and_edge_cases() {
        let cases = [
            // Single-token ASCII, punctuation, contractions, whitespace
            "Hello, world! Don't stop at 12345.",
            // Long >64 B ASCII text exercising BatchOffsetsSink SIMD path
            "The quick brown fox jumps over the lazy dog. {\"status\":\"ok\",\"count\":42,\"items\":[\"alpha\",\"beta\",\"gamma\"]} fn main() { println!(\"hello\"); }\n",
            // Multi-byte UTF-8 split across multiple byte tokens (4-byte emoji, 3-byte CJK, 2-byte Latin)
            "prefix 😀🌊👨‍👩‍👧‍👦 水の沸点 café suffix",
            // Long >64 B mixed ASCII + emoji + CJK + added tokens
            "start of a long ascii prefix exceeding sixty-four bytes so the SIMD batched offsets sink runs cleanly before <|endoftext|> 😀 水の沸点 café and another long ascii tail exceeding sixty-four bytes for a second batched flush!",
        ];

        for name in ["glm", "dsv", "qwen38"] {
            let path = format!(
                "{}/testdata/{name}.json",
                std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR")
            );
            let json = std::fs::read(path).unwrap();
            let hf = tokenizers::Tokenizer::from_bytes(&json).unwrap();
            let mut hf_nosplit = hf.clone();
            hf_nosplit.set_encode_special_tokens(true);

            let mut engines = vec![Engine::Dfa];
            let probe = Tokenizer::from_json(&json).unwrap();
            if probe.pattern() == Pattern::Llama3 {
                engines.push(Engine::Hand);
            }
            engines.extend(
                simd::Mode::all()
                    .into_iter()
                    .filter(|m| m.supported())
                    .map(Engine::Simd),
            );

            for engine in engines {
                let mut tok = Tokenizer::from_json(&json).unwrap();
                tok.set_engine(engine).unwrap();
                for text in cases {
                    for (split_special, reference) in [(true, &hf), (false, &hf_nosplit)] {
                        let got = tok
                            .encode_with_offsets(text, split_special)
                            .expect("unchanged UTF-8 text must return offsets");
                        let want = reference.encode(text, false).unwrap();
                        assert_eq!(got.ids, want.get_ids(), "{name} {engine:?} ids on {text:?}");
                        assert_eq!(
                            got.offsets,
                            want.get_offsets(),
                            "{name} {engine:?} offsets on {text:?}"
                        );
                        assert!(
                            got.words
                                .iter()
                                .map(|&w| Some(w))
                                .eq(want.get_word_ids().iter().copied()),
                            "{name} {engine:?} words on {text:?}"
                        );
                    }
                }
            }
        }

        // Verify split multi-byte UTF-8 emoji explicitly shares char-boundary offsets across byte tokens.
        let glm_bytes = serde_json::to_vec(&fixture_value("glm")).unwrap();
        let glm = Tokenizer::from_json(&glm_bytes).unwrap();
        let emoji_text = "a😀b";
        let enc = glm.encode_with_offsets(emoji_text, true).unwrap();
        // 'a' is 0..1, '😀' is 1..5 (4 bytes), 'b' is 5..6.
        let emoji_spans: Vec<(usize, usize)> = enc
            .offsets
            .iter()
            .copied()
            .filter(|&(s, e)| s == 1 && e == 5)
            .collect();
        assert!(
            emoji_spans.len() >= 2,
            "trimmed glm fixture should split 4-byte emoji into >=2 tokens sharing (1, 5): {:?}",
            enc.offsets
        );

        // Verify Qwen3.8 NFC: returns Some when NFC leaves text unchanged, None when NFC modifies it.
        let qwen38_bytes = serde_json::to_vec(&fixture_value("qwen38")).unwrap();
        let qwen38 = Tokenizer::from_json(&qwen38_bytes).unwrap();
        assert!(
            qwen38
                .encode_with_offsets("Café already NFC", true)
                .is_some()
        );
        assert!(qwen38.encode_with_offsets("Cafe\u{301}", true).is_none());
        let long_nfc = format!("{}e\u{301}", "a ".repeat(60));
        assert!(qwen38.encode_with_offsets(&long_nfc, true).is_none());

        // Verify unique_id_len == false fallback on both SIMD (>= 64 B) and scalar paths
        // (two distinct vocab keys aliased to the same token ID with different byte lengths).
        let mut aliased = fixture_value("glm");
        let vobj = aliased["model"]["vocab"].as_object_mut().unwrap();
        let id_a = vobj["a"].as_u64().unwrap();
        let old_vlen = vobj.len() as u64;
        vobj.insert("zzzz_alias".into(), Value::from(id_a));
        if let Some(arr) = aliased["added_tokens"].as_array_mut() {
            for a in arr {
                if let Some(id) = a["id"].as_u64()
                    && id >= old_vlen
                {
                    a["id"] = Value::from(id + 1);
                }
            }
        }
        let aliased_bytes = serde_json::to_vec(&aliased).unwrap();
        let mut aliased_tok = Tokenizer::from_json(&aliased_bytes).unwrap();
        assert!(!aliased_tok.unique_id_len);
        let short_txt = "hello world";
        let long_txt = "hello world ".repeat(12); // >= 64 B to hit BatchOffsetsSink
        for engine in [Engine::Dfa, default_engine(Pattern::Llama3)] {
            aliased_tok.set_engine(engine).unwrap();
            for txt in [short_txt, long_txt.as_str()] {
                let enc = aliased_tok.encode_with_offsets(txt, true).unwrap();
                let mut plain = Vec::new();
                aliased_tok.encode_into(txt, true, &mut plain);
                assert_eq!(enc.ids, plain);
                assert_eq!(enc.offsets.len(), enc.ids.len());
                assert_eq!(enc.words.len(), enc.ids.len());
            }
        }
    }

    #[test]
    fn streaming_loader_duplicate_keys() {
        let glm = fixture_value("glm");
        let glm_bytes = serde_json::to_vec(&glm).unwrap();
        let base_glm = Tokenizer::from_json(&glm_bytes).unwrap();
        let sample = "Hello world! 12345 foo_bar";
        let base_ids = base_glm.encode(sample);

        let inner = std::str::from_utf8(&glm_bytes)
            .unwrap()
            .strip_prefix('{')
            .unwrap();

        // 1. Duplicate top-level "model" key: earlier invalid value overridden by valid model.
        let dup_model = format!(r#"{{"model":null,"model":{{"vocab":[]}},{inner}"#);
        let tok_dup_model = Tokenizer::from_json(dup_model.as_bytes()).unwrap();
        assert_eq!(tok_dup_model.encode(sample), base_ids);

        // 2. Duplicate "vocab"/"merges" inside "model" including vocab -> merges -> vocab where
        //    merges only match the final vocab, plus bad earlier vocab/merges overridden by good.
        let model_obj = glm["model"].as_object().unwrap();
        let vocab_json = serde_json::to_string(&model_obj["vocab"]).unwrap();
        let merges_json = serde_json::to_string(&model_obj["merges"]).unwrap();
        let dup_vmv = format!(
            r#"{{"added_tokens":{},"normalizer":{},"pre_tokenizer":{},"post_processor":{},"decoder":{},"model":{{"type":"BPE","ignore_merges":true,"vocab":{{"only_old":0}},"merges":{},"vocab":{}}}}}"#,
            serde_json::to_string(&glm["added_tokens"]).unwrap(),
            serde_json::to_string(&glm["normalizer"]).unwrap(),
            serde_json::to_string(&glm["pre_tokenizer"]).unwrap(),
            serde_json::to_string(&glm["post_processor"]).unwrap(),
            serde_json::to_string(&glm["decoder"]).unwrap(),
            merges_json,
            vocab_json,
        );
        let tok_vmv = Tokenizer::from_json(dup_vmv.as_bytes()).unwrap();
        assert_eq!(tok_vmv.encode(sample), base_ids);

        // Invalid earlier vocab and merges overridden by later valid ones.
        let dup_bad_then_good = format!(
            r#"{{"added_tokens":{},"normalizer":{},"pre_tokenizer":{},"post_processor":{},"decoder":{},"model":{{"type":"BPE","ignore_merges":true,"vocab":123,"merges":["not_in_vocab x"],"vocab":{},"merges":{}}}}}"#,
            serde_json::to_string(&glm["added_tokens"]).unwrap(),
            serde_json::to_string(&glm["normalizer"]).unwrap(),
            serde_json::to_string(&glm["pre_tokenizer"]).unwrap(),
            serde_json::to_string(&glm["post_processor"]).unwrap(),
            serde_json::to_string(&glm["decoder"]).unwrap(),
            vocab_json,
            merges_json,
        );
        let tok_btg = Tokenizer::from_json(dup_bad_then_good.as_bytes()).unwrap();
        assert_eq!(tok_btg.encode(sample), base_ids);

        // Valid earlier vocab overridden by later invalid vocab must fail (last key wins).
        let dup_good_then_bad = format!(
            r#"{{"added_tokens":{},"normalizer":{},"pre_tokenizer":{},"post_processor":{},"decoder":{},"model":{{"type":"BPE","ignore_merges":true,"vocab":{},"merges":{},"vocab":123}}}}"#,
            serde_json::to_string(&glm["added_tokens"]).unwrap(),
            serde_json::to_string(&glm["normalizer"]).unwrap(),
            serde_json::to_string(&glm["pre_tokenizer"]).unwrap(),
            serde_json::to_string(&glm["post_processor"]).unwrap(),
            serde_json::to_string(&glm["decoder"]).unwrap(),
            vocab_json,
            merges_json,
        );
        assert!(Tokenizer::from_json(dup_good_then_bad.as_bytes()).is_err());

        // 3. Duplicate keys inside model.vocab (including downward max_id recomputation and
        //    escaped+unescaped long-key duplicate) — O(1) amortized, no O(N^2) stall.
        let mut vocab_entries = Vec::new();
        for (k, v) in model_obj["vocab"].as_object().unwrap() {
            vocab_entries.push(format!("{}:{}", serde_json::to_string(k).unwrap(), v));
        }
        let next_id = model_obj["vocab"].as_object().unwrap().len() as u64;
        // First insert a high out-of-range id for a long key, then overwrite it downward via escape.
        let long_key = "abcdefghijklmnopqr";
        let escaped_long = r"\u0061bcdefghijklmnopqr";
        vocab_entries.push(format!(r#""{long_key}":9999999"#));
        vocab_entries.push(format!(r#""{escaped_long}":{next_id}"#));
        // Repeat the duplicate 2000 times to verify linear-time handling.
        for _ in 0..2000 {
            vocab_entries.push(format!(r#""{long_key}":{next_id}"#));
        }
        let dup_inner_vocab = format!(
            r#"{{"added_tokens":[],"normalizer":{},"pre_tokenizer":{},"post_processor":{},"decoder":{},"model":{{"type":"BPE","ignore_merges":true,"vocab":{{{}}},"merges":{}}}}}"#,
            serde_json::to_string(&glm["normalizer"]).unwrap(),
            serde_json::to_string(&glm["pre_tokenizer"]).unwrap(),
            serde_json::to_string(&glm["post_processor"]).unwrap(),
            serde_json::to_string(&glm["decoder"]).unwrap(),
            vocab_entries.join(","),
            merges_json,
        );
        let tok_dup_inner = Tokenizer::from_json(dup_inner_vocab.as_bytes()).unwrap();
        assert_eq!(tok_dup_inner.vocab_size(), (next_id as usize) + 1);

        // 4. Many repeated empty/small "vocab" and "merges" keys inside a >=1 MiB JSON must not
        //    churn multi-MiB preallocations.
        let mut big = String::with_capacity(1_200_000);
        big.push_str(r#"{"model":{"type":"BPE","ignore_merges":true,"#);
        for _ in 0..40_000 {
            big.push_str(r#""vocab":{},"vocab":{"a":0},"merges":[],"merges":["a a"],"#);
        }
        big.push_str(r#""vocab":{},"merges":[]}}"#);
        assert!(big.len() >= 1_000_000);
        assert!(Tokenizer::from_json(big.as_bytes()).is_err());
    }

    /// Three-mode `SimdCap` (`Scalar`, `Bits128`, `Native`) parity across all four patterns and all
    /// five model pipelines (`glm`, `dsv`, `kimi`, `qwen4`, `qwen38`) on English, code,
    /// JSON, Chinese, mixed, contractions, combining marks, and special tokens, checking both
    /// `encode` and `encode_with_offsets` (and verifying `SimdCap::Scalar` runs pure scalar).
    #[test]
    fn simd_cap_three_mode_parity_across_all_models() {
        let samples = [
            // English + contractions (>64 B to hit full SIMD/SWAR windows and BatchEncodeSink)
            "The quick brown fox jumps over the lazy dog. Don't stop, we've got I'LL they're can't won't it's HTTPServer camelCase 1234567890!",
            // Code
            "fn main() {\n    let mut sum = 0usize;\n    for i in 0..100 {\n        sum += i * 2; // comment\n    }\n    println!(\"{sum}\");\n}\n",
            // JSON
            "{\"model\":\"rtok\",\"status\":\"ok\",\"items\":[1,2,3,456789],\"nested\":{\"flag\":true,\"empty\":null,\"path\":\"/v1/chat/completions\"}}",
            // Chinese + CJK punctuation + embedded short ASCII islands
            "水的沸点是一百摄氏度。今天天气怎么样？2026年，人工智能技术取得了显著进展！\n（注：包括中文、English与12345混合文本。）",
            // Mixed + combining marks + emoji + NFC-changing + control chars
            "prefix Cafe\u{0301} e\u{0301} a\u{0301}\u{0316} 'ſ 😀🌊👨‍👩‍👧‍👦 水の沸点 ひらがな カタカナ \x00\x01\x7f  \t  trailing ASCII run exceeding sixty four bytes so batched paths run cleanly!",
            // Special tokens across all models
            "before <|endoftext|> [gMASK] <sop> <think>x</think> <|im_start|>user\nhi<|im_end|> <｜begin▁of▁sentence｜> ｜DSML｜ after",
        ];

        let models: Vec<(&str, Vec<u8>)> = ["glm", "dsv", "kimi", "qwen4", "qwen38"]
            .into_iter()
            .map(|name| (name, serde_json::to_vec(&fixture_value(name)).unwrap()))
            .collect();

        for (name, bytes) in &models {
            let mut tok_native = Tokenizer::from_json(bytes).unwrap();
            let mut tok_128 = Tokenizer::from_json(bytes).unwrap();
            let mut tok_scalar = Tokenizer::from_json(bytes).unwrap();
            assert_eq!(tok_native.simd_cap(), SimdCap::Native);
            tok_native.set_simd_cap(SimdCap::Native);
            tok_128.set_simd_cap(SimdCap::Bits128);
            tok_scalar.set_simd_cap(SimdCap::Scalar);
            assert_eq!(tok_128.simd_cap(), SimdCap::Bits128);
            assert_eq!(tok_scalar.simd_cap(), SimdCap::Scalar);
            assert_eq!(tok_scalar.engine(), Engine::Simd(simd::Mode::Scalar));
            if *name == "qwen4" {
                assert_eq!(tok_native.model(), Model::Qwen4);
            }

            for text in samples {
                let want = tok_native.encode(text);
                assert_eq!(
                    tok_128.encode(text),
                    want,
                    "{name} Bits128 encode: {text:?}"
                );
                assert_eq!(
                    tok_scalar.encode(text),
                    want,
                    "{name} Scalar encode: {text:?}"
                );
                for split_special in [true, false] {
                    let want_off = tok_native.encode_with_offsets(text, split_special);
                    assert_eq!(
                        tok_128.encode_with_offsets(text, split_special),
                        want_off,
                        "{name} Bits128 offsets split={split_special}: {text:?}"
                    );
                    assert_eq!(
                        tok_scalar.encode_with_offsets(text, split_special),
                        want_off,
                        "{name} Scalar offsets split={split_special}: {text:?}"
                    );
                }
            }
        }
    }

    /// Lightweight pure-scalar `Tokenizer` end-to-end test (fast enough for Miri) exercising
    /// `AddedSet` SWAR, `Normalizer` SWAR, `run_swar` + `BatchEncodeSink`/`BatchOffsetsSink`, and
    /// `Bpe` `ScalarMin` without loading external files or building 21k CJK pre-merge tables.
    #[test]
    fn simd_cap_scalar_full_pipeline_miri_friendly() {
        let mut vocab_map = serde_json::Map::new();
        for (i, &c) in BYTE_LEVEL_DEC.iter().enumerate() {
            if c != BYTE_LEVEL_INVALID {
                let ch = char::from_u32(i as u32).unwrap();
                vocab_map.insert(ch.to_string(), Value::from(c as u64));
            }
        }
        let json = serde_json::json!({
            "added_tokens": [
                {"id": 256, "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 257, "content": "[MASK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 258, "content": "/nothink", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            ],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": LLAMA3_PATTERN}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                ]
            },
            "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "model": {
                "type": "BPE",
                "ignore_merges": true,
                "vocab": vocab_map,
                "merges": [],
            }
        });
        let bytes = serde_json::to_vec(&json).unwrap();
        let mut tok_scl = Tokenizer::from_json(&bytes).unwrap();
        tok_scl.set_simd_cap(SimdCap::Scalar);
        let mut tok_dfa = Tokenizer::from_json(&bytes).unwrap();
        tok_dfa.set_engine(Engine::Dfa).unwrap();

        let text = "The quick brown fox jumps over the lazy dog, don't stop! <|end|> 水の沸点。2026 [MASK] /nothink trailing ascii exceeding sixty four bytes!";
        assert_eq!(tok_scl.encode(text), tok_dfa.encode(text));
        assert_eq!(
            tok_scl.encode_with_offsets(text, true),
            tok_dfa.encode_with_offsets(text, true)
        );
    }

    /// Miri-clean unit test exercising `encode_hits::<false>` AND `encode_hits::<true>` directly
    /// across all piece lengths (0, 1, 2-ASCII 1-tok/2-tok, 2-non-ASCII, 3..=15 static/derived/
    /// overflow/miss, >=16 long), unaligned offsets, tail boundaries (`s.len() - a < 16`),
    /// pre-populated output buffers, `ignore_merges = true/false`, and `BatchEncodeSink` mixing
    /// `piece_window` + `piece`.
    #[test]
    fn encode_hits_prefetch_on_and_off_all_cases_miri() {
        let mut vocab: Vec<(Vec<u8>, u32)> = (0u8..=255).map(|b| (vec![b], b as u32)).collect();
        vocab.push((b"ab".to_vec(), 300)); // self-reaching 2B ASCII
        vocab.push((b"xy".to_vec(), 301)); // unreachable 2B ASCII (dropped on restrict)
        vocab.push((b"the".to_vec(), 302)); // 3B static
        vocab.push((b" world".to_vec(), 303)); // 6B static
        vocab.push((vec![0x00, 0x00, 0x00], 304)); // 3B NUL static
        vocab.push((vec![0xFF, 0xFE], 305)); // 2B non-ASCII static
        vocab.push((b"0123456789abcdef".to_vec(), 306)); // 16B long static
        vocab.push((b"abcdefghijklmno".to_vec(), 307)); // 15B static
        let pairs = vec![
            (b'a' as u32, b'b' as u32, 0, 300),
            (b't' as u32, b'h' as u32, 1, 308),
            (308, b'e' as u32, 2, 302),
            (0x00u32, 0x00u32, 3, 309),
            (309, 0x00u32, 4, 304),
        ];
        vocab.push((b"th".to_vec(), 308));
        vocab.push((vec![0x00, 0x00], 309));

        let mut bpe = Bpe::new(&vocab, &pairs).unwrap();
        for restrict in [false, true] {
            if restrict {
                bpe.restrict_to_self_reaching(&vocab);
            }

            // Build one contiguous buffer containing every piece category and boundary condition.
            let pieces: Vec<Vec<u8>> = vec![
                vec![],                       // len 0
                vec![b'0'],                   // len 1 ASCII digit
                vec![0x00],                   // len 1 NUL
                vec![0x7F],                   // len 1 DEL
                vec![0x80],                   // len 1 non-ASCII
                vec![0xFF],                   // len 1 0xFF
                b"ab".to_vec(),               // len 2 ASCII 1-tok (self-reaching)
                b"xy".to_vec(),               // len 2 ASCII (1-tok vs 2-tok after restrict)
                b"qw".to_vec(),               // len 2 ASCII 2-tok split
                vec![0x00, 0x00],             // len 2 ASCII NUL 1-tok
                vec![0xFF, 0xFE],             // len 2 non-ASCII static/miss
                vec![0xC3, 0xA9],             // len 2 non-ASCII miss
                b"the".to_vec(),              // len 3 static
                b" world".to_vec(),           // len 6 static
                vec![0x00, 0x00, 0x00],       // len 3 NUL static
                b"abxy".to_vec(),             // len 4 derived inline (3 toks)
                b"abxyz".to_vec(),            // len 5 derived inline (4 toks)
                b"abxyz01".to_vec(),          // len 7 derived overflow (6 toks)
                b"abcdefghijklmno".to_vec(),  // len 15 static
                b"0123456789abcdef".to_vec(), // len 16 long static
                b"abxy".to_vec(),             // repeat -> FastTable derived inline hit
                b"abxyz01".to_vec(),          // repeat -> FastTable overflow hit
                b"the".to_vec(),              // tail static near end
                b"ab".to_vec(),               // tail 2B ASCII near end
                b"z".to_vec(),                // final 1B tail
            ];

            // Test across prefix offsets (including unaligned) and batch sizes (0, 1..5, 16, 17, full).
            let lead_pads: &[usize] = if cfg!(miri) { &[1] } else { &[0, 1, 3, 7] };
            for &lead_pad in lead_pads {
                let mut buf = vec![0xAAu8; lead_pad];
                let mut ends = Vec::new();
                for p in &pieces {
                    buf.extend_from_slice(p);
                    ends.push(buf.len());
                }
                // Also repeat pieces to exceed ENCODE_BATCH_HIGH (256) and test multi-chunk Prefetch.
                let reps = if cfg!(miri) { 2 } else { 12 };
                let mut big_buf = vec![0xBBu8; lead_pad];
                let mut big_ends = Vec::new();
                for _ in 0..reps {
                    for p in &pieces {
                        big_buf.extend_from_slice(p);
                        big_ends.push(big_buf.len());
                    }
                }

                let suites: &[(&[u8], &[usize], &[usize])] = if cfg!(miri) {
                    &[(&buf[..], &ends[..], &[0, 4, 17, ends.len()])]
                } else {
                    &[
                        (
                            &buf[..],
                            &ends[..],
                            &[0, 1, 2, 3, 4, 5, 15, 16, 17, ends.len()],
                        ),
                        (&big_buf[..], &big_ends[..], &[15, 16, 17, big_ends.len()]),
                    ]
                };
                let passes = if cfg!(miri) { 1 } else { 2 };
                for &(data, all_ends, raw_counts) in suites {
                    for &count in raw_counts {
                        if count > all_ends.len() {
                            continue;
                        }
                        let sub_ends = &all_ends[..count];
                        let mut want = vec![999_999u32, 888_888u32];
                        let mut a = lead_pad;
                        for &b in sub_ends {
                            bpe.encode_piece_at(data, a, b, &mut want);
                            a = b;
                        }

                        // `pieces` already repeats derived/overflow entries; native runs 2 full passes.
                        for _pass in 0..passes {
                            let mut got_off = vec![999_999u32, 888_888u32];
                            encode_hits::<false>(&bpe, data, lead_pad, sub_ends, &mut got_off);
                            assert_eq!(
                                got_off, want,
                                "encode_hits::<false> mismatch restrict={restrict} lead={lead_pad} count={count}"
                            );

                            let mut got_on = vec![999_999u32, 888_888u32];
                            encode_hits::<true>(&bpe, data, lead_pad, sub_ends, &mut got_on);
                            assert_eq!(
                                got_on, want,
                                "encode_hits::<true> mismatch restrict={restrict} lead={lead_pad} count={count}"
                            );
                        }
                    }
                }
            }

            // Exercise `>= 16 B` long-miss (`LongDerived`) through both `encode_hits` modes
            // (`count = 5 > 4` so `PREFETCH = true` enters the chunked `TAG_LONG` path).
            if !restrict || !cfg!(miri) {
                let long_data = b"abcdab_long_miss_0123456789abcdef";
                let long_ends = [1usize, 2, 3, 4, 33];
                let mut long_want = Vec::new();
                let mut la = 0;
                for &lb in &long_ends {
                    bpe.encode_piece_at(long_data, la, lb, &mut long_want);
                    la = lb;
                }
                let mut long_off = Vec::new();
                encode_hits::<false>(&bpe, long_data, 0, &long_ends, &mut long_off);
                assert_eq!(long_off, long_want);
                let mut long_on = Vec::new();
                encode_hits::<true>(&bpe, long_data, 0, &long_ends, &mut long_on);
                assert_eq!(long_on, long_want);
            }

            // Exercise `BatchEncodeSink` mixing `piece_window`, contiguous `piece`, and non-contiguous `piece`.
            let data = b"abxy the world 0123456789abcdef qw z";
            let spans = [
                (0, 2),
                (2, 4),
                (4, 5),
                (5, 8),
                (9, 14),
                (15, 31),
                (32, 34),
                (35, 36),
            ];
            let mut want = Vec::new();
            for &(a, b) in &spans {
                bpe.encode_piece_at(data, a, b, &mut want);
            }
            let mut got = Vec::new();
            {
                use simd::PieceSink;
                let mut sink = BatchEncodeSink::new(&bpe, data, &mut got);
                let mut sref = &mut sink;
                sref.piece_window(0, 2);
                sref.piece_window(2, 4);
                sref.piece(4, 5); // contiguous with buffered window
                sref.piece(5, 8); // contiguous
                sref.piece(9, 14); // non-contiguous gap -> flushes prior batch cleanly
                sref.piece_window(14, 14); // empty piece
                sref.piece(15, 31); // non-contiguous long piece
                sref.piece(32, 34); // non-contiguous 2B ASCII
                sref.piece(35, 36); // non-contiguous 1B tail
                sink.flush_inner();
            }
            assert_eq!(
                got, want,
                "BatchEncodeSink mixed piece_window/piece mismatch"
            );
        }
    }

    /// Miri-friendly three-mode (`Native`, `Bits128`, `Scalar`) test covering BOTH
    /// `ignore_merges = true` and `ignore_merges = false` with 2-byte ASCII merges, unreachable
    /// 2-byte vocab tokens, single digits, multi-byte UTF-8, and `> 64 B` batched segments.
    #[test]
    fn simd_cap_ignore_merges_true_and_false_ascii2_miri_friendly() {
        for ignore_merges in [true, false] {
            let mut vocab_map = serde_json::Map::new();
            for (i, &c) in BYTE_LEVEL_DEC.iter().enumerate() {
                if c != BYTE_LEVEL_INVALID {
                    let ch = char::from_u32(i as u32).unwrap();
                    vocab_map.insert(ch.to_string(), Value::from(c as u64));
                }
            }
            vocab_map.insert("ab".to_string(), Value::from(256u64));
            vocab_map.insert("xy".to_string(), Value::from(257u64)); // unreachable when ignore_merges=false
            vocab_map.insert("Ġa".to_string(), Value::from(258u64)); // " a"
            vocab_map.insert("th".to_string(), Value::from(259u64));
            vocab_map.insert("the".to_string(), Value::from(260u64));
            let json = serde_json::json!({
                "added_tokens": [
                    {"id": 261, "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                ],
                "normalizer": null,
                "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [
                        {"type": "Split", "pattern": {"Regex": QWEN4_PATTERN}, "behavior": "Isolated", "invert": false},
                        {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                    ]
                },
                "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                "model": {
                    "type": "BPE",
                    "ignore_merges": ignore_merges,
                    "vocab": vocab_map,
                    "merges": [["a", "b"], ["t", "h"], ["th", "e"]],
                }
            });
            let bytes = serde_json::to_vec(&json).unwrap();
            let mut tok_dfa = Tokenizer::from_json(&bytes).unwrap();
            tok_dfa.set_engine(Engine::Dfa).unwrap();

            let text = "ab xy a the 0123456789 !@#$%^&*() ab xy a the abxy the_long_unseen_word_0123456789 <|end|> 水の沸点 ab xy a the 9876543210 trailing text past 64 bytes!";
            let want = tok_dfa.encode(text);

            for cap in [SimdCap::Native, SimdCap::Bits128, SimdCap::Scalar] {
                if cfg!(miri) && cap != SimdCap::Scalar {
                    continue;
                }
                let mut tok = Tokenizer::from_json(&bytes).unwrap();
                tok.set_simd_cap(cap);
                assert_eq!(
                    tok.encode(text),
                    want,
                    "ignore_merges={ignore_merges} cap={cap:?} encode mismatch"
                );
                // Also verify `encode_into` on both fresh empty Vec and pre-populated Vec.
                let mut out = vec![777u32];
                tok.encode_into(text, true, &mut out);
                assert_eq!(&out[1..], want.as_slice());
            }
        }
    }

    /// Miri-friendly three-mode parity test for fused `AddedSet + NFC` (including edge cases:
    /// added token right before/after `>= 0xCC`, NFD combining mark inside/outside added token,
    /// `split_special_tokens = false`, `encode_with_offsets`, `encode_cut`, and `> 24 KiB` NFC
    /// L1-tiling) plus `dsv`-like `added_b_subsumes_a` two-pass parity.
    #[test]
    fn fused_added_nfc_and_subsumed_two_pass_three_mode_miri_friendly() {
        let mut vocab_map = serde_json::Map::new();
        for (i, &c) in BYTE_LEVEL_DEC.iter().enumerate() {
            if c != BYTE_LEVEL_INVALID {
                let ch = char::from_u32(i as u32).unwrap();
                vocab_map.insert(ch.to_string(), Value::from(c as u64));
            }
        }
        // 1. Qwen3.8-style NFC tokenizer with both special and non-special added tokens,
        // including an added token containing an NFD combining sequence (`<e\u{0301}>`).
        let nfc_json = serde_json::json!({
            "added_tokens": [
                {"id": 256, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 257, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 258, "content": "<e\u{0301}>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            ],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": QWEN4_PATTERN}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                ]
            },
            "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "model": {
                "type": "BPE",
                "ignore_merges": false,
                "vocab": vocab_map,
                "merges": [],
            }
        });
        let nfc_bytes = serde_json::to_vec(&nfc_json).unwrap();
        let mut tok_ref = Tokenizer::from_json(&nfc_bytes).unwrap();
        tok_ref.set_engine(Engine::Dfa).unwrap();

        let nfc_cases = [
            "plain ascii longer than sixty four bytes so every single pass lane executes without NFC work!",
            "caf\u{0065}\u{0301}<|im_start|>after",
            "before<|im_start|>caf\u{0065}\u{0301}",
            "before<e\u{0301}>after<think>e\u{0301}",
            "ascii prefix exceeding sixty four bytes then trailing NFD at very end e\u{0301}",
            "水的沸点，测试！<|im_start|>hello world 12345 <think>caf\u{0065}\u{0301}",
        ];
        // Also test >24 KiB long texts exercising NFC L1-tiling: punctuation/contraction/added
        // token/NFD boundaries near 16 KiB cuts, plus a pure-CJK document with no ASCII cut
        // boundaries exercising the bounded 4 KiB probe fallback (kept modest for Miri speed).
        let mut long_nfc =
            "The quick brown fox!\n/foo bar\r\n's baz foo e\u{0301} <|im_start|>.\n".repeat(420);
        long_nfc.push_str("mid caf\u{0065}\u{0301}\n<|im_start|> <think> end e\u{0301}");
        let long_cjk_no_cut = "水的沸点测试！\n中文没有空格边界caf\u{0065}\u{0301}\n".repeat(600);

        for cap in [SimdCap::Scalar, SimdCap::Bits128, SimdCap::Native] {
            let mut tok = Tokenizer::from_json(&nfc_bytes).unwrap();
            tok.set_simd_cap(cap);
            for split_special in [true, false] {
                let opts = split_special;
                for &text in &nfc_cases {
                    let want = tok_ref.encode_with(text, opts);
                    assert_eq!(
                        tok.encode_with(text, opts),
                        want,
                        "nfc cap={cap:?} split_special={split_special} text={text:?}"
                    );
                    assert_eq!(
                        tok.encode_cut(text, opts, 32),
                        want,
                        "nfc cut cap={cap:?} split_special={split_special}"
                    );
                    assert_eq!(
                        tok.encode_with_offsets(text, split_special),
                        tok_ref.encode_with_offsets(text, split_special),
                        "nfc offsets cap={cap:?} split_special={split_special} text={text:?}"
                    );
                }
                if !cfg!(miri) {
                    for (label, long_txt) in [
                        ("mixed", long_nfc.as_str()),
                        ("cjk_nocut", long_cjk_no_cut.as_str()),
                    ] {
                        let want_long = tok_ref.encode_cut(long_txt, opts, 4096);
                        assert_eq!(
                            tok.encode_with(long_txt, opts),
                            want_long,
                            "nfc tiled ({label}) cap={cap:?} split_special={split_special}"
                        );
                    }
                }
            }
        }

        // 2. Two-pass subsumed added tokens (`added_b_subsumes_a = true`, DeepSeek-like),
        // including prefix-sharing and overlapping tokens across `added_a` and `added_b`.
        let sub_json = serde_json::json!({
            "added_tokens": [
                {"id": 256, "content": "<|place_0|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 257, "content": "<|nonsp_a|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 258, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false},
                {"id": 259, "content": "<|EOT|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": true},
                {"id": 260, "content": "\u{ff5c}DSML\u{ff5c}", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false},
                {"id": 261, "content": "<|ovl|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 262, "content": "<|ovl|>ext", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false},
                {"id": 263, "content": "<|pre<|place_0|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false},
            ],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": DSV_SPLITS[0]}, "behavior": "Isolated", "invert": false},
                    {"type": "Split", "pattern": {"Regex": DSV_SPLITS[1]}, "behavior": "Isolated", "invert": false},
                    {"type": "Split", "pattern": {"Regex": DSV_SPLITS[2]}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                ]
            },
            "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "model": {
                "type": "BPE",
                "ignore_merges": false,
                "vocab": vocab_map,
                "merges": [],
            }
        });
        let sub_bytes = serde_json::to_vec(&sub_json).unwrap();
        let mut sub_plain = Tokenizer::from_json(&sub_bytes).unwrap();
        assert!(sub_plain.added_b_subsumes_a);
        sub_plain.added_b_subsumes_a = false; // Force reference two-pass path.

        for text in [
            "plain text exceeding sixty four bytes with zero added tokens and 12345 digits!",
            "lead <think> mid <|place_0|> tail <|EOT|> \u{ff5c}DSML\u{ff5c}",
            "lead <|place_0|> <think> <|nonsp_a|> end",
            "<|place_0|><think><|EOT|>",
            "prefix <|ovl|>ext and <|ovl|> alone plus <|pre<|place_0|> overlap",
            "overlap <|pre<|place_0|><|ovl|>ext<|nonsp_a|>",
        ] {
            for cap in [SimdCap::Scalar, SimdCap::Bits128, SimdCap::Native] {
                let mut tok = Tokenizer::from_json(&sub_bytes).unwrap();
                tok.set_simd_cap(cap);
                for split_special in [true, false] {
                    assert_eq!(
                        tok.added_segments(text, split_special),
                        sub_plain.added_segments(text, split_special),
                        "subsumed segments cap={cap:?} split_special={split_special} text={text:?}"
                    );
                    let opts = split_special;
                    assert_eq!(
                        tok.encode_with(text, opts),
                        sub_plain.encode_with(text, opts),
                        "subsumed encode cap={cap:?} split_special={split_special} text={text:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn arena_from_json_edge_cases_opaque_duplicate_ids_sparse_and_ignore_merges_false() {
        let mut base_vocab = serde_json::Map::new();
        for (i, &c) in BYTE_LEVEL_DEC.iter().enumerate() {
            if c != BYTE_LEVEL_INVALID {
                let ch = char::from_u32(i as u32).unwrap();
                base_vocab.insert(ch.to_string(), Value::from(c as u64));
            }
        }
        let mk_json = |vocab: serde_json::Map<String, Value>,
                       merges: Value,
                       added: Value,
                       ignore_merges: bool| {
            serde_json::json!({
                "added_tokens": added,
                "normalizer": null,
                "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [
                        {"type": "Split", "pattern": {"Regex": QWEN4_PATTERN}, "behavior": "Isolated", "invert": false},
                        {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                    ]
                },
                "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
                "model": {
                    "type": "BPE",
                    "ignore_merges": ignore_merges,
                    "vocab": vocab,
                    "merges": merges,
                }
            })
        };

        // 1. Opaque token (non-ByteLevel UTF-8), unreachable short/long tokens under
        //    `ignore_merges = false`, and duplicate-ID aliasing (general non-fast path).
        {
            let mut v = base_vocab.clone();
            v.insert("ab".into(), Value::from(256u64)); // self-reaching short
            v.insert("xy".into(), Value::from(257u64)); // unreachable short (dropped)
            v.insert("0123456789abcdef".into(), Value::from(258u64)); // unreachable long (dropped)
            v.insert("｜OPAQUE｜".into(), Value::from(259u64)); // non-ByteLevel opaque token
            v.insert("cd".into(), Value::from(256u64)); // duplicate ID with same len -> still checks unique_id_len
            v.insert("efgh".into(), Value::from(256u64)); // duplicate ID with different len -> unique_id_len = false
            let json = mk_json(
                v,
                serde_json::json!([["a", "b"]]),
                serde_json::json!([
                    {"id": 259, "content": "｜OPAQUE｜", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                ]),
                false,
            );
            let bytes = serde_json::to_vec(&json).unwrap();
            let tok = Tokenizer::from_json(&bytes).unwrap();
            assert!(!tok.unique_id_len);
            // `xy`, `cd`, `efgh`, and `0123456789abcdef` are not self-reaching under `a+b->256`.
            assert_eq!(tok.dropped_whole, 4);
            assert_eq!(tok.bpe().lookup(b"ab"), Some(256));
            assert_eq!(tok.bpe().lookup(b"xy"), None);
            assert_eq!(tok.bpe().lookup(b"0123456789abcdef"), None);
            assert_eq!(
                tok.encode("ab ｜OPAQUE｜ xy"),
                vec![256, 32, 259, 32, b'x' as u32, b'y' as u32]
            );
            assert_eq!(tok.decode(&[259], false), "｜OPAQUE｜");
            assert_eq!(tok.decode(&[259], true), "");
        }

        // 2. Opaque token involved in a merge must be rejected.
        {
            let mut v = base_vocab.clone();
            v.insert("｜OP｜".into(), Value::from(256u64));
            v.insert("｜OP｜a".into(), Value::from(257u64));
            let json = mk_json(
                v,
                serde_json::json!([["｜OP｜", "a"]]),
                serde_json::json!([]),
                true,
            );
            assert!(Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).is_err());
        }

        // 3. Sparse IDs rejected both when upper_ids fails and when duplicate IDs shrink distinct_ids.
        {
            let mut v = base_vocab.clone();
            v.insert("sparse".into(), Value::from(10_000u64));
            let json = mk_json(v, serde_json::json!([]), serde_json::json!([]), true);
            assert!(Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).is_err());
        }
        {
            // 256 byte tokens (0..256) + 200 duplicate keys all mapped to id 0 + 1 key at id 600:
            // upper_ids = 457 (2 * 457 = 914 >= 601, passes upper check)
            // distinct_ids = 257 (2 * 257 = 514 < 601, must be rejected by distinct_ids check!).
            let mut v = base_vocab.clone();
            for k in 0..200u32 {
                v.insert(format!("dup{k:03}"), Value::from(0u64));
            }
            v.insert("high_id".into(), Value::from(600u64));
            let json = mk_json(v, serde_json::json!([]), serde_json::json!([]), true);
            assert!(Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).is_err());
        }

        // 4. Duplicate opaque key inside vocab (last key wins, downward max_id recomputation).
        {
            let mut entries = Vec::new();
            for (k, v) in &base_vocab {
                entries.push(format!("{}:{}", serde_json::to_string(k).unwrap(), v));
            }
            entries.push(r#""｜OP｜":999999"#.to_string());
            entries.push(r#""｜OP｜":256"#.to_string());
            let raw = format!(
                r#"{{"added_tokens":[{{"id":256,"content":"｜OP｜","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}],"normalizer":null,"pre_tokenizer":{{"type":"Sequence","pretokenizers":[{{"type":"Split","pattern":{{"Regex":{}}},"behavior":"Isolated","invert":false}},{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}}]}},"post_processor":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"model":{{"type":"BPE","ignore_merges":false,"vocab":{{{}}},"merges":[]}}}}"#,
                serde_json::to_string(QWEN4_PATTERN).unwrap(),
                entries.join(","),
            );
            let tok = Tokenizer::from_json(raw.as_bytes()).unwrap();
            assert_eq!(tok.vocab_size(), 257);
            assert_eq!(tok.encode("a｜OP｜b"), vec![b'a' as u32, 256, b'b' as u32]);
        }

        // 5. `from_tiktoken` end-to-end with out-of-order ranks, 1/2/3..7/8..15/>=16-byte tokens,
        //    and duplicate token bytes rejection.
        {
            const ALPHA: &[u8; 64] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let b64 = |input: &[u8]| -> String {
                let mut s = String::new();
                for chunk in input.chunks(3) {
                    let b0 = chunk[0] as u32;
                    let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
                    let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
                    let n = (b0 << 16) | (b1 << 8) | b2;
                    s.push(ALPHA[((n >> 18) & 63) as usize] as char);
                    s.push(ALPHA[((n >> 12) & 63) as usize] as char);
                    s.push(if chunk.len() > 1 {
                        ALPHA[((n >> 6) & 63) as usize] as char
                    } else {
                        '='
                    });
                    s.push(if chunk.len() > 2 {
                        ALPHA[(n & 63) as usize] as char
                    } else {
                        '='
                    });
                }
                s
            };
            let kimi_py = format!(
                concat!(
                    "TIKTOKEN_MAX_ENCODE_CHARS = 400_000\n",
                    "MAX_NO_WHITESPACES_CHARS = 25_000\n",
                    "num_reserved_special_tokens = 256\n",
                    "if current_slice_len > max_consecutive_slice_len:\n",
                    "allowed_special=\"all\"\n",
                    "disallowed_special=()\n",
                    "pat_str = \"|\".join([{}])\n",
                ),
                kimi::KIMI_PATTERN_PARTS
                    .iter()
                    .map(|p| format!("r\"\"\"{p}\"\"\""))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let mut toks: Vec<Vec<u8>> = (0u8..=255).map(|x| vec![x]).collect();
            toks.push(b"ab".to_vec()); // 256 (len 2)
            toks.push(b"abc".to_vec()); // 257 (len 3)
            toks.push(b"abcdefgh".to_vec()); // 258 (len 8)
            toks.push(b"abcdefghijkl".to_vec()); // 259 (len 12)
            toks.push(b"abcdefghijklmnop".to_vec()); // 260 (len 16)
            toks.push(b"abcdefghijklmnopab".to_vec()); // 261 (len 18 = 260 + 256)
            toks.push(b"defgh".to_vec()); // 262 (len 5 -> 257 + 262 = 258!)
            toks.push(b"ijkl".to_vec()); // 263 (len 4 -> 258 + 263 = 259!)
            let mut model_in_order = String::new();
            for (r, t) in toks.iter().enumerate() {
                model_in_order.push_str(&format!("{} {r}\n", b64(t)));
            }
            let mut model_rev = String::new();
            for (r, t) in toks.iter().enumerate().rev() {
                model_rev.push_str(&format!("{} {r}\n", b64(t)));
            }
            let nb = toks.len();
            let cfg = format!(r#"{{"added_tokens_decoder":{{"{nb}":{{"content":"<|bos|>"}}}}}}"#);
            let t1 = Tokenizer::from_tiktoken(&model_in_order, &cfg, &kimi_py).unwrap();
            let t2 = Tokenizer::from_tiktoken(&model_rev, &cfg, &kimi_py).unwrap();
            assert_eq!(t1.vocab_size(), nb + 256);
            assert_eq!(
                t1.encode("<|bos|>abcdefghijkl\nabcdefghijklmnopab\nabc"),
                vec![nb as u32, 259, b'\n' as u32, 261, b'\n' as u32, 257]
            );
            assert_eq!(
                t1.encode("<|bos|>abcdefghijkl\nabcdefghijklmnopab\nabc"),
                t2.encode("<|bos|>abcdefghijkl\nabcdefghijklmnopab\nabc")
            );
            // Verify tiktoken pair generation across every length bucket (`1`, `2`, `3..=7`, `8..=15`, `>=16`).
            assert_eq!(t1.bpe().pair(b'a' as u32, b'b' as u32) as u32, 256); // 1B + 1B
            assert_eq!(t1.bpe().pair(256, b'c' as u32) as u32, 257); // 2B + 1B
            assert_eq!(t1.bpe().pair(257, 262) as u32, 258); // 3B + 5B -> 8B
            assert_eq!(t1.bpe().pair(258, 263) as u32, 259); // 8B + 4B -> 12B
            assert_eq!(t1.bpe().pair(260, 256) as u32, 261); // 16B + 2B -> 18B
            assert_eq!(t1.encode("abcz"), vec![257, b'z' as u32]);
            assert_eq!(
                t1.decode(&[nb as u32, 259, 261], false),
                "<|bos|>abcdefghijklabcdefghijklmnopab"
            );
            assert_eq!(
                t1.decode(&[nb as u32, 259, 261], true),
                "abcdefghijklabcdefghijklmnopab"
            );

            // Duplicate token bytes in each length bucket (1, 2, 3..7, 8..15, >=16) must fail.
            for dup_tok in [&b"a"[..], b"ab", b"abc", b"abcdefgh", b"abcdefghijklmnop"] {
                let mut bad = model_in_order.clone();
                bad.push_str(&format!("{} {}\n", b64(dup_tok), nb));
                let bad_cfg = format!(
                    r#"{{"added_tokens_decoder":{{"{}":{{"content":"<|bos|>"}}}}}}"#,
                    nb + 1
                );
                assert!(
                    Tokenizer::from_tiktoken(&bad, &bad_cfg, &kimi_py).is_err(),
                    "duplicate tiktoken token {dup_tok:?} should be refused"
                );
            }
        }
    }

    /// Miri-clean unit test exercising `BatchEncodeSink` with `> 65,535 B` pieces (including via
    /// `piece_window`, matching `simd::emit_batched`'s long-run contract) plus forced `FastTable`
    /// hop-chain fallback resolution (`fallback_piece_short`) across `encode_hits::<false>` and
    /// `encode_hits::<true>` under both `ignore_merges = true` and `ignore_merges = false`.
    #[test]
    fn batch_encode_sink_large_piece_and_hop_fallback_miri() {
        let mut vocab: Vec<(Vec<u8>, u32)> = (0u8..=255).map(|b| (vec![b], b as u32)).collect();
        let mut pairs = Vec::new();
        vocab.push((b"ab".to_vec(), 256));
        pairs.push((b'a' as u32, b'b' as u32, 0, 256));

        // Add enough short static tokens so `FastTable` (size 64..256 lines) has genuine hop-chain
        // displacements exercised by `fallback_piece_short`.
        let n_static = if cfg!(miri) { 96u32 } else { 320u32 };
        let mut next_id = 300u32;
        let mut static_pieces: Vec<Vec<u8>> = Vec::new();
        for k in 0..n_static {
            let tok = format!("k{k:03}z").into_bytes();
            vocab.push((tok.clone(), next_id));
            static_pieces.push(tok);
            next_id += 1;
        }
        // Unreachable 7-byte token -> expands to 6 tokens (overflow arena!) after restrict.
        vocab.push((b"ab01234".to_vec(), next_id));

        // 1. Hop-chain static + derived inline + derived overflow + true miss through `encode_hits`.
        let mut bpe = Bpe::new(&vocab, &pairs).unwrap();
        for restrict in [false, true] {
            if restrict {
                bpe.restrict_to_self_reaching(&vocab);
            }

            let mut buf = Vec::new();
            let mut ends = Vec::<usize>::new();
            for p in &static_pieces {
                buf.extend_from_slice(p);
                ends.push(buf.len());
            }
            for extra in [
                &b"abxy"[..],          // 3-tok inline derived miss -> hit on pass 2
                b"ab01234",            // 6-tok overflow derived
                b"ab9876543",          // 8-tok overflow derived miss -> hit on pass 2
                b"z",                  // 1-byte piece
                b"0123456789abcdef01", // >= 16 B long piece
            ] {
                buf.extend_from_slice(extra);
                ends.push(buf.len());
            }
            // Add trailing padding so all pieces above hit the fast leaf path (plus 1 tail piece).
            buf.extend_from_slice(b"tail_pad_0123456");
            ends.push(buf.len());

            let mut want = Vec::new();
            let mut a = 0usize;
            for &b in &ends {
                bpe.encode_piece_at(&buf, a, b, &mut want);
                a = b;
            }
            let passes = if cfg!(miri) { 1 } else { 2 };
            for _pass in 0..passes {
                let mut got_off = Vec::new();
                encode_hits::<false>(&bpe, &buf, 0, &ends, &mut got_off);
                assert_eq!(
                    got_off, want,
                    "hop fallback encode_hits::<false> restrict={restrict}"
                );

                let mut got_on = Vec::new();
                encode_hits::<true>(&bpe, &buf, 0, &ends, &mut got_on);
                assert_eq!(
                    got_on, want,
                    "hop fallback encode_hits::<true> restrict={restrict}"
                );
            }
        }

        // 2. `BatchEncodeSink` > 65,535 B pieces via BOTH `piece()` and `piece_window()`.
        let big_len = if cfg!(miri) { 66_000 } else { 70_000 };
        let mut big_vocab = vocab.clone();
        let big_pairs = if cfg!(miri) {
            big_vocab.push((vec![b'z'; 30_000], next_id + 1));
            big_vocab.push((vec![b'y'; 20_000], next_id + 2));
            big_vocab.push((vec![b'x'; big_len], next_id + 3));
            &[][..]
        } else {
            &pairs[..]
        };
        let bpe = Bpe::new(&big_vocab, big_pairs).unwrap();
        let mut big = Vec::with_capacity(30_000 + 20_000 + big_len + 64);
        let s0 = 0;
        big.extend(std::iter::repeat_n(b'z', 30_000));
        let e0 = big.len();
        big.extend(std::iter::repeat_n(b'y', 20_000));
        let e1 = big.len();
        big.extend_from_slice(b"k000z");
        let e2 = big.len();
        big.extend(std::iter::repeat_n(b'x', big_len)); // single > 65,535 B piece via `piece_window`!
        let e3 = big.len();
        big.extend_from_slice(b"k001z");
        let e4 = big.len();
        big.extend_from_slice(b"abxy");
        let e5 = big.len();

        let spans = [(s0, e0), (e0, e1), (e1, e2), (e2, e3), (e3, e4), (e4, e5)];
        let mut want = Vec::new();
        for &(sa, sb) in &spans {
            bpe.encode_piece_at(&big, sa, sb, &mut want);
        }
        let mut got = Vec::new();
        {
            use simd::PieceSink;
            let mut sink = BatchEncodeSink::new(&bpe, &big, &mut got);
            let mut sref = &mut sink;
            sref.piece(s0, e0);
            sref.piece(e0, e1);
            sref.piece_window(e1, e2);
            sref.piece_window(e2, e3); // `emit_batched` calls `piece_window` with >65,535 B runs!
            sref.piece_window(e3, e4);
            sref.piece(e4, e5);
            sink.flush_inner();
        }
        assert_eq!(got, want, "BatchEncodeSink large-piece mismatch");
    }
}
