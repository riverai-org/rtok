//! simdjson-style vectorised front ends for the Llama-3 (GLM-5.3), Qwen4 (Qwen4, Qwen3.5/3.6/3.8),
//! Kimi and DeepSeek V4.1 pre-tokenizers.
//!
//! Stage 1 classifies a 64-byte window into ASCII class bitmasks (letters, digits, `\r\n`, other
//! whitespace, space, apostrophe, non-ASCII) with table shuffles (x86 `vpshufb`, AArch64
//! `vqtbl1q_u8`) or vector range compares (RVV), one bit per byte, like simdjson's
//! structural-character masks.
//! Stage 2 turns those masks into a *piece-start* bitmask with shifts, adds and ands (the pattern's
//! alternatives reduce to local rules over class runs on ASCII; see `starts` below), then walks the
//! starts with `ctz`. A window always begins at a known piece start (the pattern has no look-behind,
//! so the text before it is irrelevant) and commits only up to its last *hard* boundary: a start whose
//! existence does not depend on bytes after it. Non-ASCII text, and runs longer than a window, fall
//! back to the scalar matcher (`llama3::piece_end`, or the pattern's DFA), so the semantics stay those
//! of the reference.

pub const B_LX: u8 = 1; // [A-Oa-o] minus '@' '`' : hi nibble 4/6, lo 1..F
pub const B_LY: u8 = 2; // [P-Zp-z]               : hi nibble 5/7, lo 0..A
pub const B_N: u8 = 4; // [0-9]
pub const B_WO: u8 = 8; // \t \v \f
pub const B_NL: u8 = 16; // \n \r
pub const B_SP: u8 = 32; // ' '
pub const B_AP: u8 = 64; // '\''

const fn nibble_tables() -> ([u8; 16], [u8; 16]) {
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    let mut l = 0;
    while l < 16 {
        if l >= 1 {
            lo[l] |= B_LX;
        }
        if l <= 10 {
            lo[l] |= B_LY;
        }
        if l <= 9 {
            lo[l] |= B_N;
        }
        if l == 9 || l == 11 || l == 12 {
            lo[l] |= B_WO;
        }
        if l == 10 || l == 13 {
            lo[l] |= B_NL;
        }
        if l == 0 {
            lo[l] |= B_SP;
        }
        if l == 7 {
            lo[l] |= B_AP;
        }
        l += 1;
    }
    hi[0] = B_WO | B_NL;
    hi[2] = B_SP | B_AP;
    hi[3] = B_N;
    hi[4] = B_LX;
    hi[5] = B_LY;
    hi[6] = B_LX;
    hi[7] = B_LY;
    (lo, hi)
}
pub const LO_TAB: [u8; 16] = nibble_tables().0;
pub const HI_TAB: [u8; 16] = nibble_tables().1;

/// Class of an ASCII byte from the nibble tables.
#[inline(always)]
pub fn nib_class(b: u8) -> u8 {
    if b >= 0x80 {
        0
    } else {
        LO_TAB[(b & 15) as usize] & HI_TAB[(b >> 4) as usize]
    }
}

/// One bit per byte of a 64-byte window (bit i = byte i).
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Masks {
    pub l: u64,
    pub n: u64,
    pub wo: u64,
    pub nl: u64,
    pub sp: u64,
    pub ap: u64,
    pub hi: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Pure-scalar SWAR run scanner (all four patterns; zero SIMD intrinsics).
    Scalar,
    /// Bitmask stage 2 with a portable (byte loop) classifier: correctness reference only.
    Portable,
    /// x86_64 128-bit SSSE3 (`pshufb` + `pmovmskb` over 4×16B = 64B windows).
    #[cfg(target_arch = "x86_64")]
    Sse128,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    /// AArch64 Advanced SIMD (NEON, 128-bit): nibble tables with `vqtbl1q_u8` (the `vpshufb`
    /// analogue). Every AArch64 Linux CPU has it.
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// RISC-V Vector Extension (RVV 1.0): range compares, adapting LMUL to the core's `vlenb`.
    #[cfg(target_arch = "riscv64")]
    Rvv,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        Some(match s {
            "scalar" => Mode::Scalar,
            "portable" => Mode::Portable,
            #[cfg(target_arch = "x86_64")]
            "sse128" => Mode::Sse128,
            #[cfg(target_arch = "x86_64")]
            "avx2" => Mode::Avx2,
            #[cfg(target_arch = "x86_64")]
            "avx512" => Mode::Avx512,
            #[cfg(target_arch = "aarch64")]
            "neon" => Mode::Neon,
            #[cfg(target_arch = "riscv64")]
            "rvv" => Mode::Rvv,
            "auto" => Mode::best(),
            _ => return None,
        })
        .filter(|mode| mode.supported())
    }

    /// Whether this CPU runs the mode's instructions.
    pub fn supported(self) -> bool {
        match self {
            Mode::Scalar | Mode::Portable => true,
            #[cfg(target_arch = "x86_64")]
            Mode::Sse128 => std::is_x86_feature_detected!("ssse3"),
            #[cfg(target_arch = "x86_64")]
            Mode::Avx2 => std::is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "x86_64")]
            Mode::Avx512 => {
                std::is_x86_feature_detected!("avx512bw")
                    && std::is_x86_feature_detected!("avx512f")
            }
            #[cfg(target_arch = "aarch64")]
            Mode::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            #[cfg(target_arch = "riscv64")]
            Mode::Rvv => rvv_present(),
        }
    }

    /// Every mode this build has, whether or not this CPU runs it.
    pub fn all() -> Vec<Mode> {
        let mut modes = vec![Mode::Scalar, Mode::Portable];
        #[cfg(target_arch = "x86_64")]
        modes.extend([Mode::Sse128, Mode::Avx2, Mode::Avx512]);
        #[cfg(target_arch = "aarch64")]
        modes.push(Mode::Neon);
        #[cfg(target_arch = "riscv64")]
        modes.push(Mode::Rvv);
        modes
    }

    pub fn best() -> Mode {
        #[cfg(target_arch = "x86_64")]
        {
            if Mode::Avx512.supported() {
                return Mode::Avx512;
            }
            if Mode::Avx2.supported() {
                return Mode::Avx2;
            }
            if Mode::Sse128.supported() {
                return Mode::Sse128;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if Mode::Neon.supported() {
                return Mode::Neon;
            }
        }
        #[cfg(target_arch = "riscv64")]
        {
            if rvv_present() {
                return Mode::Rvv;
            }
        }
        #[allow(unreachable_code)]
        Mode::Scalar
    }

    pub fn best_for_cap(cap: crate::SimdCap) -> Mode {
        match cap {
            crate::SimdCap::Native => Mode::best(),
            crate::SimdCap::Bits128 => {
                #[cfg(target_arch = "x86_64")]
                if Mode::Sse128.supported() {
                    return Mode::Sse128;
                }
                #[cfg(target_arch = "aarch64")]
                if Mode::Neon.supported() {
                    return Mode::Neon;
                }
                #[cfg(target_arch = "riscv64")]
                if rvv_present() {
                    return Mode::Rvv;
                }
                #[allow(unreachable_code)]
                Mode::Scalar
            }
            crate::SimdCap::Scalar => Mode::Scalar,
        }
    }
}

/// Detect RVV 1.0 and return `vlenb` (vector register length in bytes), or 0 if unavailable.
#[cfg(all(target_arch = "riscv64", target_os = "linux"))]
#[cold]
#[inline(never)]
fn detect_rvv_vlenb() -> usize {
    unsafe extern "C" {
        fn getauxval(t: u64) -> u64;
    }
    const AT_HWCAP: u64 = 16;
    // SAFETY: getauxval reads the process's auxiliary vector and has no preconditions.
    let has_v = unsafe { getauxval(AT_HWCAP) & (1 << (b'V' - b'A')) != 0 };
    if !has_v {
        return 0;
    }
    let vlenb: usize;
    // SAFETY: AT_HWCAP bit 'V' confirms the V extension (and its read-only `vlenb` CSR) is present.
    unsafe {
        core::arch::asm!(
            ".option push",
            ".option arch, +v",
            "csrr {v}, vlenb",
            ".option pop",
            v = out(reg) vlenb,
            options(nomem, nostack, preserves_flags),
        );
    }
    vlenb
}

#[cfg(all(target_arch = "riscv64", not(target_os = "linux")))]
fn detect_rvv_vlenb() -> usize {
    0
}

/// Cached `vlenb` in bytes (`>= 16` when RVV 1.0 is usable; `1` when probed and absent).
#[cfg(target_arch = "riscv64")]
#[inline(always)]
fn rvv_vlenb() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static VLENB: AtomicUsize = AtomicUsize::new(0);
    let v = VLENB.load(Ordering::Relaxed);
    if v != 0 {
        return v;
    }
    let detected = detect_rvv_vlenb();
    let stored = if detected >= 16 { detected } else { 1 };
    VLENB.store(stored, Ordering::Relaxed);
    stored
}

/// RVV 1.0 present with `VLEN >= 128`?
#[cfg(target_arch = "riscv64")]
fn rvv_present() -> bool {
    rvv_vlenb() >= 16
}

pub fn classify_portable(p: &[u8; 64]) -> Masks {
    let mut m = Masks::default();
    for (i, &b) in p.iter().enumerate() {
        let bit = 1u64 << i;
        if b >= 0x80 {
            m.hi |= bit;
            continue;
        }
        let c = nib_class(b);
        if c & (B_LX | B_LY) != 0 {
            m.l |= bit;
        }
        if c & B_N != 0 {
            m.n |= bit;
        }
        if c & B_WO != 0 {
            m.wo |= bit;
        }
        if c & B_NL != 0 {
            m.nl |= bit;
        }
        if c & B_SP != 0 {
            m.sp |= bit;
        }
        if c & B_AP != 0 {
            m.ap |= bit;
        }
    }
    m
}

/// Stage-1 extra bitmask selector (const-generic so dead paths fold away per pattern).
const EXTRA_NONE: u8 = 0;
/// Bit 5 of each window byte (lower-case bit for ASCII letters; Kimi).
const EXTRA_BIT5: u8 = 1;
/// Non-printable ASCII (`< 0x20` or `>= 0x7F`; DeepSeek skips `ap` and `hi`).
const EXTRA_CTRL: u8 = 2;

/// 3-bit plane encoder for the low nibble of `c` (`B_LX=1`, `B_LY=2`, `B_N=4`, `B_WO=8`):
/// combined with `c << 1` (`B_NL=16 -> 0x20`, `B_SP=32 -> 0x40`, `B_AP=64 -> 0x80`), this maps all
/// 7 mutually exclusive ASCII classes into 3 bit-planes `(bit 7, bit 6, bit 5)`:
/// `P/HI=000`, `NL=001`, `SP=010`, `AP=100`, `L=011`, `N=101`, `WO=110` (`111` unused).
/// Halves x86 `pmovmskb` port pressure in `Sse128Ctx` and `Avx2Ctx` while decoding all 6 masks
/// in 9 single-cycle 64-bit GPR ops (`l = p1 & p0`, `n = p2 & p0`, `wo = p2 & p1`, ...).
#[cfg(target_arch = "x86_64")]
const PLANE_LO_TAB: [u8; 16] = [
    0x00, 0x60, 0x60, 0x00, 0xA0, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn decode_3planes<const EXTRA: u8>(p2: u64, p1: u64, p0: u64, hi: u64) -> Masks {
    let l = p1 & p0;
    let n = p2 & p0;
    let wo = p2 & p1;
    let ap = if EXTRA == EXTRA_CTRL {
        0
    } else {
        p2 & !(wo | n)
    };
    let sp = p1 & !(wo | l);
    let nl = p0 & !(n | l);
    Masks {
        l,
        n,
        wo,
        nl,
        sp,
        ap,
        hi,
    }
}

#[cfg(target_arch = "x86_64")]
struct Sse128Ctx {
    lo_t: std::arch::x86_64::__m128i,
    hi_t: std::arch::x86_64::__m128i,
    map_lo: std::arch::x86_64::__m128i,
    f: std::arch::x86_64::__m128i,
    c60: std::arch::x86_64::__m128i,
    c_neg34: std::arch::x86_64::__m128i,
}

#[cfg(target_arch = "x86_64")]
impl Sse128Ctx {
    #[target_feature(enable = "ssse3")]
    #[inline]
    unsafe fn new() -> Self {
        use std::arch::x86_64::*;
        // SAFETY: `LO_TAB`, `HI_TAB`, and `PLANE_LO_TAB` are 16-byte arrays; caller verified SSSE3.
        unsafe {
            Self {
                lo_t: _mm_loadu_si128(LO_TAB.as_ptr() as *const __m128i),
                hi_t: _mm_loadu_si128(HI_TAB.as_ptr() as *const __m128i),
                map_lo: _mm_loadu_si128(PLANE_LO_TAB.as_ptr() as *const __m128i),
                f: _mm_set1_epi8(0x0F),
                c60: _mm_set1_epi8(0x60),
                // Signed `(v + 0x60) > -34` iff `v < 0x20 || v >= 0x7F` for all 256 byte values.
                c_neg34: _mm_set1_epi8(-34),
            }
        }
    }

    #[target_feature(enable = "ssse3")]
    #[inline]
    unsafe fn quarter<const EXTRA: u8>(
        &self,
        q: *const u8,
    ) -> (std::arch::x86_64::__m128i, [u32; 4]) {
        use std::arch::x86_64::*;
        // SAFETY: `q` points to at least 16 readable bytes; caller verified SSSE3 support.
        unsafe {
            let v = _mm_loadu_si128(q as *const __m128i);
            // `pshufb` already masks index bits `[3:0]` when bit 7 == 0 and outputs `0` when
            // bit 7 == 1 (non-ASCII), matching `c == 0` for bytes `>= 0x80` without `v & 0x0F`.
            let hn = _mm_and_si128(_mm_srli_epi16(v, 4), self.f);
            let c = _mm_and_si128(
                _mm_shuffle_epi8(self.lo_t, v),
                _mm_shuffle_epi8(self.hi_t, hn),
            );
            // Bit 7 of `c` is always 0: `c << 1` places NL/SP/AP in bits 5/6/7 with zero carry,
            // and `pshufb(map_lo, c)` maps low-nibble classes L/N/WO into bits 5/6/7 (0 for NL/SP/AP).
            let code = _mm_or_si128(_mm_slli_epi16(c, 1), _mm_shuffle_epi8(self.map_lo, c));
            let p2 = _mm_movemask_epi8(code) as u32;
            let p1 = _mm_movemask_epi8(_mm_slli_epi16(code, 1)) as u32;
            let p0 = _mm_movemask_epi8(_mm_slli_epi16(code, 2)) as u32;
            let extra = if EXTRA == EXTRA_CTRL {
                _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_add_epi8(v, self.c60), self.c_neg34)) as u32
            } else if EXTRA == EXTRA_BIT5 {
                _mm_movemask_epi8(_mm_slli_epi16(v, 2)) as u32
            } else {
                0
            };
            (v, [p2, p1, p0, extra])
        }
    }

    #[target_feature(enable = "ssse3")]
    #[inline]
    unsafe fn classify<const EXTRA: u8>(&self, p: *const u8) -> (Masks, u64) {
        use std::arch::x86_64::*;
        // SAFETY: `p` points to at least 64 readable bytes; caller verified SSSE3 support.
        unsafe {
            let (v0, a) = self.quarter::<EXTRA>(p);
            let (v1, b) = self.quarter::<EXTRA>(p.add(16));
            let (v2, c) = self.quarter::<EXTRA>(p.add(32));
            let (v3, d) = self.quarter::<EXTRA>(p.add(48));
            let j = |k: usize| {
                (a[k] as u64)
                    | ((b[k] as u64) << 16)
                    | ((c[k] as u64) << 32)
                    | ((d[k] as u64) << 48)
            };
            let hi = if EXTRA == EXTRA_CTRL {
                0
            } else {
                let v_or = _mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3));
                if _mm_movemask_epi8(v_or) != 0 {
                    (_mm_movemask_epi8(v0) as u32 as u64)
                        | ((_mm_movemask_epi8(v1) as u32 as u64) << 16)
                        | ((_mm_movemask_epi8(v2) as u32 as u64) << 32)
                        | ((_mm_movemask_epi8(v3) as u32 as u64) << 48)
                } else {
                    0
                }
            };
            (decode_3planes::<EXTRA>(j(0), j(1), j(2), hi), j(3))
        }
    }
}

#[cfg(target_arch = "x86_64")]
struct Avx2Ctx {
    lo_t: std::arch::x86_64::__m256i,
    hi_t: std::arch::x86_64::__m256i,
    map_lo: std::arch::x86_64::__m256i,
    f: std::arch::x86_64::__m256i,
    c60: std::arch::x86_64::__m256i,
    c_neg34: std::arch::x86_64::__m256i,
}

#[cfg(target_arch = "x86_64")]
impl Avx2Ctx {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn new() -> Self {
        use std::arch::x86_64::*;
        // SAFETY: `LO_TAB`, `HI_TAB`, and `PLANE_LO_TAB` are 16-byte arrays; caller verified AVX2.
        unsafe {
            Self {
                lo_t: _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    LO_TAB.as_ptr() as *const __m128i
                )),
                hi_t: _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    HI_TAB.as_ptr() as *const __m128i
                )),
                map_lo: _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    PLANE_LO_TAB.as_ptr() as *const __m128i
                )),
                f: _mm256_set1_epi8(0x0F),
                c60: _mm256_set1_epi8(0x60),
                // Signed `(v + 0x60) > -34` iff `v < 0x20 || v >= 0x7F` for all 256 byte values.
                c_neg34: _mm256_set1_epi8(-34),
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn half<const EXTRA: u8>(&self, q: *const u8) -> (std::arch::x86_64::__m256i, [u32; 4]) {
        use std::arch::x86_64::*;
        // SAFETY: `q` points to at least 32 readable bytes; caller verified AVX2 support.
        unsafe {
            let v = _mm256_loadu_si256(q as *const __m256i);
            let hn = _mm256_and_si256(_mm256_srli_epi16(v, 4), self.f);
            let c = _mm256_and_si256(
                _mm256_shuffle_epi8(self.lo_t, v),
                _mm256_shuffle_epi8(self.hi_t, hn),
            );
            // Bit 7 of `c` is always 0, so `c << 1` carries 0 into the next byte's bit 0, puts
            // `B_NL`/`B_SP`/`B_AP` in bits 5/6/7, and `vpshufb(map_lo, c)` maps L/N/WO into bits 5/6/7.
            let code =
                _mm256_or_si256(_mm256_slli_epi16(c, 1), _mm256_shuffle_epi8(self.map_lo, c));
            let p2 = _mm256_movemask_epi8(code) as u32;
            let p1 = _mm256_movemask_epi8(_mm256_slli_epi16(code, 1)) as u32;
            let p0 = _mm256_movemask_epi8(_mm256_slli_epi16(code, 2)) as u32;
            let extra = if EXTRA == EXTRA_CTRL {
                _mm256_movemask_epi8(_mm256_cmpgt_epi8(
                    _mm256_add_epi8(v, self.c60),
                    self.c_neg34,
                )) as u32
            } else if EXTRA == EXTRA_BIT5 {
                _mm256_movemask_epi8(_mm256_slli_epi16(v, 2)) as u32
            } else {
                0
            };
            (v, [p2, p1, p0, extra])
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn classify<const EXTRA: u8>(&self, p: *const u8) -> (Masks, u64) {
        use std::arch::x86_64::*;
        // SAFETY: `p` points to at least 64 readable bytes; caller verified AVX2 support.
        unsafe {
            let (v0, a) = self.half::<EXTRA>(p);
            let (v1, b) = self.half::<EXTRA>(p.add(32));
            let j = |k: usize| a[k] as u64 | ((b[k] as u64) << 32);
            let hi = if EXTRA == EXTRA_CTRL {
                0
            } else if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) != 0 {
                (_mm256_movemask_epi8(v0) as u32 as u64)
                    | ((_mm256_movemask_epi8(v1) as u32 as u64) << 32)
            } else {
                0
            };
            (decode_3planes::<EXTRA>(j(0), j(1), j(2), hi), j(3))
        }
    }
}

#[cfg(target_arch = "x86_64")]
struct Avx512Ctx {
    lo_t: std::arch::x86_64::__m512i,
    hi_t: std::arch::x86_64::__m512i,
    f: std::arch::x86_64::__m512i,
    m_l: std::arch::x86_64::__m512i,
    m_n: std::arch::x86_64::__m512i,
    m_wo: std::arch::x86_64::__m512i,
    m_nl: std::arch::x86_64::__m512i,
    /// `0x20`: space character, `B_SP` bit, bit 5 mask (Kimi), and DeepSeek printable offset.
    m_20: std::arch::x86_64::__m512i,
    m_ap_ch: std::arch::x86_64::__m512i,
    m_5f: std::arch::x86_64::__m512i,
}

#[cfg(target_arch = "x86_64")]
impl Avx512Ctx {
    #[target_feature(enable = "avx512bw,avx512f")]
    #[inline]
    unsafe fn new() -> Self {
        use std::arch::x86_64::*;
        // SAFETY: `LO_TAB` and `HI_TAB` are 16-byte arrays; caller verified AVX-512BW/F support.
        unsafe {
            Self {
                lo_t: _mm512_broadcast_i32x4(_mm_loadu_si128(LO_TAB.as_ptr() as *const __m128i)),
                hi_t: _mm512_broadcast_i32x4(_mm_loadu_si128(HI_TAB.as_ptr() as *const __m128i)),
                f: _mm512_set1_epi8(0x0F),
                m_l: _mm512_set1_epi8((B_LX | B_LY) as i8),
                m_n: _mm512_set1_epi8(B_N as i8),
                m_wo: _mm512_set1_epi8(B_WO as i8),
                m_nl: _mm512_set1_epi8(B_NL as i8),
                m_20: _mm512_set1_epi8(0x20),
                m_ap_ch: _mm512_set1_epi8(b'\'' as i8),
                m_5f: _mm512_set1_epi8(0x5F),
            }
        }
    }

    #[target_feature(enable = "avx512bw,avx512f")]
    #[inline]
    unsafe fn classify<const EXTRA: u8>(&self, p: *const u8) -> (Masks, u64) {
        use std::arch::x86_64::*;
        // SAFETY: `p` points to at least 64 readable bytes; caller verified AVX-512BW/F support.
        unsafe {
            let v = _mm512_loadu_si512(p as *const __m512i);
            // `vpshufb` already masks index bits `[3:0]` for ASCII and zeroes non-ASCII (`>= 0x80`).
            let hn = _mm512_and_si512(_mm512_srli_epi16(v, 4), self.f);
            let c = _mm512_and_si512(
                _mm512_shuffle_epi8(self.lo_t, v),
                _mm512_shuffle_epi8(self.hi_t, hn),
            );
            let l = _mm512_test_epi8_mask(c, self.m_l);
            let n = _mm512_test_epi8_mask(c, self.m_n);
            let wo = _mm512_test_epi8_mask(c, self.m_wo);
            let nl = _mm512_test_epi8_mask(c, self.m_nl);
            let sp = _mm512_cmpeq_epi8_mask(v, self.m_20);
            let (ap, hi, extra) = if EXTRA == EXTRA_CTRL {
                let np = _mm512_cmpge_epu8_mask(_mm512_sub_epi8(v, self.m_20), self.m_5f);
                (0, 0, np)
            } else {
                let ap = _mm512_cmpeq_epi8_mask(v, self.m_ap_ch);
                let hi = _mm512_movepi8_mask(v);
                let b5 = if EXTRA == EXTRA_BIT5 {
                    _mm512_test_epi8_mask(v, self.m_20)
                } else {
                    0
                };
                (ap, hi, b5)
            };
            (
                Masks {
                    l,
                    n,
                    wo,
                    nl,
                    sp,
                    ap,
                    hi,
                },
                extra,
            )
        }
    }
}

/// NEON-local non-ASCII bit (`0x80`) folded into [`NEON_LO_TAB`]/[`NEON_HI_TAB`] so `NeonCtx`'s
/// folded `present` byte directly detects non-ASCII windows without a separate `v_or` + `vmaxvq_u8`
/// reduction, while leaving shared `LO_TAB`/`HI_TAB` bit 7 == 0 intact for x86 `Avx2Ctx`/`Sse128Ctx`.
#[cfg(any(target_arch = "aarch64", test))]
const B_HI: u8 = 128;

#[cfg(any(target_arch = "aarch64", test))]
const fn neon_nibble_tables() -> ([u8; 16], [u8; 16]) {
    let mut lo = LO_TAB;
    let mut hi = HI_TAB;
    let mut i = 0;
    while i < 16 {
        lo[i] |= B_HI;
        if i >= 8 {
            hi[i] = B_HI;
        }
        i += 1;
    }
    (lo, hi)
}

#[cfg(any(target_arch = "aarch64", test))]
const NEON_LO_TAB: [u8; 16] = neon_nibble_tables().0;
#[cfg(any(target_arch = "aarch64", test))]
const NEON_HI_TAB: [u8; 16] = neon_nibble_tables().1;

/// AArch64 NEON: `vld4q_u8` de-interleaves the 64-byte window into 4 stride-4 vectors, `vqtbl1q_u8`
/// classifies nibbles (with `B_HI` folded into NEON-local tables), and `vbslq_u8` +
/// `vshrn_n_u16::<4>` packs each 64-byte predicate into a `u64` in 5 ops (down from 9). Constants
/// stay hoisted across windows; windows absent `n`/`wo`/`nl`/`ap`/`hi` skip those extractions via
/// the single folded `present` class OR byte.
#[cfg(target_arch = "aarch64")]
struct NeonCtx {
    lo_t: std::arch::aarch64::uint8x16_t,
    hi_t: std::arch::aarch64::uint8x16_t,
    low: std::arch::aarch64::uint8x16_t,
    c55: std::arch::aarch64::uint8x16_t,
    c33: std::arch::aarch64::uint8x16_t,
    k_l: std::arch::aarch64::uint8x16_t,
    k_n: std::arch::aarch64::uint8x16_t,
    k_wo: std::arch::aarch64::uint8x16_t,
    k_nl: std::arch::aarch64::uint8x16_t,
    c20: std::arch::aarch64::uint8x16_t,
    c27: std::arch::aarch64::uint8x16_t,
    c5f: std::arch::aarch64::uint8x16_t,
    c80: std::arch::aarch64::uint8x16_t,
}

#[cfg(target_arch = "aarch64")]
impl NeonCtx {
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn new() -> Self {
        use std::arch::aarch64::*;
        // SAFETY: `NEON_LO_TAB` and `NEON_HI_TAB` are 16-byte arrays; caller verified NEON support.
        unsafe {
            Self {
                lo_t: vld1q_u8(NEON_LO_TAB.as_ptr()),
                hi_t: vld1q_u8(NEON_HI_TAB.as_ptr()),
                low: vdupq_n_u8(0x0F),
                c55: vdupq_n_u8(0x55),
                c33: vdupq_n_u8(0x33),
                k_l: vdupq_n_u8(B_LX | B_LY),
                k_n: vdupq_n_u8(B_N),
                k_wo: vdupq_n_u8(B_WO),
                k_nl: vdupq_n_u8(B_NL),
                c20: vdupq_n_u8(0x20),
                c27: vdupq_n_u8(b'\''),
                c5f: vdupq_n_u8(0x5F),
                c80: vdupq_n_u8(0x80),
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn pack4(
        &self,
        m0: std::arch::aarch64::uint8x16_t,
        m1: std::arch::aarch64::uint8x16_t,
        m2: std::arch::aarch64::uint8x16_t,
        m3: std::arch::aarch64::uint8x16_t,
    ) -> u64 {
        use std::arch::aarch64::*;
        let t01 = vbslq_u8(self.c55, m0, m1);
        let t23 = vbslq_u8(self.c55, m2, m3);
        let t0123 = vbslq_u8(self.c33, t01, t23);
        let narrowed = vshrn_n_u16::<4>(vreinterpretq_u16_u8(t0123));
        vget_lane_u64::<0>(vreinterpret_u64_u8(narrowed))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn mask_bit(
        &self,
        x: [std::arch::aarch64::uint8x16_t; 4],
        bit: std::arch::aarch64::uint8x16_t,
    ) -> u64 {
        use std::arch::aarch64::*;
        self.pack4(
            vtstq_u8(x[0], bit),
            vtstq_u8(x[1], bit),
            vtstq_u8(x[2], bit),
            vtstq_u8(x[3], bit),
        )
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn classify<const EXTRA: u8>(&self, p: *const u8) -> (Masks, u64) {
        use std::arch::aarch64::*;
        // SAFETY: `p` points to at least 64 readable bytes; caller verified NEON support.
        unsafe {
            let raw = vld4q_u8(p);
            let v = [raw.0, raw.1, raw.2, raw.3];
            let c = [
                vandq_u8(
                    vqtbl1q_u8(self.lo_t, vandq_u8(v[0], self.low)),
                    vqtbl1q_u8(self.hi_t, vshrq_n_u8::<4>(v[0])),
                ),
                vandq_u8(
                    vqtbl1q_u8(self.lo_t, vandq_u8(v[1], self.low)),
                    vqtbl1q_u8(self.hi_t, vshrq_n_u8::<4>(v[1])),
                ),
                vandq_u8(
                    vqtbl1q_u8(self.lo_t, vandq_u8(v[2], self.low)),
                    vqtbl1q_u8(self.hi_t, vshrq_n_u8::<4>(v[2])),
                ),
                vandq_u8(
                    vqtbl1q_u8(self.lo_t, vandq_u8(v[3], self.low)),
                    vqtbl1q_u8(self.hi_t, vshrq_n_u8::<4>(v[3])),
                ),
            ];
            let c_or = vorrq_u8(vorrq_u8(c[0], c[1]), vorrq_u8(c[2], c[3]));
            let b8 = vorr_u8(vget_low_u8(c_or), vget_high_u8(c_or));
            let u = vget_lane_u64::<0>(vreinterpret_u64_u8(b8));
            let p32 = (u | (u >> 32)) as u32;
            let p16 = (p32 | (p32 >> 16)) as u16;
            let present = (p16 | (p16 >> 8)) as u8;

            let l = self.mask_bit(c, self.k_l);
            let n = if present & B_N != 0 {
                self.mask_bit(c, self.k_n)
            } else {
                0
            };
            let wo = if present & B_WO != 0 {
                self.mask_bit(c, self.k_wo)
            } else {
                0
            };
            let nl = if present & B_NL != 0 {
                self.mask_bit(c, self.k_nl)
            } else {
                0
            };
            let sp = self.pack4(
                vceqq_u8(v[0], self.c20),
                vceqq_u8(v[1], self.c20),
                vceqq_u8(v[2], self.c20),
                vceqq_u8(v[3], self.c20),
            );
            let (ap, hi, extra) = if EXTRA == EXTRA_CTRL {
                let np = self.pack4(
                    vcgeq_u8(vsubq_u8(v[0], self.c20), self.c5f),
                    vcgeq_u8(vsubq_u8(v[1], self.c20), self.c5f),
                    vcgeq_u8(vsubq_u8(v[2], self.c20), self.c5f),
                    vcgeq_u8(vsubq_u8(v[3], self.c20), self.c5f),
                );
                (0, 0, np)
            } else {
                let ap = if present & B_AP != 0 {
                    self.pack4(
                        vceqq_u8(v[0], self.c27),
                        vceqq_u8(v[1], self.c27),
                        vceqq_u8(v[2], self.c27),
                        vceqq_u8(v[3], self.c27),
                    )
                } else {
                    0
                };
                let hi = if present & B_HI != 0 {
                    self.mask_bit(v, self.c80)
                } else {
                    0
                };
                let b5 = if EXTRA == EXTRA_BIT5 {
                    self.mask_bit(v, self.c20)
                } else {
                    0
                };
                (ap, hi, b5)
            };
            (
                Masks {
                    l,
                    n,
                    wo,
                    nl,
                    sp,
                    ap,
                    hi,
                },
                extra,
            )
        }
    }
}

/// RVV 1.0 range-compare classifier for a 64-byte window, parameterized by LMUL so wide-vector
/// cores use the smallest register group that fits 64 bytes (`m1` at `VLEN >= 512`, `m2` at
/// `VLEN >= 256`, `m4` at `VLEN >= 128`). Masks leave the vector unit with `vmv.x.s` at e64.
#[cfg(target_arch = "riscv64")]
macro_rules! def_classify_rvv {
    ($name:ident, $lmul:literal) => {
        #[inline(always)]
        unsafe fn $name(p: *const u8) -> Masks {
            let (l, n, wo, nl, sp, ap, hi): (u64, u64, u64, u64, u64, u64, u64);
            unsafe {
                core::arch::asm!(
                    ".option push",
                    ".option arch, +v",
                    concat!("vsetvli {t}, {c64}, e8, ", $lmul, ", ta, ma"),
                    "vle8.v v8, ({p})",
                    "vmsgtu.vx v1, v8, {c127}",      // HI
                    "vor.vx v12, v8, {c32}",
                    "vsub.vx v12, v12, {c97}",
                    "vmsleu.vx v2, v12, {c25}",      // L = (b|0x20)-'a' <= 25
                    "vsub.vx v16, v8, {c48}",
                    "vmsleu.vi v3, v16, 9",          // N
                    "vmseq.vi v4, v8, 10",
                    "vmseq.vi v5, v8, 13",
                    "vmor.mm v4, v4, v5",            // NL
                    "vadd.vi v16, v8, -9",
                    "vmsleu.vi v5, v16, 4",          // 9..13
                    "vmandn.mm v5, v5, v4",          // WO
                    "vmseq.vx v6, v8, {c32}",        // SP
                    "vmseq.vx v7, v8, {c39}",        // AP
                    "vsetivli zero, 1, e64, m1, ta, ma",
                    "vmv.x.s {hi}, v1",
                    "vmv.x.s {l}, v2",
                    "vmv.x.s {n}, v3",
                    "vmv.x.s {nl}, v4",
                    "vmv.x.s {wo}, v5",
                    "vmv.x.s {sp}, v6",
                    "vmv.x.s {ap}, v7",
                    ".option pop",
                    p = in(reg) p,
                    c64 = in(reg) 64usize,
                    c127 = in(reg) 127usize,
                    c32 = in(reg) 32usize,
                    c97 = in(reg) 97usize,
                    c25 = in(reg) 25usize,
                    c48 = in(reg) 48usize,
                    c39 = in(reg) 39usize,
                    t = out(reg) _,
                    hi = out(reg) hi, l = out(reg) l, n = out(reg) n, nl = out(reg) nl,
                    wo = out(reg) wo, sp = out(reg) sp, ap = out(reg) ap,
                    out("v1") _, out("v2") _, out("v3") _, out("v4") _,
                    out("v5") _, out("v6") _, out("v7") _,
                    out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                    out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    options(readonly, nostack, preserves_flags),
                );
            }
            Masks {
                l,
                n,
                wo,
                nl,
                sp,
                ap,
                hi,
            }
        }
    };
}

#[cfg(target_arch = "riscv64")]
def_classify_rvv!(classify_rvv_m1, "m1");
#[cfg(target_arch = "riscv64")]
def_classify_rvv!(classify_rvv_m2, "m2");
#[cfg(target_arch = "riscv64")]
def_classify_rvv!(classify_rvv_m4, "m4");

#[cfg(target_arch = "riscv64")]
#[inline(always)]
unsafe fn classify_rvv(p: *const u8) -> Masks {
    // SAFETY: caller verified `rvv_present()` (`rvv_vlenb() >= 16`) and `p` points at 64 readable bytes.
    unsafe {
        match rvv_vlenb() {
            64.. => classify_rvv_m1(p),
            32.. => classify_rvv_m2(p),
            _ => classify_rvv_m4(p),
        }
    }
}

#[inline(always)]
fn classify_portable_extra<const EXTRA: u8>(p: *const u8) -> (Masks, u64) {
    // SAFETY: callers guarantee `p` points to at least 64 readable bytes.
    let m = classify_portable(unsafe { &*(p as *const [u8; 64]) });
    if EXTRA == EXTRA_CTRL {
        let np = ctrl_mask(p) | m.hi;
        (Masks { ap: 0, hi: 0, ..m }, np)
    } else if EXTRA == EXTRA_BIT5 {
        (m, bit5_mask(p))
    } else {
        (m, 0)
    }
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
unsafe fn rvv_attach_extra<const EXTRA: u8>(m: Masks, p: *const u8) -> (Masks, u64) {
    if EXTRA == EXTRA_CTRL {
        let np = ctrl_mask(p) | m.hi;
        (Masks { ap: 0, hi: 0, ..m }, np)
    } else if EXTRA == EXTRA_BIT5 {
        (m, bit5_mask(p))
    } else {
        (m, 0)
    }
}

/// Piece-start bitmask of an ASCII window whose byte 0 is a piece start, and its hard boundaries,
/// for Llama-3 (`SINGLE_DIGIT = false`, `\p{N}{1,3}`) and Qwen4 (`SINGLE_DIGIT = true`, `\p{N}`).
/// `known` = bits of bytes that are ASCII and inside the text. `s`/`pos` are used only for the rare
/// contraction check (`'s 't 're 've 'm 'll 'd`, ASCII case-insensitive).
///
/// Rules (W = whitespace except \r\n, NL = \r\n, P = ASCII not letter/digit/whitespace):
/// - letter run start a is a start unless the letter piece takes s[a-1] as its `[^\r\n\p{L}\p{N}]?`
///   prefix: s[a-1] in W, or s[a-1] a lone P (P-run of length 1) not preceded by ' ';
/// - digit runs start pieces at offsets 0, 3, 6, ... (Llama-3) or at every digit (Qwen4);
/// - a P-run starts a piece unless preceded by ' ' (then ` ?[^\s\p{L}\p{N}]+` starts at the space);
///   a P piece absorbs the `[\r\n]*` that follows it;
/// - a whitespace run (after any absorbed NLs) starts a piece; if it holds NLs, `\s*[\r\n]+` ends
///   after the last NL; `\s+(?!\S)` leaves the run's last char to start the next piece when that char
///   is W and a non-space follows (not at end of text);
/// - an apostrophe that starts a piece and is followed by a contraction ends that piece after it.
///
/// For Qwen4 (`[\p{L}\p{M}]+`), there are no ASCII `\p{M}` characters; any non-ASCII byte (including
/// combining marks like `\u{0301}`) stops `known` strictly before it, and `hard` never marks a
/// boundary inside or after a trailing ASCII letter run before `hi`, so e.g. `e\u{0301}` is always
/// handed intact to `tables::qwen4_dfa::QWEN4`.
#[inline(always)]
fn starts_llama_or_qwen<const SINGLE_DIGIT: bool>(
    m: &Masks,
    known: u64,
    s: &[u8],
    pos: usize,
) -> (u64, u64) {
    let l = m.l & known;
    let n = m.n & known;
    let nl = m.nl & known;
    let wo = m.wo & known;
    let sp = m.sp & known;
    let w = wo | sp;
    let ws = w | nl;
    let p = known & !(l | n | ws);
    let pv = |x: u64| x << 1;

    // letters
    let ls = l & !pv(l);
    let pfx = ls & (pv(w) | (pv(p) & !(p << 2) & !(sp << 2)));
    let mut st = ls & !pfx;
    // digits: every digit for Qwen4 (`\p{N}`), or run starts and every third digit for Llama-3
    if SINGLE_DIGIT {
        st |= n;
    } else {
        let mut dg = n & !pv(n);
        let n3 = n & (n << 1) & (n << 2);
        let mut nx = (dg << 3) & n3;
        while nx != 0 {
            dg |= nx;
            nx = (dg << 3) & n3 & !dg;
        }
        st |= dg;
    }
    // punctuation runs
    let ps = p & !pv(p);
    st |= ps & !pv(sp);
    // whitespace runs; NL runs right after a P are absorbed by the P piece
    let absorbed = nl & !(nl.wrapping_add(nl & pv(p)));
    let wss = ws & !pv(ws);
    st |= (wss & !absorbed) | ((absorbed << 1) & w);
    st |= w & ((l | n | p) >> 1); // last W of a run before a non-space: \s+(?!\S) / prefix
    // first W after the last NL of a run: only if the W run ends at a non-NL
    let mut q = w & pv(nl);
    while q != 0 {
        let b = q.trailing_zeros();
        q &= q - 1;
        let end = b + (!(w >> b)).trailing_zeros();
        if end >= 64 || (nl >> end) & 1 == 0 {
            st |= 1 << b;
        }
    }
    // contractions at an apostrophe that starts a piece (rare): end the piece after them
    let mut c = m.ap & ps & !pv(sp) & (l >> 1);
    while c != 0 {
        let b = c.trailing_zeros() as usize;
        c &= c - 1;
        let i = pos + b;
        let c1 = s[i + 1] | 0x20;
        let c2 = if i + 2 < s.len() { s[i + 2] | 0x20 } else { 0 };
        let k = if matches!(c1, b's' | b't' | b'm' | b'd') {
            2
        } else if (matches!(c1, b'r' | b'v') && c2 == b'e') || (c1 == b'l' && c2 == b'l') {
            3
        } else {
            0
        };
        if k != 0 && b + k < 64 {
            st |= 1 << (b + k);
        }
    }
    st |= 1;
    // hard boundaries: starts that exist and whose preceding pieces are fixed whatever follows
    let hard = if SINGLE_DIGIT {
        known & ((pv(l) & !l) | (pv(n) & !n) | n | (pv(nl) & !ws) | (pv(p) & w)) & !1
    } else {
        known & ((pv(l) & !l) | (pv(n) & !n) | (pv(nl) & !ws) | (pv(p) & (n | w))) & !1
    };
    debug_assert_eq!(hard & !st, 0, "hard boundary not a start");
    (st, hard)
}

/// Consumer of pre-token boundaries. A dedicated sink with `#[inline(always)]` lets the encode
/// work inline into the window loop, rather than live in a closure that is also passed to the
/// out-of-line scalar fallback.
pub trait PieceSink {
    fn piece(&mut self, a: usize, b: usize);

    /// Optional batching hook for sinks that buffer pieces and flush out-of-line between SIMD
    /// windows. When `flush_ready()` returns `false`, the sink guarantees room for at least 64
    /// calls to [`Self::piece_window`] (the maximum one 64-byte window can emit) without calling
    /// any out-of-line function, keeping the inner SIMD loop completely call-free.
    #[inline(always)]
    fn flush_ready(&self) -> bool {
        false
    }

    /// Emit one piece inside a 64-byte SIMD window while [`Self::flush_ready`] is `false`.
    #[inline(always)]
    fn piece_window(&mut self, a: usize, b: usize) {
        self.piece(a, b);
    }

    /// Flush buffered pieces out-of-line between windows.
    #[inline(always)]
    fn flush(&mut self) {}
}
impl<F: FnMut(usize, usize)> PieceSink for F {
    #[inline(always)]
    fn piece(&mut self, a: usize, b: usize) {
        self(a, b)
    }
}

/// Pattern-specific rules plugged into the specialized `#[target_feature]` SIMD window loops
/// and the pure-scalar SWAR bitmask loop (`run_swar`).
trait SimdPattern {
    fn is_scalar_start(b0: u8) -> bool;
    fn stop_mask(m: &Masks, extra: u64, full: u64) -> u64;
    fn starts(m: &Masks, extra: u64, known: u64, s: &[u8], pos: usize) -> (u64, u64);
    fn scalar_span<F: PieceSink>(s: &[u8], pos: usize, f: &mut F) -> usize;
}

struct Llama3Pat;
impl SimdPattern for Llama3Pat {
    #[inline(always)]
    fn is_scalar_start(b0: u8) -> bool {
        b0 >= 0x80
    }
    #[inline(always)]
    fn stop_mask(m: &Masks, _extra: u64, full: u64) -> u64 {
        m.hi & full
    }
    #[inline(always)]
    fn starts(m: &Masks, _extra: u64, known: u64, s: &[u8], pos: usize) -> (u64, u64) {
        starts_llama_or_qwen::<false>(m, known, s, pos)
    }
    #[inline(always)]
    fn scalar_span<F: PieceSink>(s: &[u8], pos: usize, f: &mut F) -> usize {
        scalar_span_llama_or_qwen::<false, F>(s, pos, f)
    }
}

struct Qwen4Pat;
impl SimdPattern for Qwen4Pat {
    #[inline(always)]
    fn is_scalar_start(b0: u8) -> bool {
        b0 >= 0x80
    }
    #[inline(always)]
    fn stop_mask(m: &Masks, _extra: u64, full: u64) -> u64 {
        m.hi & full
    }
    #[inline(always)]
    fn starts(m: &Masks, _extra: u64, known: u64, s: &[u8], pos: usize) -> (u64, u64) {
        starts_llama_or_qwen::<true>(m, known, s, pos)
    }
    #[inline(always)]
    fn scalar_span<F: PieceSink>(s: &[u8], pos: usize, f: &mut F) -> usize {
        scalar_span_llama_or_qwen::<true, F>(s, pos, f)
    }
}

struct KimiPat;
impl SimdPattern for KimiPat {
    #[inline(always)]
    fn is_scalar_start(b0: u8) -> bool {
        b0 >= 0x80
    }
    #[inline(always)]
    fn stop_mask(m: &Masks, _extra: u64, full: u64) -> u64 {
        m.hi & full
    }
    #[inline(always)]
    fn starts(m: &Masks, bit5: u64, known: u64, s: &[u8], pos: usize) -> (u64, u64) {
        starts_kimi(m, m.l & !bit5, known, s, pos)
    }
    #[inline(always)]
    fn scalar_span<F: PieceSink>(s: &[u8], pos: usize, f: &mut F) -> usize {
        scalar_span_kimi(s, pos, f)
    }
}

struct DeepSeekPat;
impl SimdPattern for DeepSeekPat {
    #[inline(always)]
    fn is_scalar_start(b0: u8) -> bool {
        b0.wrapping_sub(0x20) >= 0x5F && b0.wrapping_sub(9) > 4
    }
    #[inline(always)]
    fn stop_mask(m: &Masks, non_printable: u64, full: u64) -> u64 {
        (non_printable & !(m.wo | m.nl)) & full
    }
    #[inline(always)]
    fn starts(m: &Masks, _extra: u64, known: u64, _s: &[u8], _pos: usize) -> (u64, u64) {
        starts_deepseek(m, known)
    }
    #[inline(always)]
    fn scalar_span<F: PieceSink>(s: &[u8], pos: usize, f: &mut F) -> usize {
        scalar_span_deepseek(s, pos, f)
    }
}

/// Stage 2 + piece emission for one full 64-byte window (`pos + 64 <= s.len()`).
/// Returns `Some(next_pos)` when a hard boundary was committed, or `None` when the caller should
/// fall back to `P::scalar_span` (e.g. a run longer than 64 bytes or a non-ASCII byte before any
/// hard boundary). Having no cold fallback call inside this helper keeps the inner hot loop free
/// of calls so LLVM keeps hoisted SIMD constants in vector registers across iterations.
#[inline(always)]
fn commit_full_window<P: SimdPattern, F: PieceSink>(
    s: &[u8],
    pos: usize,
    m: &Masks,
    extra: u64,
    f: &mut F,
) -> Option<usize> {
    let stop = P::stop_mask(m, extra, !0u64);
    let known = if stop != 0 {
        (1u64 << stop.trailing_zeros()) - 1
    } else {
        !0u64
    };
    let (st, hard) = P::starts(m, extra, known, s, pos);
    if hard == 0 {
        return None;
    }
    let h = 63 - hard.leading_zeros() as usize;
    let mut mm = (st & ((1u64 << h) - 1)) & !1;
    let mut a = 0usize;
    while mm != 0 {
        let b = mm.trailing_zeros() as usize;
        mm &= mm - 1;
        f.piece_window(pos + a, pos + b);
        a = b;
    }
    f.piece_window(pos + a, pos + h);
    Some(pos + h)
}

/// Stage 2 + piece emission for the final `< 64`-byte tail window. Out-of-line so the hot full-window
/// loop stays compact and does not duplicate the sink's code (such as `Bpe::encode_piece_at`).
#[inline(never)]
fn commit_tail_window<P: SimdPattern, F: PieceSink>(
    s: &[u8],
    pos: usize,
    avail: usize,
    m: &Masks,
    extra: u64,
    f: &mut F,
) -> usize {
    let full = if avail >= 64 {
        !0u64
    } else {
        (1u64 << avail) - 1
    };
    let stop = P::stop_mask(m, extra, full);
    let known = if stop != 0 {
        (1u64 << stop.trailing_zeros()) - 1
    } else {
        full
    };
    let text_end = avail <= 64 && stop == 0;
    let (st, hard) = P::starts(m, extra, known, s, pos);
    let h = if text_end {
        avail
    } else if hard != 0 {
        63 - hard.leading_zeros() as usize
    } else {
        return P::scalar_span(s, pos, f);
    };
    let mut mm = (st & if h >= 64 { !0 } else { (1u64 << h) - 1 }) & !1;
    let mut a = 0usize;
    while mm != 0 {
        let b = mm.trailing_zeros() as usize;
        mm &= mm - 1;
        f.piece(pos + a, pos + b);
        a = b;
    }
    f.piece(pos + a, pos + h);
    pos + h
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f")]
unsafe fn run_avx512<const EXTRA: u8, P: SimdPattern, F: PieceSink>(s: &[u8], mut f: F) {
    let n = s.len();
    let mut pos = 0;
    while pos < n {
        // Stay in scalar mode across consecutive non-ASCII spans so pure CJK/UTF-8 text never
        // loads ZMM constants or triggers `vzeroupper` every 64 bytes.
        if P::is_scalar_start(s[pos]) {
            pos = P::scalar_span(s, pos, &mut f);
            continue;
        }
        if pos + 64 <= n {
            if f.flush_ready() {
                f.flush();
            }
            // SAFETY: caller verified `Mode::Avx512.supported()`.
            let ctx = unsafe { Avx512Ctx::new() };
            loop {
                // SAFETY: `pos + 64 <= s.len()` guarantees 64 readable bytes.
                let (m, extra) = unsafe { ctx.classify::<EXTRA>(s.as_ptr().add(pos)) };
                match commit_full_window::<P, F>(s, pos, &m, extra, &mut f) {
                    Some(next) => pos = next,
                    None => {
                        pos = P::scalar_span(s, pos, &mut f);
                        break;
                    }
                }
                if pos + 64 > n || P::is_scalar_start(s[pos]) || f.flush_ready() {
                    break;
                }
            }
            if f.flush_ready() {
                f.flush();
            }
            continue;
        }
        let avail = n - pos;
        let mut buf = [0u8; 64];
        buf[..avail].copy_from_slice(&s[pos..]);
        // SAFETY: caller verified `Mode::Avx512.supported()` and `buf` has 64 readable bytes.
        let (m, extra) = unsafe { Avx512Ctx::new().classify::<EXTRA>(buf.as_ptr()) };
        pos = commit_tail_window::<P, F>(s, pos, avail, &m, extra, &mut f);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run_avx2<const EXTRA: u8, P: SimdPattern, F: PieceSink>(s: &[u8], mut f: F) {
    let n = s.len();
    let mut pos = 0;
    while pos < n {
        if P::is_scalar_start(s[pos]) {
            pos = P::scalar_span(s, pos, &mut f);
            continue;
        }
        if pos + 64 <= n {
            if f.flush_ready() {
                f.flush();
            }
            // SAFETY: caller verified `Mode::Avx2.supported()`.
            let ctx = unsafe { Avx2Ctx::new() };
            loop {
                // SAFETY: `pos + 64 <= s.len()` guarantees 64 readable bytes.
                let (m, extra) = unsafe { ctx.classify::<EXTRA>(s.as_ptr().add(pos)) };
                match commit_full_window::<P, F>(s, pos, &m, extra, &mut f) {
                    Some(next) => pos = next,
                    None => {
                        pos = P::scalar_span(s, pos, &mut f);
                        break;
                    }
                }
                if pos + 64 > n || P::is_scalar_start(s[pos]) || f.flush_ready() {
                    break;
                }
            }
            if f.flush_ready() {
                f.flush();
            }
            continue;
        }
        let avail = n - pos;
        let mut buf = [0u8; 64];
        buf[..avail].copy_from_slice(&s[pos..]);
        // SAFETY: caller verified `Mode::Avx2.supported()` and `buf` has 64 readable bytes.
        let (m, extra) = unsafe { Avx2Ctx::new().classify::<EXTRA>(buf.as_ptr()) };
        pos = commit_tail_window::<P, F>(s, pos, avail, &m, extra, &mut f);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn run_sse128<const EXTRA: u8, P: SimdPattern, F: PieceSink>(s: &[u8], mut f: F) {
    let n = s.len();
    let mut pos = 0;
    while pos < n {
        if P::is_scalar_start(s[pos]) {
            pos = P::scalar_span(s, pos, &mut f);
            continue;
        }
        if pos + 64 <= n {
            if f.flush_ready() {
                f.flush();
            }
            // SAFETY: caller verified `Mode::Sse128.supported()`.
            let ctx = unsafe { Sse128Ctx::new() };
            loop {
                // SAFETY: `pos + 64 <= s.len()` guarantees 64 readable bytes.
                let (m, extra) = unsafe { ctx.classify::<EXTRA>(s.as_ptr().add(pos)) };
                match commit_full_window::<P, F>(s, pos, &m, extra, &mut f) {
                    Some(next) => pos = next,
                    None => {
                        pos = P::scalar_span(s, pos, &mut f);
                        break;
                    }
                }
                if pos + 64 > n || P::is_scalar_start(s[pos]) || f.flush_ready() {
                    break;
                }
            }
            if f.flush_ready() {
                f.flush();
            }
            continue;
        }
        let avail = n - pos;
        let mut buf = [0u8; 64];
        buf[..avail].copy_from_slice(&s[pos..]);
        // SAFETY: caller verified `Mode::Sse128.supported()` and `buf` has 64 readable bytes.
        let (m, extra) = unsafe { Sse128Ctx::new().classify::<EXTRA>(buf.as_ptr()) };
        pos = commit_tail_window::<P, F>(s, pos, avail, &m, extra, &mut f);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn run_neon<const EXTRA: u8, P: SimdPattern, F: PieceSink>(s: &[u8], mut f: F) {
    let n = s.len();
    let mut pos = 0;
    while pos < n {
        if P::is_scalar_start(s[pos]) {
            pos = P::scalar_span(s, pos, &mut f);
            continue;
        }
        if pos + 64 <= n {
            if f.flush_ready() {
                f.flush();
            }
            // SAFETY: caller verified `Mode::Neon.supported()`.
            let ctx = unsafe { NeonCtx::new() };
            loop {
                // SAFETY: `pos + 64 <= s.len()` guarantees 64 readable bytes.
                let (m, extra) = unsafe { ctx.classify::<EXTRA>(s.as_ptr().add(pos)) };
                match commit_full_window::<P, F>(s, pos, &m, extra, &mut f) {
                    Some(next) => pos = next,
                    None => {
                        pos = P::scalar_span(s, pos, &mut f);
                        break;
                    }
                }
                if pos + 64 > n || P::is_scalar_start(s[pos]) || f.flush_ready() {
                    break;
                }
            }
            if f.flush_ready() {
                f.flush();
            }
            continue;
        }
        let avail = n - pos;
        let mut buf = [0u8; 64];
        buf[..avail].copy_from_slice(&s[pos..]);
        // SAFETY: caller verified `Mode::Neon.supported()` and `buf` has 64 readable bytes.
        let (m, extra) = unsafe { NeonCtx::new().classify::<EXTRA>(buf.as_ptr()) };
        pos = commit_tail_window::<P, F>(s, pos, avail, &m, extra, &mut f);
    }
}

#[cfg(target_arch = "riscv64")]
unsafe fn run_rvv<const EXTRA: u8, P: SimdPattern, F: PieceSink>(s: &[u8], mut f: F) {
    let n = s.len();
    let mut pos = 0;
    while pos < n {
        while pos + 64 <= n && !P::is_scalar_start(s[pos]) && !f.flush_ready() {
            // SAFETY: `pos + 64 <= s.len()` and caller verified RVV support.
            let (m, extra) = unsafe {
                let p = s.as_ptr().add(pos);
                rvv_attach_extra::<EXTRA>(classify_rvv(p), p)
            };
            match commit_full_window::<P, F>(s, pos, &m, extra, &mut f) {
                Some(next) => pos = next,
                None => break,
            }
        }
        if f.flush_ready() {
            f.flush();
            continue;
        }
        if pos >= n {
            break;
        }
        if P::is_scalar_start(s[pos]) || pos + 64 <= n {
            pos = P::scalar_span(s, pos, &mut f);
            continue;
        }
        let avail = n - pos;
        let mut buf = [0u8; 64];
        buf[..avail].copy_from_slice(&s[pos..]);
        // SAFETY: `buf` has 64 readable bytes and caller verified RVV support.
        let (m, extra) = unsafe {
            let p = buf.as_ptr();
            rvv_attach_extra::<EXTRA>(classify_rvv(p), p)
        };
        pos = commit_tail_window::<P, F>(s, pos, avail, &m, extra, &mut f);
    }
}

/// Transpose an 8×8 bit matrix stored in a `u64`: moves bit `8*j + k` to bit `8*k + j`
/// (Warren, *Hacker's Delight*, Fig. 7-2; 18 simple 1-cycle ALU ops, zero integer multiplies).
#[inline(always)]
fn transpose8(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x = x ^ t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x = x ^ t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

/// Cold non-ASCII fallback for [`classify_swar64_inner`] (window contains at least one byte >= 0x80).
#[cold]
#[inline(never)]
fn classify_swar64_nonascii<const EXTRA: u8>(chunk: &[u8; 64]) -> (Masks, u64) {
    const HI: u64 = SWAR_HI;
    const LO7: u64 = SWAR_LO7;
    const C20: u64 = 0x2020_2020_2020_2020;
    const C27: u64 = 0x2727_2727_2727_2727;
    const C0A: u64 = 0x0A0A_0A0A_0A0A_0A0A;
    const C0D: u64 = 0x0D0D_0D0D_0D0D_0D0D;
    const C1F: u64 = 0x1F1F_1F1F_1F1F_1F1F;
    const C05: u64 = 0x0505_0505_0505_0505;
    const C50: u64 = 0x5050_5050_5050_5050;
    const C46: u64 = 0x4646_4646_4646_4646;
    const C60: u64 = 0x6060_6060_6060_6060;
    const C77: u64 = 0x7777_7777_7777_7777;
    const C73: u64 = 0x7373_7373_7373_7373;
    const C01: u64 = 0x0101_0101_0101_0101;

    let mut l_acc = 0u64;
    let mut n_acc = 0u64;
    let mut sp_acc = 0u64;
    let mut nl_acc = 0u64;
    let mut wo_acc = 0u64;
    let mut ap_acc = 0u64;
    let mut hi_acc = 0u64;
    let mut extra_acc = 0u64;

    let mut off = 0usize;
    while off < 64 {
        let x = u64::from_le_bytes([
            chunk[off],
            chunk[off + 1],
            chunk[off + 2],
            chunk[off + 3],
            chunk[off + 4],
            chunk[off + 5],
            chunk[off + 6],
            chunk[off + 7],
        ]);
        let hi = x & HI;
        let asc = (!x) & HI;
        let v = x & LO7;
        let vl = v | C20;
        let l = asc & vl.wrapping_add(C1F) & !vl.wrapping_add(C05);
        let n = asc & v.wrapping_add(C50) & !v.wrapping_add(C46);
        let sp = asc & !(v ^ C20).wrapping_add(LO7);
        let lt20 = asc & !v.wrapping_add(C60);
        l_acc = (l_acc >> 1) | l;
        n_acc = (n_acc >> 1) | n;
        sp_acc = (sp_acc >> 1) | sp;
        let nl = asc & (!(v ^ C0A).wrapping_add(LO7) | !(v ^ C0D).wrapping_add(LO7));
        let wo = asc & v.wrapping_add(C77) & !v.wrapping_add(C73) & !nl;
        nl_acc = (nl_acc >> 1) | nl;
        wo_acc = (wo_acc >> 1) | wo;
        if EXTRA == EXTRA_CTRL {
            let del = asc & v.wrapping_add(C01);
            extra_acc = (extra_acc >> 1) | (hi | lt20 | del);
        } else {
            let ap = asc & !(v ^ C27).wrapping_add(LO7);
            ap_acc = (ap_acc >> 1) | ap;
            hi_acc = (hi_acc >> 1) | hi;
            if EXTRA == EXTRA_BIT5 {
                extra_acc = (extra_acc >> 1) | ((x << 2) & HI);
            }
        }
        off += 8;
    }

    (
        Masks {
            l: if l_acc != 0 { transpose8(l_acc) } else { 0 },
            n: if n_acc != 0 { transpose8(n_acc) } else { 0 },
            wo: if wo_acc != 0 { transpose8(wo_acc) } else { 0 },
            nl: if nl_acc != 0 { transpose8(nl_acc) } else { 0 },
            sp: if sp_acc != 0 { transpose8(sp_acc) } else { 0 },
            ap: if ap_acc != 0 { transpose8(ap_acc) } else { 0 },
            hi: if hi_acc != 0 { transpose8(hi_acc) } else { 0 },
        },
        if extra_acc != 0 {
            transpose8(extra_acc)
        } else {
            0
        },
    )
}

/// Combine 8 high-bit masks (each having bits only in `SWAR_HI`, i.e. bit `7 + 8*j`) into an
/// 8×8 bit matrix using a 3-level parallel shift-OR reduction tree (6-cycle latency, max 2 live
/// accumulators, zero `movabs` shift tables), then transpose bit `8*j + k` to bit `8*k + j` via
/// [`transpose8`] (zero multiplies).
macro_rules! pack_tree8_fn {
    ($w:expr, $f:expr) => {{
        let w = &$w;
        let f = $f;
        let p0 = (f(w[0]) >> 1) | f(w[1]);
        let q0 = (p0 >> 2) | (f(w[2]) >> 1) | f(w[3]);
        let p2 = (f(w[4]) >> 1) | f(w[5]);
        let q1 = (p2 >> 2) | (f(w[6]) >> 1) | f(w[7]);
        (q0 >> 4) | q1
    }};
}

/// Pure-scalar 64-bit SWAR Stage-1 classifier for a 64-byte window (zero SIMD intrinsics, zero
/// integer multiplies). Uses branch-free folded presence masks (`any_n`, `all_ge20`, `all_no_ap`,
/// `any_del`) and streaming 3-level parallel pair-tree reduction + [`transpose8`] (max 2 live
/// accumulators per class, 6-cycle reduction latency, zero `movabs` shift tables, zero multiplies).
///
/// When `EXACT_BIT5` is `false` (used by `run_swar` for `KimiPat`), `EXTRA == EXTRA_BIT5` collects
/// uppercase letter bits (`l & !(x << 2)`) and returns `!upper_letters` (skipping `transpose8`
/// whenever no uppercase ASCII letters exist in the window) since `KimiPat::starts` reads only
/// `m.l & !extra`.
#[inline(always)]
fn classify_swar64_inner<const EXTRA: u8, const EXACT_BIT5: bool>(
    chunk: &[u8; 64],
) -> (Masks, u64) {
    const HI: u64 = SWAR_HI;
    const LO7: u64 = SWAR_LO7;
    const C20: u64 = 0x2020_2020_2020_2020;
    const C27: u64 = 0x2727_2727_2727_2727;
    const C0A: u64 = 0x0A0A_0A0A_0A0A_0A0A;
    const C0D: u64 = 0x0D0D_0D0D_0D0D_0D0D;
    const C1F: u64 = 0x1F1F_1F1F_1F1F_1F1F;
    const C05: u64 = 0x0505_0505_0505_0505;
    const C50: u64 = 0x5050_5050_5050_5050;
    const C46: u64 = 0x4646_4646_4646_4646;
    const C60: u64 = 0x6060_6060_6060_6060;
    const C77: u64 = 0x7777_7777_7777_7777;
    const C72: u64 = 0x7272_7272_7272_7272;
    const C01: u64 = 0x0101_0101_0101_0101;

    let ptr = chunk.as_ptr();
    // SAFETY: `chunk` is `&[u8; 64]`, so `ptr.add(off)` reads 8 bytes inside `chunk` for `off <= 56`.
    let w = unsafe {
        [
            u64::from_le((ptr as *const u64).read_unaligned()),
            u64::from_le((ptr.add(8) as *const u64).read_unaligned()),
            u64::from_le((ptr.add(16) as *const u64).read_unaligned()),
            u64::from_le((ptr.add(24) as *const u64).read_unaligned()),
            u64::from_le((ptr.add(32) as *const u64).read_unaligned()),
            u64::from_le((ptr.add(40) as *const u64).read_unaligned()),
            u64::from_le((ptr.add(48) as *const u64).read_unaligned()),
            u64::from_le((ptr.add(56) as *const u64).read_unaligned()),
        ]
    };
    let or_all = (w[0] | w[1]) | (w[2] | w[3]) | (w[4] | w[5]) | (w[6] | w[7]);
    if (or_all & HI) != 0 {
        return classify_swar64_nonascii::<EXTRA>(chunk);
    }

    let mut any_n = 0u64;
    let mut all_ge20 = !0u64;
    let mut all_no_ap = !0u64;
    let mut any_del = 0u64;

    macro_rules! eval_word {
        ($x:expr) => {{
            let x = $x;
            let vl = x | C20;
            let l = vl.wrapping_add(C1F) & !vl.wrapping_add(C05) & HI;
            let nsp = (x ^ C20).wrapping_add(LO7) & HI;
            any_n |= x.wrapping_add(C50) & !x.wrapping_add(C46);
            all_ge20 &= x.wrapping_add(C60);
            let e = if EXTRA == EXTRA_CTRL {
                any_del |= x.wrapping_add(C01);
                0
            } else {
                all_no_ap &= (x ^ C27).wrapping_add(LO7);
                if EXTRA == EXTRA_BIT5 {
                    if EXACT_BIT5 {
                        (x << 2) & HI
                    } else {
                        l & !(x << 2)
                    }
                } else {
                    0
                }
            };
            (l, nsp, e)
        }};
    }

    let (l0, s0, e0) = eval_word!(w[0]);
    let (l1, s1, e1) = eval_word!(w[1]);
    let (lp0, sp0, ep0) = ((l0 >> 1) | l1, (s0 >> 1) | s1, (e0 >> 1) | e1);
    let (l2, s2, e2) = eval_word!(w[2]);
    let (l3, s3, e3) = eval_word!(w[3]);
    let (lq0, sq0, eq0) = (
        (lp0 >> 2) | (l2 >> 1) | l3,
        (sp0 >> 2) | (s2 >> 1) | s3,
        (ep0 >> 2) | (e2 >> 1) | e3,
    );
    let (l4, s4, e4) = eval_word!(w[4]);
    let (l5, s5, e5) = eval_word!(w[5]);
    let (lp2, sp2, ep2) = ((l4 >> 1) | l5, (s4 >> 1) | s5, (e4 >> 1) | e5);
    let (l6, s6, e6) = eval_word!(w[6]);
    let (l7, s7, e7) = eval_word!(w[7]);
    let l_acc = (lq0 >> 4) | (lp2 >> 2) | (l6 >> 1) | l7;
    let nsp_acc = (sq0 >> 4) | (sp2 >> 2) | (s6 >> 1) | s7;
    let extra_acc = (eq0 >> 4) | (ep2 >> 2) | (e6 >> 1) | e7;

    let l_m = transpose8(l_acc);
    let sp_m = !transpose8(nsp_acc);

    let mut n_m = 0u64;
    if (any_n & HI) != 0 {
        let n_acc = pack_tree8_fn!(w, |x: u64| x.wrapping_add(C50) & !x.wrapping_add(C46) & HI);
        n_m = transpose8(n_acc);
    }

    let mut ap_m = 0u64;
    if EXTRA != EXTRA_CTRL && (!all_no_ap & HI) != 0 {
        let nap_acc = pack_tree8_fn!(w, |x: u64| (x ^ C27).wrapping_add(LO7) & HI);
        ap_m = !transpose8(nap_acc);
    }

    let mut nl_m = 0u64;
    let mut wo_m = 0u64;
    let mut extra = if EXTRA == EXTRA_BIT5 {
        if EXACT_BIT5 {
            transpose8(extra_acc)
        } else if extra_acc == 0 {
            !0u64
        } else {
            !transpose8(extra_acc)
        }
    } else {
        0u64
    };

    if (!all_ge20 & HI) != 0 {
        // Single-pass Unix `\n`-only fast path (~100% of control-containing windows in code,
        // English, and JSON): check `lf = (x == 0x0A)` while folding `any_other_lt20` for any
        // byte `< 0x20` other than `\n`. When zero, `nl_m = transpose8(lf_acc)`, `wo_m = 0`, and
        // DeepSeek's `extra |= nl_m` finish with a single reduction tree and single `transpose8`.
        let mut any_other_lt20 = 0u64;
        let mut lf_word = |x: u64| -> u64 {
            let not_lf = (x ^ C0A).wrapping_add(LO7);
            any_other_lt20 |= !x.wrapping_add(C60) & not_lf;
            (!not_lf) & HI
        };
        let p0 = (lf_word(w[0]) >> 1) | lf_word(w[1]);
        let q0 = (p0 >> 2) | (lf_word(w[2]) >> 1) | lf_word(w[3]);
        let p2 = (lf_word(w[4]) >> 1) | lf_word(w[5]);
        let q1 = (p2 >> 2) | (lf_word(w[6]) >> 1) | lf_word(w[7]);
        let lf_acc = (q0 >> 4) | q1;
        if (any_other_lt20 & HI) == 0 {
            nl_m = transpose8(lf_acc);
            if EXTRA == EXTRA_CTRL {
                extra |= nl_m;
            }
        } else {
            let cr_acc = pack_tree8_fn!(w, |x: u64| !(x ^ C0D).wrapping_add(LO7) & HI);
            let nl_acc = lf_acc | cr_acc;
            let wo_acc =
                pack_tree8_fn!(w, |x: u64| x.wrapping_add(C77) & !x.wrapping_add(C72) & HI)
                    & !nl_acc;
            if nl_acc != 0 {
                nl_m = transpose8(nl_acc);
            }
            if wo_acc != 0 {
                wo_m = transpose8(wo_acc);
            }
            if EXTRA == EXTRA_CTRL {
                let ctrl_acc = pack_tree8_fn!(w, |x: u64| !x.wrapping_add(C60) & HI);
                extra |= transpose8(ctrl_acc);
            }
        }
    }

    if EXTRA == EXTRA_CTRL && (any_del & HI) != 0 {
        let del_acc = pack_tree8_fn!(w, |x: u64| x.wrapping_add(C01) & HI);
        extra |= transpose8(del_acc);
    }

    (
        Masks {
            l: l_m,
            n: n_m,
            wo: wo_m,
            nl: nl_m,
            sp: sp_m,
            ap: ap_m,
            hi: 0,
        },
        extra,
    )
}

/// Exact Stage-1 pure-scalar 64-bit SWAR classifier (zero SIMD intrinsics; tested directly against
/// `classify_portable_extra` for all `EXTRA` modes).
#[cfg(test)]
#[inline(always)]
fn classify_swar64<const EXTRA: u8>(chunk: &[u8; 64]) -> (Masks, u64) {
    classify_swar64_inner::<EXTRA, true>(chunk)
}

#[cold]
#[inline(never)]
fn run_swar_tail<const EXTRA: u8, P: SimdPattern, F: PieceSink>(
    s: &[u8],
    pos: usize,
    avail: usize,
    f: &mut F,
) -> usize {
    let mut buf = [0u8; 64];
    buf[..avail].copy_from_slice(&s[pos..]);
    let (m, extra) = classify_swar64_inner::<EXTRA, false>(&buf);
    commit_tail_window::<P, F>(s, pos, avail, &m, extra, f)
}

/// Pure-scalar 64-byte SWAR Stage-1 -> Stage-2 bitmask engine for all four patterns,
/// paired with the fast pure-scalar non-ASCII / tail run scanner (zero SIMD intrinsics).
fn run_swar<const EXTRA: u8, P: SimdPattern, F: PieceSink>(s: &[u8], mut f: F) {
    let n = s.len();
    let mut pos = 0;
    while pos < n {
        if P::is_scalar_start(s[pos]) {
            pos = P::scalar_span(s, pos, &mut f);
            continue;
        }
        if pos + 64 <= n {
            if f.flush_ready() {
                f.flush();
            }
            loop {
                let chunk: &[u8; 64] = s[pos..pos + 64].try_into().unwrap();
                let (m, extra) = classify_swar64_inner::<EXTRA, false>(chunk);
                match commit_full_window::<P, F>(s, pos, &m, extra, &mut f) {
                    Some(next) => pos = next,
                    None => {
                        pos = P::scalar_span(s, pos, &mut f);
                        break;
                    }
                }
                if pos + 64 > n || P::is_scalar_start(s[pos]) || f.flush_ready() {
                    break;
                }
            }
            if f.flush_ready() {
                f.flush();
            }
            continue;
        }
        pos = run_swar_tail::<EXTRA, P, F>(s, pos, n - pos, &mut f);
    }
}

fn run_portable<const EXTRA: u8, P: SimdPattern, F: PieceSink>(s: &[u8], mut f: F) {
    let n = s.len();
    let mut pos = 0;
    while pos < n {
        while pos + 64 <= n && !P::is_scalar_start(s[pos]) && !f.flush_ready() {
            // SAFETY: `pos + 64 <= s.len()` guarantees 64 readable bytes.
            let (m, extra) = classify_portable_extra::<EXTRA>(unsafe { s.as_ptr().add(pos) });
            match commit_full_window::<P, F>(s, pos, &m, extra, &mut f) {
                Some(next) => pos = next,
                None => break,
            }
        }
        if f.flush_ready() {
            f.flush();
            continue;
        }
        if pos >= n {
            break;
        }
        if P::is_scalar_start(s[pos]) || pos + 64 <= n {
            pos = P::scalar_span(s, pos, &mut f);
            continue;
        }
        let avail = n - pos;
        let mut buf = [0u8; 64];
        buf[..avail].copy_from_slice(&s[pos..]);
        let (m, extra) = classify_portable_extra::<EXTRA>(buf.as_ptr());
        pos = commit_tail_window::<P, F>(s, pos, avail, &m, extra, &mut f);
    }
}

#[inline(always)]
fn run_mode<const EXTRA: u8, P: SimdPattern, F: PieceSink>(mode: Mode, s: &[u8], f: F) {
    // An unsupported mode would execute instructions this CPU lacks.
    let mode = if mode.supported() { mode } else { Mode::Scalar };
    match mode {
        Mode::Scalar => run_swar::<EXTRA, P, F>(s, f),
        Mode::Portable => run_portable::<EXTRA, P, F>(s, f),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `mode.supported()` above verified AVX-512BW and AVX-512F.
        Mode::Avx512 => unsafe { run_avx512::<EXTRA, P, F>(s, f) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `mode.supported()` above verified AVX2.
        Mode::Avx2 => unsafe { run_avx2::<EXTRA, P, F>(s, f) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `mode.supported()` above verified SSSE3.
        Mode::Sse128 => unsafe { run_sse128::<EXTRA, P, F>(s, f) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `mode.supported()` above verified NEON.
        Mode::Neon => unsafe { run_neon::<EXTRA, P, F>(s, f) },
        #[cfg(target_arch = "riscv64")]
        // SAFETY: `mode.supported()` above verified RVV 1.0.
        Mode::Rvv => unsafe { run_rvv::<EXTRA, P, F>(s, f) },
    }
}

/// Call `f.piece(start, end)` for every pre-token of `s` (no special tokens inside), in order,
/// using the Llama-3 pattern.
#[inline(always)]
pub fn for_each_piece_simd<F: PieceSink>(mode: Mode, s: &[u8], f: F) {
    run_mode::<EXTRA_NONE, Llama3Pat, F>(mode, s, f);
}

/// [`for_each_piece_simd`] for Qwen4 / Qwen3.5 / Qwen3.6 / Qwen3.8 (`Pattern::Qwen4`). Non-ASCII
/// text (including `\p{M}` combining marks) and long runs go to `tables::qwen4_dfa::QWEN4`.
#[inline(always)]
pub fn for_each_piece_simd_qwen4<F: PieceSink>(mode: Mode, s: &[u8], f: F) {
    run_mode::<EXTRA_NONE, Qwen4Pat, F>(mode, s, f);
}

/// Whether `s[i..]` starts a valid 3-byte UTF-8 character in `U+4E00..=U+9F7F` (20,864 core CJK
/// Unified Ideographs, UTF-8 `E4 B8 80 ..= E9 BD BF`). Every scalar in this range is `Lo` (`\p{L}`,
/// `\p{Han}`, and inside DeepSeek's `U+4E00..=U+9FA5` CJK split) across both Oniguruma and
/// `regex-syntax`. Checks continuation bits on `s[i + 1]` and `s[i + 2]` so arbitrary invalid UTF-8
/// byte slices never match or over-read past `s.len()`.
#[inline(always)]
fn is_cjk_core(s: &[u8], i: usize) -> bool {
    i + 2 < s.len()
        && u16::from_be_bytes([s[i], s[i + 1]]).wrapping_sub(0xE4B8) <= (0xE9BD - 0xE4B8)
        && ((s[i + 1] ^ 0x80) | (s[i + 2] ^ 0x80)) < 0x40
}

/// Advance `e` past consecutive 3-byte `U+4E00..=U+9F7F` characters starting at `e` (which already
/// points to one).
#[inline(always)]
fn skip_cjk_core(s: &[u8], mut e: usize) -> usize {
    let n = s.len();
    e += 3;
    while e + 3 <= n && is_cjk_core(s, e) {
        e += 3;
    }
    e
}

/// Consecutive ASCII bytes ahead required inside `scalar_span` before immediately returning control
/// to a 64-byte SIMD or SWAR window loop. Checked in O(1) via lazy 8-byte SWAR words so embedded
/// newlines/numbers inside CJK stay scalar (failing on word 0) while long ASCII paragraphs in mixed
/// text resume SIMD immediately without spending 48 bytes in the scalar DFA.
const ASCII_RESUME_THRESHOLD: usize = 48;

const SWAR_HI: u64 = 0x8080_8080_8080_8080;
const SWAR_LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;

/// Checks whether `s[i..i + ASCII_RESUME_THRESHOLD]` is all ASCII (`< 0x80`).
/// Returns `Ok(())` if all 48 bytes are ASCII, or `Err(next_check)` pointing just past the first
/// 8-byte word containing a non-ASCII byte so callers never re-scan the same non-ASCII island.
#[inline(always)]
fn check_ascii_resume(s: &[u8], i: usize) -> Result<(), usize> {
    debug_assert!(i + ASCII_RESUME_THRESHOLD <= s.len());
    let ptr = s.as_ptr();
    let mut off = 0usize;
    while off < ASCII_RESUME_THRESHOLD {
        // SAFETY: `i + off + 8 <= i + ASCII_RESUME_THRESHOLD <= s.len()`.
        let w = unsafe { u64::from_le((ptr.add(i + off) as *const u64).read_unaligned()) };
        if (w & SWAR_HI) != 0 {
            return Err(i + off + 8);
        }
        off += 8;
    }
    Ok(())
}

/// Fast path for one or more consecutive common CJK punctuation chars (`。`, `，`, `）`, `《`, ...)
/// followed by EOF, `' '`, `[\r\n]+`, or (when length >= 2 chars) a core CJK run. Returns
/// `Some(end)` (absorbing any trailing `[\r\n]*`) when exact across all 4 patterns, else `None`.
#[inline(always)]
fn fast_cjk_punct_piece_end(s: &[u8], i: usize) -> Option<usize> {
    let n = s.len();
    let mut e = i + 3;
    while e + 3 <= n && is_common_cjk_punct(s, e) {
        e += 3;
    }
    if e >= n {
        return Some(e);
    }
    let next = s[e];
    if next == b'\n' || next == b'\r' {
        e += 1;
        while e < n && (s[e] == b'\n' || s[e] == b'\r') {
            e += 1;
        }
        return Some(e);
    }
    if next == b' ' || (e > i + 3 && is_cjk_core(s, e)) {
        return Some(e);
    }
    None
}

#[inline(always)]
fn emit_batched<F: PieceSink>(f: &mut F, a: usize, b: usize) {
    if f.flush_ready() {
        f.flush();
    }
    f.piece_window(a, b);
}

/// Whether `s[i..]` starts a valid 3-byte UTF-8 common CJK/general punctuation scalar that is
/// strictly in `[\p{P}\p{S}]` (`[^\s\p{L}\p{M}\p{N}]`), outside `\p{Han}` and DeepSeek's CJK/kana
/// segment (`U+3040..=U+30FF`, `U+4E00..=U+9FA5`). Exhaustively verified over all Unicode scalars
/// in `tests`.
#[inline(always)]
fn is_common_cjk_punct(s: &[u8], i: usize) -> bool {
    if i + 2 >= s.len() {
        return false;
    }
    let b0 = s[i];
    let b1 = s[i + 1];
    let b2 = s[i + 2];
    (b0 == 0xEF && b1 == 0xBC && (b2.wrapping_sub(0x81) < 15 || b2.wrapping_sub(0x9A) < 6))
        || (b0 == 0xE3 && b1 == 0x80 && (b2 == 0x81 || b2 == 0x82 || b2.wrapping_sub(0x88) < 10))
        || (b0 == 0xE2 && b1 == 0x80 && b2.wrapping_sub(0x98) < 8)
}

#[inline(always)]
fn fallback_lq<const SINGLE_DIGIT: bool>(s: &[u8], i: usize) -> usize {
    if SINGLE_DIGIT {
        crate::tables::qwen4_dfa::QWEN4.piece_at(s, i)
    } else {
        crate::llama3::piece_end(s, i)
    }
}

/// Scalar pieces from `pos` for Llama-3 (`SINGLE_DIGIT = false`) and Qwen4 (`SINGLE_DIGIT = true`):
/// stays in scalar mode across dense non-ASCII (fast-scanning core CJK runs and common CJK
/// punctuation prefixes) and short ASCII islands until `ASCII_RESUME_THRESHOLD` ASCII bytes
/// accumulate ahead of a 64-byte window.
#[inline(never)]
fn scalar_span_llama_or_qwen<const SINGLE_DIGIT: bool, F: PieceSink>(
    s: &[u8],
    pos: usize,
    f: &mut F,
) -> usize {
    let n = s.len();
    let mut i = pos;
    let mut no_resume_before = 0usize;
    while i < n {
        let b0 = s[i];
        if i > pos && i >= no_resume_before && i + 64 <= n && b0 < 0x80 && s[i + 1] < 0x80 {
            match check_ascii_resume(s, i) {
                Ok(()) => return i,
                Err(next) => no_resume_before = next,
            }
        }
        if b0 >= 0x80 {
            if is_cjk_core(s, i) {
                let e = skip_cjk_core(s, i);
                let end = if e >= n
                    || (s[e] < 0x80 && !s[e].is_ascii_alphabetic())
                    || is_common_cjk_punct(s, e)
                {
                    e
                } else {
                    fallback_lq::<SINGLE_DIGIT>(s, e - 3)
                };
                emit_batched(f, i, end);
                i = end;
                continue;
            }
            if is_common_cjk_punct(s, i) {
                if i + 3 < n && is_cjk_core(s, i + 3) {
                    let e = skip_cjk_core(s, i + 3);
                    let end = if e >= n
                        || (s[e] < 0x80 && !s[e].is_ascii_alphabetic())
                        || is_common_cjk_punct(s, e)
                    {
                        e
                    } else {
                        fallback_lq::<SINGLE_DIGIT>(s, e - 3)
                    };
                    emit_batched(f, i, end);
                    i = end;
                    continue;
                }
                if let Some(end) = fast_cjk_punct_piece_end(s, i) {
                    emit_batched(f, i, end);
                    i = end;
                    continue;
                }
            }
            let (l0, not_digit) = if SINGLE_DIGIT {
                let t = &crate::tables::qwen4_dfa::QWEN4;
                let (a0, l0) = t.atom_at(s, i);
                (l0, t.flags[a0 as usize] & crate::pretok::F_N == 0)
            } else {
                let (cp0, l0) = crate::pretok::decode_at(s, i);
                (
                    l0,
                    crate::llama3::class_of(cp0) & crate::tables::llama3_classes::CL_N == 0,
                )
            };
            if not_digit && i + l0 < n && is_cjk_core(s, i + l0) {
                let e = skip_cjk_core(s, i + l0);
                let end = if e >= n
                    || (s[e] < 0x80 && !s[e].is_ascii_alphabetic())
                    || is_common_cjk_punct(s, e)
                {
                    e
                } else {
                    fallback_lq::<SINGLE_DIGIT>(s, e - 3)
                };
                emit_batched(f, i, end);
                i = end;
                continue;
            }
            let e = fallback_lq::<SINGLE_DIGIT>(s, i);
            emit_batched(f, i, e);
            i = e;
            continue;
        }
        let e = fallback_lq::<SINGLE_DIGIT>(s, i);
        emit_batched(f, i, e);
        i = e;
    }
    i
}

/// Scalar pieces from `pos` for Kimi (`tables::kimi_dfa::KIMI`): `[\p{Han}]+` is alternative 1,
/// with dense non-ASCII fast-skip and common CJK punctuation separation.
#[inline(never)]
fn scalar_span_kimi<F: PieceSink>(s: &[u8], pos: usize, f: &mut F) -> usize {
    let t = &crate::tables::kimi_dfa::KIMI;
    let n = s.len();
    let mut i = pos;
    let mut no_resume_before = 0usize;
    while i < n {
        let b0 = s[i];
        if i > pos && i >= no_resume_before && i + 64 <= n && b0 < 0x80 && s[i + 1] < 0x80 {
            match check_ascii_resume(s, i) {
                Ok(()) => return i,
                Err(next) => no_resume_before = next,
            }
        }
        if b0 >= 0x80 {
            if is_cjk_core(s, i) {
                let mut e = skip_cjk_core(s, i);
                if e < n && s[e] >= 0x80 && !is_common_cjk_punct(s, e) {
                    while e < n && s[e] >= 0x80 {
                        let (a, l) = t.atom_at(s, e);
                        if t.flags[a as usize] & crate::pretok::F_SEG == 0 {
                            break;
                        }
                        e += l;
                    }
                }
                emit_batched(f, i, e);
                i = e;
                continue;
            }
            if is_common_cjk_punct(s, i) {
                if i + 3 < n && is_cjk_core(s, i + 3) {
                    emit_batched(f, i, i + 3);
                    i += 3;
                    continue;
                }
                if let Some(end) = fast_cjk_punct_piece_end(s, i) {
                    emit_batched(f, i, end);
                    i = end;
                    continue;
                }
            }
            let e = t.piece_at(s, i);
            emit_batched(f, i, e);
            i = e;
            continue;
        }
        let e = t.piece_at(s, i);
        emit_batched(f, i, e);
        i = e;
    }
    i
}

/// Scalar pieces from `pos` for DeepSeek V4.1 (`tables::deepseek_dfa::DEEPSEEK`): Split 2 isolates
/// `U+4E00..=U+9FA5` and Hiragana/Katakana (`F_SEG`), with dense non-ASCII fast-skip.
#[inline(never)]
fn scalar_span_deepseek<F: PieceSink>(s: &[u8], pos: usize, f: &mut F) -> usize {
    let t = &crate::tables::deepseek_dfa::DEEPSEEK;
    let n = s.len();
    let mut i = pos;
    let mut no_resume_before = 0usize;
    while i < n {
        let b0 = s[i];
        if i > pos
            && i >= no_resume_before
            && i + 64 <= n
            && !DeepSeekPat::is_scalar_start(b0)
            && s[i + 1] < 0x80
        {
            match check_ascii_resume(s, i) {
                Ok(()) => return i,
                Err(next) => no_resume_before = next,
            }
        }
        if b0 >= 0x80 {
            if is_cjk_core(s, i) {
                let e = skip_cjk_core(s, i);
                let end = if e >= n || s[e] < 0x80 || is_common_cjk_punct(s, e) {
                    e
                } else {
                    let (a, _) = t.atom_at(s, e);
                    if t.flags[a as usize] & crate::pretok::F_SEG != 0 {
                        t.piece_at(s, e - 3)
                    } else {
                        e
                    }
                };
                emit_batched(f, i, end);
                i = end;
                continue;
            }
            if is_common_cjk_punct(s, i) {
                if i + 3 < n && is_cjk_core(s, i + 3) {
                    emit_batched(f, i, i + 3);
                    i += 3;
                    continue;
                }
                if let Some(end) = fast_cjk_punct_piece_end(s, i) {
                    emit_batched(f, i, end);
                    i = end;
                    continue;
                }
            }
            let e = t.piece_at(s, i);
            emit_batched(f, i, e);
            i = e;
            continue;
        }
        let e = t.piece_at(s, i);
        emit_batched(f, i, e);
        i = e;
    }
    i
}

/// Bit i set where byte i of the 64-byte window at `p` has bit 5 set: lower case, for an ASCII
/// letter. Eight words, each byte's bit packed into one byte of the mask by one multiply.
#[inline(always)]
fn bit5_mask(p: *const u8) -> u64 {
    let mut m = 0u64;
    for w in 0..8 {
        // SAFETY: the caller passes a 64-byte window; each read is 8 bytes inside it.
        let word =
            u64::from_le_bytes(unsafe { std::ptr::read_unaligned(p.add(8 * w) as *const [u8; 8]) });
        let t = (word >> 5) & 0x0101_0101_0101_0101;
        m |= (t.wrapping_mul(0x0102_0408_1020_4080) >> 56) << (8 * w);
    }
    m
}

/// Kimi's pattern on ASCII (`kimi::KIMI_PATTERN_PARTS`), as `starts_llama_or_qwen` does the Llama-3
/// pattern. On ASCII the two differ in two ways, and the rest of the rules hold as they are:
/// - a letter run is two word forms, `[A-Z]*[a-z]+` and `[A-Z]+[a-z]*`, tried in that order, so a
///   piece also starts at an upper-case letter that follows a lower-case one (and nowhere else
///   inside a run: `HTTPServer` is one piece, `abcDEF` two);
/// - a contraction (`'s 't 're 've 'm 'll 'd`, any case) right after a letter piece ends that
///   piece, wherever the letters after it go (`it'sabc` is `it's` `abc`); there is no contraction
///   piece of its own, and an apostrophe after a contraction starts a piece.
///
/// `up` marks the upper-case letters.
#[inline(always)]
fn starts_kimi(m: &Masks, up: u64, known: u64, s: &[u8], pos: usize) -> (u64, u64) {
    let l = m.l & known;
    let up = up & known;
    let lo = l & !up;
    let n = m.n & known;
    let nl = m.nl & known;
    let wo = m.wo & known;
    let sp = m.sp & known;
    let w = wo | sp;
    let ws = w | nl;
    let p = known & !(l | n | ws);
    let pv = |x: u64| x << 1;

    // letters: run starts not taken as a prefix, and lower-to-upper case changes
    let ls = l & !pv(l);
    let pfx = ls & (pv(w) | (pv(p) & !(p << 2) & !(sp << 2)));
    let mut st = (ls & !pfx) | (up & pv(lo));
    // digits: run starts, then every third digit
    let mut dg = n & !pv(n);
    let n3 = n & (n << 1) & (n << 2);
    let mut nx = (dg << 3) & n3;
    while nx != 0 {
        dg |= nx;
        nx = (dg << 3) & n3 & !dg;
    }
    st |= dg;
    // punctuation runs
    let ps = p & !pv(p);
    st |= ps & !pv(sp);
    // whitespace runs; NL runs right after a P are absorbed by the P piece
    let absorbed = nl & !(nl.wrapping_add(nl & pv(p)));
    let wss = ws & !pv(ws);
    st |= (wss & !absorbed) | ((absorbed << 1) & w);
    st |= w & ((l | n | p) >> 1); // last W of a run before a non-space: \s+(?!\S) / prefix
    // first W after the last NL of a run: only if the W run ends at a non-NL
    let mut q = w & pv(nl);
    while q != 0 {
        let b = q.trailing_zeros();
        q &= q - 1;
        let end = b + (!(w >> b)).trailing_zeros();
        if end >= 64 || (nl >> end) & 1 == 0 {
            st |= 1 << b;
        }
    }
    // contractions after a letter piece, left to right
    let mut inside = 0u64;
    let mut after = 0usize;
    let mut c = m.ap & known & pv(l);
    while c != 0 {
        let b = c.trailing_zeros() as usize;
        c &= c - 1;
        if b == after {
            // the letter before is a contraction's: that piece has ended
            continue;
        }
        let i = pos + b;
        let c1 = s.get(i + 1).map_or(0, |&x| x | 0x20);
        let c2 = s.get(i + 2).map_or(0, |&x| x | 0x20);
        let k = if matches!(c1, b's' | b't' | b'm' | b'd') {
            2
        } else if (matches!(c1, b'r' | b'v') && c2 == b'e') || (c1 == b'l' && c2 == b'l') {
            3
        } else {
            0
        };
        if k == 0 {
            continue;
        }
        let end = b + k;
        let below = |x: usize| if x >= 64 { !0u64 } else { (1u64 << x) - 1 };
        inside |= below(end) & !below(b);
        if end < 64 {
            st |= 1 << end;
        }
        after = end;
    }
    st &= !inside;
    st |= 1;
    // hard boundaries: starts that exist whatever follows (not before an apostrophe: a contraction
    // may extend the piece)
    let hard = known
        & ((pv(l) & !l & !m.ap)
            | (up & pv(lo))
            | (pv(n) & !n)
            | (pv(nl) & !ws)
            | (pv(p) & (n | w)))
        & !1
        & st;
    (st, hard)
}

/// [`for_each_piece_simd`] for Kimi's pattern. Non-ASCII text and long runs go to the generated
/// DFA (`tables::kimi_dfa`), the scalar matcher for this pattern.
#[inline(always)]
pub fn for_each_piece_simd_kimi<F: PieceSink>(mode: Mode, s: &[u8], f: F) {
    run_mode::<EXTRA_BIT5, KimiPat, F>(mode, s, f);
}

/// Bit i set where byte i of the 64-byte window at `p` is an ASCII control byte
/// (`0x00..=0x1F` or `0x7F`, ignoring bit 7 which `Masks::hi` already captures).
#[inline(always)]
fn ctrl_mask(p: *const u8) -> u64 {
    let mut m = 0u64;
    for w in 0..8 {
        // SAFETY: the caller passes a 64-byte window; each read is 8 bytes inside it.
        let word =
            u64::from_le_bytes(unsafe { std::ptr::read_unaligned(p.add(8 * w) as *const [u8; 8]) });
        let v = word & 0x7F7F_7F7F_7F7F_7F7F;
        // For v_byte in 0..=0x7F:
        //   v_byte + 0x60 has bit 7 == 0 iff v_byte < 0x20 (no inter-byte carry: max 0xDF).
        //   v_byte + 0x01 has bit 7 == 1 iff v_byte == 0x7F (no inter-byte carry: max 0x80).
        let flags =
            (!(v + 0x6060_6060_6060_6060) | (v + 0x0101_0101_0101_0101)) & 0x8080_8080_8080_8080;
        if flags != 0 {
            let bits = (flags >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56;
            m |= bits << (8 * w);
        }
    }
    m
}

/// DeepSeek V4.1's three-Split cascade on printable ASCII + ASCII whitespace (`0x09..=0x0D`,
/// `0x20..=0x7E`; ASCII control bytes and non-ASCII bytes end `known` and fall back to the DFA).
///
/// Differences from Llama-3's `starts_llama_or_qwen`:
/// - no English contraction alternative (apostrophe is ordinary ASCII punctuation `P`);
/// - Split 1 (`\p{N}{1,3}`) isolates digit runs into their own cascade segments before Split 3 runs,
///   so `\s+(?!\S)` before a digit sees end-of-segment and does NOT give back its last whitespace
///   character (only `w & ((l | p) >> 1)` gives back, not `n`);
/// - every digit-chunk start `dg` is a Split-1 segment boundary, hence a hard boundary.
#[inline(always)]
fn starts_deepseek(m: &Masks, known: u64) -> (u64, u64) {
    let l = m.l & known;
    let n = m.n & known;
    let nl = m.nl & known;
    let wo = m.wo & known;
    let sp = m.sp & known;
    let w = wo | sp;
    let ws = w | nl;
    let p = known & !(l | n | ws);
    let pv = |x: u64| x << 1;

    // letters: run starts unless preceded by W (Alt 2 optional prefix) or lone P not after ' ' or P (Alt 1)
    let ls = l & !pv(l);
    let pfx = ls & (pv(w) | (pv(p) & !(p << 2) & !(sp << 2)));
    let mut st = ls & !pfx;
    // digits: Split 1 (\p{N}{1,3}) run starts, then every third digit
    let mut dg = n & !pv(n);
    let n3 = n & (n << 1) & (n << 2);
    let mut nx = (dg << 3) & n3;
    while nx != 0 {
        dg |= nx;
        nx = (dg << 3) & n3 & !dg;
    }
    st |= dg;
    // punctuation/symbol runs (Alt 3 ` ?[\p{P}\p{S}]+[\r\n]*` or Alt 1 `P[A-Za-z]+`)
    let ps = p & !pv(p);
    st |= ps & !pv(sp);
    // whitespace runs; NL runs immediately after P are absorbed by Alt 3's `[\r\n]*`
    let absorbed = nl & !(nl.wrapping_add(nl & pv(p)));
    let wss = ws & !pv(ws);
    st |= (wss & !absorbed) | ((absorbed << 1) & w);
    // `\s+(?!\S)` give-back: before L or P only (N is a Split-1 segment boundary)
    st |= w & ((l | p) >> 1);
    // first W after the last NL of a run: only if the W run ends at a non-NL
    let mut q = w & pv(nl);
    while q != 0 {
        let b = q.trailing_zeros();
        q &= q - 1;
        let end = b + (!(w >> b)).trailing_zeros();
        if end >= 64 || (nl >> end) & 1 == 0 {
            st |= 1 << b;
        }
    }
    st |= 1;
    // hard boundaries: starts that exist and whose preceding pieces are fixed whatever follows
    let hard = known & ((pv(l) & !l) | (pv(n) & !n) | dg | (pv(nl) & !ws) | (pv(p) & (n | w))) & !1;
    debug_assert_eq!(hard & !st, 0, "hard boundary not a start");
    (st, hard)
}

/// [`for_each_piece_simd`] for DeepSeek V4.1's pattern. Non-ASCII text, ASCII control bytes, and
/// long runs go to the generated DFA (`tables::deepseek_dfa`).
#[inline(always)]
pub fn for_each_piece_simd_deepseek<F: PieceSink>(mode: Mode, s: &[u8], f: F) {
    run_mode::<EXTRA_CTRL, DeepSeekPat, F>(mode, s, f);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tables_match_ascii_spec() {
        for b in 0u8..128 {
            let c = nib_class(b);
            assert!(c.count_ones() <= 1, "{b}");
            assert_eq!(c & (B_LX | B_LY) != 0, b.is_ascii_alphabetic(), "{b}");
            assert_eq!(c & B_N != 0, b.is_ascii_digit(), "{b}");
            assert_eq!(c & B_NL != 0, b == b'\n' || b == b'\r', "{b}");
            assert_eq!(c & B_WO != 0, b == 9 || b == 11 || b == 12, "{b}");
            assert_eq!(c & B_SP != 0, b == b' ', "{b}");
            assert_eq!(c & B_AP != 0, b == b'\'', "{b}");
        }
    }

    #[test]
    fn bit5_mask_marks_bit_5_of_each_byte() {
        let mut w = [0u8; 64];
        let mut state = 7u64;
        for _ in 0..200 {
            for b in w.iter_mut() {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                *b = (state >> 56) as u8;
            }
            let want = w
                .iter()
                .enumerate()
                .fold(0u64, |m, (i, &b)| m | (u64::from(b >> 5 & 1) << i));
            assert_eq!(super::bit5_mask(w.as_ptr()), want);
        }
    }

    /// Kimi's SIMD front end splits text as the generated DFA does, on every mode this CPU runs,
    /// on random text dense in what its rules turn on: case changes, contractions, apostrophes,
    /// digits, whitespace runs, punctuation, and non-ASCII that goes to the DFA mid-window.
    #[test]
    fn kimi_front_end_splits_like_the_dfa() {
        let pool: [&str; 30] = [
            "a",
            "z",
            "A",
            "Z",
            "abc",
            "ABC",
            "Ab",
            "aB",
            "HTTPServer",
            "'",
            "'s",
            "'S",
            "'re",
            "'Ll",
            "'d",
            "'x",
            "1",
            "123",
            "4567",
            " ",
            "  ",
            "\t",
            "\n",
            "\r\n",
            ".",
            "!?",
            "-",
            "é",
            "水",
            "🌊",
        ];
        let dfa = &crate::tables::kimi_dfa::KIMI;
        let mut state = 11u64;
        let mut next = |n: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % n
        };
        for case in 0..20_000 {
            let len = next(120);
            let text: String = (0..len).map(|_| pool[next(pool.len())]).collect();
            let s = text.as_bytes();
            let mut want = vec![];
            dfa.for_each_piece(s, |a, b| want.push((a, b)));
            for mode in Mode::all().into_iter().filter(|m| m.supported()) {
                let mut got = vec![];
                super::for_each_piece_simd_kimi(mode, s, |a: usize, b: usize| got.push((a, b)));
                assert_eq!(got, want, "case {case} {mode:?}: {text:?}");
            }
        }
    }

    /// DeepSeek V4.1's SIMD front end splits text as the generated DFA does, on every mode this
    /// CPU runs, on random text dense in digits, whitespace before digits vs letters/punctuation,
    /// lone vs multi-char punctuation before letters, newlines after punctuation, ASCII control
    /// bytes (gaps & prefixes), and non-ASCII text (CJK, combining marks, emoji).
    #[test]
    fn deepseek_front_end_splits_like_the_dfa() {
        let pool: [&str; 36] = [
            "a",
            "z",
            "A",
            "Z",
            "abc",
            "HTTPServer",
            "'",
            "'s",
            ":",
            "::",
            " :",
            ".",
            "!?",
            "-",
            "_",
            "/",
            "<",
            ">",
            "0",
            "12",
            "123",
            "4567890",
            " ",
            "  ",
            "   ",
            "\t",
            "\x0b",
            "\x0c",
            "\n",
            "\r\n",
            "\x00",
            "\x01",
            "\x7f",
            "é",
            "e\u{0301}",
            "中文あア🌊",
        ];
        let dfa = &crate::tables::deepseek_dfa::DEEPSEEK;
        let mut state = 29u64;
        let mut next = |n: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % n
        };
        for case in 0..30_000 {
            let len = next(140);
            let text: String = (0..len).map(|_| pool[next(pool.len())]).collect();
            let s = text.as_bytes();
            let mut want = vec![];
            dfa.for_each_piece(s, |a, b| want.push((a, b)));
            for mode in Mode::all().into_iter().filter(|m| m.supported()) {
                let mut got = vec![];
                super::for_each_piece_simd_deepseek(mode, s, |a: usize, b: usize| got.push((a, b)));
                assert_eq!(got, want, "case {case} {mode:?}: {text:?}");
            }
        }
    }

    fn classify_mode<const EXTRA: u8>(mode: Mode, w: &[u8; 64]) -> (Masks, u64) {
        let p = w.as_ptr();
        match mode {
            Mode::Scalar => classify_swar64::<EXTRA>(w),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: callers only pass modes where `mode.supported()` is true, and `w` is 64 B.
            Mode::Sse128 => unsafe { Sse128Ctx::new().classify::<EXTRA>(p) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: callers only pass modes where `mode.supported()` is true, and `w` is 64 B.
            Mode::Avx2 => unsafe { Avx2Ctx::new().classify::<EXTRA>(p) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: callers only pass modes where `mode.supported()` is true, and `w` is 64 B.
            Mode::Avx512 => unsafe { Avx512Ctx::new().classify::<EXTRA>(p) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: callers only pass modes where `mode.supported()` is true, and `w` is 64 B.
            Mode::Neon => unsafe { NeonCtx::new().classify::<EXTRA>(p) },
            #[cfg(target_arch = "riscv64")]
            // SAFETY: callers only pass modes where `mode.supported()` is true, and `w` is 64 B.
            Mode::Rvv => unsafe { rvv_attach_extra::<EXTRA>(classify_rvv(p), p) },
            _ => classify_portable_extra::<EXTRA>(p),
        }
    }

    /// Qwen4/Qwen3.5/3.6/3.8 SIMD front end matches `tables::qwen4_dfa::QWEN4` on every ASCII class
    /// immediately preceding combining marks (`\p{M}`), contractions, single-digit runs, whitespace
    /// runs, punctuation, and 30,000 dense random strings in every supported mode.
    #[test]
    fn qwen4_front_end_splits_like_the_dfa() {
        let dfa = &crate::tables::qwen4_dfa::QWEN4;
        let modes: Vec<Mode> = Mode::all().into_iter().filter(|m| m.supported()).collect();

        // Exhaustive ASCII class immediately before combining marks `\p{M}` and case-fold `ſ`.
        let marks = ["\u{0301}", "\u{0308}", "\u{0316}\u{0301}", "\u{20dd}", "ſ"];
        let prefixes = [
            "", "a", "ab", " ", "  ", "\t", "\n", "\r\n", "1", "12", "!", "!!", " !", "'", "'s",
            "'r", "'re", "a's", "a'r", "a!", "a ", "1!", "1 ", "! ", "x1", "x's!", "x  ", "\n ",
            "\n!", " 's",
        ];
        for pfx in prefixes {
            for mk in marks {
                for tail in ["", "x", "1", " ", "\u{0301}"] {
                    let text = format!("{pfx}{mk}{tail}");
                    let s = text.as_bytes();
                    let mut want = vec![];
                    dfa.for_each_piece(s, |a, b| want.push((a, b)));
                    for &mode in &modes {
                        let mut got = vec![];
                        super::for_each_piece_simd_qwen4(mode, s, |a: usize, b: usize| {
                            got.push((a, b))
                        });
                        assert_eq!(got, want, "edge {mode:?}: {text:?}");
                    }
                }
            }
        }

        let pool: [&str; 36] = [
            "a",
            "z",
            "A",
            "Z",
            "abc",
            "'",
            "'s",
            "'S",
            "'re",
            "'ve",
            "'ll",
            "'m",
            "'d",
            "'x",
            "0",
            "1",
            "12",
            "12345",
            " ",
            "  ",
            "\t",
            "\x0b",
            "\x0c",
            "\n",
            "\r\n",
            ".",
            "!?",
            "-",
            "\x00",
            "\x7f",
            "é",
            "e\u{0301}",
            "\u{0301}",
            "\u{20dd}",
            "ſ",
            "水🌊",
        ];
        let mut state = 41u64;
        let mut next = |n: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % n
        };
        for case in 0..30_000 {
            let len = next(140);
            let text: String = (0..len).map(|_| pool[next(pool.len())]).collect();
            let s = text.as_bytes();
            let mut want = vec![];
            dfa.for_each_piece(s, |a, b| want.push((a, b)));
            for &mode in &modes {
                let mut got = vec![];
                super::for_each_piece_simd_qwen4(mode, s, |a: usize, b: usize| got.push((a, b)));
                assert_eq!(got, want, "case {case} {mode:?}: {text:?}");
            }
        }
    }

    /// Reference bit-order check for the AArch64 NEON `vld4q_u8` + `vbslq_u8` + `vshrn_n_u16::<4>`
    /// 64-byte mask packer (verified on every architecture, including x86_64).
    #[test]
    fn neon_pack4_bit_order_matches_reference() {
        let pack_sim = |bytes: &[bool; 64]| -> u64 {
            let mut m = [[0u8; 16]; 4];
            for i in 0..16 {
                for lane in 0..4 {
                    m[lane][i] = if bytes[4 * i + lane] { 0xFF } else { 0x00 };
                }
            }
            let mut t0123 = [0u8; 16];
            for i in 0..16 {
                let t01 = (m[0][i] & 0x55) | (m[1][i] & !0x55);
                let t23 = (m[2][i] & 0x55) | (m[3][i] & !0x55);
                t0123[i] = (t01 & 0x33) | (t23 & !0x33);
            }
            let mut out = [0u8; 8];
            for k in 0..8 {
                let u = u16::from_le_bytes([t0123[2 * k], t0123[2 * k + 1]]);
                out[k] = (u >> 4) as u8;
            }
            u64::from_le_bytes(out)
        };
        for bit in 0..64 {
            let mut b = [false; 64];
            b[bit] = true;
            assert_eq!(pack_sim(&b), 1u64 << bit, "bit {bit}");
        }
        let mut x = 0x1234_5678_9abc_def1u64;
        for _ in 0..1_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let mut b = [false; 64];
            for (i, slot) in b.iter_mut().enumerate() {
                *slot = (x >> i) & 1 != 0;
            }
            assert_eq!(pack_sim(&b), x);
        }
    }

    /// Exhaustive cross-architecture verification of `NeonCtx`'s exact classification algorithm:
    /// `NEON_LO_TAB`/`NEON_HI_TAB` (with `B_HI` folded into bit 7 without altering shared
    /// `LO_TAB`/`HI_TAB`), `vld4q_u8` de-interleaving, `present`-gated `n`/`wo`/`nl`/`ap`/`hi`,
    /// and `pack4` bit packing across all 256 byte values, all 64 positions, all 3 `EXTRA` modes,
    /// and 5,000 dense random windows.
    #[test]
    fn neon_classify_logic_matches_portable_reference() {
        // Confirm shared `LO_TAB`/`HI_TAB` still have bit 7 == 0 (required by x86 `c << 1`).
        for i in 0..16 {
            assert_eq!(LO_TAB[i] & 0x80, 0, "LO_TAB[{i}] bit 7 must stay 0");
            assert_eq!(HI_TAB[i] & 0x80, 0, "HI_TAB[{i}] bit 7 must stay 0");
        }
        for b in 0u8..=255 {
            let nc = NEON_LO_TAB[(b & 0x0F) as usize] & NEON_HI_TAB[(b >> 4) as usize];
            if b >= 0x80 {
                assert_eq!(nc, B_HI, "NEON class for non-ASCII 0x{b:02X}");
            } else {
                assert_eq!(nc, nib_class(b), "NEON class for ASCII 0x{b:02X}");
            }
        }

        let pack4_sim = |m: [[u8; 16]; 4]| -> u64 {
            let mut t0123 = [0u8; 16];
            for i in 0..16 {
                let t01 = (m[0][i] & 0x55) | (m[1][i] & !0x55);
                let t23 = (m[2][i] & 0x55) | (m[3][i] & !0x55);
                t0123[i] = (t01 & 0x33) | (t23 & !0x33);
            }
            let mut out = [0u8; 8];
            for k in 0..8 {
                let u = u16::from_le_bytes([t0123[2 * k], t0123[2 * k + 1]]);
                out[k] = (u >> 4) as u8;
            }
            u64::from_le_bytes(out)
        };
        let mask_bit_sim = |x: &[[u8; 16]; 4], bit: u8| -> u64 {
            let mut m = [[0u8; 16]; 4];
            for lane in 0..4 {
                for i in 0..16 {
                    m[lane][i] = if x[lane][i] & bit != 0 { 0xFF } else { 0 };
                }
            }
            pack4_sim(m)
        };
        let neon_sim = |w: &[u8; 64], extra_mode: u8| -> (Masks, u64) {
            let mut v = [[0u8; 16]; 4];
            let mut c = [[0u8; 16]; 4];
            let mut present = 0u8;
            for i in 0..16 {
                for lane in 0..4 {
                    let b = w[4 * i + lane];
                    v[lane][i] = b;
                    let cls = NEON_LO_TAB[(b & 0x0F) as usize] & NEON_HI_TAB[(b >> 4) as usize];
                    c[lane][i] = cls;
                    present |= cls;
                }
            }
            let l = mask_bit_sim(&c, B_LX | B_LY);
            let n = if present & B_N != 0 {
                mask_bit_sim(&c, B_N)
            } else {
                0
            };
            let wo = if present & B_WO != 0 {
                mask_bit_sim(&c, B_WO)
            } else {
                0
            };
            let nl = if present & B_NL != 0 {
                mask_bit_sim(&c, B_NL)
            } else {
                0
            };
            let mut sp_v = [[0u8; 16]; 4];
            for lane in 0..4 {
                for i in 0..16 {
                    sp_v[lane][i] = if v[lane][i] == 0x20 { 0xFF } else { 0 };
                }
            }
            let sp = pack4_sim(sp_v);
            let (ap, hi, extra) = if extra_mode == EXTRA_CTRL {
                let mut np_v = [[0u8; 16]; 4];
                for lane in 0..4 {
                    for i in 0..16 {
                        np_v[lane][i] = if v[lane][i].wrapping_sub(0x20) >= 0x5F {
                            0xFF
                        } else {
                            0
                        };
                    }
                }
                (0, 0, pack4_sim(np_v))
            } else {
                let ap = if present & B_AP != 0 {
                    let mut ap_v = [[0u8; 16]; 4];
                    for lane in 0..4 {
                        for i in 0..16 {
                            ap_v[lane][i] = if v[lane][i] == b'\'' { 0xFF } else { 0 };
                        }
                    }
                    pack4_sim(ap_v)
                } else {
                    0
                };
                let hi = if present & B_HI != 0 {
                    mask_bit_sim(&v, B_HI)
                } else {
                    0
                };
                let b5 = if extra_mode == EXTRA_BIT5 {
                    mask_bit_sim(&v, 0x20)
                } else {
                    0
                };
                (ap, hi, b5)
            };
            (
                Masks {
                    l,
                    n,
                    wo,
                    nl,
                    sp,
                    ap,
                    hi,
                },
                extra,
            )
        };

        for b in 0u8..=255 {
            for at in [0usize, 1, 2, 3, 15, 31, 63] {
                let mut w = [b'a'; 64];
                w[at] = b;
                assert_eq!(
                    neon_sim(&w, EXTRA_NONE),
                    classify_portable_extra::<EXTRA_NONE>(w.as_ptr())
                );
                assert_eq!(
                    neon_sim(&w, EXTRA_BIT5),
                    classify_portable_extra::<EXTRA_BIT5>(w.as_ptr())
                );
                assert_eq!(
                    neon_sim(&w, EXTRA_CTRL),
                    classify_portable_extra::<EXTRA_CTRL>(w.as_ptr())
                );
            }
            let w = [b; 64];
            assert_eq!(
                neon_sim(&w, EXTRA_NONE),
                classify_portable_extra::<EXTRA_NONE>(w.as_ptr())
            );
            assert_eq!(
                neon_sim(&w, EXTRA_BIT5),
                classify_portable_extra::<EXTRA_BIT5>(w.as_ptr())
            );
            assert_eq!(
                neon_sim(&w, EXTRA_CTRL),
                classify_portable_extra::<EXTRA_CTRL>(w.as_ptr())
            );
        }
        let edges = b"aAzZ09 \t\n\r\x0b\x0c'@`[{/:!~\x7f\x80\xbf\xc3\xa9\xe4\xb8\xad\xff";
        let mut x = 0x517c_c1b7_2722_0a95u64;
        for _ in 0..5_000 {
            let mut w = [0u8; 64];
            for byte in &mut w {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *byte = if x & 3 == 0 {
                    (x >> 8) as u8
                } else {
                    edges[(x >> 16) as usize % edges.len()]
                };
            }
            assert_eq!(
                neon_sim(&w, EXTRA_NONE),
                classify_portable_extra::<EXTRA_NONE>(w.as_ptr())
            );
            assert_eq!(
                neon_sim(&w, EXTRA_BIT5),
                classify_portable_extra::<EXTRA_BIT5>(w.as_ptr())
            );
            assert_eq!(
                neon_sim(&w, EXTRA_CTRL),
                classify_portable_extra::<EXTRA_CTRL>(w.as_ptr())
            );
        }
    }

    /// Exhaustive proof over all 1,112,064 Unicode scalars that `is_cjk_core` matches exactly
    /// `U+4E00..=U+9F7F`, that every matched scalar is `\p{L}` (all 4 patterns) and `F_SEG`
    /// (Kimi & DeepSeek), and that every non-ASCII scalar immediately before or after a core CJK
    /// run splits identically to the reference DFA across all 4 patterns.
    #[test]
    fn cjk_core_fast_path_matches_all_four_patterns_for_all_unicode_scalars() {
        let llama = &crate::tables::llama3_dfa::LLAMA3;
        let qwen4 = &crate::tables::qwen4_dfa::QWEN4;
        let kimi = &crate::tables::kimi_dfa::KIMI;
        let dsv = &crate::tables::deepseek_dfa::DEEPSEEK;
        let modes = [Mode::best(), Mode::Scalar];
        let mut buf = [0u8; 4];
        for cp in 0u32..0x110000 {
            let Some(c) = char::from_u32(cp) else {
                continue;
            };
            let enc = c.encode_utf8(&mut buf).as_bytes();
            let core = super::is_cjk_core(enc, 0);
            assert_eq!(core, (0x4E00..=0x9F7F).contains(&cp), "U+{cp:04X}");
            if core {
                assert_ne!(
                    crate::llama3::class_of(cp) & crate::tables::llama3_classes::CL_L,
                    0,
                    "llama3 class U+{cp:04X}"
                );
                assert_ne!(
                    qwen4.flags[qwen4.atom_cp(cp) as usize] & crate::pretok::F_L,
                    0,
                    "qwen4 F_L U+{cp:04X}"
                );
                assert_ne!(
                    kimi.flags[kimi.atom_cp(cp) as usize] & crate::pretok::F_SEG,
                    0,
                    "kimi F_SEG U+{cp:04X}"
                );
                assert_ne!(
                    dsv.flags[dsv.atom_cp(cp) as usize] & crate::pretok::F_SEG,
                    0,
                    "dsv F_SEG U+{cp:04X}"
                );
                assert_ne!(
                    dsv.flags[dsv.atom_cp(cp) as usize] & crate::pretok::F_L,
                    0,
                    "dsv F_L U+{cp:04X}"
                );
            }
            if super::is_common_cjk_punct(enc, 0) {
                assert_eq!(enc.len(), 3, "common_cjk_punct len U+{cp:04X}");
                assert_eq!(
                    crate::llama3::class_of(cp)
                        & (crate::tables::llama3_classes::CL_L
                            | crate::tables::llama3_classes::CL_N
                            | crate::tables::llama3_classes::CL_S),
                    0,
                    "llama3 punct U+{cp:04X}"
                );
                assert_eq!(
                    qwen4.flags[qwen4.atom_cp(cp) as usize]
                        & (crate::pretok::F_L | crate::pretok::F_N | crate::pretok::F_WS),
                    0,
                    "qwen4 punct U+{cp:04X}"
                );
                assert_eq!(
                    qwen4.piece_at(format!("a{c}").as_bytes(), 0),
                    1,
                    "qwen4 must not attach U+{cp:04X} as \\p{{M}}"
                );
                assert_eq!(
                    kimi.flags[kimi.atom_cp(cp) as usize]
                        & (crate::pretok::F_L
                            | crate::pretok::F_N
                            | crate::pretok::F_WS
                            | crate::pretok::F_SEG),
                    0,
                    "kimi punct U+{cp:04X}"
                );
                assert_eq!(
                    kimi.piece_at(format!("a{c}").as_bytes(), 0),
                    1,
                    "kimi must not attach U+{cp:04X} to letters"
                );
                assert_eq!(
                    dsv.flags[dsv.atom_cp(cp) as usize]
                        & (crate::pretok::F_L
                            | crate::pretok::F_N
                            | crate::pretok::F_WS
                            | crate::pretok::F_SEG),
                    0,
                    "dsv punct U+{cp:04X}"
                );
                assert_eq!(
                    dsv.piece_at(format!(" {c}").as_bytes(), 0),
                    4,
                    "dsv must classify U+{cp:04X} as [\\p{{P}}\\p{{S}}]"
                );
            }
            if cp >= 0x80 {
                // Verify prefix and suffix adjacency with core CJK for every non-ASCII scalar.
                let s = format!("{c}中文{c}。");
                let b = s.as_bytes();
                for (name, dfa) in [
                    ("llama3", llama),
                    ("qwen4", qwen4),
                    ("kimi", kimi),
                    ("dsv", dsv),
                ] {
                    let mut want = vec![];
                    dfa.for_each_piece(b, |x, y| want.push((x, y)));
                    for mode in modes {
                        let mut got = vec![];
                        match name {
                            "llama3" => {
                                super::for_each_piece_simd(mode, b, |x, y| got.push((x, y)))
                            }
                            "qwen4" => {
                                super::for_each_piece_simd_qwen4(mode, b, |x, y| got.push((x, y)))
                            }
                            "kimi" => {
                                super::for_each_piece_simd_kimi(mode, b, |x, y| got.push((x, y)))
                            }
                            "dsv" => super::for_each_piece_simd_deepseek(mode, b, |x, y| {
                                got.push((x, y))
                            }),
                            _ => unreachable!(),
                        }
                        assert_eq!(got, want, "{name} {mode:?} U+{cp:04X}: {s:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_utf8_cjk_prefixes_match_reference_without_panicking() {
        // Truncated 2-byte sequences are rejected directly by `is_cjk_core` without over-reading.
        assert!(!super::is_cjk_core(&[0xE4, 0xB8], 0));
        assert!(!super::is_cjk_core(&[0xE4, 0xB8, 0x80, 0xE4, 0xB8], 3));
        assert!(!super::is_cjk_core(&[0xEF, 0xBC, 0x8C, 0xE4, 0xB8], 3));

        assert!(!super::is_common_cjk_punct(&[0xEF, 0xBC], 0));
        assert!(!super::is_common_cjk_punct(&[0xE3, 0x80], 0));
        assert!(!super::is_common_cjk_punct(&[0xE2, 0x80], 0));

        // 3-byte sequences with non-continuation trailing bytes fall back to the reference DFA and
        // behave identically to it across all four patterns.
        let cases: &[&[u8]] = &[
            &[0xE5, 0x00, b'a'],
            &[0xE4, 0xB8, b'a'],
            &[0xE9, 0xBD, 0xFF],
            &[0xE5, 0x80, 0x80, 0xE5, 0x00, 0x80],
        ];
        for mode in [Mode::best(), Mode::Scalar] {
            for &b in cases {
                for (name, dfa) in [
                    ("llama3", &crate::tables::llama3_dfa::LLAMA3),
                    ("qwen4", &crate::tables::qwen4_dfa::QWEN4),
                    ("kimi", &crate::tables::kimi_dfa::KIMI),
                    ("dsv", &crate::tables::deepseek_dfa::DEEPSEEK),
                ] {
                    let mut want = vec![];
                    dfa.for_each_piece(b, |x, y| want.push((x, y)));
                    let mut got = vec![];
                    match name {
                        "llama3" => super::for_each_piece_simd(mode, b, |x, y| got.push((x, y))),
                        "qwen4" => {
                            super::for_each_piece_simd_qwen4(mode, b, |x, y| got.push((x, y)))
                        }
                        "kimi" => super::for_each_piece_simd_kimi(mode, b, |x, y| got.push((x, y))),
                        "dsv" => {
                            super::for_each_piece_simd_deepseek(mode, b, |x, y| got.push((x, y)))
                        }
                        _ => unreachable!(),
                    }
                    assert_eq!(got, want, "{name} {mode:?} invalid utf8: {b:02x?}");
                }
            }
        }
    }

    /// Every mode this CPU runs classifies every window exactly like the portable reference: each
    /// byte value at each of the 64 positions, each value filling a window, and random windows
    /// weighted towards the class boundaries.
    #[test]
    fn every_mode_classifies_like_the_portable_reference() {
        let mut windows = Vec::new();
        for b in 0..=255u8 {
            for at in 0..64 {
                let mut w = [b'a'; 64];
                w[at] = b;
                windows.push(w);
            }
            windows.push([b; 64]);
        }
        let edges = b"aAzZ09 \t\n\r\x0b\x0c'@`[{/:!~\x7f\x80\xbf\xc3\xa9\xe4\xb8\xad\xff";
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..20_000 {
            let mut w = [0u8; 64];
            for byte in &mut w {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *byte = if x & 3 == 0 {
                    (x >> 8) as u8
                } else {
                    edges[(x >> 16) as usize % edges.len()]
                };
            }
            windows.push(w);
        }
        let modes: Vec<Mode> = Mode::all().into_iter().filter(|m| m.supported()).collect();
        assert!(modes.contains(&Mode::best()), "{modes:?}");
        for mode in modes {
            for w in &windows {
                assert_eq!(
                    classify_mode::<EXTRA_NONE>(mode, w),
                    classify_portable_extra::<EXTRA_NONE>(w.as_ptr()),
                    "EXTRA_NONE {mode:?} {w:?}"
                );
                assert_eq!(
                    classify_mode::<EXTRA_BIT5>(mode, w),
                    classify_portable_extra::<EXTRA_BIT5>(w.as_ptr()),
                    "EXTRA_BIT5 {mode:?} {w:?}"
                );
                assert_eq!(
                    classify_mode::<EXTRA_CTRL>(mode, w),
                    classify_portable_extra::<EXTRA_CTRL>(w.as_ptr()),
                    "EXTRA_CTRL {mode:?} {w:?}"
                );
            }
        }
    }

    /// Miri-friendly focused check exercising the pure-scalar SWAR classifier (`classify_swar64`),
    /// `run_swar`, and `scalar_span_*` across contractions, digits, spaces, control bytes,
    /// combining marks, CJK punctuation, emoji, and 64B boundaries.
    #[test]
    fn pure_scalar_swar_and_run_scanners_match_dfa() {
        let long_runs = format!("{}!{}中{}!", "a".repeat(70), " ".repeat(70), "1".repeat(70));
        let samples: [&str; 9] = [
            "",
            "a",
            " ",
            "\n",
            "The quick brown fox jumps over the lazy dog, don't you think? HTTPServer camelCase 1234567890!",
            "def f(x):\n    return {\"a\": 1, \"b\": \"don't\"}\r\n  \t  123   456\n\n",
            "水的沸点是一百摄氏度。今天天气怎么样？2026年 (注) 汉字，汉字！\n中文与English混合，再接一段超过四十八个字节的纯ASCII英文段落The quick brown fox jumps over the lazy dog again!",
            "cafe\u{0301} 'ſ 're 've 'll 'd 'm 's 't  \x00\x01\x7f  \u{3000}😀🌊  ...  ",
            &long_runs,
        ];
        for s in samples {
            let b = s.as_bytes();
            let mut want = Vec::new();
            let mut got = Vec::new();

            crate::tables::llama3_dfa::LLAMA3.for_each_piece(b, |x, y| want.push((x, y)));
            super::for_each_piece_simd(Mode::Scalar, b, |x, y| got.push((x, y)));
            assert_eq!(got, want, "llama3 swar: {s:?}");

            want.clear();
            got.clear();
            crate::tables::qwen4_dfa::QWEN4.for_each_piece(b, |x, y| want.push((x, y)));
            super::for_each_piece_simd_qwen4(Mode::Scalar, b, |x, y| got.push((x, y)));
            assert_eq!(got, want, "qwen4 swar: {s:?}");

            want.clear();
            got.clear();
            crate::tables::deepseek_dfa::DEEPSEEK.for_each_piece(b, |x, y| want.push((x, y)));
            super::for_each_piece_simd_deepseek(Mode::Scalar, b, |x, y| got.push((x, y)));
            assert_eq!(got, want, "deepseek swar: {s:?}");

            want.clear();
            got.clear();
            crate::tables::kimi_dfa::KIMI.for_each_piece(b, |x, y| want.push((x, y)));
            super::for_each_piece_simd_kimi(Mode::Scalar, b, |x, y| got.push((x, y)));
            assert_eq!(got, want, "kimi swar: {s:?}");
        }

        // Verify classify_swar64 directly against classify_portable_extra on ASCII & mixed windows.
        for w in [
            [b'a'; 64],
            [0x7F; 64],
            [0x00; 64],
            *b"The quick brown fox, don't 12345\t\x0b\x0c\r\n  HTTPServer! {}[]\"':;<>/~?",
            *b"ASCII prefix then \xe4\xb8\xad\xe6\x96\x87\xe3\x80\x82 and trailing ASCII 9876543210!   \n\x7f\x00",
        ] {
            assert_eq!(
                super::classify_swar64::<EXTRA_NONE>(&w),
                classify_portable_extra::<EXTRA_NONE>(w.as_ptr())
            );
            assert_eq!(
                super::classify_swar64::<EXTRA_BIT5>(&w),
                classify_portable_extra::<EXTRA_BIT5>(w.as_ptr())
            );
            assert_eq!(
                super::classify_swar64::<EXTRA_CTRL>(&w),
                classify_portable_extra::<EXTRA_CTRL>(w.as_ptr())
            );
            // Verify Kimi's lean `EXACT_BIT5 = false` classifier yields exact uppercase letters
            // (`m.l & !extra`) with and without apostrophes/contractions/uppercase letters.
            let (m_kimi, b5_kimi) = super::classify_swar64_inner::<EXTRA_BIT5, false>(&w);
            let (m_ref, b5_ref) = classify_portable_extra::<EXTRA_BIT5>(w.as_ptr());
            assert_eq!(m_kimi, m_ref);
            assert_eq!(m_kimi.l & !b5_kimi, m_ref.l & !b5_ref);
        }
        // Contractions and all-lowercase window (exercises zero-uppercase fast path in Kimi).
        for text in [
            "the quick brown fox jumps over the lazy dog and runs away fast! ",
            "it's i've you'll we're he'd i'm don't 'S 'T 'RE 'VE 'M 'LL 'D ! ",
            "camelCase HTTPServer abcDEF don't 's't're've'm'll'd 'S'T'RE 123 ",
        ] {
            let b = text.as_bytes();
            let w: &[u8; 64] = b.try_into().unwrap();
            let (m_kimi, b5_kimi) = super::classify_swar64_inner::<EXTRA_BIT5, false>(w);
            let (m_ref, b5_ref) = classify_portable_extra::<EXTRA_BIT5>(w.as_ptr());
            assert_eq!(m_kimi, m_ref);
            assert_eq!(m_kimi.l & !b5_kimi, m_ref.l & !b5_ref);
            let mut want = Vec::new();
            let mut got = Vec::new();
            crate::tables::kimi_dfa::KIMI.for_each_piece(b, |x, y| want.push((x, y)));
            super::for_each_piece_simd_kimi(Mode::Scalar, b, |x, y| got.push((x, y)));
            assert_eq!(got, want, "kimi scalar contractions: {text:?}");
            want.clear();
            got.clear();
            crate::tables::llama3_dfa::LLAMA3.for_each_piece(b, |x, y| want.push((x, y)));
            super::for_each_piece_simd(Mode::Scalar, b, |x, y| got.push((x, y)));
            assert_eq!(got, want, "llama3 scalar contractions: {text:?}");
            want.clear();
            got.clear();
            crate::tables::qwen4_dfa::QWEN4.for_each_piece(b, |x, y| want.push((x, y)));
            super::for_each_piece_simd_qwen4(Mode::Scalar, b, |x, y| got.push((x, y)));
            assert_eq!(got, want, "qwen4 scalar contractions: {text:?}");
        }
    }
}
