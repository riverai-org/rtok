//! Pre-tokenizers.
//!
//! **Generic atom DFA** (the portable scalar path for every model). Each pattern is compiled offline by
//! `tools/gen.rs` into:
//! - a code point → *atom* map (ASCII table + two-level table over 256-cp blocks), generated from the
//!   reference engine's Unicode classes;
//! - an anchored, leftmost-first, minimized DFA over atoms, `[state][32] -> u8`, bit 7 of an entry = a
//!   match ends after this character, state 0 = dead, state 1 = start;
//! - per-atom flags (whitespace, CR/LF, letter, digit, cascade boundary, segment kind).
//!
//! The engine runs the DFA from a piece start until it dies; the last accepting position is the piece
//! end (leftmost-first semantics are in the DFA). Two small rules make it exact:
//! - **give-back** replaces `\s+(?!\S)`, which is compiled out of the DFA: a match of ≥2 characters that
//!   ends in non-CR/LF whitespace (only the `\s+` alternative can produce one) and is followed by a
//!   character that is neither whitespace nor a cascade boundary gives back its last character;
//! - **gaps** (DeepSeek only): characters where no match starts form one piece, but a gap never spans
//!   two cascade segments (a CJK-range run and the text around it are split separately by HF).
//!
//! DeepSeek's three Splits (`\p{N}{1,3}`, then `[一-龥぀-ゟ゠-ヿ]+`, then the main regex) are folded into
//! one pass: `\p{N}{1,3} | R3 restricted to CJK | R3 restricted to ¬(N ∪ CJK)`; N ∪ CJK is the
//! "boundary" for the give-back rule, because at a segment end the look-ahead sees end-of-text.

pub const F_WS: u8 = 1;
pub const F_NL: u8 = 2;
pub const F_L: u8 = 4;
pub const F_N: u8 = 8;
pub const F_BOUND: u8 = 16;
pub const F_SEG: u8 = 32;

/// A generated DFA (`src/tables`). Its methods index the tables unchecked, so only the generated tables
/// in this crate may construct one.
pub struct DfaTables {
    pub(crate) ascii: &'static [u8; 128],
    pub(crate) stage1: &'static [u16; 4352],
    pub(crate) stage2: &'static [[u8; 256]],
    pub(crate) trans: &'static [u8],
    /// `trans` indexed by ASCII byte: `[state][128]` (one load per ASCII character).
    pub(crate) trans128: &'static [u8],
    pub(crate) flags: &'static [u8; 32],
    pub(crate) atoms: usize,
    pub(crate) states: usize,
}

/// Decode the UTF-8 scalar at `s[i]` (`s` is valid UTF-8): (code point, length).
#[inline(always)]
pub fn decode_at(s: &[u8], i: usize) -> (u32, usize) {
    let b0 = s[i] as u32;
    if b0 < 0x80 {
        (b0, 1)
    } else if b0 < 0xE0 {
        (((b0 & 0x1F) << 6) | (s[i + 1] as u32 & 0x3F), 2)
    } else if b0 < 0xF0 {
        (
            ((b0 & 0x0F) << 12) | ((s[i + 1] as u32 & 0x3F) << 6) | (s[i + 2] as u32 & 0x3F),
            3,
        )
    } else {
        (
            ((b0 & 0x07) << 18)
                | ((s[i + 1] as u32 & 0x3F) << 12)
                | ((s[i + 2] as u32 & 0x3F) << 6)
                | (s[i + 3] as u32 & 0x3F),
            4,
        )
    }
}

impl DfaTables {
    /// (atoms, states): the size of the code-point classes and of the automaton.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.atoms, self.states)
    }

    #[inline(always)]
    pub fn atom_cp(&self, cp: u32) -> u8 {
        if cp < 128 {
            self.ascii[cp as usize]
        } else {
            self.stage2[self.stage1[(cp >> 8) as usize] as usize][(cp & 0xFF) as usize]
        }
    }

    /// (atom, byte length) of the character at `s[j]`.
    #[inline(always)]
    pub fn atom_at(&self, s: &[u8], j: usize) -> (u8, usize) {
        let b = s[j];
        if b < 0x80 {
            (self.ascii[b as usize], 1)
        } else {
            let (cp, l) = decode_at(s, j);
            (
                self.stage2[self.stage1[(cp >> 8) as usize] as usize][(cp & 0xFF) as usize],
                l,
            )
        }
    }

    #[inline(always)]
    pub fn flags_at(&self, s: &[u8], j: usize) -> u8 {
        self.flags[self.atom_at(s, j).0 as usize]
    }

    /// End of the pre-token that starts at `i`, or 0 if no match starts there (a gap character).
    #[inline(always)]
    pub fn piece_end(&self, s: &[u8], i: usize) -> usize {
        let n = s.len();
        let mut st = 1usize;
        let mut j = i;
        let mut last = 0usize;
        while j < n {
            let b = s[j];
            let x;
            if b < 0x80 {
                // SAFETY: st < states (table entries are state ids), b < 128
                x = unsafe { *self.trans128.get_unchecked((st << 7) | b as usize) };
                if x == 0 {
                    break;
                }
                j += 1;
            } else {
                let (cp, l) = decode_at(s, j);
                let a = self.stage2[self.stage1[(cp >> 8) as usize] as usize][(cp & 0xFF) as usize];
                x = unsafe { *self.trans.get_unchecked((st << 5) | a as usize) };
                if x == 0 {
                    break;
                }
                j += l;
            }
            st = (x & 0x7F) as usize;
            last = if x & 0x80 != 0 { j } else { last };
        }
        if last == 0 {
            return 0;
        }
        // give-back (`\s+(?!\S)`): only a whitespace-only match can end in non-CR/LF whitespace
        if last < n {
            let mut lc = last - 1;
            while s[lc] & 0xC0 == 0x80 {
                lc -= 1;
            }
            if lc > i
                && self.flags_at(s, lc) & (F_WS | F_NL) == F_WS
                && self.flags_at(s, last) & (F_WS | F_BOUND) == 0
            {
                return lc;
            }
        }
        last
    }

    /// Call `f(start, end)` for every pre-token of `s` (a segment with no special tokens), in order.
    /// One call site for `f`, so the encode sink inlines into the DFA loop.
    #[inline(always)]
    pub fn for_each_piece<F: FnMut(usize, usize)>(&self, s: &[u8], mut f: F) {
        let n = s.len();
        let mut i = 0;
        while i < n {
            let e = self.piece_at(s, i);
            f(i, e);
            i = e;
        }
    }

    /// End of the piece starting at `i`: a match, or a gap where no match starts.
    #[inline(always)]
    pub(crate) fn piece_at(&self, s: &[u8], i: usize) -> usize {
        match self.piece_end(s, i) {
            0 => self.gap_end(s, i),
            e => e,
        }
    }

    /// End of a gap piece starting at `i`: characters where no match starts, within one cascade segment.
    #[inline(never)]
    fn gap_end(&self, s: &[u8], i: usize) -> usize {
        let (a0, l0) = self.atom_at(s, i);
        let seg = self.flags[a0 as usize] & F_SEG;
        let mut e = i + l0;
        while e < s.len() {
            let (a, l) = self.atom_at(s, e);
            if self.flags[a as usize] & F_SEG != seg || self.piece_end(s, e) != 0 {
                break;
            }
            e += l;
        }
        e
    }
}

/// Which pre-tokenizer pattern a tokenizer uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pattern {
    /// Llama-3 regex: GLM-5.3.
    Llama3,
    /// Qwen4 regex (`[\p{L}\p{M}]+`, single-digit `\p{N}`).
    Qwen4,
    /// DeepSeek V4.1's three-Split cascade.
    DeepSeek,
    /// Kimi K3/K3.1's tiktoken regex.
    Kimi,
}

impl Pattern {
    pub fn tables(self) -> &'static DfaTables {
        match self {
            Pattern::Llama3 => &crate::tables::llama3_dfa::LLAMA3,
            Pattern::Qwen4 => &crate::tables::qwen4_dfa::QWEN4,
            Pattern::DeepSeek => &crate::tables::deepseek_dfa::DEEPSEEK,
            Pattern::Kimi => &crate::tables::kimi_dfa::KIMI,
        }
    }

    /// Safe cut positions for parallel encoding of one special-token-free segment, about every `target`
    /// bytes. A cut is placed
    /// (a) right after a '\n' whose next character is not whitespace, or
    /// (b) at a ' ' whose previous character is a letter and whose next character is a letter outside the
    ///     pattern's isolated script (DeepSeek: the CJK ranges; Kimi: Han).
    ///
    /// No pre-token can span either position, and the pre-token starting there does not depend on the text
    /// before it (no pattern has look-behind):
    /// - (a) every alternative that can contain '\n' ends at the last newline of its run or continues only
    ///   through whitespace; letter/punctuation alternatives exclude '\r\n' from their optional prefix.
    ///   DeepSeek's cascade does not change this ('\n' is in no digit or CJK run).
    /// - (b) letter-run alternatives stop at the space; at the space the letter alternative with the optional
    ///   one-character prefix matches (` ` + letters): Llama-3 `[^\r\n\p{L}\p{N}]?\p{L}+`, DeepSeek
    ///   `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+` (the next letter is not CJK, so it is in the same segment),
    ///   Qwen4 `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`, Kimi `[^\r\n\p{L}\p{N}]?[Lu…]*[Ll…]+` or `…[Lu…]+[Ll…]*` (the next letter is not Han).
    ///
    /// The fuzz suite checks this with a cut at every safe position.
    pub fn safe_cuts(self, s: &[u8], target: usize) -> Vec<usize> {
        // A cut at `from` must move `from` forward.
        let target = target.max(1);
        let t = self.tables();
        let mut cuts = vec![0];
        let mut from = target;
        while from < s.len() {
            let mut found = None;
            let mut q = from;
            while let Some(off) = memchr::memchr2(b'\n', b' ', &s[q..]) {
                let at = q + off;
                if at + 1 >= s.len() {
                    break;
                }
                if s[at] == b'\n' {
                    if t.flags_at(s, at + 1) & F_WS == 0 {
                        found = Some(at + 1);
                        break;
                    }
                } else if at > 0 {
                    let mut p = at - 1;
                    while p > 0 && (s[p] & 0xC0) == 0x80 {
                        p -= 1;
                    }
                    let fp = t.flags_at(s, p);
                    let fnx = t.flags_at(s, at + 1);
                    if fp & F_L != 0 && fnx & F_L != 0 && fnx & F_SEG == 0 {
                        found = Some(at);
                        break;
                    }
                }
                q = at + 1;
            }
            match found {
                Some(at) => {
                    cuts.push(at);
                    from = at + target;
                }
                None => break,
            }
        }
        cuts.push(s.len());
        cuts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The engine indexes these tables unchecked: every row must be as long as it assumes.
    #[test]
    fn generated_tables_have_the_dimensions_the_engine_indexes() {
        for pattern in [
            Pattern::Llama3,
            Pattern::Qwen4,
            Pattern::DeepSeek,
            Pattern::Kimi,
        ] {
            let t = pattern.tables();
            let (atoms, states) = t.dimensions();
            assert!(atoms <= 32, "{pattern:?}");
            assert_eq!(t.trans.len(), states * 32, "{pattern:?}");
            assert_eq!(t.trans128.len(), states * 128, "{pattern:?}");
            let blocks = t.stage2.len();
            assert!(
                t.stage1.iter().all(|&b| usize::from(b) < blocks),
                "{pattern:?}"
            );
            assert!(
                t.stage2.iter().flatten().all(|&a| usize::from(a) < atoms),
                "{pattern:?}"
            );
            assert!(
                t.ascii.iter().all(|&a| usize::from(a) < atoms),
                "{pattern:?}"
            );
        }
    }

    #[test]
    fn qwen4_dfa_splits_marks_and_single_digits() {
        let split = |pat: Pattern, text: &str| -> Vec<String> {
            let mut out = Vec::new();
            pat.tables().for_each_piece(text.as_bytes(), |a, b| {
                out.push(text[a..b].to_string());
            });
            out
        };
        // Qwen4 splits each digit individually (\p{N}), unlike Llama3 (\p{N}{1,3}).
        assert_eq!(
            split(Pattern::Qwen4, "x1234"),
            vec!["x", "1", "2", "3", "4"]
        );
        assert_eq!(split(Pattern::Llama3, "x1234"), vec!["x", "123", "4"]);
        // Qwen4 keeps combining marks [\p{L}\p{M}]+ attached to their base letter.
        assert_eq!(
            split(Pattern::Qwen4, " cafe\u{0301} ok"),
            vec![" cafe\u{0301}", " ok"]
        );
    }
}
