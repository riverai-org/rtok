//! rtok parity suite.
//!
//! Suites (deterministic inputs, identical on every platform):
//!   corpus:<file>[,<file>...]  every file whole, plus 8 KiB prompts
//!   fuzz:<n>:<seed>            random strings over adversarial pools (incl. this tokenizer's added tokens)
//!   codepoints                 all 1,112,064 scalar values × 10 contexts
//!   edge                       long, whitespace-free, chunk-boundary and special-token edge cases
//!   decode:<n>:<seed>          random id sequences (decode / skip-special decode / DecodeStream)
//!
//! Views (what is digested per case): encode suites → A / B = HF encode(add_special_tokens=false / true)
//! against rtok's `encode` (rtok refuses a post-processor that adds tokens, so both are its one encode),
//! C = special tokens encoded as text (`encode_with(text, false)`), O / P = the IDs, offsets and word ids of HF's `Encoding`
//! with special tokens matched / as text, Q = `encode_plain` against HF without its added tokens,
//! S = the pre-tokenizer's splits; decode suite → D = decode(false), E = decode(true),
//! F = DecodeStream(false) steps, G = DecodeStream(true) steps. Each case digests to one CRC-32 over
//! its views; an expected file holds the per-case CRCs.
//!
//! Commands:
//!   rtok-parity expect <tok> <suite> <out.x> [views]   reference = HF tokenizers 0.23.2 (feature `reference`)
//!   rtok-parity [--simd-cap=native|128|scalar] check <tok> <suite> <exp.x>
//!   rtok-parity [--simd-cap=native|128|scalar] live  <tok> <suite>
//!   (`expect`/`live`: env RTOK_HF=<tokenizer.json> selects a different reference file, e.g. Kimi's converted one)
//!   rtok-parity inputs <tok> <suite> <out.bin>         dump inputs (for an external reference)
//!   rtok-parity cmp    <a.x> <b.x>                     compare two expected files (case indices that differ)
//!   rtok-parity show   <tok> <suite> <idx>...          print inputs and rtok ids for cases
//!
//! Internal checks done by `check` and `live` on every encode case: `decode(encode(text))` is the text
//! (normalized, for a tokenizer with a normalizer),
//! and `encode_cut` (the parallel jobs run in order) equals `encode` in views A and C, with a random
//! target of 1–8 bytes, or 4–64 KiB for texts over 100,000 bytes.
use rayon::prelude::*;
use rtok::Tokenizer;
use std::io::Write;
use std::process::exit;

// ------------------------------------------------------------------ crc32 (IEEE)
const fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}
static CRC: [u32; 256] = crc_table();
#[derive(Clone, Copy)]
struct Crc(u32);
impl Crc {
    fn new() -> Crc {
        Crc(0xFFFF_FFFF)
    }
    fn bytes(&mut self, b: &[u8]) {
        let mut c = self.0;
        for &x in b {
            c = CRC[((c ^ x as u32) & 0xFF) as usize] ^ (c >> 8);
        }
        self.0 = c;
    }
    fn ids(&mut self, ids: &[u32]) {
        self.bytes(&(ids.len() as u32).to_le_bytes());
        for &i in ids {
            self.bytes(&i.to_le_bytes());
        }
    }
    fn blob(&mut self, b: &[u8]) {
        self.bytes(&(b.len() as u32).to_le_bytes());
        self.bytes(b);
    }
    fn done(self) -> u32 {
        !self.0
    }
}

// ------------------------------------------------------------------ rng
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

// ------------------------------------------------------------------ suites
enum Case {
    Text(String),
    Ids(Vec<u32>),
}

struct Suite {
    name: String,
    n: usize,
    make: Box<dyn Fn(usize) -> Case + Sync + Send>,
    is_decode: bool,
}

fn added_contents(t: &Tokenizer) -> Vec<String> {
    t.added_tokens()
        .iter()
        .map(|(b, _)| String::from_utf8(b.clone()).unwrap())
        .collect()
}

const POOL_ASCII: &[&str] = &[
    "a",
    "Z",
    "q",
    "s",
    "S",
    "t",
    "T",
    "re",
    "RE",
    "rE",
    "ve",
    "Ve",
    "m",
    "M",
    "ll",
    "LL",
    "lL",
    "d",
    "D",
    "e",
    "l",
    "r",
    "v",
    "'",
    "'",
    "'",
    "0",
    "7",
    "42",
    "1234",
    " ",
    " ",
    "  ",
    "\t",
    "\n",
    "\r",
    "\r\n",
    "\n\n",
    " \n",
    "\u{b}",
    "\u{c}",
    ".",
    ",",
    "!",
    "?",
    "-",
    "_",
    "(",
    ")",
    "{",
    "}",
    "[",
    "]",
    "\"",
    "<",
    ">",
    "|",
    "/",
    "\\",
    "#",
    "@",
    "$",
    "%",
    "^",
    "&",
    "*",
    "+",
    "=",
    "~",
    "`",
    ":",
    ";",
    "Hello",
    "HTTPServer",
    "fooBar",
    "ABC",
    "don't",
    "I'M",
    "\u{0}",
    "\u{1b}",
    "\u{7f}",
    "\u{1c}",
    "\u{1f}",
];
const POOL_UNI: &[&str] = &[
    "é",
    "e\u{301}",
    "\u{301}",
    "\u{300}\u{301}",
    "ß",
    "ſ",
    "ſt",
    "\u{212a}",
    "\u{fb06}",
    "\u{fb01}",
    "İ",
    "ı",
    "Σ",
    "ς",
    "Ω",
    "\u{2126}",
    "ǅ",
    "ǈ",
    "ǉ",
    "Ä",
    "ö",
    "ж",
    "Ж",
    "ע",
    "ع",
    "ह",
    "\u{93f}",
    "ก",
    "\u{e31}",
    "한",
    "글",
    "日",
    "本",
    "語",
    "中",
    "文",
    "の",
    "カ",
    "ｶ",
    "Ａ",
    "ａ",
    "１",
    "٣",
    "۴",
    "߁",
    "५",
    "²",
    "½",
    "Ⅻ",
    "ⅻ",
    "〇",
    "𝟘",
    "𝔸",
    "\u{a0}",
    "\u{2003}",
    "\u{3000}",
    "\u{85}",
    "\u{2028}",
    "\u{2029}",
    "\u{200b}",
    "\u{feff}",
    "\u{1680}",
    "\u{180e}",
    "\u{202f}",
    "😀",
    "👍🏽",
    "👨‍👩‍👧",
    "🇺🇸",
    "\u{fffd}",
    "\u{10ffff}",
    "\u{e000}",
    "\u{1d400}",
    "’",
    "‘",
    "“",
    "”",
    "—",
    "…",
    "«",
    "»",
    "¿",
    "¡",
    "§",
    "°",
    "€",
    "₿",
    "™",
    // CJK-range edges and kana marks (DeepSeek's split; Kimi's Han)
    "\u{4e00}",
    "\u{9fa5}",
    "\u{9fa6}",
    "\u{3040}",
    "\u{3041}",
    "\u{3096}",
    "\u{3097}",
    "\u{3099}",
    "\u{309b}",
    "\u{309c}",
    "\u{309f}",
    "\u{30a0}",
    "\u{30fb}",
    "\u{30fc}",
    "\u{30ff}",
    "\u{3005}",
    "\u{3007}",
    "\u{2e80}",
    "\u{f900}",
    "\u{20000}",
    "\u{3400}",
    "ア・イ",
    "ー",
    "，",
    "。",
    "！",
    "（",
    "）",
    "：",
    "\u{ff5c}",
    "\u{2581}",
    "\u{3001}",
    // text NFC changes (Qwen3.5/3.6/3.8): singletons, exclusions, out-of-order marks, jamo
    "\u{212b}",
    "\u{f900}",
    "\u{958}",
    "\u{93c}",
    "\u{316}",
    "\u{338}",
    "\u{1100}",
    "\u{1161}",
    "\u{11a8}",
    "\u{651}\u{64e}",
    "\u{b47}\u{b3e}",
    "\u{304b}\u{3099}",
];

fn fragments(specials: &[String]) -> Vec<String> {
    let mut v = vec![];
    for s in specials {
        v.push(s.clone());
        let cs: Vec<char> = s.chars().collect();
        if cs.len() > 2 {
            v.push(cs[..cs.len() - 1].iter().collect());
            v.push(cs[1..].iter().collect());
            v.push(cs[..cs.len() / 2].iter().collect());
            v.push(cs[cs.len() / 2..].iter().collect());
        }
    }
    v.sort();
    v.dedup();
    v
}

fn suite(t: &Tokenizer, spec: &str) -> Suite {
    let parts: Vec<&str> = spec.split(':').collect();
    match parts[0] {
        "corpus" => {
            let mut cases: Vec<String> = vec![];
            for f in parts[1].split(',') {
                let text = std::fs::read_to_string(f).unwrap_or_else(|e| panic!("{f}: {e}"));
                let b = text.as_bytes();
                let mut i = 0;
                let mut prompts = vec![];
                while i < b.len() {
                    let mut e = (i + 8192).min(b.len());
                    while !text.is_char_boundary(e) {
                        e += 1;
                    }
                    prompts.push(text[i..e].to_string());
                    i = e;
                }
                cases.push(text);
                cases.extend(prompts);
            }
            let n = cases.len();
            Suite {
                name: spec.into(),
                n,
                make: Box::new(move |i| Case::Text(cases[i].clone())),
                is_decode: false,
            }
        }
        "fuzz" => {
            let n: usize = parts[1].parse().unwrap();
            let seed: u64 = parts.get(2).map(|s| s.parse().unwrap()).unwrap_or(0x5eed);
            let frags = fragments(&added_contents(t));
            Suite {
                name: spec.into(),
                n,
                make: Box::new(move |k| {
                    let mut r = Rng(seed ^ (k as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 1);
                    let len = r.below(40);
                    let mut s = String::new();
                    for _ in 0..len {
                        let pick = r.below(100);
                        if pick < 50 {
                            s.push_str(POOL_ASCII[r.below(POOL_ASCII.len())]);
                        } else if pick < 85 {
                            s.push_str(POOL_UNI[r.below(POOL_UNI.len())]);
                        } else if pick < 92 && !frags.is_empty() {
                            s.push_str(&frags[r.below(frags.len())]);
                        } else if pick < 95 {
                            // a run of one character class
                            let c = [" ", "a", "中", "1", "!", "\n", "\u{3000}", "A"][r.below(8)];
                            for _ in 0..r.below(70) {
                                s.push_str(c);
                            }
                        } else {
                            loop {
                                let cp = (r.next() % 0x110000) as u32;
                                if let Some(c) = char::from_u32(cp) {
                                    s.push(c);
                                    break;
                                }
                            }
                        }
                    }
                    Case::Text(s)
                }),
                is_decode: false,
            }
        }
        "codepoints" => {
            let templates: [&str; 10] = [
                "a{}b", "'{}", "'{}e", "'{}l", " {}x", "{}{}{}", "1{}2", "\n{} ", "x {}", "{}  y",
            ];
            let cps: Vec<char> = (0u32..0x110000).filter_map(char::from_u32).collect();
            let n = cps.len() * templates.len();
            Suite {
                name: spec.into(),
                n,
                make: Box::new(move |i| {
                    let (ti, ci) = (i / cps.len(), i % cps.len());
                    Case::Text(templates[ti].replace("{}", cps[ci].encode_utf8(&mut [0u8; 4])))
                }),
                is_decode: false,
            }
        }
        "edge" => {
            let cases = edge_cases(&added_contents(t));
            let n = cases.len();
            Suite {
                name: spec.into(),
                n,
                make: Box::new(move |i| Case::Text(cases[i].clone())),
                is_decode: false,
            }
        }
        "decode" => {
            let n: usize = parts[1].parse().unwrap();
            let seed: u64 = parts.get(2).map(|s| s.parse().unwrap()).unwrap_or(0xdec0);
            let vs = t.vocab_size() as u64;
            let mut specials = vec![];
            for id in 0..t.vocab_size() as u32 {
                if t.is_special(id) {
                    specials.push(id);
                }
            }
            // ids of single bytes ≥ 0x80 (to make split / invalid UTF-8) come from encode of byte strings
            let mut byte_ids = vec![];
            for b in 0x80u32..0x100 {
                for id in 0..t.vocab_size() as u32 {
                    if t.token_bytes(id) == Some(&[b as u8][..]) {
                        byte_ids.push(id);
                        break;
                    }
                }
            }
            Suite {
                name: spec.into(),
                n,
                make: Box::new(move |k| {
                    let mut r = Rng(seed ^ (k as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 7);
                    let len = 1 + r.below(24);
                    let mut v = vec![];
                    for _ in 0..len {
                        let p = r.below(100);
                        if p < 60 {
                            v.push((r.next() % vs) as u32);
                        } else if p < 85 && !byte_ids.is_empty() {
                            v.push(byte_ids[r.below(byte_ids.len())]);
                        } else if !specials.is_empty() {
                            v.push(specials[r.below(specials.len())]);
                        }
                    }
                    Case::Ids(v)
                }),
                is_decode: true,
            }
        }
        _ => panic!("unknown suite {spec}"),
    }
}

fn edge_cases(specials: &[String]) -> Vec<String> {
    let mut v: Vec<String> = vec![];
    let rep = |s: &str, n: usize| s.repeat(n);
    // whitespace-free and long runs (incl. Kimi's 25,000-code-point run limit and 400,000-code-point blocks)
    for n in [24_999usize, 25_000, 25_001, 50_001, 100_000] {
        v.push(rep("a", n));
    }
    v.push(rep("ab", 30_000));
    v.push(rep("Ab", 30_000));
    v.push(rep("中文", 20_000));
    v.push(rep("日本語のテキスト", 5_000));
    v.push(rep("한국어", 10_000));
    v.push(rep("ภาษาไทย", 6_000));
    v.push(rep("7", 30_000));
    v.push(rep("!", 30_000));
    v.push(rep("!?", 30_000));
    v.push(rep(" ", 30_000));
    v.push(rep(" ", 30_000) + "x");
    v.push(rep("\n", 30_000));
    v.push(rep(" \n", 20_000));
    v.push(rep("\u{3000}", 26_000) + "x");
    v.push(rep("😀", 26_000));
    v.push(rep("e\u{301}", 20_000));
    v.push(rep("a", 24_998) + " " + &rep("b", 24_998));
    v.push(rep("a", 25_000) + &rep(" ", 25_001) + &rep("b", 25_002));
    v.push(rep("x1", 26_000));
    // a base64-like blob and a long JSON line without spaces
    {
        let mut r = Rng(42);
        let al = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let s: String = (0..120_000).map(|_| al[r.below(64)] as char).collect();
        v.push(s);
        let mut j = String::from("{");
        for k in 0..8_000 {
            j.push_str(&format!("\"key{k}\":[{k},\"v{}\",{{\"x\":null}}],", k * 7));
        }
        j.push('}');
        v.push(j);
    }
    // > 400,000 code points with whitespace (block cut), CJK and mixed
    {
        let mut s = String::new();
        let mut r = Rng(7);
        while s.chars().count() < 420_000 {
            s.push_str(["word ", "Word ", "中文", "\n", "123 ", "don't ", "  ", "。"][r.below(8)]);
        }
        v.push(s);
    }
    // special tokens: all of them back to back, in context, and across Kimi's chunk boundaries
    if !specials.is_empty() {
        v.push(specials.concat());
        v.push(specials.iter().map(|s| format!(" {s}\n")).collect());
        v.push(specials.iter().map(|s| format!("x{s}y")).collect());
        v.push(
            specials
                .iter()
                .map(|s| format!("{s} {s}  {s}\n\n"))
                .collect(),
        );
        let s0 = &specials[specials.len() / 2];
        for k in 0..s0.chars().count() + 1 {
            // special straddling the 25,000-code-point run limit
            v.push(rep("a", 25_000 - k) + s0 + "tail");
        }
        v.push(rep("a", 399_990) + " " + &rep(s0, 3) + " z");
        v.push(rep(&s0.to_string(), 5_000));
        v.push(rep("<|", 10_000));
        v.push(rep("<｜", 10_000));
        v.push(rep("[", 10_000));
    }
    // whitespace mixes
    v.push(rep(" \t \u{a0}\u{3000}\r\n", 2_000) + "end");
    v.push(rep("  \n  x", 3_000));
    v.push(rep("a  \u{2003}", 3_000));
    v.push(String::new());
    v.push(" ".into());
    v.push("\n".into());
    v
}

// ------------------------------------------------------------------ evaluation
/// A, B, C: ids (HF add special tokens no / yes / no, special-token text matched / matched / as text).
/// O, P: ids, offsets and word ids of HF's `Encoding` (as A / as C), or "no offsets" where HF's
/// normalizer changes the text between two added tokens (rtok gives no offsets there).
/// Q: `encode_plain`, the ids of the tokenizer without its added tokens.
/// S: `pieces`, the pre-tokenizer's splits of the text (HF `pre_tokenize`).
const ENC_VIEWS: &str = "ABCOPQS";
const DEC_VIEWS: &str = "DEFG";

/// rtok's `split_special_tokens` for view A, B or C.
fn split_special(v: char) -> bool {
    match v {
        'A' | 'B' => true,
        'C' => false,
        _ => unreachable!(),
    }
}

/// Byte ranges, in one digest.
fn splits_digest(c: &mut Crc, splits: &[(usize, usize)]) {
    for &(a, b) in splits {
        c.bytes(&(a as u64).to_le_bytes());
        c.bytes(&(b as u64).to_le_bytes());
    }
}

/// Ids, offsets and word ids (`u32::MAX` for none), in one digest.
fn encoding_digest(c: &mut Crc, ids: &[u32], offsets: &[(usize, usize)], words: &[u32]) {
    c.ids(ids);
    for &(a, b) in offsets {
        c.bytes(&(a as u64).to_le_bytes());
        c.bytes(&(b as u64).to_le_bytes());
    }
    c.ids(words);
}

fn stream_digest(c: &mut Crc, steps: &[Result<Option<String>, ()>]) {
    c.bytes(&(steps.len() as u32).to_le_bytes());
    for s in steps {
        match s {
            Ok(None) => c.bytes(&[0]),
            Ok(Some(t)) => {
                c.bytes(&[1]);
                c.blob(t.as_bytes());
            }
            Err(()) => c.bytes(&[2]),
        }
    }
}

fn ours_digest(t: &Tokenizer, case: &Case, views: &str) -> u32 {
    let mut c = Crc::new();
    for v in views.chars() {
        match (v, case) {
            ('A' | 'B' | 'C', Case::Text(s)) => c.ids(&t.encode_with(s, split_special(v))),
            ('Q', Case::Text(s)) => {
                let mut ids = Vec::new();
                t.encode_plain(s.as_bytes(), &mut ids);
                c.ids(&ids);
            }
            ('S', Case::Text(s)) => splits_digest(&mut c, &t.pieces(s.as_bytes())),
            ('O' | 'P', Case::Text(s)) => match t.encode_with_offsets(s, v == 'O') {
                Some(e) => encoding_digest(&mut c, &e.ids, &e.offsets, &e.words),
                None => c.bytes(b"no offsets"),
            },
            ('D', Case::Ids(ids)) => c.blob(t.decode(ids, false).as_bytes()),
            ('E', Case::Ids(ids)) => c.blob(t.decode(ids, true).as_bytes()),
            ('F' | 'G', Case::Ids(ids)) => {
                let mut ds = t.decode_stream(v == 'G');
                let steps: Vec<Result<Option<String>, ()>> =
                    ids.iter().map(|&i| ds.step(i).map_err(|_| ())).collect();
                stream_digest(&mut c, &steps);
            }
            _ => panic!("view {v} does not apply"),
        }
    }
    c.done()
}

#[cfg(feature = "reference")]
mod hf {
    use super::*;
    pub struct Hf {
        pub plain: tokenizers::Tokenizer,
        pub nosplit: tokenizers::Tokenizer,
        /// The tokenizer without its added tokens (view Q).
        pub noadded: tokenizers::Tokenizer,
    }
    pub fn load(path: &str) -> Hf {
        let plain = tokenizers::Tokenizer::from_file(path).expect("hf load");
        let mut nosplit = tokenizers::Tokenizer::from_file(path).expect("hf load");
        nosplit.set_encode_special_tokens(true);
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).expect("read")).expect("json");
        config["added_tokens"] = serde_json::json!([]);
        let noadded = tokenizers::Tokenizer::from_bytes(config.to_string()).expect("hf load");
        Hf {
            plain,
            nosplit,
            noadded,
        }
    }
    pub fn encode(h: &Hf, s: &str, v: char) -> Vec<u32> {
        match v {
            'A' => h.plain.encode_fast(s, false).unwrap().get_ids().to_vec(),
            'B' => h.plain.encode_fast(s, true).unwrap().get_ids().to_vec(),
            'C' => h.nosplit.encode_fast(s, false).unwrap().get_ids().to_vec(),
            _ => unreachable!(),
        }
    }
    /// Whether HF's normalizer changes any stretch of `s` between the added tokens `t` matches.
    pub fn normalizes(h: &Hf, t: &Tokenizer, s: &str, split_special: bool) -> bool {
        let Some(normalizer) = h.plain.get_normalizer() else {
            return false;
        };
        t.added_segments(s, split_special)
            .into_iter()
            .any(|segment| match segment {
                rtok::AddedSegment::Text(a, b) => {
                    let mut n = tokenizers::NormalizedString::from(&s[a..b]);
                    tokenizers::Normalizer::normalize(normalizer, &mut n).unwrap();
                    n.get() != &s[a..b]
                }
                rtok::AddedSegment::Tok(..) => false,
            })
    }
    pub fn digest(h: &Hf, t: &Tokenizer, case: &Case, views: &str) -> u32 {
        let mut c = Crc::new();
        for v in views.chars() {
            match (v, case) {
                ('A' | 'B' | 'C', Case::Text(s)) => c.ids(&encode(h, s, v)),
                ('Q', Case::Text(s)) => {
                    c.ids(h.noadded.encode_fast(s.as_str(), false).unwrap().get_ids())
                }
                ('S', Case::Text(s)) => {
                    let mut split = tokenizers::PreTokenizedString::from(s.as_str());
                    if let Some(pre) = h.plain.get_pre_tokenizer() {
                        tokenizers::PreTokenizer::pre_tokenize(pre, &mut split).unwrap();
                    }
                    let ranges: Vec<(usize, usize)> = split
                        .get_splits(
                            tokenizers::OffsetReferential::Original,
                            tokenizers::OffsetType::Byte,
                        )
                        .into_iter()
                        .map(|(_, range, _)| range)
                        .collect();
                    splits_digest(&mut c, &ranges);
                }
                ('O' | 'P', Case::Text(s)) if normalizes(h, t, s, v == 'O') => {
                    c.bytes(b"no offsets")
                }
                ('O' | 'P', Case::Text(s)) => {
                    let hf = if v == 'O' { &h.plain } else { &h.nosplit };
                    let e = hf.encode(s.as_str(), false).unwrap();
                    let words: Vec<u32> = e
                        .get_word_ids()
                        .iter()
                        .map(|w| w.unwrap_or(u32::MAX))
                        .collect();
                    encoding_digest(&mut c, e.get_ids(), e.get_offsets(), &words);
                }
                ('D', Case::Ids(ids)) => c.blob(h.plain.decode(ids, false).unwrap().as_bytes()),
                ('E', Case::Ids(ids)) => c.blob(h.plain.decode(ids, true).unwrap().as_bytes()),
                ('F' | 'G', Case::Ids(ids)) => {
                    let mut ds = h.plain.decode_stream(v == 'G');
                    let steps: Vec<Result<Option<String>, ()>> =
                        ids.iter().map(|&i| ds.step(i).map_err(|_| ())).collect();
                    stream_digest(&mut c, &steps);
                }
                _ => panic!(),
            }
        }
        c.done()
    }
}

/// `s` as view C encodes it: each stretch between the added tokens it matches normalized.
fn normalized(t: &Tokenizer, s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for segment in t.added_segments(s, false) {
        match segment {
            rtok::AddedSegment::Text(a, b) => match t.normalizer().apply(&s.as_bytes()[a..b]) {
                Some(n) => out.push_str(&n),
                None => out.push_str(&s[a..b]),
            },
            rtok::AddedSegment::Tok(_, a, b) => out.push_str(&s[a..b]),
        }
    }
    out
}

/// Internal consistency on a text case: cut jobs with a small random target equal `encode`.
fn internal(t: &Tokenizer, s: &str, k: usize) -> Result<(), String> {
    let mut r = Rng(k as u64 ^ 0xC0FFEE);
    let target = if s.len() > 100_000 {
        1 << (12 + r.below(5))
    } else {
        1 + r.below(8)
    };
    let ids = t.encode_with(s, split_special('C'));
    if t.decode(&ids, false) != normalized(t, s) {
        return Err("decode(encode(text)) != the normalized text".into());
    }
    for v in ['A', 'C'] {
        let a = t.encode_with(s, split_special(v));
        let p = t.encode_cut(s, split_special(v), target);
        if a != p {
            return Err(format!(
                "encode_cut target {target} view {v} differs from encode"
            ));
        }
    }
    Ok(())
}

fn esc(s: &str) -> String {
    if s.len() < 300 {
        format!("{s:?}")
    } else {
        format!(
            "{:?}… ({} bytes)",
            &s[..s.floor_char_boundary(300)],
            s.len()
        )
    }
}

fn write_x(path: &str, views: &str, crcs: &[u32]) {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    f.write_all(b"RTOKX1").unwrap();
    f.write_all(&(views.len() as u32).to_le_bytes()).unwrap();
    f.write_all(views.as_bytes()).unwrap();
    f.write_all(&(crcs.len() as u64).to_le_bytes()).unwrap();
    for c in crcs {
        f.write_all(&c.to_le_bytes()).unwrap();
    }
}

fn read_x(path: &str) -> (String, Vec<u32>) {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert_eq!(&b[..6], b"RTOKX1");
    let nv = u32::from_le_bytes(b[6..10].try_into().unwrap()) as usize;
    let views = String::from_utf8(b[10..10 + nv].to_vec()).unwrap();
    let mut o = 10 + nv;
    let n = u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as usize;
    o += 8;
    let crcs = (0..n)
        .map(|i| u32::from_le_bytes(b[o + 4 * i..o + 4 * i + 4].try_into().unwrap()))
        .collect();
    (views, crcs)
}

fn main() {
    let mut raw_args = std::env::args();
    let prog = raw_args.next().unwrap_or_default();
    let mut simd_cap = rtok::SimdCap::Native;
    let mut a: Vec<String> = vec![prog];
    for arg in raw_args {
        if let Some(v) = arg.strip_prefix("--simd-cap=") {
            simd_cap = match v {
                "native" => rtok::SimdCap::Native,
                "128" | "bits128" => rtok::SimdCap::Bits128,
                "scalar" => rtok::SimdCap::Scalar,
                _ => {
                    eprintln!("unknown --simd-cap={v} (expected native|128|scalar)");
                    exit(2);
                }
            };
        } else {
            a.push(arg);
        }
    }
    if a.len() < 2 {
        eprintln!("see the doc comment at the top of tools/parity.rs");
        exit(2);
    }
    if a[1] == "cmp" {
        let (va, ca) = read_x(&a[2]);
        let (vb, cb) = read_x(&a[3]);
        assert_eq!(ca.len(), cb.len(), "case counts differ");
        let views: String = va.chars().filter(|c| vb.contains(*c)).collect();
        assert!(va == vb, "views differ: {va} vs {vb}");
        let diff: Vec<usize> = (0..ca.len()).filter(|&i| ca[i] != cb[i]).collect();
        println!(
            "{} of {} cases differ (views {views})",
            diff.len(),
            ca.len()
        );
        for i in diff.iter().take(50) {
            println!("  case {i}");
        }
        exit(if diff.is_empty() { 0 } else { 1 });
    }
    let tok_path = &a[2];
    let t0 = std::time::Instant::now();
    let mut t = Tokenizer::from_file(tok_path).unwrap_or_else(|e| {
        eprintln!("rtok load failed: {e}");
        exit(3)
    });
    if simd_cap != rtok::SimdCap::Native {
        t.set_simd_cap(simd_cap);
    }
    if std::env::var("RTOK_KIMI_CHUNKING").as_deref() == Ok("0") {
        // reproduce the converted tokenizer.json (no tokenization_kimi.py chunking)
        t.set_kimi_chunking(false);
        eprintln!("Kimi chunking OFF");
    }
    eprintln!(
        "loaded {tok_path}: {:?}, pattern {:?}, engine {:?}, simd_cap {:?}, {} ids, {} pairs, {} whole-piece entries dropped (not self-reaching), {:.2}s",
        t.model(),
        t.pattern(),
        t.engine(),
        t.simd_cap(),
        t.vocab_size(),
        t.bpe().n_pairs,
        t.dropped_whole,
        t0.elapsed().as_secs_f64()
    );
    let su = suite(&t, &a[3]);
    let default_views = if su.is_decode { DEC_VIEWS } else { ENC_VIEWS };
    match a[1].as_str() {
        "inputs" => {
            let mut f = std::io::BufWriter::new(std::fs::File::create(&a[4]).unwrap());
            f.write_all(if su.is_decode { b"RTOKI1D" } else { b"RTOKI1T" })
                .unwrap();
            f.write_all(&(su.n as u64).to_le_bytes()).unwrap();
            for i in 0..su.n {
                match (su.make)(i) {
                    Case::Text(s) => {
                        f.write_all(&(s.len() as u32).to_le_bytes()).unwrap();
                        f.write_all(s.as_bytes()).unwrap();
                    }
                    Case::Ids(v) => {
                        f.write_all(&(v.len() as u32).to_le_bytes()).unwrap();
                        for x in v {
                            f.write_all(&x.to_le_bytes()).unwrap();
                        }
                    }
                }
            }
            eprintln!("wrote {} cases of {}", su.n, su.name);
        }
        "show" => {
            for idx in &a[4..] {
                let i: usize = idx.parse().unwrap();
                match (su.make)(i) {
                    Case::Text(s) => {
                        println!("case {i}: {}", esc(&s));
                        // rtok's two encodes (view B is view A's); the other
                        // views are digests of offsets and splits, compared by `run`.
                        for v in "AC".chars() {
                            let ids = t.encode_with(&s, split_special(v));
                            println!("  {v}: {} ids {:?}", ids.len(), &ids[..ids.len().min(60)]);
                        }
                    }
                    Case::Ids(ids) => {
                        println!("case {i}: ids {ids:?}");
                        println!(
                            "  D: {:?}\n  E: {:?}",
                            t.decode(&ids, false),
                            t.decode(&ids, true)
                        );
                    }
                }
            }
        }
        #[cfg(feature = "reference")]
        "expect" => {
            let views = a
                .get(5)
                .map(|s| s.as_str())
                .unwrap_or(default_views)
                .to_string();
            let hfp = std::env::var("RTOK_HF")
                .ok()
                .filter(|s| !s.is_empty())
                .unwrap_or(tok_path.clone());
            let h = hf::load(&hfp);
            let crcs: Vec<u32> = (0..su.n)
                .into_par_iter()
                .map(|i| hf::digest(&h, &t, &(su.make)(i), &views))
                .collect();
            write_x(&a[4], &views, &crcs);
            println!(
                "expect {}: {} cases, views {views}, reference HF tokenizers 0.23.2 on {hfp} -> {}",
                su.name, su.n, a[4]
            );
        }
        "check" => {
            let (views, exp) = read_x(&a[4]);
            assert_eq!(
                exp.len(),
                su.n,
                "expected file has {} cases, suite {}",
                exp.len(),
                su.n
            );
            let res: Vec<(usize, Option<String>)> = (0..su.n)
                .into_par_iter()
                .filter_map(|i| {
                    let case = (su.make)(i);
                    let d = ours_digest(&t, &case, &views);
                    if d != exp[i] {
                        return Some((i, None));
                    }
                    if let Case::Text(s) = &case
                        && let Err(e) = internal(&t, s, i)
                    {
                        return Some((i, Some(e)));
                    }
                    None
                })
                .collect();
            let bad: Vec<_> = res.iter().filter(|r| r.1.is_none()).collect();
            let bad_int: Vec<_> = res.iter().filter(|r| r.1.is_some()).collect();
            for (i, e) in res.iter().take(20) {
                let s = match (su.make)(*i) {
                    Case::Text(s) => esc(&s),
                    Case::Ids(v) => format!("{v:?}"),
                };
                eprintln!(
                    "MISMATCH case {i} {}: {s}",
                    e.clone().unwrap_or("vs expected".into())
                );
            }
            println!(
                "check {} [{}]: {} cases, views {views}: {} mismatches vs expected, {} internal (parallel-cut) failures",
                su.name,
                tok_path,
                su.n,
                bad.len(),
                bad_int.len()
            );
            exit(if res.is_empty() { 0 } else { 1 });
        }
        #[cfg(feature = "reference")]
        "live" => {
            let hfp = std::env::var("RTOK_HF")
                .ok()
                .filter(|s| !s.is_empty())
                .unwrap_or(tok_path.clone());
            let h = hf::load(&hfp);
            let views = default_views;
            let fails: Vec<String> = (0..su.n)
                .into_par_iter()
                .filter_map(|i| {
                    let case = (su.make)(i);
                    match &case {
                        Case::Text(s) => {
                            for v in views.chars() {
                                if matches!(v, 'O' | 'P' | 'Q' | 'S') {
                                    let one = v.to_string();
                                    if ours_digest(&t, &case, &one) != hf::digest(&h, &t, &case, &one) {
                                        return Some(format!("case {i} view {v}: {}", esc(s)));
                                    }
                                    continue;
                                }
                                let o = t.encode_with(s, split_special(v));
                                let r = hf::encode(&h, s, v);
                                if o != r {
                                    let k = o.iter().zip(&r).take_while(|(x, y)| x == y).count();
                                    return Some(format!(
                                        "case {i} view {v}: {}\n   first diff at {k}: ours {:?}\n   hf   {:?}",
                                        esc(s),
                                        &o[k.saturating_sub(3)..(k + 6).min(o.len())],
                                        &r[k.saturating_sub(3)..(k + 6).min(r.len())]
                                    ));
                                }
                            }
                            if let Err(e) = internal(&t, s, i) {
                                return Some(format!("case {i}: {e}: {}", esc(s)));
                            }
                            None
                        }
                        Case::Ids(ids) => {
                            if ours_digest(&t, &case, views) != hf::digest(&h, &t, &case, views) {
                                let mut d = String::new();
                                for v in views.chars() {
                                    if ours_digest(&t, &case, &v.to_string()) != hf::digest(&h, &t, &case, &v.to_string()) {
                                        d.push(v);
                                    }
                                }
                                return Some(format!("case {i} ids {ids:?}: views {d} differ; ours D {:?}, hf D {:?}", t.decode(ids, false), h.plain.decode(ids, false).unwrap()));
                            }
                            None
                        }
                    }
                })
                .collect();
            for f in fails.iter().take(15) {
                eprintln!("MISMATCH {f}");
            }
            println!(
                "live {} [{}]: {} cases, views {views}: {} mismatches",
                su.name,
                tok_path,
                su.n,
                fails.len()
            );
            exit(if fails.is_empty() { 0 } else { 1 });
        }
        other => {
            eprintln!("unknown command {other}");
            exit(2)
        }
    }
}
