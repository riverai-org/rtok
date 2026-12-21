//! Generate `src/tables/{llama3,qwen4,deepseek,kimi}_dfa.rs`: the atom-DFA pre-tokenizer tables.
//!
//! For each supported pre-tokenizer pattern:
//! 1. parse it with regex-syntax (with `\s+(?!\S)|` removed: the engine's one-character give-back rule
//!    replaces the look-ahead; for DeepSeek the three-Split cascade is folded into one pass);
//! 2. split the code points into *atoms*: equivalence classes over every class and literal in the pattern,
//!    plus the flag sets the engine needs (letters, whitespace, CR/LF, segment/boundary sets);
//! 3. rewrite the pattern over atom ids and build a minimized, anchored, leftmost-first DFA with
//!    regex-automata; export it as a flat `[state][32 atoms] -> u8` table whose top bit marks
//!    "a match ends after this character";
//! 4. export the code point -> atom map as an ASCII table plus a two-level table over 256-cp blocks.
//!
//! The Unicode classes must be the *reference engine's*: Oniguruma for the HF tokenizer.json models
//! (GLM, Qwen4, DeepSeek) and regex-syntax (fancy-regex) for Kimi's tiktoken. For the HF patterns every
//! primitive class is compared code point by code point between regex-syntax and Oniguruma; any
//! disagreement aborts generation. For Kimi the same comparison is printed (it explains how the
//! converted tokenizer.json, which runs on Oniguruma, can differ from tiktoken).
//!
//! Usage: rtok-gen <out dir (src/tables)>
use regex_automata::{
    Anchored, Input, MatchKind,
    dfa::{Automaton, StartKind, dense},
    nfa::thompson,
    util::primitives::StateID,
};
use regex_syntax::hir::{
    Class, ClassBytes, ClassBytesRange, ClassUnicode, ClassUnicodeRange, Hir, HirKind, Repetition,
};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::Write;

pub const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub const QWEN4: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub const DSV_1: &str = r"\p{N}{1,3}";
pub const DSV_2: &str = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";
pub const DSV_3: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
pub const KIMI: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// atom flag bits (must match src/pretok.rs)
const F_WS: u8 = 1;
const F_NL: u8 = 2;
const F_L: u8 = 4;
const F_N: u8 = 8;
const F_BOUND: u8 = 16;
const F_SEG: u8 = 32;

fn parse(p: &str) -> Hir {
    regex_syntax::ParserBuilder::new()
        .unicode(true)
        .utf8(true)
        .build()
        .parse(p)
        .unwrap()
}

fn uclass(p: &str) -> ClassUnicode {
    match parse(p).kind() {
        HirKind::Class(Class::Unicode(c)) => c.clone(),
        HirKind::Literal(l) => {
            let s = std::str::from_utf8(&l.0).unwrap();
            ClassUnicode::new(s.chars().map(|c| ClassUnicodeRange::new(c, c)))
        }
        k => panic!("not a class: {p} {k:?}"),
    }
}

fn set_of(c: &ClassUnicode) -> Vec<(u32, u32)> {
    c.ranges()
        .iter()
        .map(|r| (r.start() as u32, r.end() as u32))
        .collect()
}

fn collect_sets(h: &Hir, sets: &mut Vec<Vec<(u32, u32)>>) {
    match h.kind() {
        HirKind::Class(Class::Unicode(c)) => sets.push(set_of(c)),
        HirKind::Class(Class::Bytes(b)) => {
            assert!(b.ranges().is_empty(), "byte class in unicode pattern")
        }
        HirKind::Literal(l) => {
            for ch in std::str::from_utf8(&l.0).unwrap().chars() {
                sets.push(vec![(ch as u32, ch as u32)]);
            }
        }
        HirKind::Repetition(r) => collect_sets(&r.sub, sets),
        HirKind::Capture(c) => collect_sets(&c.sub, sets),
        HirKind::Concat(v) | HirKind::Alternation(v) => {
            v.iter().for_each(|x| collect_sets(x, sets))
        }
        HirKind::Empty => {}
        HirKind::Look(_) => panic!("look-around left in pattern"),
    }
}

fn contains(set: &[(u32, u32)], c: u32) -> bool {
    let i = set.partition_point(|&(_, e)| e < c);
    i < set.len() && set[i].0 <= c
}

struct Atoms {
    iv: Vec<(u32, u32, u8)>,
    n: usize,
}

fn atoms(sets: &[Vec<(u32, u32)>]) -> Atoms {
    let mut bp: Vec<u32> = vec![0, 0x110000];
    for s in sets {
        for &(a, b) in s {
            bp.push(a);
            bp.push(b + 1);
        }
    }
    bp.sort();
    bp.dedup();
    // atom 0 is reserved for nothing in particular; ids are assigned in order of first appearance,
    // ASCII first, so the common atoms get small ids.
    let mut sigmap: BTreeMap<Vec<usize>, u8> = BTreeMap::new();
    let mut iv = vec![];
    for w in bp.windows(2) {
        let (a, b) = (w[0], w[1] - 1);
        let sig: Vec<usize> = sets
            .iter()
            .enumerate()
            .filter(|(_, s)| contains(s, a))
            .map(|(i, _)| i)
            .collect();
        let n = sigmap.len();
        let id = *sigmap.entry(sig).or_insert(n as u8);
        iv.push((a, b, id));
    }
    let n = sigmap.len();
    assert!(n <= 32, "{n} atoms > 32");
    Atoms { iv, n }
}

fn atoms_of(at: &Atoms, set: &[(u32, u32)]) -> ClassBytes {
    let mut ids: Vec<u8> = at
        .iv
        .iter()
        .filter(|(a, _, _)| contains(set, *a))
        .map(|x| x.2)
        .collect();
    // every interval of an atom must agree (atoms refine every set)
    for &(a, b, id) in &at.iv {
        if ids.contains(&id) {
            assert!(
                contains(set, a) && contains(set, b),
                "atom {id} straddles a set"
            );
        }
    }
    ids.sort();
    ids.dedup();
    ClassBytes::new(ids.into_iter().map(|i| ClassBytesRange::new(i, i)))
}

fn rewrite(h: &Hir, at: &Atoms) -> Hir {
    match h.kind() {
        HirKind::Class(Class::Unicode(c)) => Hir::class(Class::Bytes(atoms_of(at, &set_of(c)))),
        HirKind::Literal(l) => Hir::concat(
            std::str::from_utf8(&l.0)
                .unwrap()
                .chars()
                .map(|ch| Hir::class(Class::Bytes(atoms_of(at, &[(ch as u32, ch as u32)]))))
                .collect(),
        ),
        HirKind::Repetition(r) => Hir::repetition(Repetition {
            min: r.min,
            max: r.max,
            greedy: r.greedy,
            sub: Box::new(rewrite(&r.sub, at)),
        }),
        HirKind::Capture(c) => rewrite(&c.sub, at),
        HirKind::Concat(v) => Hir::concat(v.iter().map(|x| rewrite(x, at)).collect()),
        HirKind::Alternation(v) => Hir::alternation(v.iter().map(|x| rewrite(x, at)).collect()),
        HirKind::Empty => Hir::empty(),
        HirKind::Class(Class::Bytes(b)) if b.ranges().is_empty() => h.clone(),
        _ => panic!(),
    }
}

/// Intersect every class in `h` with `mask` (DeepSeek: restrict the main regex to one cascade segment kind).
fn mask_classes(h: &Hir, mask: &ClassUnicode) -> Hir {
    match h.kind() {
        HirKind::Class(Class::Unicode(c)) => {
            let mut c = c.clone();
            c.intersect(mask);
            Hir::class(Class::Unicode(c))
        }
        HirKind::Literal(l) => {
            let ok = std::str::from_utf8(&l.0).unwrap().chars().all(|ch| {
                mask.ranges()
                    .iter()
                    .any(|r| r.start() <= ch && ch <= r.end())
            });
            if ok { h.clone() } else { Hir::fail() }
        }
        HirKind::Repetition(r) => Hir::repetition(Repetition {
            min: r.min,
            max: r.max,
            greedy: r.greedy,
            sub: Box::new(mask_classes(&r.sub, mask)),
        }),
        HirKind::Capture(c) => mask_classes(&c.sub, mask),
        HirKind::Concat(v) => Hir::concat(v.iter().map(|x| mask_classes(x, mask)).collect()),
        HirKind::Alternation(v) => {
            Hir::alternation(v.iter().map(|x| mask_classes(x, mask)).collect())
        }
        _ => h.clone(),
    }
}

/// Compare regex-syntax's class with Oniguruma's for every scalar value. Returns the disagreeing code points.
fn onig_vs_syntax(p: &str) -> Vec<u32> {
    let rs = set_of(&uclass(p));
    let re = onig::Regex::new(&format!(r"\A(?:{p})\z")).unwrap();
    let mut bad = vec![];
    let mut buf = [0u8; 4];
    for cp in 0u32..0x110000 {
        let Some(ch) = char::from_u32(cp) else {
            continue;
        };
        let a = re.is_match(ch.encode_utf8(&mut buf));
        if a != contains(&rs, cp) {
            bad.push(cp);
        }
    }
    bad
}

struct Out {
    name: &'static str,
    text: String,
    states: usize,
    atoms: usize,
}

fn build(name: &'static str, doc: &str, hir: &Hir, flag_sets: &[(u8, ClassUnicode)]) -> Out {
    let mut sets = vec![];
    collect_sets(hir, &mut sets);
    for (_, c) in flag_sets {
        sets.push(set_of(c));
    }
    let at = atoms(&sets);
    let ah = rewrite(hir, &at);
    let nfa = thompson::Compiler::new()
        .configure(
            thompson::Config::new()
                .utf8(false)
                .nfa_size_limit(None)
                .shrink(true)
                .which_captures(thompson::WhichCaptures::None),
        )
        .build_from_hir(&ah)
        .unwrap();
    let dfa = dense::Builder::new()
        .configure(
            dense::DFA::config()
                .match_kind(MatchKind::LeftmostFirst)
                .start_kind(StartKind::Anchored)
                .byte_classes(false)
                .minimize(true),
        )
        .build_from_nfa(&nfa)
        .unwrap();
    // number the states reachable over atom symbols; dead = 0
    let s0 = dfa
        .start_state_forward(&Input::new("").anchored(Anchored::Yes))
        .unwrap();
    let mut idx: HashMap<StateID, u8> = HashMap::new();
    let mut order: Vec<StateID> = vec![];
    let mut q = VecDeque::new();
    let dead = {
        // find the dead state: any state with is_dead_state
        let mut d = None;
        let mut seen = std::collections::HashSet::new();
        let mut qq = VecDeque::from([s0]);
        seen.insert(s0);
        while let Some(s) = qq.pop_front() {
            if dfa.is_dead_state(s) {
                d = Some(s);
            }
            for a in 0..at.n as u8 {
                let t = dfa.next_state(s, a);
                if seen.insert(t) {
                    qq.push_back(t);
                }
            }
        }
        d.expect("no dead state")
    };
    idx.insert(dead, 0);
    order.push(dead);
    idx.insert(s0, 1);
    order.push(s0);
    q.push_back(s0);
    while let Some(s) = q.pop_front() {
        for a in 0..at.n as u8 {
            let t = dfa.next_state(s, a);
            if let std::collections::hash_map::Entry::Vacant(e) = idx.entry(t) {
                let k = order.len();
                assert!(k < 128, "more than 127 states");
                e.insert(k as u8);
                order.push(t);
                q.push_back(t);
            }
        }
    }
    let ns = order.len();
    let mut trans = vec![0u8; ns * 32];
    for (si, &s) in order.iter().enumerate() {
        if si == 0 {
            continue;
        }
        for a in 0..at.n as u8 {
            let t = dfa.next_state(s, a);
            let ti = idx[&t];
            let acc = ti != 0 && dfa.is_match_state(dfa.next_eoi_state(t));
            trans[si * 32 + a as usize] = ti | if acc { 0x80 } else { 0 };
        }
    }
    // the start state itself never accepts (no pattern matches the empty string)
    assert!(
        !dfa.is_match_state(dfa.next_eoi_state(s0)),
        "pattern matches empty"
    );

    // code point -> atom
    let mut cp_atom = vec![0u8; 0x110000];
    for &(a, b, id) in &at.iv {
        for c in a..=b {
            cp_atom[c as usize] = id;
        }
    }
    let mut flags = [0u8; 32];
    assert!(
        at.n <= flags.len(),
        "{} atoms do not fit the flag table",
        at.n
    );
    for (a, flag) in flags.iter_mut().enumerate().take(at.n) {
        let rep = at.iv.iter().find(|x| x.2 as usize == a).unwrap().0;
        for (f, c) in flag_sets {
            if contains(&set_of(c), rep) {
                *flag |= f;
            }
        }
    }
    let mut blocks: Vec<Vec<u8>> = vec![];
    let mut bmap: HashMap<Vec<u8>, u16> = HashMap::new();
    let mut stage1 = vec![0u16; 0x110000 / 256];
    for b in 0..stage1.len() {
        let blk = cp_atom[b * 256..b * 256 + 256].to_vec();
        let n = bmap.len() as u16;
        let id = *bmap.entry(blk.clone()).or_insert_with(|| {
            blocks.push(blk);
            n
        });
        stage1[b] = id;
    }

    let mut t = String::new();
    let up = name.to_uppercase();
    writeln!(t, "// @generated by tools/gen.rs -- do not edit.").unwrap();
    writeln!(t, "// {doc}").unwrap();
    writeln!(
        t,
        "// {} atoms, {} DFA states (incl. dead), {} unique 256-cp blocks.",
        at.n,
        ns,
        blocks.len()
    )
    .unwrap();
    writeln!(t, "use crate::pretok::DfaTables;").unwrap();
    write!(t, "static ASCII: [u8; 128] = [").unwrap();
    for atom in &cp_atom[..128] {
        write!(t, "{atom},").unwrap();
    }
    writeln!(t, "];").unwrap();
    write!(t, "static STAGE1: [u16; {}] = [", stage1.len()).unwrap();
    for (i, v) in stage1.iter().enumerate() {
        if i % 64 == 0 {
            write!(t, "\n    ").unwrap();
        }
        write!(t, "{v},").unwrap();
    }
    writeln!(t, "\n];").unwrap();
    writeln!(t, "static STAGE2: [[u8; 256]; {}] = [", blocks.len()).unwrap();
    for blk in &blocks {
        write!(t, "    [").unwrap();
        for v in blk {
            write!(t, "{v},").unwrap();
        }
        writeln!(t, "],").unwrap();
    }
    writeln!(t, "];").unwrap();
    write!(t, "static TRANS: [u8; {}] = [", ns * 32).unwrap();
    for (i, v) in trans.iter().enumerate() {
        if i % 32 == 0 {
            write!(t, "\n    ").unwrap();
        }
        write!(t, "{v},").unwrap();
    }
    writeln!(t, "\n];").unwrap();
    // the same transitions indexed directly by ASCII byte: [state][128]
    write!(t, "static TRANS128: [u8; {}] = [", ns * 128).unwrap();
    for si in 0..ns {
        write!(t, "\n    ").unwrap();
        for c in 0..128 {
            write!(t, "{},", trans[si * 32 + cp_atom[c] as usize]).unwrap();
        }
    }
    writeln!(t, "\n];").unwrap();
    write!(t, "static FLAGS: [u8; 32] = [").unwrap();
    for v in flags {
        write!(t, "{v},").unwrap();
    }
    writeln!(t, "];").unwrap();
    writeln!(
        t,
        "pub static {up}: DfaTables = DfaTables {{ ascii: &ASCII, stage1: &STAGE1, stage2: &STAGE2, trans: &TRANS, trans128: &TRANS128, flags: &FLAGS, atoms: {}, states: {} }};",
        at.n, ns
    )
    .unwrap();
    Out {
        name,
        text: t,
        states: ns,
        atoms: at.n,
    }
}

fn main() {
    let out_dir = std::path::PathBuf::from(std::env::args().nth(1).expect("out dir"));
    let strip = |p: &str| p.replace(r"\s+(?!\S)|", "");
    let cl = |p: &str| uclass(p);
    let crlf = ClassUnicode::new([
        ClassUnicodeRange::new('\n', '\n'),
        ClassUnicodeRange::new('\r', '\r'),
    ]);
    let cjk = ClassUnicode::new([
        ClassUnicodeRange::new('\u{4e00}', '\u{9fa5}'),
        ClassUnicodeRange::new('\u{3040}', '\u{309f}'),
        ClassUnicodeRange::new('\u{30a0}', '\u{30ff}'),
    ]);

    // ---- reference-engine agreement for the HF patterns (Oniguruma) ----
    let hf_prims = [
        r"\p{L}", r"\p{N}", r"\s", r"\p{M}", r"\p{P}", r"\p{S}", r"(?i:s)", r"(?i:t)", r"(?i:r)",
        r"(?i:e)", r"(?i:v)", r"(?i:m)", r"(?i:l)", r"(?i:d)",
    ];
    let mut fatal = false;
    for p in hf_prims {
        let bad = onig_vs_syntax(p);
        eprintln!(
            "onig vs regex-syntax {p:>10}: {} disagreements {:x?}",
            bad.len(),
            &bad[..bad.len().min(12)]
        );
        if !bad.is_empty() {
            fatal = true;
        }
    }
    for p in [
        r"\p{Han}", r"\p{Lu}", r"\p{Ll}", r"\p{Lt}", r"\p{Lm}", r"\p{Lo}",
    ] {
        let bad = onig_vs_syntax(p);
        eprintln!(
            "(kimi, informational) onig vs regex-syntax {p:>8}: {} disagreements {:x?}",
            bad.len(),
            &bad[..bad.len().min(12)]
        );
    }
    assert!(
        !fatal,
        "Oniguruma and regex-syntax disagree on a class used by an HF pattern"
    );

    let mut outs = vec![];
    // ---- Llama-3 (GLM-5.3) ----
    {
        let h = parse(&strip(LLAMA3));
        let fs = [
            (F_WS, cl(r"\s")),
            (F_NL, crlf.clone()),
            (F_L, cl(r"\p{L}")),
            (F_N, cl(r"\p{N}")),
        ];
        outs.push(build(
            "llama3",
            "Llama-3 / GLM pattern (Oniguruma classes)",
            &h,
            &fs,
        ));
    }
    // ---- Qwen4 (Qwen4-35B-A3B, Qwen4Tokenizer) ----
    {
        let h = parse(&strip(QWEN4));
        let fs = [
            (F_WS, cl(r"\s")),
            (F_NL, crlf.clone()),
            (F_L, cl(r"\p{L}")),
            (F_N, cl(r"\p{N}")),
        ];
        outs.push(build("qwen4", "Qwen4 pattern (Oniguruma classes)", &h, &fs));
    }
    // ---- DeepSeek V4.1: the three-Split cascade as one pass ----
    {
        let mut ncjk = cjk.clone();
        ncjk.union(&cl(r"\p{N}"));
        let mut rest = ncjk.clone();
        rest.negate();
        let r3 = parse(&strip(DSV_3));
        let h = Hir::alternation(vec![
            parse(DSV_1),
            mask_classes(&r3, &cjk),
            mask_classes(&r3, &rest),
        ]);
        let _ = parse(DSV_2); // the CJK split itself: its class is `cjk` above
        let fs = [
            (F_WS, cl(r"\s")),
            (F_NL, crlf.clone()),
            (F_L, cl(r"\p{L}")),
            (F_N, cl(r"\p{N}")),
            (F_BOUND, ncjk.clone()),
            (F_SEG, cjk.clone()),
        ];
        // N and CJK must not overlap (the cascade's segment kinds are disjoint)
        let mut x = cjk.clone();
        x.intersect(&cl(r"\p{N}"));
        assert!(x.ranges().is_empty());
        outs.push(build(
            "deepseek",
            "DeepSeek V4.1: \\p{N}{1,3} | R3 within CJK | R3 outside N and CJK (Oniguruma classes)",
            &h,
            &fs,
        ));
    }
    // ---- Kimi K3/K3.1 (tiktoken, fancy-regex/regex-syntax classes) ----
    {
        let h = parse(&strip(KIMI));
        let fs = [
            (F_WS, cl(r"\s")),
            (F_NL, crlf.clone()),
            (F_L, cl(r"\p{L}")),
            (F_N, cl(r"\p{N}")),
            (F_SEG, cl(r"\p{Han}")),
        ];
        outs.push(build(
            "kimi",
            "Kimi K3/K3.1 tiktoken pattern (regex-syntax 0.8.11 classes, Unicode 16.0)",
            &h,
            &fs,
        ));
    }
    for o in outs {
        let p = out_dir.join(format!("{}_dfa.rs", o.name));
        std::fs::write(&p, o.text).unwrap();
        eprintln!(
            "wrote {}: {} atoms, {} states",
            p.display(),
            o.atoms,
            o.states
        );
    }
}
